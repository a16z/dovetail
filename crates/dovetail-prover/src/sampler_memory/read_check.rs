//! Stage 1c read-check sum-check kernel: parallel over records, sparse
//! touched-address slot rounds, L1-resident zero-mul-scatter address rounds
//! (no 256 MiB dense materialization), and fused cache-resident folds.
//!
//! Proves:
//!
//! `v_R = sum_{tau, a, t} eq(r_R, (t, tau)) * ra'(a, t, tau) * Val(a, t, tau)`
//!
//! Slot coordinates (7 or 9) precede eight address coordinates and the record point.

use super::field_ops::{
    eq_table_into, fold_in_place, lt_table_into, scale_i64, Interpolator, ProductSum,
};
use super::parallel::{
    for_each_tile_with_scratches, map_tiles_ordered, tile_size_for, worker_count,
};
use super::{compact_records, MAX_SLOTS};
use crate::sampler::layout::PieceLayout;
use akita_error::AkitaError;
use dovetail_proof::{
    field::Ext2,
    sumcheck::{SumcheckKernel, UnivariatePoly},
};
use dovetail_protocol::{
    claims::eq_table_lsb as eq_table,
    sampler::{
        field_ops::ext_i64,
        layout::{
            has_padding, ADDRESS_VARIABLES, COEFFICIENTS, COL_ACCEPT, COL_BYTE, COL_COUNTER,
            COL_SIGN, COL_V_MINUS, COL_V_PLUS,
        },
    },
};
use dovetail_types::{MlDsa87, ParamSet};
use jolt_field::{Unreduced, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

mod address_rounds;

/// Degree of the read-check sum-check round polynomials.
pub use dovetail_protocol::sampler::STAGE1_DEGREE as READ_CHECK_DEGREE;
const READ_CHECK_POINTS: usize = READ_CHECK_DEGREE + 1;

/// Number of address rounds evaluated directly in L1 per-worker buffers before
/// materializing a compact interleaved table (`4` entries per record = 4 MiB
/// at `N = 32,768`, down from 256 MiB).
const SPARSE_ADDR_ROUNDS: usize = 6;
const DENSE_ADDR_PER_RECORD: usize = COEFFICIENTS >> SPARSE_ADDR_ROUNDS; // 4

/// One accepted slot in chronological order.
#[derive(Clone, Copy, Default)]
pub struct TraceStep {
    pub slot: u16,
    pub byte: u8,
    pub target: u8,
    pub read: i8,
    pub rest: i8,
}

impl TraceStep {
    #[inline]
    fn delta_at(self, address: u8) -> i16 {
        i16::from(self.byte == address) * i16::from(self.rest)
            + i16::from(self.target == address) * i16::from(self.read)
    }

    #[inline]
    pub fn write(self, memory: &mut [i16; COEFFICIENTS]) {
        memory[usize::from(self.target)] += i16::from(self.read);
        memory[usize::from(self.byte)] += i16::from(self.rest);
    }
}

/// Endpoints and quadratic coefficient of the read/address inner product
/// before any slot coordinate is bound. Between the two slots memory changes
/// only by the first slot's write, even when its two destinations coincide.
#[inline]
fn first_pair_terms(memory: &mut [i16; COEFFICIENTS], steps: &[TraceStep]) -> [i16; 3] {
    let first = steps[0];
    let value = memory[usize::from(first.byte)];
    first.write(memory);
    if first.slot & 1 != 0 {
        return [0, value, 0];
    }
    let mut c2 = -first.delta_at(first.byte);
    let mut right = 0;
    if let Some(&second) = steps.get(1) {
        right = memory[usize::from(second.byte)];
        c2 += first.delta_at(second.byte);
        second.write(memory);
    }
    [value, right, c2]
}

/// Compact CSR list of accepted slots per record.
pub struct SparseTrace {
    offsets: Vec<usize>,
    steps: Vec<TraceStep>,
}

impl SparseTrace {
    /// Extract accepted draws and accumulate the read claim over all live slots.
    /// The slot weights cover the padded domain, even for compact rows.
    pub fn collect_packed<P: ParamSet>(
        slots: &[u64],
        masks: &[u64],
        slot_weight: &[Ext2; MAX_SLOTS],
        record_weight: &[Ext2],
    ) -> (Self, Ext2) {
        let (records, stride) = if has_padding::<P>() {
            let records = compact_records::<P>(slots).expect("whole compact sampler records");
            let stride = PieceLayout::TWO_BIT_MASK_STRIDE;
            assert_eq!(records, record_weight.len());
            assert_eq!(masks.len(), records * P::SAMPLER_WORDS_PER_COLUMN * stride);
            (records, stride)
        } else {
            let records = slots.len() / P::LIVE_DRAWS;
            (
                records,
                masks.len() / (P::SAMPLER_WORDS_PER_COLUMN * records),
            )
        };
        Self::collect_records::<P>(records, |t, steps| {
            let row = &slots[P::LIVE_DRAWS * t..P::LIVE_DRAWS * (t + 1)];
            let planes = &masks[P::SAMPLER_WORDS_PER_COLUMN * stride * t
                ..P::SAMPLER_WORDS_PER_COLUMN * stride * (t + 1)];
            let mut inner = Ext2::zero();
            for (half, plane) in planes.chunks_exact(stride).enumerate() {
                let base = 64 * half;
                let read_weight = |mut set: u64| {
                    let mut sum = Ext2::zero();
                    while set != 0 {
                        sum += slot_weight[base + set.trailing_zeros() as usize];
                        set &= set - 1;
                    }
                    sum
                };
                inner += read_weight(plane[COL_V_PLUS]) - read_weight(plane[COL_V_MINUS]);
                let mut accepted = plane[COL_ACCEPT];
                while accepted != 0 {
                    let slot = base + accepted.trailing_zeros() as usize;
                    let word = row[slot];
                    let read = ((word >> COL_V_PLUS) & 1) as i8 - ((word >> COL_V_MINUS) & 1) as i8;
                    let signed = 1 - 2 * ((word >> COL_SIGN) & 1) as i8;
                    steps.push(TraceStep {
                        slot: trace_slot(slot),
                        byte: (word >> COL_BYTE) as u8,
                        target: 255 - ((word >> COL_COUNTER) & 63) as u8,
                        read,
                        rest: signed - read,
                    });
                    accepted &= accepted - 1;
                }
            }
            inner * record_weight[t]
        })
    }

    fn collect_records<P: ParamSet>(
        records: usize,
        append: impl Fn(usize, &mut Vec<TraceStep>) -> Ext2 + Sync + Send,
    ) -> (Self, Ext2) {
        let tile_records = tile_size_for(records);
        let num_tiles = records.div_ceil(tile_records);
        let extract_tile = |tile: usize| {
            let start = tile * tile_records;
            let end = (start + tile_records).min(records);
            let mut lens = Vec::with_capacity(end - start);
            let mut local = Vec::with_capacity((end - start) * P::TAU);
            let mut claim = Ext2::zero();
            for t in start..end {
                let before = local.len();
                claim += append(t, &mut local);
                lens.push((local.len() - before) as u32);
            }
            (lens, local, claim)
        };
        let chunks = map_tiles_ordered(num_tiles, extract_tile);

        let total_steps: usize = chunks.iter().map(|(_, s, _)| s.len()).sum();
        let mut offsets = Vec::with_capacity(records + 1);
        let mut steps = Vec::with_capacity(total_steps);
        offsets.push(0);
        let mut cursor = 0_usize;
        let mut claim = Ext2::zero();
        for (lens, chunk_steps, subtotal) in chunks {
            claim += subtotal;
            for len in lens {
                cursor += len as usize;
                offsets.push(cursor);
            }
            steps.extend_from_slice(&chunk_steps);
        }
        (Self { offsets, steps }, claim)
    }

    #[inline]
    pub fn of(&self, record: usize) -> &[TraceStep] {
        &self.steps[self.offsets[record]..self.offsets[record + 1]]
    }
}

/// Pre-allocated L1-resident scratch for one worker (heap-resident in
/// `ReadCheckKernelFor`, never copied on worker thread stacks).
struct SparseScratch {
    // At most 128 slots each contribute at most two signed byte deltas.
    memory: [i16; COEFFICIENTS],
    sum: [[i16; COEFFICIENTS]; 2],
    fold: [[Ext2; COEFFICIENTS]; 2],
    read: [[Ext2; COEFFICIENTS]; 2],
    seen: [bool; COEFFICIENTS],
    touched: [u8; COEFFICIENTS],
    touched_len: usize,
    /// Per-pair quadratic accumulators `[p0, p1, c2]` for slot rounds 0..6.
    pair_acc: [[Ext2; 3]; MAX_SLOTS / 2],
    /// L1-resident address buffers reused across sparse address rounds `k = 0..3`.
    r_addr: [Ext2; COEFFICIENTS],
    v_addr: [Ext2; COEFFICIENTS],
    seen_pair: [bool; COEFFICIENTS / 2],
    touched_pairs: [u8; COEFFICIENTS / 2],
}

impl SparseScratch {
    fn new() -> Self {
        Self {
            memory: [0; COEFFICIENTS],
            sum: [[0; COEFFICIENTS]; 2],
            fold: [[Ext2::zero(); COEFFICIENTS]; 2],
            read: [[Ext2::zero(); COEFFICIENTS]; 2],
            seen: [false; COEFFICIENTS],
            touched: [0; COEFFICIENTS],
            touched_len: 0,
            pair_acc: [[Ext2::zero(); 3]; MAX_SLOTS / 2],
            r_addr: [Ext2::zero(); COEFFICIENTS],
            v_addr: [Ext2::zero(); COEFFICIENTS],
            seen_pair: [false; COEFFICIENTS / 2],
            touched_pairs: [0; COEFFICIENTS / 2],
        }
    }

    #[inline]
    fn clear_pair_acc(&mut self, pairs: usize) {
        for entry in &mut self.pair_acc[..pairs] {
            *entry = [Ext2::zero(); 3];
        }
    }

    #[inline]
    fn mark(&mut self, addr: usize) {
        if !self.seen[addr] {
            self.seen[addr] = true;
            self.touched[self.touched_len] = addr as u8;
            self.touched_len += 1;
        }
    }

    #[inline]
    fn add_step(&mut self, step: TraceStep, half: usize, weight: Ext2, after: Ext2) {
        let byte = usize::from(step.byte);
        self.mark(byte);
        self.read[half][byte] += weight;
        if step.read != 0 {
            let target = usize::from(step.target);
            self.mark(target);
            self.fold[half][target] += scale_i64(after, i64::from(step.read));
            self.sum[half][target] += i16::from(step.read);
        }
        if step.rest != 0 {
            self.fold[half][byte] += scale_i64(after, i64::from(step.rest));
            self.sum[half][byte] += i16::from(step.rest);
        }
    }

    /// Return `[q(0), q(1), c2]` of the degree-2 inner product `sum_a r(a, X) * v(a, X)`,
    /// exploiting single-half reads (`r0 == 0` or `r1 == 0`), zero/equal memory cells,
    /// and shared products for repeated terms.
    fn close_pair(&mut self) -> [Ext2; 3] {
        let [mut p0, mut p1, mut c2] = [ProductSum::zero(); 3];
        for i in 0..self.touched_len {
            let addr = usize::from(self.touched[i]);
            let r0 = self.read[0][addr];
            let r1 = self.read[1][addr];
            let z0 = r0.is_zero();
            let z1 = r1.is_zero();
            if !(z0 && z1) {
                let entry = self.memory[addr];
                let v0 = if entry == 0 {
                    self.fold[0][addr]
                } else {
                    ext_i64(i64::from(entry)) + self.fold[0][addr]
                };
                let entry1 = entry + self.sum[0][addr];
                let v1 = if entry1 == 0 {
                    self.fold[1][addr]
                } else {
                    ext_i64(i64::from(entry1)) + self.fold[1][addr]
                };
                if z1 {
                    if v0.is_zero() {
                        if !v1.is_zero() {
                            c2 += (-r0).mul_unreduced(v1);
                        }
                    } else {
                        let prod0 = r0.mul_unreduced(v0);
                        p0 += prod0;
                        if v1.is_zero() {
                            c2 += prod0;
                        } else if v0 != v1 {
                            c2 += r0.mul_unreduced(v0 - v1);
                        }
                    }
                } else if z0 {
                    if v1.is_zero() {
                        if !v0.is_zero() {
                            c2 += (-r1).mul_unreduced(v0);
                        }
                    } else {
                        let prod1 = r1.mul_unreduced(v1);
                        p1 += prod1;
                        if v0.is_zero() {
                            c2 += prod1;
                        } else if v0 != v1 {
                            c2 += r1.mul_unreduced(v1 - v0);
                        }
                    }
                } else {
                    if !v0.is_zero() {
                        p0 += r0.mul_unreduced(v0);
                    }
                    if !v1.is_zero() {
                        p1 += r1.mul_unreduced(v1);
                    }
                    if r0 != r1 && v0 != v1 {
                        c2 += (r1 - r0).mul_unreduced(v1 - v0);
                    }
                }
            }
            self.memory[addr] += self.sum[0][addr] + self.sum[1][addr];
            for half in 0..2 {
                self.sum[half][addr] = 0;
                self.fold[half][addr] = Ext2::zero();
                self.read[half][addr] = Ext2::zero();
            }
            self.seen[addr] = false;
        }
        self.touched_len = 0;
        [p0, p1, c2].map(ProductSum::reduce_product)
    }

    fn reset_memory(&mut self, steps: &[TraceStep]) {
        for step in steps {
            self.memory[usize::from(step.byte)] = 0;
            if step.read != 0 {
                self.memory[usize::from(step.target)] = 0;
            }
        }
    }
}

#[inline]
fn add_points(
    mut left: [Ext2; READ_CHECK_POINTS],
    right: [Ext2; READ_CHECK_POINTS],
) -> [Ext2; READ_CHECK_POINTS] {
    for (l, r) in left.iter_mut().zip(right) {
        *l += r;
    }
    left
}

#[inline]
fn deg2_poly(c0: Ext2, c2: Ext2, claim: Ext2) -> UnivariatePoly<Ext2> {
    let c1 = claim - c0 - c0 - c2;
    UnivariatePoly::new(vec![c0, c1, c2, Ext2::zero()])
}

/// Parallel, L1-fused prover kernel for the Stage-1c read-check.
pub struct ReadCheckKernelFor<P: ParamSet> {
    marker: core::marker::PhantomData<fn() -> P>,
    trace: SparseTrace,
    records: usize,
    num_rounds: usize,
    input_claim: Ext2,
    interpolator: Interpolator,
    bound_slot: [Ext2; MlDsa87::SAMPLER_SLOT_BITS],
    bound_slot_len: usize,
    bound_addr: [Ext2; ADDRESS_VARIABLES],
    bound_addr_len: usize,
    slot_eq: [Ext2; MAX_SLOTS],
    slot_lt: [Ext2; MAX_SLOTS],
    slot_tables_ready: bool,
    slot_weight: [Ext2; MAX_SLOTS],
    slot_weight_len: usize,
    record_weight: Vec<Ext2>,
    record_weight_len: usize,
    /// Interleaved `(ra', Val)` table materialized only after `SPARSE_ADDR_ROUNDS`
    /// address rounds (`4` entries per record = `4 MiB` at `N = 32,768`).
    dense: Vec<(Ext2, Ext2)>,
    scratches: Vec<SparseScratch>,
    block: usize,
    active_records: usize,
    pending_deg2: Option<(Ext2, Ext2)>,
    pending_evals: Option<[Ext2; READ_CHECK_POINTS]>,
    bound_count: usize,
}

impl<P: ParamSet> ReadCheckKernelFor<P> {
    /// Extract the accepted trace and the independent read-value claim together.
    /// A nonzero read in a rejected slot still contributes to the claim.
    pub fn from_packed(slots: &[u64], masks: &[u64], r_slot: &[Ext2], r_record: &[Ext2]) -> Self {
        // The equality polynomial covers the padded suffix even for compact rows.
        let mut slot_weight = [Ext2::zero(); MAX_SLOTS];
        eq_table_into(r_slot, &mut slot_weight[..P::SAMPLER_SLOTS_PADDED]);

        let record_weight = eq_table(r_record);
        let (trace, input_claim) =
            SparseTrace::collect_packed::<P>(slots, masks, &slot_weight, &record_weight);
        Self::from_trace(trace, slot_weight, record_weight, input_claim)
    }

    fn from_trace(
        trace: SparseTrace,
        slot_weight: [Ext2; MAX_SLOTS],
        record_weight: Vec<Ext2>,
        input_claim: Ext2,
    ) -> Self {
        let records = record_weight.len();
        let num_rounds = P::SAMPLER_SLOT_BITS + ADDRESS_VARIABLES + records.ilog2() as usize;
        let tile_records = tile_size_for(records);
        let workers = worker_count().min(records.div_ceil(tile_records).max(1));
        let scratches: Vec<SparseScratch> = (0..workers).map(|_| SparseScratch::new()).collect();
        Self {
            marker: core::marker::PhantomData,
            trace,
            records,
            num_rounds,
            input_claim,
            interpolator: Interpolator::new(READ_CHECK_DEGREE),
            bound_slot: [Ext2::zero(); MlDsa87::SAMPLER_SLOT_BITS],
            bound_slot_len: 0,
            bound_addr: [Ext2::zero(); ADDRESS_VARIABLES],
            bound_addr_len: 0,
            slot_eq: [Ext2::zero(); MAX_SLOTS],
            slot_lt: [Ext2::zero(); MAX_SLOTS],
            slot_tables_ready: false,
            slot_weight,
            slot_weight_len: P::SAMPLER_SLOTS_PADDED,
            record_weight,
            record_weight_len: records,
            dense: Vec::new(),
            scratches,
            block: COEFFICIENTS,
            active_records: records,
            pending_deg2: None,
            pending_evals: None,
            bound_count: 0,
        }
    }

    /// Return the two terminal leaf values `(ra'(r'), Val(r'))` after `finish`.
    #[must_use]
    pub fn leaves(&self) -> Option<[Ext2; 2]> {
        if self.bound_count == self.num_rounds && self.active_records == 1 {
            let (r, v) = self.dense[0];
            Some([r, v])
        } else {
            None
        }
    }

    /// Evaluate the final memory `c_hat(r_a, r_t)` directly from the already-extracted
    /// compact `SparseTrace` without re-scanning the 17 bit columns.
    #[must_use]
    pub fn final_memory_eval(&self, r_a: &[Ext2], r_t: &[Ext2]) -> Ext2 {
        let eq_a = eq_table(r_a);
        let eq_t = eq_table(r_t);
        let trace = &self.trace;
        let one_rec = |(t, &wt): (usize, &Ext2)| -> Ext2 {
            let mut inner = Ext2::zero();
            for step in trace.of(t) {
                if step.read != 0 {
                    inner += scale_i64(eq_a[usize::from(step.target)], i64::from(step.read));
                }
                if step.rest != 0 {
                    inner += scale_i64(eq_a[usize::from(step.byte)], i64::from(step.rest));
                }
            }
            wt * inner
        };
        #[cfg(feature = "parallel")]
        {
            eq_t.par_iter()
                .enumerate()
                .with_min_len(tile_size_for(self.records))
                .map(one_rec)
                .reduce(Ext2::zero, |a, b| a + b)
        }
        #[cfg(not(feature = "parallel"))]
        {
            eq_t.iter()
                .enumerate()
                .map(one_rec)
                .fold(Ext2::zero(), |a, b| a + b)
        }
    }

    fn finalize_slot_pairs(
        &self,
        pairs: usize,
        active_workers: usize,
    ) -> [Ext2; READ_CHECK_POINTS] {
        let mut sums = [Ext2::zero(); READ_CHECK_POINTS];
        for pair in 0..pairs {
            let mut p0 = Ext2::zero();
            let mut p1 = Ext2::zero();
            let mut c2 = Ext2::zero();
            for scratch in &self.scratches[..active_workers] {
                p0 += scratch.pair_acc[pair][0];
                p1 += scratch.pair_acc[pair][1];
                c2 += scratch.pair_acc[pair][2];
            }
            let two_c2 = c2 + c2;
            let p2 = p1 + p1 - p0 + two_c2;
            let p3 = p2 + (p1 - p0) + two_c2 + two_c2;
            let vals = [p0, p1, p2, p3];
            let mut w_at = self.slot_weight[2 * pair];
            let w_step = self.slot_weight[2 * pair + 1] - w_at;
            for (dst, &src) in sums.iter_mut().zip(&vals) {
                *dst += w_at * src;
                w_at += w_step;
            }
        }
        sums
    }

    fn slot_round0_evals(&mut self) -> [Ext2; READ_CHECK_POINTS] {
        let records = self.records;
        let tile_records = tile_size_for(records);
        let num_tiles = records.div_ceil(tile_records);
        let trace = &self.trace;
        let record_weight = &self.record_weight;

        let active = for_each_tile_with_scratches(
            num_tiles,
            &mut self.scratches,
            |scratch| scratch.clear_pair_acc(P::SAMPLER_SLOTS_PADDED / 2),
            |scratch, tile| {
                let start = tile * tile_records;
                let end = (start + tile_records).min(records);
                for t in start..end {
                    let rw = record_weight[t];
                    let steps = trace.of(t);
                    let mut memory = [0_i16; COEFFICIENTS];
                    for pair_steps in steps.chunk_by(|a, b| a.slot / 2 == b.slot / 2) {
                        let pair = usize::from(pair_steps[0].slot) / 2;
                        let inner = first_pair_terms(&mut memory, pair_steps);
                        for (dst, &k) in scratch.pair_acc[pair].iter_mut().zip(&inner) {
                            if k != 0 {
                                *dst += scale_i64(rw, i64::from(k));
                            }
                        }
                    }
                }
            },
        );

        self.finalize_slot_pairs(P::SAMPLER_SLOTS_PADDED / 2, active)
    }

    fn slot_round_evals(&mut self) -> [Ext2; READ_CHECK_POINTS] {
        let round = self.bound_slot_len;
        let group = 1_usize << round;
        let span = 2 * group;
        let pairs = P::SAMPLER_SLOTS_PADDED / span;
        let mut inner_eq = [Ext2::zero(); MAX_SLOTS / 2];
        let mut inner_lt = [Ext2::zero(); MAX_SLOTS / 2];
        eq_table_into(&self.bound_slot[..round], &mut inner_eq);
        lt_table_into(&self.bound_slot[..round], &mut inner_lt);

        let records = self.records;
        let tile_records = tile_size_for(records);
        let num_tiles = records.div_ceil(tile_records);
        let trace = &self.trace;
        let record_weight = &self.record_weight;

        let active = for_each_tile_with_scratches(
            num_tiles,
            &mut self.scratches,
            |scratch| scratch.clear_pair_acc(pairs),
            |scratch, tile| {
                let start = tile * tile_records;
                let end = (start + tile_records).min(records);
                for t in start..end {
                    let rw = record_weight[t];
                    let steps = trace.of(t);
                    let mut cursor = 0_usize;
                    while cursor < steps.len() {
                        let pair = usize::from(steps[cursor].slot) / span;
                        let first = pair * span;
                        while cursor < steps.len() && usize::from(steps[cursor].slot) < first + span
                        {
                            let step = steps[cursor];
                            let offset = usize::from(step.slot) - first;
                            let half = usize::from(offset >= group);
                            let inside = offset - half * group;
                            scratch.add_step(step, half, inner_eq[inside], inner_lt[inside]);
                            cursor += 1;
                        }
                        let [p0, p1, c2] = scratch.close_pair();
                        scratch.pair_acc[pair][0] += rw * p0;
                        scratch.pair_acc[pair][1] += rw * p1;
                        scratch.pair_acc[pair][2] += rw * c2;
                    }
                    scratch.reset_memory(steps);
                }
            },
        );

        self.finalize_slot_pairs(pairs, active)
    }

    fn prepare_slot_tables(&mut self) {
        if !self.slot_tables_ready {
            eq_table_into(
                &self.bound_slot[..P::SAMPLER_SLOT_BITS],
                &mut self.slot_eq[..P::SAMPLER_SLOTS_PADDED],
            );
            lt_table_into(
                &self.bound_slot[..P::SAMPLER_SLOT_BITS],
                &mut self.slot_lt[..P::SAMPLER_SLOTS_PADDED],
            );
            let last_slot_weight = self.slot_weight[0];
            for w in &mut self.record_weight[..self.record_weight_len] {
                *w *= last_slot_weight;
            }
            self.slot_tables_ready = true;
        }
    }

    fn record_round_evals(&self) -> [Ext2; READ_CHECK_POINTS] {
        let pairs = self.active_records / 2;
        let eval_pair = |pair: usize| {
            let (lo, hi) = (2 * pair, 2 * pair + 1);
            let mut r_at = self.dense[lo].0;
            let r_step = self.dense[hi].0 - r_at;
            let mut v_at = self.dense[lo].1;
            let v_step = self.dense[hi].1 - v_at;
            let mut w_at = self.record_weight[lo];
            let w_step = self.record_weight[hi] - w_at;
            let mut out = [Ext2::zero(); READ_CHECK_POINTS];
            for entry in &mut out {
                *entry = w_at * r_at * v_at;
                r_at += r_step;
                v_at += v_step;
                w_at += w_step;
            }
            out
        };

        #[cfg(feature = "parallel")]
        if pairs >= 2 * super::parallel::RECORD_TILE {
            return (0..pairs)
                .into_par_iter()
                .with_min_len(super::parallel::RECORD_TILE)
                .map(eval_pair)
                .reduce(|| [Ext2::zero(); READ_CHECK_POINTS], add_points);
        }

        let mut sums = [Ext2::zero(); READ_CHECK_POINTS];
        for pair in 0..pairs {
            sums = add_points(sums, eval_pair(pair));
        }
        sums
    }
}

impl<P: ParamSet> SumcheckKernel<Ext2> for ReadCheckKernelFor<P> {
    fn num_rounds(&self) -> usize {
        self.num_rounds
    }

    fn degree_bound(&self) -> usize {
        READ_CHECK_DEGREE
    }

    fn input_claim(&self) -> Ext2 {
        self.input_claim
    }

    fn round_polynomial(
        &mut self,
        round: usize,
        claim: Ext2,
    ) -> Result<UnivariatePoly<Ext2>, AkitaError> {
        let poly = if let Some((c0, c2)) = self.pending_deg2.take() {
            deg2_poly(c0, c2, claim)
        } else if let Some(evals) = self.pending_evals.take() {
            self.interpolator.to_poly(&evals)
        } else if round == 0 {
            let evals = self.slot_round0_evals();
            self.interpolator.to_poly(&evals)
        } else if round < P::SAMPLER_SLOT_BITS {
            let evals = self.slot_round_evals();
            self.interpolator.to_poly(&evals)
        } else if round < P::SAMPLER_SLOT_BITS + SPARSE_ADDR_ROUNDS {
            let (c0, c2) = self.sparse_address_round_deg2(round - P::SAMPLER_SLOT_BITS);
            deg2_poly(c0, c2, claim)
        } else {
            let evals = self.record_round_evals();
            self.interpolator.to_poly(&evals)
        };
        Ok(poly)
    }

    fn bind_challenge(&mut self, round: usize, challenge: Ext2) -> Result<(), AkitaError> {
        if round < P::SAMPLER_SLOT_BITS {
            self.slot_weight_len =
                fold_in_place(&mut self.slot_weight[..self.slot_weight_len], challenge);
            self.bound_slot[self.bound_slot_len] = challenge;
            self.bound_slot_len += 1;
        } else if round < P::SAMPLER_SLOT_BITS + SPARSE_ADDR_ROUNDS {
            self.bound_addr[self.bound_addr_len] = challenge;
            self.bound_addr_len += 1;
            if self.bound_addr_len == SPARSE_ADDR_ROUNDS {
                self.materialize_compact_and_eval_addr6();
            }
        } else if self.block > 2 {
            self.fold_compact_addr_and_eval(challenge);
        } else if self.block == 2 {
            self.fold_last_addr_and_eval_rec0(challenge);
        } else {
            let half = self.active_records / 2;
            for i in 0..half {
                let (r0, v0) = self.dense[2 * i];
                let (r1, v1) = self.dense[2 * i + 1];
                self.dense[i] = (r0 + challenge * (r1 - r0), v0 + challenge * (v1 - v0));
            }
            self.record_weight_len =
                fold_in_place(&mut self.record_weight[..self.record_weight_len], challenge);
            self.active_records = half;
        }
        self.bound_count += 1;
        Ok(())
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        if self.bound_count != self.num_rounds || self.active_records != 1 {
            return Err(AkitaError::Internal(
                "read-check kernel finished in an inconsistent state".into(),
            ));
        }
        Ok(())
    }
}

fn trace_slot(slot: usize) -> u16 {
    u16::try_from(slot).expect("live draw index is at most 263")
}

/// Check record extents and the unused lanes of each final mask group.
pub fn validate_shape<P: ParamSet>(
    slots: &[u64],
    masks: &[u64],
    record_weight_len: usize,
) -> Result<usize, AkitaError> {
    let records = compact_records::<P>(slots).ok_or(akita_error::AkitaError::InvalidProof)?;
    if !records.is_power_of_two()
        || records > dovetail_types::MAX_RECORDS
        || record_weight_len != records
    {
        return Err(akita_error::AkitaError::InvalidProof);
    }
    let columns = PieceLayout::TWO_BIT_MASK_STRIDE;
    let masks_per_record = P::SAMPLER_WORDS_PER_COLUMN
        .checked_mul(columns)
        .ok_or(akita_error::AkitaError::InvalidProof)?;
    if records.checked_mul(masks_per_record) != Some(masks.len()) {
        return Err(akita_error::AkitaError::InvalidProof);
    }
    let stray = P::LIVE_DRAWS % 64 != 0
        && masks.chunks_exact(masks_per_record).any(|row| {
            let tail = &row[masks_per_record - columns..];
            tail.iter().any(|&word| word >> (P::LIVE_DRAWS % 64) != 0)
        });
    if stray {
        return Err(akita_error::AkitaError::InvalidProof);
    }
    Ok(records)
}

#[cfg(test)]
mod first_pair_tests;
