use super::{
    add_points, eq_table_into, scale_i64, tile_size_for, Ext2, ParamSet, ProductSum,
    ReadCheckKernelFor, Unreduced, Zero, DENSE_ADDR_PER_RECORD, READ_CHECK_POINTS,
    SPARSE_ADDR_ROUNDS,
};
use crate::sampler_memory::parallel::map_reduce_with_scratches;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[inline]
fn add_pair(left: (Ext2, Ext2), right: (Ext2, Ext2)) -> (Ext2, Ext2) {
    (left.0 + right.0, left.1 + right.1)
}

impl<P: ParamSet> ReadCheckKernelFor<P> {
    /// Evaluate sparse address round `k in 0..SPARSE_ADDR_ROUNDS` directly in
    /// per-worker L1 buffers with precomputed `(slot_eq * eq_low, slot_lt * eq_low)`
    /// tables (zero scatter multiplications and zero 256 MiB allocation).
    pub(super) fn sparse_address_round_deg2(&mut self, k: usize) -> (Ext2, Ext2) {
        self.prepare_slot_tables();
        let low_len = 1_usize << k;
        let low_mask = low_len - 1;
        let mut eq_low = [Ext2::zero(); 1 << SPARSE_ADDR_ROUNDS];
        eq_table_into(&self.bound_addr[..k], &mut eq_low[..low_len]);

        let lut_len = P::LIVE_DRAWS * low_len;
        let mut slot_eq_lo = vec![Ext2::zero(); lut_len];
        let mut slot_lt_lo = vec![Ext2::zero(); lut_len];
        for s in 0..P::LIVE_DRAWS {
            let se = self.slot_eq[s];
            let sl = self.slot_lt[s];
            let row = s * low_len;
            for lo in 0..low_len {
                let w = eq_low[lo];
                slot_eq_lo[row + lo] = se * w;
                slot_lt_lo[row + lo] = sl * w;
            }
        }

        let records = self.records;
        let tile_records = tile_size_for(records);
        let num_tiles = records.div_ceil(tile_records);
        let trace = &self.trace;
        let record_weight = &self.record_weight;

        map_reduce_with_scratches(
            num_tiles,
            &mut self.scratches,
            || (Ext2::zero(), Ext2::zero()),
            |scratch, acc, tile| {
                let start = tile * tile_records;
                let end = (start + tile_records).min(records);
                let mut sum_c0 = Ext2::zero();
                let mut sum_c2 = Ext2::zero();
                for t in start..end {
                    let rw = record_weight[t];
                    let steps = trace.of(t);
                    let mut touched_len = 0_usize;
                    for step in steps {
                        let s_off = usize::from(step.slot) * low_len;
                        let byte = usize::from(step.byte);
                        let b_hi = byte >> k;
                        let b_lo = byte & low_mask;
                        scratch.r_addr[b_hi] += slot_eq_lo[s_off + b_lo];
                        let p = b_hi >> 1;
                        if !scratch.seen_pair[p] {
                            scratch.seen_pair[p] = true;
                            scratch.touched_pairs[touched_len] = p as u8;
                            touched_len += 1;
                        }
                        if step.read != 0 {
                            let target = usize::from(step.target);
                            let t_hi = target >> k;
                            let t_lo = target & low_mask;
                            scratch.v_addr[t_hi] +=
                                scale_i64(slot_lt_lo[s_off + t_lo], i64::from(step.read));
                        }
                        if step.rest != 0 {
                            scratch.v_addr[b_hi] +=
                                scale_i64(slot_lt_lo[s_off + b_lo], i64::from(step.rest));
                        }
                    }
                    let [mut c0, mut c2] = [ProductSum::zero(); 2];
                    for i in 0..touched_len {
                        let p = usize::from(scratch.touched_pairs[i]);
                        scratch.seen_pair[p] = false;
                        let r0 = scratch.r_addr[2 * p];
                        let r1 = scratch.r_addr[2 * p + 1];
                        let v0 = scratch.v_addr[2 * p];
                        let v1 = scratch.v_addr[2 * p + 1];
                        if r0.is_zero() {
                            if !r1.is_zero() && v0 != v1 {
                                c2 += r1.mul_unreduced(v1 - v0);
                            }
                        } else if r1.is_zero() {
                            if v0.is_zero() {
                                if !v1.is_zero() {
                                    c2 += (-r0).mul_unreduced(v1);
                                }
                            } else {
                                let prod0 = r0.mul_unreduced(v0);
                                c0 += prod0;
                                if v1.is_zero() {
                                    c2 += prod0;
                                } else if v0 != v1 {
                                    c2 += r0.mul_unreduced(v0 - v1);
                                }
                            }
                        } else {
                            if !v0.is_zero() {
                                c0 += r0.mul_unreduced(v0);
                            }
                            if r0 != r1 && v0 != v1 {
                                c2 += (r1 - r0).mul_unreduced(v1 - v0);
                            }
                        }
                    }
                    sum_c0 += rw * c0.reduce_product();
                    sum_c2 += rw * c2.reduce_product();
                    for step in steps {
                        let b_hi = usize::from(step.byte) >> k;
                        scratch.r_addr[b_hi] = Ext2::zero();
                        scratch.v_addr[b_hi] = Ext2::zero();
                        if step.read != 0 {
                            let t_hi = usize::from(step.target) >> k;
                            scratch.v_addr[t_hi] = Ext2::zero();
                        }
                    }
                }
                acc.0 += sum_c0;
                acc.1 += sum_c2;
            },
            add_pair,
        )
    }

    /// Materialize the compact interleaved `(ra', Val)` table (`4` entries/rec)
    /// directly from `trace` and immediately evaluate address round `6` in L1.
    pub(super) fn materialize_compact_and_eval_addr6(&mut self) {
        let low_len = 1_usize << SPARSE_ADDR_ROUNDS; // 64
        let low_mask = low_len - 1;
        let mut eq_low = [Ext2::zero(); 1 << SPARSE_ADDR_ROUNDS];
        eq_table_into(&self.bound_addr[..SPARSE_ADDR_ROUNDS], &mut eq_low);

        let lut_len = P::LIVE_DRAWS * low_len;
        let mut slot_eq_lo = vec![Ext2::zero(); lut_len];
        let mut slot_lt_lo = vec![Ext2::zero(); lut_len];
        for s in 0..P::LIVE_DRAWS {
            let se = self.slot_eq[s];
            let sl = self.slot_lt[s];
            let row = s * low_len;
            for lo in 0..low_len {
                let w = eq_low[lo];
                slot_eq_lo[row + lo] = se * w;
                slot_lt_lo[row + lo] = sl * w;
            }
        }

        self.scratches = Vec::new();
        let mut dense = vec![(Ext2::zero(), Ext2::zero()); DENSE_ADDR_PER_RECORD * self.records];

        let trace = &self.trace;
        let record_weight = &self.record_weight;
        let fill_and_eval = |(t, row): (usize, &mut [(Ext2, Ext2)])| -> (Ext2, Ext2) {
            for step in trace.of(t) {
                let s_off = usize::from(step.slot) * low_len;
                let byte = usize::from(step.byte);
                let b_hi = byte >> SPARSE_ADDR_ROUNDS;
                let b_lo = byte & low_mask;
                row[b_hi].0 += slot_eq_lo[s_off + b_lo];
                if step.read != 0 {
                    let target = usize::from(step.target);
                    let t_hi = target >> SPARSE_ADDR_ROUNDS;
                    let t_lo = target & low_mask;
                    row[t_hi].1 += scale_i64(slot_lt_lo[s_off + t_lo], i64::from(step.read));
                }
                if step.rest != 0 {
                    row[b_hi].1 += scale_i64(slot_lt_lo[s_off + b_lo], i64::from(step.rest));
                }
            }
            let mut c0 = Ext2::zero();
            let mut c2 = Ext2::zero();
            for pair in row.as_chunks::<2>().0 {
                let (r0, v0) = pair[0];
                let (r1, v1) = pair[1];
                if !(r0.is_zero() && r1.is_zero()) {
                    c0 += r0 * v0;
                    c2 += (r1 - r0) * (v1 - v0);
                }
            }
            let rw = record_weight[t];
            (rw * c0, rw * c2)
        };

        #[cfg(feature = "parallel")]
        let deg2 = dense
            .par_chunks_exact_mut(DENSE_ADDR_PER_RECORD)
            .enumerate()
            .with_min_len(tile_size_for(self.records))
            .map(fill_and_eval)
            .reduce(|| (Ext2::zero(), Ext2::zero()), add_pair);
        #[cfg(not(feature = "parallel"))]
        let deg2 = dense
            .as_chunks_mut::<DENSE_ADDR_PER_RECORD>()
            .0
            .iter_mut()
            .enumerate()
            .map(|(i, row)| fill_and_eval((i, row)))
            .fold((Ext2::zero(), Ext2::zero()), add_pair);

        self.dense = dense;
        self.block = DENSE_ADDR_PER_RECORD;
        self.pending_deg2 = Some(deg2);
    }

    /// Fold compact interleaved `(ra', Val)` rows in L1 and evaluate the next
    /// address round in the same pass.
    pub(super) fn fold_compact_addr_and_eval(&mut self, challenge: Ext2) {
        let half = self.block / 2;
        let record_weight = &self.record_weight;
        let fold_and_eval = |(t, row): (usize, &mut [(Ext2, Ext2)])| -> (Ext2, Ext2) {
            for i in 0..half {
                let (r0, v0) = row[2 * i];
                let (r1, v1) = row[2 * i + 1];
                row[i] = (r0 + challenge * (r1 - r0), v0 + challenge * (v1 - v0));
            }
            let mut c0 = Ext2::zero();
            let mut c2 = Ext2::zero();
            for pair in row[..half].as_chunks::<2>().0 {
                let (r0, v0) = pair[0];
                let (r1, v1) = pair[1];
                c0 += r0 * v0;
                c2 += (r1 - r0) * (v1 - v0);
            }
            let rw = record_weight[t];
            (rw * c0, rw * c2)
        };

        #[cfg(feature = "parallel")]
        let deg2 = self
            .dense
            .par_chunks_exact_mut(DENSE_ADDR_PER_RECORD)
            .enumerate()
            .with_min_len(tile_size_for(self.records))
            .map(fold_and_eval)
            .reduce(|| (Ext2::zero(), Ext2::zero()), add_pair);
        #[cfg(not(feature = "parallel"))]
        let deg2 = self
            .dense
            .as_chunks_mut::<DENSE_ADDR_PER_RECORD>()
            .0
            .iter_mut()
            .enumerate()
            .map(|(i, row)| fold_and_eval((i, row)))
            .fold((Ext2::zero(), Ext2::zero()), add_pair);

        self.block = half;
        self.pending_deg2 = Some(deg2);
    }

    /// Finish the last address round (`2 -> 1`), compact to `records` entries,
    /// and immediately evaluate record round 0 when `records > 1`.
    pub(super) fn fold_last_addr_and_eval_rec0(&mut self, challenge: Ext2) {
        let old = core::mem::take(&mut self.dense);
        let mut compact = vec![(Ext2::zero(), Ext2::zero()); self.records];
        let fold_one = |t: usize| -> (Ext2, Ext2) {
            let base = t * DENSE_ADDR_PER_RECORD;
            let (r0, v0) = old[base];
            let (r1, v1) = old[base + 1];
            (r0 + challenge * (r1 - r0), v0 + challenge * (v1 - v0))
        };

        if self.records == 1 {
            compact[0] = fold_one(0);
            self.pending_evals = None;
        } else {
            let record_weight = &self.record_weight;
            let eval_pair =
                |(pair, dst): (usize, &mut [(Ext2, Ext2)])| -> [Ext2; READ_CHECK_POINTS] {
                    let lo = fold_one(2 * pair);
                    let hi = fold_one(2 * pair + 1);
                    dst[0] = lo;
                    dst[1] = hi;
                    let mut r_at = lo.0;
                    let r_step = hi.0 - r_at;
                    let mut v_at = lo.1;
                    let v_step = hi.1 - v_at;
                    let mut w_at = record_weight[2 * pair];
                    let w_step = record_weight[2 * pair + 1] - w_at;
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
            let sums = compact
                .par_chunks_exact_mut(2)
                .enumerate()
                .with_min_len(tile_size_for(self.records / 2))
                .map(eval_pair)
                .reduce(|| [Ext2::zero(); READ_CHECK_POINTS], add_points);
            #[cfg(not(feature = "parallel"))]
            let sums = compact
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .enumerate()
                .map(|(i, row)| eval_pair((i, row)))
                .fold([Ext2::zero(); READ_CHECK_POINTS], add_points);
            self.pending_evals = Some(sums);
        }
        self.dense = compact;
        self.block = 1;
    }
}
