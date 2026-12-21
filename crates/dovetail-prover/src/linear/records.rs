//! Linear sum-check after the slice variables have been bound.

use super::RECORD_GROUPS;
use dovetail_bit_test::engine;
use dovetail_proof::field::Ext2;
use dovetail_protocol::claims::BRIDGE_LOW_RECORD_BITS;
use dovetail_types::bit_table::layout::RING_COEFFICIENTS;
use jolt_field::Zero;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::time::Instant;

/// Parallel threshold for inner-product pairs.
const PARALLEL_PAIRS: usize = 1 << 12;

/// Constant and quadratic coefficients of `sum left[i] * right[i]` in the top bit.
#[must_use]
pub fn product_coefficients(left: &[Ext2], right: &[Ext2]) -> (Ext2, Ext2) {
    debug_assert_eq!(left.len(), right.len());
    let half = left.len() / 2;
    let part = |start: usize, end: usize| {
        let (mut c0, mut c2) = (Ext2::zero(), Ext2::zero());
        for idx in start..end {
            let l0 = left[idx];
            let r0 = right[idx];
            c0 += l0 * r0;
            c2 += (left[idx + half] - l0) * (right[idx + half] - r0);
        }
        (c0, c2)
    };
    if half < 2 * PARALLEL_PAIRS {
        return part(0, half);
    }
    let starts: Vec<usize> = (0..half).step_by(PARALLEL_PAIRS).collect();
    #[cfg(feature = "parallel")]
    let parts: Vec<(Ext2, Ext2)> = starts
        .into_par_iter()
        .map(|s| part(s, (s + PARALLEL_PAIRS).min(half)))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let parts: Vec<(Ext2, Ext2)> = starts
        .into_iter()
        .map(|s| part(s, (s + PARALLEL_PAIRS).min(half)))
        .collect();
    parts
        .into_iter()
        .fold((Ext2::zero(), Ext2::zero()), |(a, b), (c, d)| {
            (a + c, b + d)
        })
}

/// Fold the three record groups and the parity bridge, then their combined
/// coefficient weight. Round indices here start at the first record bit.
pub struct RecordProver {
    rec_hi_end: usize,
    rec_lo_end: usize,
    round: usize,
    /// Slice weights at the bound slice point, one row per record group.
    slice_weights: [Vec<Ext2>; RECORD_GROUPS],
    /// Record equality tables for `r_t`, `r_{S,t}`, `rho`.
    record_eqs: [Vec<Ext2>; RECORD_GROUPS],
    /// Per-group record contractions `A_p(t) = sum_i U~(r_slice; t, i) * W_p(i)`.
    rec_a: [Vec<Ext2>; RECORD_GROUPS],
    /// Bridge chunk factors `E_1` (`2^14`) and `E_2` (`2^(l-6)`).
    bridge_e1: Vec<Ext2>,
    bridge_e2: Vec<Ext2>,
    /// Scaled high-record bridge factor `bridge_slice_w[0] * E_2(t_hi)`.
    bridge_e2_scaled: Vec<Ext2>,
    /// High-record bridge contraction `A_8(t_hi)`.
    bridge_a: Vec<Ext2>,
    /// Compact folded tail weight (`2^14` in record-low rounds, `256` in coeff rounds).
    tail_weight: Vec<Ext2>,
    /// Time spent in factored boundary transitions (replacing dense `Lambda` materialization).
    materialize_lambda_s: f64,
}

impl RecordProver {
    /// Take ownership of the remaining factors at the slice/record boundary.
    pub fn from_bound_slices(
        log_records: usize,
        source: &[Ext2],
        slice_weights: [Vec<Ext2>; RECORD_GROUPS],
        record_eqs: [Vec<Ext2>; RECORD_GROUPS],
        bridge_scalar: Ext2,
        bridge_e1: Vec<Ext2>,
        bridge_e2: Vec<Ext2>,
    ) -> Result<Self, String> {
        let mut prover = Self {
            rec_hi_end: log_records - BRIDGE_LOW_RECORD_BITS,
            rec_lo_end: log_records,
            round: 0,
            slice_weights,
            record_eqs,
            rec_a: [Vec::new(), Vec::new(), Vec::new()],
            bridge_e1,
            bridge_e2,
            bridge_e2_scaled: Vec::new(),
            bridge_a: Vec::new(),
            tail_weight: Vec::new(),
            materialize_lambda_s: 0.0,
        };
        prover.enter_record_hi(source, bridge_scalar)?;
        // With exactly one block there are no high record bits to bind.
        if prover.rec_hi_end == 0 {
            prover.enter_record_lo();
        }
        Ok(prover)
    }

    /// Constant and quadratic round coefficients of the linear term.
    pub fn coefficients(&self, source: Option<&[Ext2]>) -> Result<(Ext2, Ext2), String> {
        if self.round < self.rec_hi_end {
            let (mut c0, mut c2) = (Ext2::zero(), Ext2::zero());
            for g in 0..RECORD_GROUPS {
                let (a, b) = product_coefficients(&self.rec_a[g], &self.record_eqs[g]);
                c0 += a;
                c2 += b;
            }
            let (a, b) = product_coefficients(&self.bridge_a, &self.bridge_e2_scaled);
            return Ok((c0 + a, c2 + b));
        }
        let source = source.ok_or("folded source missing after record-high rounds")?;
        if source.len() != self.tail_weight.len() {
            return Err("folded source and linear tail weight length mismatch".into());
        }
        let (mut c0, mut c2) = product_coefficients(source, &self.tail_weight);
        if self.round < self.rec_lo_end {
            for g in 0..RECORD_GROUPS {
                let (a, b) = product_coefficients(&self.rec_a[g], &self.record_eqs[g]);
                c0 += a;
                c2 += b;
            }
        }
        Ok((c0, c2))
    }

    /// Bind the current record or coefficient bit.
    pub fn bind(&mut self, r: Ext2) {
        if self.round < self.rec_hi_end {
            for g in 0..RECORD_GROUPS {
                engine::fold(&mut self.rec_a[g], r);
                engine::fold(&mut self.record_eqs[g], r);
            }
            engine::fold(&mut self.bridge_a, r);
            engine::fold(&mut self.bridge_e2_scaled, r);
            if self.round + 1 == self.rec_hi_end {
                self.enter_record_lo();
            }
        } else if self.round < self.rec_lo_end {
            for g in 0..RECORD_GROUPS {
                engine::fold(&mut self.rec_a[g], r);
                engine::fold(&mut self.record_eqs[g], r);
            }
            engine::fold(&mut self.tail_weight, r);
            if self.round + 1 == self.rec_lo_end {
                self.enter_coeff();
            }
        } else {
            engine::fold(&mut self.tail_weight, r);
        }
        self.round += 1;
    }

    /// Contract the folded source `U~(r_slice; t, i)` against `W_0, W_1, W_2`
    /// and `E_1` in one parallel pass, avoiding the `256 * N` dense table.
    fn enter_record_hi(&mut self, source: &[Ext2], bridge_scalar: Ext2) -> Result<(), String> {
        let started = Instant::now();
        let records = self.record_eqs[0].len();
        if source.len() != records * RING_COEFFICIENTS {
            return Err("folded source length mismatch at slice/record boundary".into());
        }

        let w0 = &self.slice_weights[0];
        let w1 = &self.slice_weights[1];
        let w2 = &self.slice_weights[2];
        self.bridge_e2_scaled = self.bridge_e2.iter().map(|&v| bridge_scalar * v).collect();

        let need_bridge_a = self.rec_hi_end > 0;
        let block_records = 1_usize << BRIDGE_LOW_RECORD_BITS;
        let block_elems = block_records * RING_COEFFICIENTS;
        let e1 = &self.bridge_e1;

        let contract_block = |block: &[Ext2]| -> ([[Ext2; 64]; RECORD_GROUPS], Ext2) {
            let mut a = [[Ext2::zero(); 64]; RECORD_GROUPS];
            let mut b8 = Ext2::zero();
            for t_lo in 0..block_records {
                let row = &block[t_lo * RING_COEFFICIENTS..(t_lo + 1) * RING_COEFFICIENTS];
                let e1_opt = if need_bridge_a {
                    Some(&e1[t_lo * RING_COEFFICIENTS..(t_lo + 1) * RING_COEFFICIENTS])
                } else {
                    None
                };
                let sums = dovetail_bit_test::extension_kernels::dot_four(row, w0, w1, w2, e1_opt);
                a[0][t_lo] = sums[0];
                a[1][t_lo] = sums[1];
                a[2][t_lo] = sums[2];
                b8 += sums[3];
            }
            (a, b8)
        };

        #[cfg(feature = "parallel")]
        let blocks: Vec<([[Ext2; 64]; RECORD_GROUPS], Ext2)> = source
            .par_chunks_exact(block_elems)
            .map(contract_block)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let blocks: Vec<([[Ext2; 64]; RECORD_GROUPS], Ext2)> = source
            .chunks_exact(block_elems)
            .map(contract_block)
            .collect();

        let mut rec_a = [
            Vec::with_capacity(records),
            Vec::with_capacity(records),
            Vec::with_capacity(records),
        ];
        let mut bridge_a = Vec::with_capacity(if need_bridge_a { blocks.len() } else { 0 });
        for (a, b8) in blocks {
            for g in 0..RECORD_GROUPS {
                rec_a[g].extend_from_slice(&a[g]);
            }
            if need_bridge_a {
                bridge_a.push(b8);
            }
        }
        self.rec_a = rec_a;
        self.bridge_a = bridge_a;
        self.materialize_lambda_s += started.elapsed().as_secs_f64();
        Ok(())
    }

    /// Build the `2^14`-entry bridge tail weight `bridge_e2_scaled[0] * E_1`.
    fn enter_record_lo(&mut self) {
        let started = Instant::now();
        let scale = self.bridge_e2_scaled[0];
        self.tail_weight = self.bridge_e1.iter().map(|&v| scale * v).collect();
        self.bridge_e1 = Vec::new();
        self.bridge_e2 = Vec::new();
        self.bridge_e2_scaled = Vec::new();
        self.bridge_a = Vec::new();
        self.materialize_lambda_s += started.elapsed().as_secs_f64();
    }

    /// Fold the three record-bound group weights into the `256`-entry coeff tail weight.
    fn enter_coeff(&mut self) {
        let started = Instant::now();
        let s0 = self.record_eqs[0][0];
        let s1 = self.record_eqs[1][0];
        let s2 = self.record_eqs[2][0];
        for i in 0..RING_COEFFICIENTS {
            self.tail_weight[i] += s0 * self.slice_weights[0][i]
                + s1 * self.slice_weights[1][i]
                + s2 * self.slice_weights[2][i];
        }
        for g in 0..RECORD_GROUPS {
            self.rec_a[g] = Vec::new();
            self.record_eqs[g] = Vec::new();
            self.slice_weights[g] = Vec::new();
        }
        self.materialize_lambda_s += started.elapsed().as_secs_f64();
    }
}
