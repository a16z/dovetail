//! Bit test and batched sum-check prover.

mod hooks;
mod prover;

pub use hooks::{BitHooks, ProjectionTrial, RoundInputs};
pub use prover::{prove_bit_test_for, BitTestProverOutput};

use akita_error::AkitaError;
use dovetail_bit_test::{engine, field::from_i64};
use dovetail_mldsa_arith::{
    extension::{Ext6, DEGREE},
    quotient_bridge::factor_lifts,
};
use dovetail_proof::field::{Ext2, Fp};
use dovetail_protocol::claims::eq_table_lsb;
use dovetail_types::{
    bit_table::layout::{TableLayout, RECORD_WORDS, RING_COEFFICIENTS, V_RESIDUE_BITS},
    ParamSet,
};
use jolt_field::{ExtField, One, Ring, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Prover state of the filler term `sum_x Fill(x) b(x)`.
///
/// The slice rounds contract, for each filler window, the count of ones of
/// *every* slice in that window (an honest slice with a full payload may hold
/// ones there) against the indicator of the window's slice. After the slice is
/// bound the selector is independent of the record and is one vector of 256
/// coefficient weights.
pub struct FillerProver<const N: usize> {
    windows: &'static [(usize, usize); N],
    slice_counts: [Vec<Ext2>; N],
    slice_selector: [Vec<Ext2>; N],
    coeff_selector: Vec<Ext2>,
}

impl<const N: usize> FillerProver<N> {
    #[must_use]
    pub fn new(
        records: usize,
        words: &[u64],
        live_words: usize,
        windows: &'static [(usize, usize); N],
        cube: usize,
    ) -> Self {
        let specs: [(usize, u32); N] =
            core::array::from_fn(|k| (windows[k].1 / 64, (windows[k].1 % 64) as u32));
        let count = |slice: &[u64]| -> [u64; N] {
            let mut ones = [0_u64; N];
            for row in slice.as_chunks::<RECORD_WORDS>().0 {
                for (total, &(word, shift)) in ones.iter_mut().zip(&specs) {
                    let mut sum = u64::from((row[word] >> shift).count_ones());
                    for &w in &row[word + 1..] {
                        sum += u64::from(w.count_ones());
                    }
                    *total += sum;
                }
            }
            ones
        };
        #[cfg(feature = "parallel")]
        let per_slice: Vec<[u64; N]> = words[..live_words]
            .par_chunks_exact(records * RECORD_WORDS)
            .map(count)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let per_slice: Vec<[u64; N]> = words[..live_words]
            .chunks_exact(records * RECORD_WORDS)
            .map(count)
            .collect();
        let slice_counts = core::array::from_fn(|k| {
            let mut counts = vec![Ext2::zero(); cube];
            for (out, ones) in counts.iter_mut().zip(&per_slice) {
                *out = Ext2::from_u64(ones[k]);
            }
            counts
        });
        let slice_selector = core::array::from_fn(|k| {
            let mut selector = vec![Ext2::zero(); cube];
            selector[windows[k].0] = Ext2::one();
            selector
        });
        Self {
            windows,
            slice_counts,
            slice_selector,
            coeff_selector: Vec::new(),
        }
    }

    /// The 256 coefficient weights once every slice coordinate is bound.
    fn bound_coefficient_weights(&self) -> Vec<Ext2> {
        let mut weights = vec![Ext2::zero(); RING_COEFFICIENTS];
        for (selector, &(_, payload)) in self.slice_selector.iter().zip(self.windows) {
            for weight in &mut weights[payload..] {
                *weight += selector[0];
            }
        }
        weights
    }

    /// Use the same dense and sparse product kernels as the linear claims.
    pub fn coefficients(
        &self,
        dense: Option<&[Ext2]>,
        product_coefficients: impl Fn(&[Ext2], &[Ext2]) -> (Ext2, Ext2),
        product_coefficients_sparse: impl Fn(&[Ext2], &[Ext2]) -> (Ext2, Ext2),
    ) -> Result<(Ext2, Ext2), AkitaError> {
        if self.slice_counts[0].len() > 1 {
            let (mut c0, mut c2) = (Ext2::zero(), Ext2::zero());
            for (counts, selector) in self.slice_counts.iter().zip(&self.slice_selector) {
                let (k0, k2) = product_coefficients_sparse(counts, selector);
                c0 += k0;
                c2 += k2;
            }
            return Ok((c0, c2));
        }
        let source = dense.ok_or(AkitaError::InvalidProof)?;
        if source.len() > RING_COEFFICIENTS {
            // Both record endpoints have the same selector, so the quadratic
            // coefficient is zero and the constant one is the selector against
            // the column sums of the lower half.
            let lower = &source[..source.len() / 2];
            let add_rows = |mut sums: Vec<Ext2>, rows: &[Ext2]| {
                for row in rows.as_chunks::<RING_COEFFICIENTS>().0 {
                    for (sum, &value) in sums.iter_mut().zip(row) {
                        *sum += value;
                    }
                }
                sums
            };
            let zero_sums = || vec![Ext2::zero(); RING_COEFFICIENTS];
            #[cfg(feature = "parallel")]
            let sums = lower
                .par_chunks(RING_COEFFICIENTS * 64)
                .fold(zero_sums, add_rows)
                .reduce(zero_sums, |mut left, right| {
                    for (l, r) in left.iter_mut().zip(right) {
                        *l += r;
                    }
                    left
                });
            #[cfg(not(feature = "parallel"))]
            let sums = add_rows(zero_sums(), lower);
            let mut c0 = Ext2::zero();
            for (weight, sum) in self.bound_coefficient_weights().into_iter().zip(sums) {
                c0 += weight * sum;
            }
            return Ok((c0, Ext2::zero()));
        }
        Ok(product_coefficients(source, &self.coeff_selector))
    }

    pub fn bind(&mut self, r: Ext2, remaining: usize) {
        if self.slice_counts[0].len() > 1 {
            for (counts, selector) in self.slice_counts.iter_mut().zip(&mut self.slice_selector) {
                engine::fold(counts, r);
                engine::fold(selector, r);
            }
        }
        if remaining == RING_COEFFICIENTS {
            self.coeff_selector = self.bound_coefficient_weights();
        } else if remaining < RING_COEFFICIENTS {
            engine::fold(&mut self.coeff_selector, r);
        }
    }
}

/// Prover state for the six second-reduction linear claims (`F9`) on the residue slice
/// across all `d_U = 9 + l + 8` MSB-first sum-check rounds.
pub struct ResidueTieProver {
    slice_bits: usize,
    rec_end: usize,
    round: usize,
    /// Residue contractions indexed by the unbound slice coordinates.
    slice_m: Vec<Ext2>,
    slice_w: Vec<Ext2>,
    res_rec: [Vec<Ext2>; DEGREE],
    a_res: [Vec<Ext2>; DEGREE],
    coeff_w: Vec<Ext2>,
}

impl ResidueTieProver {
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn slice_m(&self) -> &[Ext2] {
        &self.slice_m
    }

    #[must_use]
    pub fn new<P: ParamSet>(
        layout: &TableLayout<P>,
        records: usize,
        words: &[u64],
        record_weights: &[Ext6],
        beta_res: &[Ext2; DEGREE],
    ) -> Self {
        let log_records = records.ilog2() as usize;
        // 1. Build R_u(i) = sum_t beta_res[t] * Omega_i^{(t, u)} for u in 0..6, i in 0..N.
        let build_rec_weights = |&e_i: &Ext6| -> [Ext2; DEGREE] {
            let lifts = factor_lifts(e_i);
            core::array::from_fn(|u| {
                let mut acc = Ext2::zero();
                for t in 0..DEGREE {
                    acc += beta_res[t].mul_base(from_i64(i64::from(lifts[t][u])));
                }
                acc
            })
        };
        #[cfg(feature = "parallel")]
        let per_rec: Vec<[Ext2; DEGREE]> =
            record_weights.par_iter().map(build_rec_weights).collect();
        #[cfg(not(feature = "parallel"))]
        let per_rec: Vec<[Ext2; DEGREE]> = record_weights.iter().map(build_rec_weights).collect();

        let mut res_rec: [Vec<Ext2>; DEGREE] =
            core::array::from_fn(|_| Vec::with_capacity(records));
        for row in &per_rec {
            for u in 0..DEGREE {
                res_rec[u].push(row[u]);
            }
        }

        // 2. Contract each live slice `s` against R_u(i) * 2^k on bit positions `0..138`
        //    using canonical 32-bit limbs accumulated in 64-record u64 blocks into u128,
        //    reducing once per slice (64 * 6 * (2^23 - 1) * (2^32 - 1) < 2^64).
        let limbs = |r_u: &[Ext2; DEGREE]| {
            core::array::from_fn(|u| {
                let c0 = r_u[u].c0().to_canonical_u64();
                let c1 = r_u[u].c1().to_canonical_u64();
                [c0 as u32, (c0 >> 32) as u32, c1 as u32, (c1 >> 32) as u32]
            })
        };
        #[cfg(feature = "parallel")]
        let per_rec_limbs: Vec<_> = per_rec.par_iter().map(limbs).collect();
        #[cfg(not(feature = "parallel"))]
        let per_rec_limbs: Vec<_> = per_rec.iter().map(limbs).collect();

        let slice_words = records * RECORD_WORDS;
        let mut slice_m = vec![Ext2::zero(); layout.cube_slices];
        let live_slices = layout.live_slices.min(words.len() / slice_words);
        // Process up to 4 slices per task so each 64-record block of `per_rec_limbs`
        // (6 KiB) stays L1D-resident and is reused across 4 slices (4x less L2/L3 read traffic).
        #[allow(clippy::items_after_statements)]
        const SLICE_GROUP: usize = 4;
        let contract_group = |group_words: &[u64]| -> [Ext2; SLICE_GROUP] {
            let count = group_words.len() / slice_words;
            if count == SLICE_GROUP {
                contract_residue_slices_4(group_words, slice_words, &per_rec_limbs)
            } else {
                let mut out = [Ext2::zero(); SLICE_GROUP];
                for (s, slot) in out.iter_mut().enumerate().take(count) {
                    *slot = contract_residue_slice(
                        &group_words[s * slice_words..(s + 1) * slice_words],
                        &per_rec_limbs,
                    );
                }
                out
            }
        };
        #[cfg(feature = "parallel")]
        let groups: Vec<[Ext2; SLICE_GROUP]> = words[..live_slices * slice_words]
            .par_chunks(SLICE_GROUP * slice_words)
            .map(contract_group)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let groups: Vec<[Ext2; SLICE_GROUP]> = words[..live_slices * slice_words]
            .chunks(SLICE_GROUP * slice_words)
            .map(contract_group)
            .collect();
        for (g, vals) in groups.into_iter().enumerate() {
            let base = g * SLICE_GROUP;
            let take = (live_slices - base).min(SLICE_GROUP);
            slice_m[base..base + take].copy_from_slice(&vals[..take]);
        }

        let mut slice_w = vec![Ext2::zero(); layout.cube_slices];
        slice_w[layout.v_res_slice()] = Ext2::one();

        Self {
            slice_bits: layout.slice_bits,
            rec_end: layout.slice_bits + log_records,
            round: 0,
            slice_m,
            slice_w,
            res_rec,
            a_res: core::array::from_fn(|_| Vec::new()),
            coeff_w: Vec::new(),
        }
    }

    /// Use the same dense and sparse product kernels as the linear claims.
    pub fn coefficients(
        &self,
        source: Option<&[Ext2]>,
        product_coefficients: impl Fn(&[Ext2], &[Ext2]) -> (Ext2, Ext2),
        product_coefficients_sparse: impl Fn(&[Ext2], &[Ext2]) -> (Ext2, Ext2),
    ) -> Result<(Ext2, Ext2), AkitaError> {
        if self.round < self.slice_bits {
            return Ok(product_coefficients_sparse(&self.slice_m, &self.slice_w));
        }
        if self.round < self.rec_end {
            let (mut c0, mut c2) = (Ext2::zero(), Ext2::zero());
            for u in 0..DEGREE {
                let (a, b) = product_coefficients(&self.a_res[u], &self.res_rec[u]);
                c0 += a;
                c2 += b;
            }
            return Ok((c0, c2));
        }
        let src = source.ok_or(AkitaError::InvalidProof)?;
        Ok(product_coefficients(src, &self.coeff_w))
    }

    pub fn bind(&mut self, r: Ext2, source: Option<&[Ext2]>) -> Result<(), AkitaError> {
        if self.round < self.slice_bits {
            engine::fold(&mut self.slice_m, r);
            engine::fold(&mut self.slice_w, r);
            if self.round + 1 == self.slice_bits {
                let slice_scalar = self.slice_w[0];
                let src = source.ok_or(AkitaError::InvalidProof)?;
                let records = self.res_rec[0].len();
                let eval_rec = |row: &[Ext2]| -> [Ext2; DEGREE] {
                    core::array::from_fn(|u| {
                        let mut acc = Ext2::zero();
                        for k in (0..V_RESIDUE_BITS).rev() {
                            acc = acc + acc + row[u * V_RESIDUE_BITS + k];
                        }
                        acc
                    })
                };
                #[cfg(feature = "parallel")]
                let per_rec: Vec<[Ext2; DEGREE]> = src
                    .par_chunks_exact(RING_COEFFICIENTS)
                    .map(eval_rec)
                    .collect();
                #[cfg(not(feature = "parallel"))]
                let per_rec: Vec<[Ext2; DEGREE]> = src
                    .as_chunks::<RING_COEFFICIENTS>()
                    .0
                    .iter()
                    .map(|row| eval_rec(row))
                    .collect();
                let mut a_res: [Vec<Ext2>; DEGREE] =
                    core::array::from_fn(|_| Vec::with_capacity(records));
                for row in per_rec {
                    for u in 0..DEGREE {
                        a_res[u].push(row[u]);
                    }
                }
                for u in 0..DEGREE {
                    for slot in &mut self.res_rec[u] {
                        *slot *= slice_scalar;
                    }
                }
                self.a_res = a_res;
                self.slice_m = Vec::new();
                self.slice_w = Vec::new();
            }
        } else if self.round < self.rec_end {
            for u in 0..DEGREE {
                engine::fold(&mut self.a_res[u], r);
                engine::fold(&mut self.res_rec[u], r);
            }
            if self.round + 1 == self.rec_end {
                let mut cw = vec![Ext2::zero(); RING_COEFFICIENTS];
                for u in 0..DEGREE {
                    let s_u = self.res_rec[u][0];
                    for k in 0..V_RESIDUE_BITS {
                        cw[u * V_RESIDUE_BITS + k] = s_u * Ext2::from_u64(1_u64 << k);
                    }
                }
                self.coeff_w = cw;
                for u in 0..DEGREE {
                    self.a_res[u] = Vec::new();
                    self.res_rec[u] = Vec::new();
                }
            }
        } else {
            engine::fold(&mut self.coeff_w, r);
        }
        self.round += 1;
        Ok(())
    }
}

/// Contract one live slice's bit words against `per_rec_limbs` (32-bit limbs of
/// `R_u(i)` for `u in 0..6`) in 64-record `u64` blocks flushed into `u128`.
///
/// Row 18 bound: each block accumulates at most `64 * 6 = 384` terms of at most
/// `(2^23 - 1) * (2^32 - 1)`, so `blk[l] <= 384 * (2^23 - 1) * (2^32 - 1) < 0.75 * 2^64`
/// (0.41 bits of headroom below `2^64`).
/// Row 19 bound: up to `65_536 / 64 = 1_024` blocks meet in `tot[l] < 2^73.6`,
/// and `tot[0] + (tot[1] << 32) < 2^106 < 2^128`.
#[must_use]
pub fn contract_residue_slice(s_words: &[u64], per_rec_limbs: &[[[u32; 4]; DEGREE]]) -> Ext2 {
    let mut tot = [0_u128; 4];
    for (word_blk, limb_blk) in s_words
        .chunks(64 * RECORD_WORDS)
        .zip(per_rec_limbs.chunks(64))
    {
        let mut blk = [0_u64; 4];
        for (rec_words, limbs) in word_blk.as_chunks::<RECORD_WORDS>().0.iter().zip(limb_blk) {
            let w0 = rec_words[0];
            let w1 = rec_words[1];
            let w2 = rec_words[2];
            if (w0 | w1 | (w2 & 0x3ff)) == 0 {
                continue;
            }
            let xs = [
                w0 & 0x7f_ffff,
                (w0 >> 23) & 0x7f_ffff,
                ((w0 >> 46) | (w1 << 18)) & 0x7f_ffff,
                (w1 >> 5) & 0x7f_ffff,
                (w1 >> 28) & 0x7f_ffff,
                ((w1 >> 51) | (w2 << 13)) & 0x7f_ffff,
            ];
            for u in 0..DEGREE {
                let x = xs[u];
                let l = &limbs[u];
                blk[0] += x * u64::from(l[0]);
                blk[1] += x * u64::from(l[1]);
                blk[2] += x * u64::from(l[2]);
                blk[3] += x * u64::from(l[3]);
            }
        }
        for l in 0..4 {
            tot[l] += u128::from(blk[l]);
        }
    }
    Ext2::new(
        Fp::from_u128(tot[0] + (tot[1] << 32)),
        Fp::from_u128(tot[2] + (tot[3] << 32)),
    )
}

/// Contract four contiguous slices together against `per_rec_limbs` in 64-record blocks,
/// reading each 6 KiB limb block once from L1D/L2 for all four slices.
fn contract_residue_slices_4(
    group_words: &[u64],
    slice_words: usize,
    per_rec_limbs: &[[[u32; 4]; DEGREE]],
) -> [Ext2; 4] {
    let s0 = &group_words[..slice_words];
    let s1 = &group_words[slice_words..2 * slice_words];
    let s2 = &group_words[2 * slice_words..3 * slice_words];
    let s3 = &group_words[3 * slice_words..4 * slice_words];
    let mut tot = [[0_u128; 4]; 4];
    let blk_words = 64 * RECORD_WORDS;
    for (b, limb_blk) in per_rec_limbs.chunks(64).enumerate() {
        let start = b * blk_words;
        let end = start + limb_blk.len() * RECORD_WORDS;
        let slices = [
            &s0[start..end],
            &s1[start..end],
            &s2[start..end],
            &s3[start..end],
        ];
        for (si, word_blk) in slices.into_iter().enumerate() {
            let mut blk = [0_u64; 4];
            for (rec_words, limbs) in word_blk.as_chunks::<RECORD_WORDS>().0.iter().zip(limb_blk) {
                let w0 = rec_words[0];
                let w1 = rec_words[1];
                let w2 = rec_words[2];
                if (w0 | w1 | (w2 & 0x3ff)) == 0 {
                    continue;
                }
                let xs = [
                    w0 & 0x7f_ffff,
                    (w0 >> 23) & 0x7f_ffff,
                    ((w0 >> 46) | (w1 << 18)) & 0x7f_ffff,
                    (w1 >> 5) & 0x7f_ffff,
                    (w1 >> 28) & 0x7f_ffff,
                    ((w1 >> 51) | (w2 << 13)) & 0x7f_ffff,
                ];
                for u in 0..DEGREE {
                    let x = xs[u];
                    let l = &limbs[u];
                    blk[0] += x * u64::from(l[0]);
                    blk[1] += x * u64::from(l[1]);
                    blk[2] += x * u64::from(l[2]);
                    blk[3] += x * u64::from(l[3]);
                }
            }
            for l in 0..4 {
                tot[si][l] += u128::from(blk[l]);
            }
        }
    }
    core::array::from_fn(|si| {
        Ext2::new(
            Fp::from_u128(tot[si][0] + (tot[si][1] << 32)),
            Fp::from_u128(tot[si][2] + (tot[si][3] << 32)),
        )
    })
}

const TRACE_TARGET: &str = "dovetail::protocol::bit_test_stage";

fn eval_v_slice_logical(v_words: &[u64], eq_i: &[Ext2], eq_t: &[Ext2]) -> Ext2 {
    let evaluate_row = |(rec_words, &wt): (&[u64], &Ext2)| {
        let mut inner = Ext2::zero();
        for (w_idx, &word) in rec_words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                inner += eq_i[w_idx * 64 + bit];
                w &= w - 1;
            }
        }
        wt * inner
    };
    #[cfg(feature = "parallel")]
    {
        v_words
            .par_chunks_exact(RECORD_WORDS)
            .zip(eq_t.par_iter())
            .with_min_len(256)
            .map(evaluate_row)
            .reduce(Ext2::zero, |a, b| a + b)
    }
    #[cfg(not(feature = "parallel"))]
    {
        v_words
            .as_chunks::<RECORD_WORDS>()
            .0
            .iter()
            .zip(eq_t)
            .map(|(row, weight)| evaluate_row((row, weight)))
            .fold(Ext2::zero(), |a, b| a + b)
    }
}

/// Evaluate the 2-slice late group `V` (`{v_slice, v_res_slice}`) at `(r_i, r_t, r_s0)`.
pub fn eval_v_two_slices_logical(
    v0_words: &[u64],
    v1_words: &[u64],
    r_i: &[Ext2],
    r_t: &[Ext2],
    r_s0: Ext2,
) -> Ext2 {
    let _span =
        tracing::info_span!(target: TRACE_TARGET, "dovetail.stage7_bit_test.eval_v").entered();
    let eq_i = eq_table_lsb(r_i);
    let eq_t = eq_table_lsb(r_t);
    let (g0, g1) = dovetail_proof::parallel::join(
        || eval_v_slice_logical(v0_words, &eq_i, &eq_t),
        || eval_v_slice_logical(v1_words, &eq_i, &eq_t),
    );
    g0 + r_s0 * (g1 - g0)
}
