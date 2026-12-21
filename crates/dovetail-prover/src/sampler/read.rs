//! Batched sampler read and arithmetic challenge rounds.
use akita_error::AkitaError;
use dovetail_proof::{
    field::Ext2,
    sumcheck::{SumcheckKernel, UnivariatePoly},
};
use dovetail_protocol::{
    claims::eq_table_lsb,
    sampler::{field_ops::eq_one, layout::COEFFICIENTS, ADDRESS_VARIABLES, STAGE1_DEGREE},
};
use jolt_field::{Fold, One, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Minimum pair count per Rayon chunk in the batched challenge sum-check.
#[cfg(feature = "parallel")]
const CHALL_CHUNK: usize = 2048;
/// Minimum output count per Rayon chunk in in-place ascending-wave folding.
#[cfg(feature = "parallel")]
const FOLD_OUT_CHUNK: usize = 1024;
/// Minimum pair count to dispatch batched challenge work onto the Rayon pool.
#[cfg(feature = "parallel")]
const CHALL_PAR_MIN: usize = 4096;

fn sum_folded_chunk(w_chunk: &[Ext2], c_chunk: &[Ext2]) -> (Ext2, Ext2, Ext2) {
    let (mut p0, mut p1, mut p2) = (Ext2::zero(), Ext2::zero(), Ext2::zero());
    for (wp, cp) in w_chunk
        .as_chunks::<2>()
        .0
        .iter()
        .zip(c_chunk.as_chunks::<2>().0)
    {
        let e0 = cp[0];
        let e1 = cp[1];
        let z0 = e0.is_zero();
        let z1 = e1.is_zero();
        if z0 && z1 {
            continue;
        }
        let w0 = wp[0];
        let w1 = wp[1];
        if z0 {
            let t1 = w1 * e1;
            p1 += t1;
            p2 += t1 - w0 * e1;
        } else if z1 {
            let t0 = w0 * e0;
            p0 += t0;
            p2 += t0 - w1 * e0;
        } else {
            p0 += w0 * e0;
            p1 += w1 * e1;
            p2 += (w1 - w0) * (e1 - e0);
        }
    }
    (p0, p1 - p0 - p2, p2)
}

/// Fold adjacent pairs of `values` in place using ascending power-of-two waves
/// so outputs `start..end` read strictly from untouched inputs `2*start..2*end`.
pub fn fold_ext2_in_place(values: &mut Vec<Ext2>, r: Ext2) {
    let half = values.len() / 2;
    let fold_ctx = Ext2::precompute(r);
    #[cfg(feature = "parallel")]
    if half >= CHALL_PAR_MIN {
        let seed = (2 * FOLD_OUT_CHUNK).min(half);
        for i in 0..seed {
            values[i] = Ext2::fold_one(&fold_ctx, values[2 * i], values[2 * i + 1]);
        }
        let mut start = seed;
        while start < half {
            let end = (2 * start).min(half);
            let (output, input) = values.split_at_mut(2 * start);
            let output = &mut output[start..end];
            let input = &input[..2 * (end - start)];
            output
                .par_chunks_mut(FOLD_OUT_CHUNK)
                .zip(input.par_chunks(2 * FOLD_OUT_CHUNK))
                .for_each(|(out_chunk, in_chunk)| {
                    for (dst, pair) in out_chunk.iter_mut().zip(in_chunk.as_chunks::<2>().0) {
                        *dst = Ext2::fold_one(&fold_ctx, pair[0], pair[1]);
                    }
                });
            start = end;
        }
        values.truncate(half);
        return;
    }
    for i in 0..half {
        values[i] = Ext2::fold_one(&fold_ctx, values[2 * i], values[2 * i + 1]);
    }
    values.truncate(half);
}

/// Mutable view of the arithmetic stage's factored challenge. The address
/// rounds replace the two active tables without copying the record weights.
pub struct Factors<'a> {
    pub weights: &'a mut Vec<Ext2>,
    pub values: &'a mut Vec<Ext2>,
    pub record_weights: &'a mut Vec<Ext2>,
    pub address_point: &'a mut Vec<Ext2>,
}

/// The caller retains ownership of the arithmetic tables across both stages.
pub trait ChallengeFactors {
    fn factors(&mut self) -> Factors<'_>;

    fn coefficients(&mut self) -> (Ext2, Ext2, Ext2) {
        let tables = self.factors();
        #[cfg(feature = "parallel")]
        if tables.weights.len() / 2 >= CHALL_PAR_MIN {
            return tables
                .weights
                .par_chunks(2 * CHALL_CHUNK)
                .zip(tables.values.par_chunks(2 * CHALL_CHUNK))
                .map(|(w, c)| sum_folded_chunk(w, c))
                .reduce(
                    || (Ext2::zero(), Ext2::zero(), Ext2::zero()),
                    |(a, b, c), (d, e, f)| (a + d, b + e, c + f),
                );
        }
        sum_folded_chunk(tables.weights, tables.values)
    }

    fn bind(&mut self, round: usize, r: Ext2, raw: &[i8]) {
        let tables = self.factors();
        fold_ext2_in_place(tables.weights, r);
        if round != ADDRESS_VARIABLES - 1 {
            fold_ext2_in_place(tables.values, r);
        }
        if round >= ADDRESS_VARIABLES {
            return;
        }
        tables.address_point.push(r);
        if round + 1 == ADDRESS_VARIABLES {
            let eq_a = eq_table_lsb(tables.address_point);
            let eval = |row: &[i8]| {
                let mut sum = Ext2::zero();
                for (&c, &w) in row.iter().zip(&eq_a) {
                    match c {
                        1 => sum += w,
                        -1 => sum -= w,
                        _ => debug_assert_eq!(c, 0),
                    }
                }
                sum
            };
            #[cfg(feature = "parallel")]
            let values = raw
                .par_chunks_exact(COEFFICIENTS)
                .with_min_len(128)
                .map(eval)
                .collect();
            #[cfg(not(feature = "parallel"))]
            let values = raw
                .as_chunks::<COEFFICIENTS>()
                .0
                .iter()
                .map(|row| eval(row))
                .collect();
            let wa = tables.weights[0];
            *tables.weights = core::mem::take(tables.record_weights);
            for w in tables.weights {
                *w *= wa;
            }
            *tables.values = values;
        }
    }
}

/// Prover kernel wrapping the sampler read check and adding the batched challenge
/// functional term `eq(r_read_slot, tau) * beta_B * W_c(a, t) * c(a, t)`.
pub struct BatchedReadCheckKernel<'a, K, C> {
    pub read: K,
    read_claim: Ext2,
    r_read_slot: Vec<Ext2>,
    beta_b: Ext2,
    s_c: Ext2,
    eq_tau_prefix: Ext2,
    /// Factor multiplying the challenge product after binding the slot.
    pub chall_scale: Ext2,
    pub challenge: C,
    c_raw: &'a [i8],
    last_read_poly: Option<UnivariatePoly<Ext2>>,
}

impl<'a, K, C: ChallengeFactors> BatchedReadCheckKernel<'a, K, C> {
    pub fn new(
        read: K,
        v_r: Ext2,
        r_read_slot: Vec<Ext2>,
        beta_b: Ext2,
        s_c: Ext2,
        mut challenge: C,
        c_raw: &'a [i8],
    ) -> Self {
        debug_assert_eq!(
            challenge.factors().record_weights.len() * COEFFICIENTS,
            c_raw.len()
        );
        Self {
            read,
            read_claim: v_r,
            r_read_slot,
            beta_b,
            s_c,
            eq_tau_prefix: Ext2::one(),
            chall_scale: Ext2::one(),
            challenge,
            c_raw,
            last_read_poly: None,
        }
    }

    /// Release the read tables before constructing the slot kernel.
    #[must_use]
    pub fn into_read_slot(self) -> Vec<Ext2> {
        self.r_read_slot
    }

    fn chall_round_poly(&mut self, round: usize) -> [Ext2; 4] {
        if round < self.r_read_slot.len() {
            // eq(r_read_slot[round], X) * (eq_tau_prefix * beta_b * s_c)
            let rk = self.r_read_slot[round];
            let scale = self.eq_tau_prefix * self.beta_b * self.s_c;
            let c0 = (Ext2::one() - rk) * scale;
            let c1 = (rk + rk - Ext2::one()) * scale;
            return [c0, c1, Ext2::zero(), Ext2::zero()];
        }
        let (c0, c1, c2) = self.challenge.coefficients();
        let sc = self.chall_scale;
        [c0 * sc, c1 * sc, c2 * sc, Ext2::zero()]
    }

    fn bind_chall(&mut self, round: usize, r: Ext2) {
        if round < self.r_read_slot.len() {
            let rk = self.r_read_slot[round];
            self.eq_tau_prefix *= eq_one(rk, r);
            if round + 1 == self.r_read_slot.len() {
                self.chall_scale = self.eq_tau_prefix * self.beta_b;
            }
            return;
        }
        self.challenge
            .bind(round - self.r_read_slot.len(), r, self.c_raw);
    }
}

impl<K: SumcheckKernel<Ext2>, C: ChallengeFactors> SumcheckKernel<Ext2>
    for BatchedReadCheckKernel<'_, K, C>
{
    fn num_rounds(&self) -> usize {
        self.read.num_rounds()
    }

    fn degree_bound(&self) -> usize {
        STAGE1_DEGREE
    }

    fn input_claim(&self) -> Ext2 {
        self.read_claim + self.beta_b * self.s_c
    }

    fn round_polynomial(
        &mut self,
        round: usize,
        _claim: Ext2,
    ) -> Result<UnivariatePoly<Ext2>, AkitaError> {
        let p_read = self.read.round_polynomial(round, self.read_claim)?;
        let c_chall = self.chall_round_poly(round);
        let mut coeffs = p_read.coefficients().to_vec();
        coeffs.resize(STAGE1_DEGREE + 1, Ext2::zero());
        for k in 0..=STAGE1_DEGREE {
            coeffs[k] += c_chall[k];
        }
        self.last_read_poly = Some(p_read);
        Ok(UnivariatePoly::new(coeffs))
    }

    fn bind_challenge(&mut self, round: usize, challenge: Ext2) -> Result<(), AkitaError> {
        if let Some(p_read) = self.last_read_poly.take() {
            self.read_claim = p_read.evaluate(challenge);
        }
        self.read.bind_challenge(round, challenge)?;
        self.bind_chall(round, challenge);
        Ok(())
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        self.read.finish()
    }
}
