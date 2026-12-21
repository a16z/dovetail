use crate::sampler::read::{ChallengeFactors, Factors};
use dovetail_proof::field::Ext2;
use dovetail_types::bit_table::layout::{COEFF_BITS, RING_COEFFICIENTS};
use jolt_field::Zero;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Sum out the still-Boolean records before the address rounds. Each worker
/// accumulates one address table. The ML-DSA challenge coefficients are ternary.
pub fn contract_challenge_records(eq_record: &[Ext2], raw: &[i8]) -> [Ext2; RING_COEFFICIENTS] {
    assert_eq!(raw.len(), eq_record.len() * RING_COEFFICIENTS);
    const RECORD_TILE: usize = 128;
    let contract = |(rows, weights): (&[i8], &[Ext2])| {
        let mut sums = [Ext2::zero(); RING_COEFFICIENTS];
        for (row, &weight) in rows.as_chunks::<RING_COEFFICIENTS>().0.iter().zip(weights) {
            for (sum, &value) in sums.iter_mut().zip(row) {
                match value {
                    1 => *sum += weight,
                    -1 => *sum -= weight,
                    _ => debug_assert_eq!(value, 0),
                }
            }
        }
        sums
    };
    let merge = |mut a: [Ext2; RING_COEFFICIENTS], b: [Ext2; RING_COEFFICIENTS]| {
        for (dst, src) in a.iter_mut().zip(b) {
            *dst += src;
        }
        a
    };
    #[cfg(feature = "parallel")]
    {
        raw.par_chunks(RECORD_TILE * RING_COEFFICIENTS)
            .zip(eq_record.par_chunks(RECORD_TILE))
            .map(contract)
            .reduce(|| [Ext2::zero(); RING_COEFFICIENTS], merge)
    }
    #[cfg(not(feature = "parallel"))]
    {
        raw.chunks(RECORD_TILE * RING_COEFFICIENTS)
            .zip(eq_record.chunks(RECORD_TILE))
            .map(contract)
            .fold([Ext2::zero(); RING_COEFFICIENTS], merge)
    }
}

/// In the address rounds these tables hold A(a) and sum_t E(t)c(a,t).
/// At the address/record boundary they become A(r_a)E(t) and c(r_a,t).
pub struct ChallengeProduct {
    pub weights: Vec<Ext2>,
    pub values: Vec<Ext2>,
    pub record_weights: Vec<Ext2>,
    pub address_point: Vec<Ext2>,
}

impl ChallengeProduct {
    #[allow(
        clippy::large_types_passed_by_value,
        reason = "the constructor takes ownership of the arrays it stores"
    )]
    pub fn new(
        address_weights: [Ext2; RING_COEFFICIENTS],
        contracted: [Ext2; RING_COEFFICIENTS],
        record_weights: Vec<Ext2>,
    ) -> Self {
        Self {
            weights: address_weights.to_vec(),
            values: contracted.to_vec(),
            record_weights,
            address_point: Vec::with_capacity(COEFF_BITS),
        }
    }

    /// Current weights on the address cube before the record binds.
    pub fn address_weights(&self) -> &[Ext2] {
        &self.weights
    }
}

impl ChallengeFactors for ChallengeProduct {
    fn factors(&mut self) -> Factors<'_> {
        Factors {
            weights: &mut self.weights,
            values: &mut self.values,
            record_weights: &mut self.record_weights,
            address_point: &mut self.address_point,
        }
    }
}
