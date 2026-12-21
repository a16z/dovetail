//! Fixed repeated-circuit identities and integer-only batch planning.

use crate::relation::{sampler::default_cap, Error, Result};
use dovetail_mldsa::ParameterSet;
use std::collections::BTreeMap;

/// Identity of a homogeneous repeated circuit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RepeatedDescriptor {
    /// Standardized parameter set.
    parameter_set: ParameterSet,
    /// Fixed rejection-draw budget, excluding sign bytes.
    sample_in_ball_cap: u32,
}

/// Maximum supported batch exponent. Larger requests fail closed.
pub const MAX_BATCH_LOG2: u32 = dovetail_mldsa::bounded::MAX_BATCH.ilog2();

impl RepeatedDescriptor {
    /// Use the frozen profile cap; the exponent gates batch admission only.
    /// Prover row construction rejects challenge traces exceeding this cap.
    pub fn for_batch(parameter_set: ParameterSet, max_batch_log2: u32) -> Result<Self> {
        if max_batch_log2 > MAX_BATCH_LOG2 {
            return Err(Error::BatchCapacity);
        }
        Ok(Self {
            parameter_set,
            sample_in_ball_cap: default_cap(parameter_set),
        })
    }

    /// Standardized parameter set.
    #[must_use]
    pub fn parameter_set(&self) -> ParameterSet {
        self.parameter_set
    }

    /// Fixed rejection-draw budget, excluding signs.
    #[must_use]
    pub fn sample_in_ball_cap(&self) -> u32 {
        self.sample_in_ball_cap
    }

    /// Stable human-readable circuit identity.
    #[must_use]
    pub fn label(&self) -> String {
        format!(
            "{}/cap-{}",
            self.parameter_set.name(),
            self.sample_in_ball_cap
        )
    }
}

/// Group records by circuit identity in parameter-set order. Reject an actual
/// row count exceeding the declared capacity or an unsupported exponent.
pub fn plan_descriptors(
    rows: &[ParameterSet],
    max_batch_log2: u32,
) -> Result<Vec<(RepeatedDescriptor, usize)>> {
    if max_batch_log2 > MAX_BATCH_LOG2 || (rows.len() as u128) > (1u128 << max_batch_log2) {
        return Err(Error::BatchCapacity);
    }
    let mut counts = BTreeMap::new();
    for &set in rows {
        *counts
            .entry(RepeatedDescriptor::for_batch(set, max_batch_log2)?)
            .or_insert(0) += 1;
    }
    Ok(counts.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_caps_cover_supported_batches() {
        use crate::relation::sampler::{self, tests::AGGREGATE_TAIL_LOG2};

        // FIPS 202 section 6.2 and FIPS 204 Algorithm 29.
        assert_eq!(dovetail_keccak::SHAKE256_RATE_BYTES, 136);
        assert_eq!(sampler::SIGN_BYTES, 8);
        let cases = [
            (ParameterSet::MlDsa44, 1, 128, "ML-DSA-44/cap-128"),
            (ParameterSet::MlDsa65, 2, 264, "ML-DSA-65/cap-264"),
            (ParameterSet::MlDsa87, 2, 264, "ML-DSA-87/cap-264"),
        ];
        assert_eq!(cases.map(|(set, ..)| set), ParameterSet::ALL);
        for (set, blocks, cap, label) in cases {
            assert_eq!(set.challenge_blocks(), blocks);
            assert_eq!(default_cap(set), cap);
            let bytes = u64::try_from(blocks * dovetail_keccak::SHAKE256_RATE_BYTES).unwrap();
            assert_eq!(u64::from(cap + sampler::SIGN_BYTES), bytes);
            assert_eq!(sampler::squeezed_bytes(cap), bytes);

            for exponent in 0..=MAX_BATCH_LOG2 {
                let d = RepeatedDescriptor::for_batch(set, exponent).unwrap();
                assert_eq!(d.parameter_set(), set);
                assert_eq!(d.label(), label);
                assert_eq!(d.sample_in_ball_cap(), cap);
                assert!(sampler::tests::min_cap(set, exponent).unwrap() <= cap);
                assert!(
                    sampler::tests::tail_log2(set, cap)
                        <= -(f64::from(AGGREGATE_TAIL_LOG2) + f64::from(exponent))
                );
            }
        }
    }

    #[test]
    fn mixed_batches_and_capacity() {
        use ParameterSet::{MlDsa44, MlDsa65, MlDsa87};
        let plan = plan_descriptors(&[MlDsa44, MlDsa65, MlDsa44, MlDsa87], 2).unwrap();
        assert_eq!(plan.iter().map(|x| x.1).collect::<Vec<_>>(), [2, 1, 1]);
        assert!(plan_descriptors(&[MlDsa44; 3], 1).is_err());
    }

    #[test]
    fn batch_capacity_matches_native_batch_size() {
        use dovetail_mldsa::bounded::BatchSize;

        // The native maximum must be exactly a power of two.
        let max_records = 1_usize << MAX_BATCH_LOG2;
        assert!(BatchSize::new(max_records).is_ok());
        assert!(BatchSize::new(max_records + 1).is_err());

        for set in ParameterSet::ALL {
            assert_eq!(
                RepeatedDescriptor::for_batch(set, MAX_BATCH_LOG2 + 1),
                Err(Error::BatchCapacity),
                "{set:?}"
            );
        }
    }
}
