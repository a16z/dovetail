//! Private SHAKE streams for the Dovetail pure-mode, empty-context relation.
//! Matrix expansion allows five blocks per entry plus one shared continuation;
//! `SampleInBall` allows 1/2/2 blocks for ML-DSA-44/65/87 at `MAX_BATCH`.
//! The proof must constrain absorption, padding, stream linkage and sampling.
use dovetail_keccak::trace::{Permutation, Shake256Trace};

/// Signature-private streams in execution order. The sampler is seeded by the
/// full final challenge hash; native acceptance already checked equality with
/// the signature's supplied challenge bytes. The proof must enforce it too.
#[derive(Clone)]
pub struct PrivateHashTrace {
    /// SHAKE256(mu || encoded high bits).
    challenge_hash: Shake256Trace,
    /// SHAKE256 of the complete challenge seed, with the profile cap.
    sample_in_ball: Shake256Trace,
}

impl core::fmt::Debug for PrivateHashTrace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PrivateHashTrace").finish_non_exhaustive()
    }
}

impl PrivateHashTrace {
    pub(crate) fn new(challenge_hash: Shake256Trace, sample_in_ball: Shake256Trace) -> Self {
        Self {
            challenge_hash,
            sample_in_ball,
        }
    }

    /// SHAKE256(mu || encoded high bits).
    #[must_use]
    pub fn challenge_hash(&self) -> &Shake256Trace {
        &self.challenge_hash
    }

    /// SHAKE256 of the complete challenge seed, with the profile cap.
    #[must_use]
    pub fn sample_in_ball(&self) -> &Shake256Trace {
        &self.sample_in_ball
    }

    /// Stable ordering for all permutation backends; no instruction-specific
    /// bit flip, zero padding, batching floor or middle states are applied here.
    pub fn permutations(&self) -> impl Iterator<Item = &Permutation> {
        self.challenge_hash
            .permutations()
            .iter()
            .chain(self.sample_in_ball.permutations())
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        bounded::BoundedVerifyingKey,
        hoisted::test_support::{direct_public_key, direct_signature},
        params::ParameterSet,
        PolyVec,
    };
    #[test]
    fn private_graph_matches_verified_signature_and_profile_counts() {
        for (set, count) in [
            (ParameterSet::MlDsa44, 8),
            (ParameterSet::MlDsa65, 9),
            (ParameterSet::MlDsa87, 11),
        ] {
            let (_, _, sig) = direct_signature(
                set,
                b"message",
                b"",
                &PolyVec::zero(set.params().l),
                &PolyVec::zero(set.params().k),
            );
            let key = BoundedVerifyingKey::new(set, &direct_public_key(set)).unwrap();
            let record = key.prepare(b"message", &sig).unwrap();
            let trace = record.hash_trace();
            assert_eq!(trace.challenge_hash().output(), record.verified().c_tilde());
            assert_eq!(
                trace.sample_in_ball().output().len(),
                if set == ParameterSet::MlDsa44 {
                    136
                } else {
                    272
                }
            );
            assert_eq!(trace.permutations().count(), count);
        }
    }
}
