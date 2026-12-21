//! Bound-session Keccak relation, binary batching and binary-to-prime lift to F8.
//! Every batching round draws behind HashBatchRound. The lift draws one
//! extension point behind LIFT_POINT_BITS after checking the message.

#[cfg(test)]
use crate::bit_table::layout::COEFF_BITS;
#[cfg(test)]
use crate::params::ParamSet;
#[cfg(test)]
use akita_error::AkitaError;
#[cfg(test)]
use dovetail_keccak_gkr::{Challenger, F as Gf128};
#[cfg(test)]
use dovetail_proof::transcript::{absorb_event, challenge_binary};
#[cfg(test)]
use dovetail_protocol::hash::channel::ChannelChallenger;
#[cfg(test)]
pub(super) use dovetail_protocol::hash::BridgeResult;
#[cfg(test)]
use dovetail_protocol::hash::{
    bridge_widths_payload, permute_hash_point_to_table, HashAdapter, BINARY_CLAIMS_LABEL,
    LIFT_WIDTHS_LABEL, SHARED_BIT_VARS,
};

#[cfg(all(test, feature = "prover"))]
mod verifier;

#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_prover::hash::HashHooks;
#[cfg(all(test, feature = "prover"))]
pub(super) use dovetail_prover::hash::{prove_hash_and_bridge_for, HashProver};
#[cfg(test)]
pub(super) use dovetail_verifier::hash::HashVerifier;
#[cfg(all(test, feature = "prover"))]
pub(super) use verifier::verify_hash_and_bridge_for;

#[cfg(all(test, feature = "prover"))]
mod test_support;

#[cfg(all(test, feature = "prover"))]
mod hooks;
#[cfg(all(test, feature = "prover"))]
pub(super) use hooks::CountedSession as BoundSession;

#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) use test_support::{hash_work_offsets, last_hash_substage, with_skip_bridge_canonical};
#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::{
    last_hash_stage_offsets, record_hash_stage_offsets, with_skip_bridge_parity, HashFault,
};

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "prover"))]
mod collapse_tests {
    use super::*;
    use crate::bit_table::layout::RECORD_WORDS;
    use dovetail_proof::binary_to_prime_lift;
    use dovetail_proof::{binary_to_prime_lift::Shape as BridgeShape, field::Ext2};

    #[test]
    fn signed_hash_stage_matches_direct_f8() {
        use crate::params::{MlDsa44, MlDsa65, MlDsa87};
        use dovetail_mldsa::{
            bounded::BoundedVerifyingKey,
            scheme::{keygen_internal, sign},
        };
        use dovetail_proof::transcript::{new_prover_channel, new_verifier_channel, FieldChannel};
        use dovetail_proof::work::bind_schedule;

        // Use both high and low record coordinates. Bind the full H bytes and
        // public representatives directly in this component transcript.
        const N: usize = 128;
        const DOMAIN: &[u8] = b"signed-hash-stage";

        fn replay_channel<'a>(
            stream: &'a [u8],
            mus: &[[u8; 64]],
            binding: &[u8],
        ) -> dovetail_proof::transcript::VerifierChannel<'a> {
            let mut verifier = new_verifier_channel(DOMAIN, mus.as_flattened(), stream).unwrap();
            bind_schedule(&mut *verifier).unwrap();
            absorb_event(&mut *verifier, b"test-H", binding).unwrap();
            verifier
        }

        // Each hash module has concrete source and proof types for bit access and replay.
        macro_rules! check {
            ($set:ident, $module:ident) => {{
                use dovetail_hash::$module::{record_from_prepared, PreparedSource, Profile};

                let set = $set::SET;
                let (pk, sk) = keygen_internal(set, &[41; 32]);
                let key = BoundedVerifyingKey::new(set, &pk).unwrap();
                let records: Vec<_> = (0..N)
                    .map(|row| {
                        let message = (row as u64).to_le_bytes();
                        let sig = sign(set, &sk, &message, b"", &[13; 32]).unwrap();
                        let record = key.prepare(&message, &sig).unwrap();
                        record_from_prepared(&record).unwrap()
                    })
                    .collect();
                let prepared = PreparedSource::new(Profile::new(N).unwrap(), &records).unwrap();
                let mus = prepared.mus().to_vec();
                let layout = &$set::LAYOUT;
                let mut words = vec![0_u64; layout.h_slices * N * RECORD_WORDS];
                for bit in 0..layout.h_bits {
                    for record in 0..N {
                        if prepared.bit(record, bit) {
                            let index = (bit / 256 * N + record) * 256 + bit % 256;
                            words[index / 64] |= 1 << (index % 64);
                        }
                    }
                }
                let binding: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                let prove = |fault| {
                    let mut prover = new_prover_channel(DOMAIN, mus.as_flattened()).unwrap();
                    bind_schedule(&mut *prover).unwrap();
                    absorb_event(&mut *prover, b"test-H", &binding).unwrap();
                    let (proof, result) = prove_hash_and_bridge_for::<$set, hooks::CountedSession>(
                        &mut prover,
                        PreparedSource::new(Profile::new(N).unwrap(), &records).unwrap(),
                        binding.clone(),
                        &words,
                        N,
                        fault,
                    )
                    .unwrap();
                    (prover, proof, result)
                };
                let (prover, mut proof, result) = prove(HashFault::None);
                let stream = prover.narg_string();
                let offsets = test_support::hash_work_offsets(
                    stream,
                    Profile::new(N).unwrap().log_bits(),
                    0,
                    stream.len(),
                );
                assert!(offsets.first_gkr_work < offsets.batch_round0_work);
                assert!(offsets.batch_round0_work < offsets.bridge_msg);
                assert!(offsets.bridge_msg < offsets.xi_work);
                let verifiers = [
                    dovetail_verifier::hash::verify_hash_and_bridge_for::<$set>,
                    verify_hash_and_bridge_for::<$set>,
                ];
                for verify in verifiers {
                    let mut channel = replay_channel(stream, &mus, &binding);
                    let checked = verify(&mut channel, &proof, &mus, binding.clone(), N).unwrap();
                    channel.check_eof().unwrap();
                    assert_eq!(checked.r_h_table, result.r_h_table);
                    assert_eq!(checked.xi, result.xi);
                    assert_eq!(checked.f8_target, result.f8_target);
                }
                let shape = BridgeShape::new(14, 1, layout.h_cube_slice_bits).unwrap();
                let weight =
                    binary_to_prime_lift::Weight::new(shape, &result.r_h_table, result.xi).unwrap();
                let mut target = <Ext2 as jolt_field::Zero>::zero();
                for (index, &word) in words.iter().enumerate() {
                    for bit in 0..64 {
                        if word >> bit & 1 != 0 {
                            target += weight.at(64 * index + bit);
                        }
                    }
                }
                assert_eq!(result.f8_target, target);

                let assert_refused = |stream: &[u8], proof: &_| {
                    for verify in verifiers {
                        let mut channel = replay_channel(stream, &mus, &binding);
                        let refused = verify(&mut channel, proof, &mus, binding.clone(), N);
                        assert_eq!(refused.err(), Some(AkitaError::InvalidProof));
                        // Unread bytes alone fail EOF. A failed challenge also
                        // establishes that the refusal invalidated the session.
                        assert!(channel.challenge_bytes::<16>().is_err());
                        assert!(channel.check_eof().is_err());
                    }
                };
                // Use the existing fixture so parity and work are valid for
                // this stream. Only the canonical encoding check should fail.
                let (noncanonical, other_proof, _) =
                    prove(HashFault::NonCanonicalBridgeLimbSameParity);
                assert_refused(noncanonical.narg_string(), &other_proof);
                assert_eq!(
                    test_support::last_hash_substage(),
                    "hash_bridge_noncanonical"
                );

                *proof.reduction.last_mut().unwrap() += Gf128::ONE;
                assert_refused(stream, &proof);
            }};
        }
        check!(MlDsa44, mldsa44);
        check!(MlDsa65, mldsa65);
        check!(MlDsa87, mldsa87);
    }
}
