//! Real keys and signatures of one parameter set for tests, from deterministic
//! seeds with capacity retries.
//!
//! A key whose matrix exceeds the bounded expansion and a signature whose
//! challenge exceeds the bounded sampler are not admitted by the aggregate.
//! Each generator tries its seeds in order and returns the first admitted
//! value, so attempt 0 is the value a caller without retries would make.
//! This file names items of `dovetail_mldsa` alone.

use dovetail_mldsa::{
    bounded::BoundedVerifyingKey,
    scheme::{keygen_internal, sign},
    Error as NativeError, ParameterSet,
};

/// The first admitted key pair among the seeds `seed_of(0)`, `seed_of(1)`, ...
pub(crate) fn admitted_key_pair(
    set: ParameterSet,
    seed_of: impl Fn(u32) -> [u8; 32],
) -> (Vec<u8>, Vec<u8>) {
    for attempt in 0..=u32::MAX {
        let (public_key, secret_key) = keygen_internal(set, &seed_of(attempt));
        match BoundedVerifyingKey::new(set, &public_key) {
            Err(NativeError::MatrixCapacity) => continue,
            result => {
                result.expect("admitted verifying key");
            }
        }
        return (public_key[..].to_vec(), secret_key[..].to_vec());
    }
    panic!("capacity retries exhausted for a key");
}

/// The first admitted signature of `message` under an admitted key among the
/// signing randomness `rnd_of(0)`, `rnd_of(1)`, ...
pub(crate) fn admitted_signature(
    set: ParameterSet,
    public_key: &[u8],
    secret_key: &[u8],
    message: &[u8],
    rnd_of: impl Fn(u32) -> [u8; 32],
) -> Vec<u8> {
    let key = BoundedVerifyingKey::new(set, public_key).expect("admitted verifying key");
    for attempt in 0..=u32::MAX {
        let signature =
            sign(set, secret_key, message, b"", &rnd_of(attempt)).expect("sign succeeds");
        match key.prepare(message, &signature) {
            Err(NativeError::ChallengeCapacity) => continue,
            result => {
                result.expect("prepared signature");
            }
        }
        return signature[..].to_vec();
    }
    panic!("capacity retries exhausted for a signature");
}
