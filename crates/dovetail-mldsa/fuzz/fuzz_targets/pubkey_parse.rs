//! No-panic ExpandA smoke test on arbitrary rho. Every key of the correct
//! length is a valid encoding; this target does not test a rejection predicate.
#![no_main]
use dovetail_mldsa::{hoisted::ExpandedVerifyingKey, ParameterSet};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    for set in ParameterSet::ALL {
        if let Ok(key) = ExpandedVerifyingKey::new(set, data) {
            assert_eq!(data.len(), set.params().public_key_bytes());
            assert_eq!(key.params().parameter_set(), set);
        }
    }
});
