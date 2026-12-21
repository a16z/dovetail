//! Packed commitments and embedded opening proofs for all ML-DSA sets.
#![allow(
    clippy::duplicate_mod,
    reason = "each ML-DSA set specializes the same source with distinct types and compile-time dimensions"
)]
#![forbid(unsafe_code)]
#[cfg(all(feature = "test-hooks", not(any(test, debug_assertions))))]
compile_error!("test-hooks is test-only. Use cargo test --profile ci for optimized tests.");

#[path = "."]
pub mod mldsa44 {
    use dovetail_commitment::mldsa::mldsa44::protocol;
    use dovetail_proof::mldsa44::opening as shared;
    #[path = "opening.rs"]
    pub mod opening;
}

#[path = "."]
pub mod mldsa65 {
    use dovetail_commitment::mldsa::mldsa65::protocol;
    use dovetail_proof::mldsa65::opening as shared;
    #[path = "opening.rs"]
    pub mod opening;
}

#[path = "."]
pub mod mldsa87 {
    use dovetail_commitment::mldsa::mldsa87::protocol;
    use dovetail_proof::mldsa87::opening as shared;
    #[path = "opening.rs"]
    pub mod opening;
}

pub mod binary_to_prime_lift;
pub mod parallel;
