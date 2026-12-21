//! Shared fields, layouts, transcript events and unauthenticated reduction claims.
//! Protocol owners supply domains, trusted shapes, terminal checks and openings.
#![allow(
    clippy::duplicate_mod,
    reason = "each ML-DSA set specializes the same source with distinct types and compile-time dimensions"
)]
#![forbid(unsafe_code)]
#![cfg_attr(
    not(feature = "prover"),
    doc = r"
Prover storage helpers are absent in the verifier-only build:
```compile_fail
use dovetail_proof::sumcheck::prove_product;
```
```compile_fail
use dovetail_proof::sumcheck::BorrowedProverChannel;
```
"
)]

#[cfg(all(feature = "test-hooks", not(any(test, debug_assertions))))]
compile_error!("test-hooks is test-only. Use cargo test --profile ci for optimized tests.");

pub mod aggregate;
pub mod binary_to_prime_lift;
#[cfg(feature = "prover")]
pub mod cells;
pub mod claims;
pub mod diagnostics;
pub mod field;
pub mod layout;
#[path = "."]
pub mod mldsa44 {
    use dovetail_commitment::mldsa::mldsa44::protocol;
    #[path = "opening.rs"]
    pub mod opening;
}

#[path = "."]
pub mod mldsa65 {
    use dovetail_commitment::mldsa::mldsa65::protocol;
    #[path = "opening.rs"]
    pub mod opening;
}

#[path = "."]
pub mod mldsa87 {
    use dovetail_commitment::mldsa::mldsa87::protocol;
    #[path = "opening.rs"]
    pub mod opening;
}

pub mod parallel;
#[cfg(feature = "test-hooks")]
pub mod rejection;
pub mod sumcheck;
pub mod transcript;
pub mod work;
