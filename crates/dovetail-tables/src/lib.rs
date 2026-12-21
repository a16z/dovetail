//! Public layouts and private witness tables for ML-DSA.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(feature = "prover"),
    doc = r"
```compile_fail
use dovetail_tables::prover::batch::Batch;
```

```compile_fail
use dovetail_tables::witness::RowWitness;
```"
)]

#[cfg(all(feature = "test-hooks", not(any(test, debug_assertions))))]
compile_error!("test-hooks is test-only. Use cargo test --profile ci for optimized tests.");

pub mod batch_layout;
pub mod challenge;
pub mod hint_weight;
pub mod prime_sources;
pub mod profile;
#[cfg(feature = "prover")]
pub mod prover;
pub mod public;
pub mod quotient;
pub mod relation;
pub mod tuple_constraints;
#[cfg(feature = "prover")]
pub mod witness;
