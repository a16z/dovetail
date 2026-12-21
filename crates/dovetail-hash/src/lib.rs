//! Binary SHAKE-256 relation for ML-DSA-44, ML-DSA-65 and ML-DSA-87.
//!
//! Choose the parameter set by importing [`mldsa44`], [`mldsa65`] or [`mldsa87`].
//!
//! The source holds encoded high bits, the final squeeze block, the seed and
//! all challenge and sampler cuts. The chain leaves eight claims at 44 and
//! 65, ten at 87. The dense relation returns one evaluation per claim.
//! The aggregate batches them and ties them to its committed bit table.
//! Standalone results still require authentication.
//!
//! Each evaluation in `claims` names the source owner and a full bit point.
//! The aggregate must tie the binary evaluations to the bits it opens.
//! The parity bridge supplies the F8 claim on
//! the hash slices of `G`. The batched sum-check reduces it with the other claims before
//! the joint opening of `G` and `V`.
//!
//! # The exact-bits precondition
//!
//! The caller must check Booleanity and filler cells so that the logical bits
//! used by the hash relation agree with the committed table. The protocol
//! commits the negation of each logical bit. `layout::SELECTED`
//! describes the live and unused coordinates. At the wide sets the dense
//! relation also checks the unused binary tail.
//!
//! # Transcript
//!
//! Every entry point borrows the caller's session. This crate creates no child
//! transcript, derives no seed, and samples no challenge outside that session.
//! Public `mu` values precede the first challenge: the relation absorbs them,
//! or, through the entry points for a bound session, the caller's session has
//! fixed them. Before returning, both roles
//! bind the complete ordered claim list, including every point, all 128 weights
//! and every value, so later consumer mixing depends on the full list. Prover
//! and verifier observe the same events in the same order.
//!
//! # Error accounting
//!
//! For ML-DSA-44, the dense map reduction is one degree-two sumcheck over
//! 15 coordinates on the combination of the eight queries under drawn
//! coefficients. For a source fixed before the coefficients it adds at most
//! `(1 + 2 * 15) / 2^128` to the interactive reduction error for the event
//! that a query is false, the final check passes and all eight returned
//! evaluations are true. This is in addition to the chain reduction's
//! `(37 l + 1037) / 2^128` for its start, layers and closings on `2^l` records.
//! Commitment, opening and Fiat-Shamir accounting are the caller's and are
//! not included. None of this is a composed knowledge-soundness statement.
//!
//! For `2^l` records, `HashProof::draw_counts` gives the following draw counts
//! at the wide sets. ML-DSA-65 uses `13 l + 206` permutation draws and 41 dense
//! draws. ML-DSA-87 uses `13 l + 214` permutation draws and 43 dense draws.
//! The dense draws cover 8 or 10 query coefficients respectively, 16 tail
//! coordinates, one tail scale and 16 sumcheck rounds.
//!
//! # Features
//!
//! Default features are verifier only and pull in no thread pool. `prover`
//! adds witness construction and source packing; it is always multithreaded,
//! because the permutation reduction's prover runs on Rayon unconditionally,
//! so there is no separate `parallel` feature and no serial prover build. The
//! proof does not depend on the worker count. `test-hooks` exposes the
//! deterministic challenge tape, which is never a production transcript.

#![allow(
    clippy::duplicate_mod,
    reason = "each ML-DSA set specializes the same source with distinct types and compile-time dimensions"
)]
#![forbid(unsafe_code)]
#![warn(clippy::cast_sign_loss)]
// Keep the SHAKE layout names consistent across input and output tables.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]
#![deny(missing_docs)]

#[cfg(all(not(any(test, debug_assertions)), feature = "test-hooks"))]
compile_error!("test-hooks is test-only. Use cargo test --profile ci for optimized tests.");

mod arithmetic;
mod equality;
mod error;
mod layout;
#[path = "query/public_mu.rs"]
mod public_mu;
mod weights;

#[cfg(any(test, feature = "test-hooks"))]
pub mod fixture;
#[cfg(all(test, feature = "test-hooks"))]
mod reference;
#[cfg(all(test, feature = "test-hooks"))]
mod schedule;

// Keep the original test scopes. The 44 fixtures use fixed array sizes,
// while the wide-set tests require a second sampler block.
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
macro_rules! enabled {
    ($($item:tt)*) => { $($item)* };
}
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
macro_rules! disabled {
    ($($item:tt)*) => {};
}
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
use {disabled, enabled};

/// Binary SHAKE-256 relation for ML-DSA-44.
#[path = ""]
pub mod mldsa44 {
    const LAYOUT: crate::layout::SourceLayout = crate::layout::SourceLayout::new(4, 256, 6, 1, 32);
    macro_rules! hash_label {
        ($purpose:literal) => {
            concat!("dovetail/mldsa44/", $purpose, "/v1").as_bytes()
        };
    }
    #[cfg(all(test, feature = "prover", feature = "test-hooks"))]
    use crate::{disabled as wide_tests, enabled as tests_44};

    #[path = "set.rs"]
    mod api;
    pub use api::*;
}

/// Binary SHAKE-256 relation for ML-DSA-65.
#[path = ""]
pub mod mldsa65 {
    const LAYOUT: crate::layout::SourceLayout = crate::layout::SourceLayout::new(6, 256, 4, 2, 48);
    macro_rules! hash_label {
        ($purpose:literal) => {
            concat!("dovetail/mldsa65/", $purpose, "/v1").as_bytes()
        };
    }
    #[cfg(all(test, feature = "prover", feature = "test-hooks"))]
    use crate::{disabled as tests_44, enabled as wide_tests};

    #[path = "set.rs"]
    mod api;
    pub use api::*;
}

/// Binary SHAKE-256 relation for ML-DSA-87.
#[path = ""]
pub mod mldsa87 {
    const LAYOUT: crate::layout::SourceLayout = crate::layout::SourceLayout::new(8, 256, 4, 2, 64);
    macro_rules! hash_label {
        ($purpose:literal) => {
            concat!("dovetail/mldsa87/", $purpose, "/v1").as_bytes()
        };
    }
    #[cfg(all(test, feature = "prover", feature = "test-hooks"))]
    use crate::{disabled as tests_44, enabled as wide_tests};

    #[path = "set.rs"]
    mod api;
    pub use api::*;
}
