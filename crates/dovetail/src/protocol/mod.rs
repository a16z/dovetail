//! Protocol single-table aggregate for the selected ML-DSA parameter set.
//!
//! Commit the early witness G and late quotient and residue pair V as negated bits.
//! After the hash, lift, native, arithmetic and sampler checks, a single sum-check
//! reduces the linear claims, six residue ties, filler checks and bit test
//! to one batched opening.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::explicit_auto_deref,
    clippy::items_after_statements,
    clippy::large_stack_arrays,
    clippy::many_single_char_names,
    clippy::map_identity,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::needless_range_loop,
    clippy::redundant_closure,
    clippy::similar_names,
    clippy::single_match_else,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]

pub mod arithmetic_stage;
pub mod bit_test_stage;
#[cfg(test)]
pub mod hash_stage;
pub mod native_sumcheck;
#[cfg(feature = "prover")]
pub mod prover;
#[cfg(test)]
pub mod sampler_stage;
pub mod verifier;

#[cfg(feature = "prover")]
use dovetail_types::binding;
#[cfg(test)]
use dovetail_types::wire;

#[cfg(test)]
mod binding_tests;

#[cfg(all(test, feature = "prover"))]
mod test_rows;
#[cfg(all(test, feature = "prover"))]
mod tests;

#[cfg(test)]
mod component_bounds;
#[cfg(all(test, any(feature = "prover", feature = "test-hooks")))]
mod test_support;

#[cfg(all(test, any(feature = "prover", feature = "test-hooks")))]
pub(crate) use test_support::note_transcript_event;
#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::take_transcript_events;
#[cfg(all(test, feature = "prover"))]
use test_support::OwnedWitness;

#[cfg(all(test, feature = "prover"))]
use verifier::UNCHECKED;
#[cfg(test)]
pub(crate) use wire::PROOF_MAGIC;
