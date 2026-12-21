//! Prover arithmetic for the first reduction and UseHint sum-check.

#![allow(
    clippy::cast_possible_wrap,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::large_stack_arrays,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

mod challenge;
use challenge::contract_challenge_records;
pub use challenge::ChallengeProduct;

#[cfg(not(feature = "test-support"))]
mod folding;
#[cfg(feature = "test-support")]
pub mod folding;
mod hooks;
mod prover;
mod quartets;
mod rounds;
pub(crate) use rounds::send_ext2;
mod witness;

pub use hooks::{ArithmeticHooks, ArithmeticObserver};
pub use prover::{prove_arithmetic_for, ArithmeticProverOutput};
pub use witness::{compute_slices_for, ArithmeticWitness, QuotientAndResidueSlices};

#[cfg(feature = "test-support")]
pub mod test_support {
    pub use super::challenge::contract_challenge_records;
    pub use super::quartets::{quartet_terms, quartet_weights, QuartetCubic};
    pub use super::rounds::{interpolate_deg4, send_arithmetic_round, send_ext2};
    pub use super::witness::{
        aggregate, pack_v_quot_record, pack_v_res_record, reduce_tile, ProjectedRecord,
    };
}

/// Borrowed UseHint planes at the physical record pitch.
#[derive(Clone, Copy)]
pub struct HintColumns<'a> {
    pub sign: &'a [i8],
    pub step: &'a [i8],
    pub wrap: &'a [i8],
    pub high: &'a [i8],
}
