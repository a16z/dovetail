//! Bit test and batched sum-check over the bit table `U = (G || V || 0)`.
//!
//! The transcript absorbs both commitments and all earlier relation messages
//! before either party draws the projection seed, the batching scalars or
//! the `d_U` sum-check challenges. Claim F8 covers only the live `H` slices.
//!
//! Polynomial identity tested on logical bits `b(x) = -c(x) in {0, 1}`:
//!   `sum_{x in {0,1}^{d_U}} [b(x)(b(x) - 1) + (P(x) + Lambda(x) + Fill(x)) b(x)] = Theta`,
//! identically in committed cells `c(x) = -b(x) in {-1, 0}`:
//!   `sum_{x in {0,1}^{d_U}} [c(x)(c(x) + 1) - (P(x) + Lambda(x) + Fill(x)) c(x)] = Theta`.
//! The returned opening values `(g_G, g_V)` are logical bit evaluations; the
//! caller negates them to `(-g_G, -g_V)` when invoking the Akita PCS opening.
//!
//! ## Extended-size projection norm caps and Boolean implication
//!
//! The balanced projection uses `GROUPS = 4` groups of `40` rows (`OUTPUTS = 160`)
//! over `p = 2^64 - 59`, with per-group centered squared norm cap `C(d_U)` from
//! `dovetail_bit_test::engine::BALANCED` and source threshold
//! `Q(d_U) = ceil((C(d_U) + 1) / theta)`. Dovetail uses the exact ratio
//! `theta = 114569963854888960 / 2^45`. The threshold is below 2^47 through 32,768
//! records and below 2^48 at 65,536. In both cases 2 Q is below the modulus.
//! See section 7 of the specification for the integer defect bound.
//!
//! `Fill` is the public indicator of the filler cells of the live slices: the
//! cells `i >= payload_bits_per_record` of the slices whose payload is
//! shorter than a ring element (the last hash slice, the slice of the last
//! sampler column, slack, any alignment slice, quotients and residues). On a
//! filler cell the Boolean summand becomes a square. Elsewhere it remains
//! the product of two consecutive integers. The same upper bound below applies
//! since only the other coordinates contribute the linear term.
//!
//! Each transmitted output `y_j` is checked as a signed `i32` word satisfying
//! `y_j^2 <= C` (`sqrt(C) <= 6.77e8 < 2^31`) and each group's sum of squares is
//! checked against `C` over the integers (`engine::check_outputs`). Under the
//! projection analysis premises (source fixed before the matrix, ternary rows),
//! a source with squared norm at least `Q` passes the four group caps only with
//! the projection's failure probability. For smaller squared norms each
//! integer summand is nonnegative and at most twice the squared entry.
//! Hence the total defect is less than `2Q < p`. A zero residue forces
//! every entry to be a bit and every filler entry to be zero.
//!
//! Work classes
//! - The projection seed uses `WorkClass::ProjectionSeed` (1 bit).
//! - Batching scalars (`beta`, `lambda`) use `WorkClass::BitTestWeight` (1 bit per group).
//! - Sum-check rounds use `WorkClass::ArithmeticAndBitTestRound` (3 bits per round).

#[cfg(test)]
use super::native_sumcheck::ClearQuotients;
#[cfg(test)]
use super::{
    arithmetic_stage::ArithmeticStageOutput, hash_stage::BridgeResult,
    sampler_stage::SamplerStageOutput,
};
#[cfg(test)]
use crate::bit_table::claims::LinearPoints;
use crate::bit_table::claims::LINEAR_CLAIMS;
#[cfg(all(test, feature = "prover"))]
use crate::bit_table::layout::RING_COEFFICIENTS;
#[cfg(test)]
use crate::bit_table::layout::{Q_MODULUS, V_RESIDUE_HALF_SHIFT};
#[cfg(test)]
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
#[cfg(all(test, feature = "prover"))]
use akita_error::AkitaError;
#[cfg(all(test, feature = "prover"))]
use dovetail_bit_test::engine::Parameters;
use dovetail_bit_test::engine::OUTPUTS;
#[cfg(test)]
use dovetail_mldsa_arith::extension::Ext6;
use dovetail_mldsa_arith::extension::DEGREE;
#[cfg(test)]
use dovetail_proof::field::{Ext2, Fp};
#[cfg(all(test, feature = "prover"))]
use dovetail_proof::transcript::absorb_event;
#[cfg(test)]
use dovetail_proof::transcript::{bind_draw_list, WorkChannel, DRAW_KIND_EXTENSION};
#[cfg(all(test, feature = "prover"))]
use dovetail_proof::work::WorkClass;
#[cfg(test)]
use jolt_field::{ExtField, Ring, Zero};

#[cfg(test)]
use dovetail_protocol::bit_test::bit_test_site;
#[cfg(test)]
use dovetail_protocol::bit_test::draw_seed;
#[cfg(test)]
use dovetail_protocol::bit_test::draw_seed_after_work;
#[cfg(all(test, feature = "prover"))]
use dovetail_protocol::bit_test::filler_windows;
#[cfg(test)]
use dovetail_protocol::bit_test::fp_from_i128;
#[cfg(test)]
pub(super) use dovetail_protocol::bit_test::linear_claims_for;
#[cfg(all(test, feature = "prover"))]
pub use dovetail_protocol::bit_test::BitTestOpenings;
#[cfg(all(test, feature = "prover"))]
pub(super) use dovetail_protocol::bit_test::ResidueTieInput;

#[cfg(all(test, feature = "prover"))]
mod hooks;
#[cfg(all(test, feature = "prover"))]
use dovetail_prover::bit_test as prover_state;
#[cfg(all(test, feature = "prover"))]
mod verifier;

#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_prover::bit_test::{prove_bit_test_for, BitHooks};
#[cfg(all(test, feature = "prover"))]
pub(crate) use verifier::verify_bit_test_for;

#[cfg(feature = "prover")]
const _: () = assert!(crate::SELECTED_LINEAR_CLAIMS == LINEAR_CLAIMS);
const _: () =
    assert!(crate::SELECTED_CUBE_SLICES == crate::bit_table::layout::OPENING_LAYOUT.cube_slices);

/// Total batched claims: 46 or 44 linear claims (`F1..F8`) + 6 second-reduction
/// residue-tie claims (`F9`) + 160 BitTest projection rows.
pub const TOTAL_CLAIMS: usize = LINEAR_CLAIMS + DEGREE + OUTPUTS;
const _: () = assert!(crate::SELECTED_TOTAL_CLAIMS == TOTAL_CLAIMS);

#[cfg(all(test, feature = "prover"))]
mod test_support;

#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::last_bit_test_offsets;
#[cfg(all(test, feature = "prover"))]
pub(super) use test_support::with_forced_cap_failures;
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(super) use test_support::with_forced_projection_failures;
#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::{clear_bit_test_substage, last_bit_test_substage};
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) use test_support::{
    last_projection_retry_reason, last_projection_seeds, with_projection_seed_work_bits,
    ForcedRetryKind,
};
#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::{
    last_seed_offset, record_bit_test_offsets, with_bit_test_verify_mutation, BitTestFault,
    BitTestVerifyMutation, CapOverflowMode, NonBitCellShift,
};

#[cfg(all(test, feature = "prover"))]
mod tests;

#[cfg(test)]
mod unit_tests;
