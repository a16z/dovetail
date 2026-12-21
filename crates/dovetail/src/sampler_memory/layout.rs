//! Address-piece layout parameters and column indexing for the read-write
//! memory check of `SampleInBall`.

use super::{ParamSet, Selected, Shape};
pub use dovetail_protocol::sampler::layout::{ADDRESS_VARIABLES, COEFFICIENTS, COUNTER_BITS};
#[cfg(test)]
pub use dovetail_protocol::sampler::layout::{
    COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_PRODUCTS, COL_SIGN, COL_SLACK, COL_V_MINUS, COL_V_PLUS,
};
#[cfg(test)]
pub use dovetail_prover::sampler::layout::PieceLayout;

#[cfg(test)]
pub use dovetail_prover::sampler::layout::PieceSpec;

/// Padded draw-byte slots per record.
pub const SLOTS: usize = Selected::SLOTS;
/// Slot variables (`log2(SLOTS)`).
pub const SLOT_VARIABLES: usize = Selected::BITS;
/// Weight `tau` of challenge polynomials.
pub const STEPS: usize = Selected::TAU;
/// Challenge seed length in bytes.
pub const SEED_BYTES: usize = Selected::SEED_BYTES;
/// ML-DSA signature length in bytes.
pub const SIGNATURE_BYTES: usize = Selected::SIGNATURE_BYTES;

// The sampler constants are those the native crate gives for the selected set, and
// the greatest active counter, `STEPS - 1`, is below the value 63 that marks
// an inactive slot.
const _: () = {
    let p = Selected::SET.params();
    assert!(STEPS == p.tau() as usize);
    assert!(SEED_BYTES == p.c_tilde_bytes());
    assert!(SIGNATURE_BYTES == p.signature_bytes());
    assert!(STEPS < (1 << COUNTER_BITS));
    assert!(1 << SLOT_VARIABLES == SLOTS && 1 << ADDRESS_VARIABLES == COEFFICIENTS);
};
