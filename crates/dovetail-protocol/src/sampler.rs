//! Sampler layout, scalar operations, terminal evaluation and stage outputs.

pub mod field_ops;
pub mod layout;
pub mod live_weights;
mod slot_terms;

pub use layout::{ADDRESS_VARIABLES, COUNTER_BITS};
use layout::{BYTE_BITS, COL_BYTE, COL_PRODUCTS};
pub use slot_terms::{fixed_slot_terminal, Products};

use akita_error::AkitaError;
use akita_transcript::{ProofChannel, ProtocolSiteId, SITE_FAMILY_SUMCHECK};
use dovetail_proof::{claims::PolynomialId, field::Ext2, transcript::WorkChannel, work::WorkClass};
use dovetail_types::ParamSet;
use jolt_field::Zero;

/// Compile-time constants for the fixed `2+2+2+2 / 2+2+2` layout.
pub const STAGE1_DEGREE: usize = 3;
pub const STAGE2_DEGREE: usize = 7;
pub const NUM_PRODUCTS: usize = 7;
pub const TOTAL_STAGE2_COLS: usize = COL_PRODUCTS + NUM_PRODUCTS;
pub const SAMPLER_COLS: usize = layout::BASE_SAMPLER_COLUMNS + NUM_PRODUCTS;
// PolynomialId reserves exactly 16 bytes for each namespace. The enclosing
// read and slot events bind these checks to the selected ML-DSA set.
pub const READ_CHECK_NS: [u8; 16] = *b"dovetail/read/v1";
pub const SLOT_CHECK_NS: [u8; 16] = *b"dovetail/slot/v1";

#[must_use]
pub fn draw_site(stage: u32, group: u32, round: u32) -> ProtocolSiteId {
    ProtocolSiteId {
        family: SITE_FAMILY_SUMCHECK,
        stage: 100 + stage,
        group,
        round,
        ..ProtocolSiteId::default()
    }
}

#[must_use]
pub fn read_check_id() -> PolynomialId {
    PolynomialId::new(READ_CHECK_NS, 0, 0).expect("valid protocol read-check id")
}

#[must_use]
pub fn slot_check_id() -> PolynomialId {
    PolynomialId::new(SLOT_CHECK_NS, 1, 0).expect("valid protocol slot-check id")
}

pub fn draw_point<C: ProofChannel + WorkChannel + ?Sized>(
    channel: &mut C,
    stage: u32,
    group: u32,
    len: usize,
    class: WorkClass,
) -> Result<Vec<Ext2>, AkitaError> {
    crate::draw_coordinates(channel, len, class, |round| draw_site(stage, group, round))
}

// The read check binds slot coordinates first, then the address and record.
#[must_use]
pub fn split_read_point<P: ParamSet>(point: &[Ext2]) -> (Vec<Ext2>, Vec<Ext2>, Vec<Ext2>) {
    let (slot, rest) = point.split_at(P::SAMPLER_SLOT_BITS);
    let (address, record) = rest.split_at(ADDRESS_VARIABLES);
    (slot.to_vec(), address.to_vec(), record.to_vec())
}

// F3 joins the base columns and products. F4 opens the intervening draw bits.
#[must_use]
pub fn split_slot_leaves(leaves: &[Ext2]) -> ([Ext2; SAMPLER_COLS], [Ext2; BYTE_BITS]) {
    let mut f3_leaves = [Ext2::zero(); SAMPLER_COLS];
    f3_leaves[..COL_BYTE].copy_from_slice(&leaves[..COL_BYTE]);
    f3_leaves[COL_BYTE..].copy_from_slice(&leaves[COL_PRODUCTS..TOTAL_STAGE2_COLS]);
    let mut f4_leaves = [Ext2::zero(); BYTE_BITS];
    f4_leaves.copy_from_slice(&leaves[COL_BYTE..COL_PRODUCTS]);
    (f3_leaves, f4_leaves)
}

/// Output of the protocol sampler stage handed to the bit test
/// (and to the verifier's weight check).
pub struct SamplerStageOutput {
    /// Read-check address point `r_a` (8 coords, LSB-first).
    pub r_a: Vec<Ext2>,
    /// Read-check record point `r_t` (`log_records` coords, LSB-first).
    pub r_t: Vec<Ext2>,
    /// Stage-2 slot point `r_{S,tau}` (7 or 9 coordinates, LSB-first).
    pub r_s_tau: Vec<Ext2>,
    /// Stage-2 record point `r_{S,t}` (`log_records` coords, LSB-first).
    pub r_s_t: Vec<Ext2>,
    /// Stage-2 sign index point `r_e` (6 coords, LSB-first).
    pub r_e: Vec<Ext2>,
    /// F3 leaves: 23 committed sampler columns at `(r_{S,tau}, r_{S,t})`
    /// (`0..16` base columns, `16..23` chunk products).
    pub f3_leaves: [Ext2; SAMPLER_COLS],
    /// F4 leaves: 8 draw-byte bit columns in `H` at `(r_{S,tau}, r_{S,t})`.
    pub f4_leaves: [Ext2; BYTE_BITS],
    /// F5 target `s' - mask(r_e)` uses sign weights in reverse order over the first `tau` labels.
    pub f5_target: Ext2,
}
