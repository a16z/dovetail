//! Hash transcript operations, binary claim framing and the table coordinates of the parity bridge.

mod adapter;
pub mod channel;
mod layout;
pub use adapter::{ExtractedBinaryClaims, HashAdapter};

pub const SHARED_BIT_VARS: usize =
    dovetail_hash::mldsa44::claims::PACKING.trailing_zeros() as usize;

use crate::claims::{BRIDGE_FIRST_BITS, BRIDGE_LOW_RECORD_BITS};
use akita_error::AkitaError;
use akita_transcript::{ProofChannel, ProtocolSiteId};
use dovetail_proof::{
    binary_to_prime_lift::Shape as BridgeShape,
    field::{Ext2, Gf128},
    transcript::absorb_event,
};
use dovetail_types::bit_table::layout::COEFF_BITS;
use dovetail_types::ParamSet;

pub const BINARY_CLAIMS_LABEL: &[u8] = b"dovetail/mldsa/binary-claims/v1";
pub const LIFT_WIDTHS_LABEL: &[u8] = b"dovetail/mldsa/binary-to-prime/widths/v1";

#[must_use]
pub fn batch_site(stage: u32, ordinal: u32) -> ProtocolSiteId {
    ProtocolSiteId {
        family: 0x4342_4154, // "CBAT"
        stage,
        round: ordinal,
        ..ProtocolSiteId::default()
    }
}

#[must_use]
pub fn bridge_xi_site() -> ProtocolSiteId {
    ProtocolSiteId {
        family: 0x4342_5247, // "CBRG"
        ..ProtocolSiteId::default()
    }
}

/// Output of the hash + binary batching + parity bridge stage, ready for F8.
pub struct BridgeResult {
    /// Binary point in table coordinates `(coefficient, record, H slice)` (LSB-first).
    pub r_h_table: Vec<Gf128>,
    /// Single binary-to-prime-lift evaluation point in `Ext2` (drawn behind 9-bit work step).
    pub xi: Ext2,
    /// Claimed linear target `C(xi)` for family F8 on the live `H` slices.
    pub f8_target: Ext2,
}

/// The low seven variables index a bit in a word. The first word variable
/// completes the coefficient, leaving the H slice and then the record.
/// Move the record before the slice to address the committed table.
#[must_use]
pub fn permute_hash_point_to_table<P: ParamSet>(
    hash_pt: &[Gf128],
    log_records: usize,
) -> Vec<Gf128> {
    debug_assert_eq!(hash_pt.len(), P::HASH_RECORD_VARIABLES + log_records);
    let (inner, records) = hash_pt.split_at(P::HASH_RECORD_VARIABLES);
    let (coeff, slices) = inner.split_at(COEFF_BITS);
    [coeff, records, slices].concat()
}

/// Group the coefficient with the six low record bits, then the high records and H slice.
pub fn bridge_shape_for<P: ParamSet>(log_records: usize) -> Result<BridgeShape, AkitaError> {
    if log_records < BRIDGE_LOW_RECORD_BITS {
        return Err(AkitaError::InvalidInput("records below 64".into()));
    }
    BridgeShape::new(
        BRIDGE_FIRST_BITS,
        log_records - BRIDGE_LOW_RECORD_BITS,
        P::HASH_SLICE_VARIABLES,
    )
    .map_err(|e| AkitaError::InvalidInput(e.to_string()))
}

pub fn absorb_binary_claims<C: ProofChannel + ?Sized>(
    channel: &mut C,
    shared: &[Gf128],
    items: &[(Vec<Gf128>, Gf128)],
) -> Result<(), AkitaError> {
    let (first, _) = items.split_first().ok_or(AkitaError::InvalidProof)?;
    let mut payload = Vec::with_capacity((shared.len() + items.len() * (first.0.len() + 1)) * 16);
    for &c in shared {
        payload.extend_from_slice(&c.to_le_bytes());
    }
    for (pt, val) in items {
        for &c in pt {
            payload.extend_from_slice(&c.to_le_bytes());
        }
        payload.extend_from_slice(&val.to_le_bytes());
    }
    absorb_event(channel, BINARY_CLAIMS_LABEL, &payload)
}

/// The three widths of the bridge shape as the bridge event absorbs them:
/// three 32-bit little-endian words.
#[must_use]
pub fn bridge_widths_payload(shape: BridgeShape) -> [u8; 12] {
    let mut payload = [0_u8; 12];
    for (chunk, width) in payload
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(shape.widths())
    {
        chunk.copy_from_slice(&(width as u32).to_le_bytes());
    }
    payload
}
