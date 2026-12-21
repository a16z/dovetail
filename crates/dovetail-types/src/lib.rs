//! Dovetail v1 parameter markers, bit-table geometry, wire formats and transcript labels.

#![forbid(unsafe_code)]

pub mod binding;
pub mod bit_table;
pub mod codec;
#[cfg(any(test, feature = "test-layout"))]
#[doc(hidden)]
pub mod frame_errors;
pub mod labels;
pub mod params;
pub mod profile;
pub mod statement;
pub mod wire;

pub use dovetail_proof::aggregate::Error;
pub use statement::{BinaryStatementFor, PublicRecordFor, StatementFor, StatementViewFor};

pub use dovetail_mldsa::ParameterSet;
pub use params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};

use dovetail_hash::mldsa44 as hash;

/// Outer format version; meaningful only together with the full magic bytes.
pub const FORMAT_VERSION: u16 = 1;
/// Required aggregate transcript version, distinct from component subdomains.
pub const TRANSCRIPT_VERSION: u16 = 1;
/// Public statement header identifier, never a proof identifier.
pub const STATEMENT_MAGIC: &[u8; 16] = b"DOVETAIL-PUBLIC\0";
/// Maximum raw message length in this statement format.
pub const MAX_MESSAGE_BYTES: usize = 1 << 20;
/// Maximum sum of message lengths in one statement.
pub const MAX_TOTAL_MESSAGE_BYTES: usize = 1 << 24;
/// Largest record count supported by this shell's fixed lane shape policy.
/// This is not grouped-opening catalog admission.
pub const MAX_RECORDS: usize = *dovetail_commitment::mldsa::aggregate::AggregateSize::RECORD_COUNTS
    .last()
    .unwrap();

/// Parser resource limit for the opaque proof body, not a measured proof size.
pub const MAX_PROOF_BODY_BYTES: usize = 1 << 26;
/// Maximum complete envelope length, including all fixed framing bytes.
pub const MAX_ENVELOPE_BYTES: usize = wire::ENVELOPE_FIXED_BYTES + MAX_PROOF_BODY_BYTES;

/// Canonical public-key byte length for `set`.
#[inline]
#[must_use]
pub const fn public_key_bytes(set: dovetail_mldsa::ParameterSet) -> usize {
    set.params().public_key_bytes()
}

/// Canonical signature byte length for `set`.
#[inline]
#[must_use]
pub const fn signature_bytes(set: dovetail_mldsa::ParameterSet) -> usize {
    set.params().signature_bytes()
}

/// Number of draw bytes after the sign lane in the sampler squeeze stream.
#[must_use]
pub const fn live_draws(set: ParameterSet) -> usize {
    use crate::hash::layout::{chain_params, BITS_PER_BYTE, LANE_BITS};

    let p = set.params();
    let blocks = set.challenge_blocks();
    let chain = chain_params(p.w1_encode_bytes(), blocks, p.c_tilde_bytes());
    (chain.stream_lanes() - 1) * (LANE_BITS / BITS_PER_BYTE)
}
