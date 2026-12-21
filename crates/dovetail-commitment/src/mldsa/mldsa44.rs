//! ML-DSA-44 opening profile and range rules.

pub use super::aggregate::range_bits::{
    LOW as SELECTED_LOW, RESPONSE as SELECTED_RESPONSE, SLACK as SELECTED_SLACK,
};

const MANIFEST: (u8, &[u8; 27]) = (44, b"dovetail/mldsa44/profile/v1");

#[path = "protocol.rs"]
pub mod protocol;
