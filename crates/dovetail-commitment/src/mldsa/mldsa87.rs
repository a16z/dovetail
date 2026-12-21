//! ML-DSA-87 opening profile and range rules.

use super::aggregate::range_bits::{wide, BitRule};

pub const SELECTED_RESPONSE: BitRule = wide::response(120);
pub const SELECTED_LOW: BitRule = wide::LOW;
pub const SELECTED_SLACK: BitRule = wide::slack(75);

const MANIFEST: (u8, &[u8; 27]) = (87, b"dovetail/mldsa87/profile/v1");

#[path = "protocol.rs"]
pub mod protocol;
