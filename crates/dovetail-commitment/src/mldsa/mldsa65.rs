//! ML-DSA-65 opening profile and range rules.

use super::aggregate::range_bits::{wide, BitRule};

pub const SELECTED_RESPONSE: BitRule = wide::response(196);
pub const SELECTED_LOW: BitRule = wide::LOW;
pub const SELECTED_SLACK: BitRule = wide::slack(55);

const MANIFEST: (u8, &[u8; 27]) = (65, b"dovetail/mldsa65/profile/v1");

#[path = "protocol.rs"]
pub mod protocol;
