use super::{SELECTED_LOW_PLANES, SELECTED_RESPONSE_PLANES};
use crate::params::{ParamSet, Selected};

pub const SELECTED_Z_SLICES: usize = Selected::RESPONSE_SLICES;
pub const SELECTED_L_SLICES: usize = Selected::LOW_SLICES;
pub const SELECTED_USEHINT_SLICES: usize = Selected::USEHINT_SLICES;
pub const SELECTED_OMEGA: u64 = Selected::OMEGA;
pub const SELECTED_SLACK_BITS: usize = Selected::SLACK_BITS;
pub const SELECTED_F3_OFFSET: usize = Selected::F3_OFFSET;
pub const SELECTED_F4_OFFSET: usize = Selected::F4_OFFSET;
pub const SELECTED_F5_INDEX: usize = Selected::F5_INDEX;
pub const SELECTED_F6_INDEX: usize = Selected::F6_INDEX;
pub const SELECTED_F7_INDEX: usize = Selected::F7_INDEX;
pub const SELECTED_F8_INDEX: usize = Selected::F8_INDEX;
pub const SELECTED_LINEAR_CLAIMS: usize = Selected::LINEAR_CLAIMS;
pub const SELECTED_SLACK_BIT_WEIGHTS: [u64; SELECTED_SLACK_BITS] = *Selected::SLACK_BIT_WEIGHTS
    .as_array()
    .expect("weight count must match the plane count");
pub const SELECTED_W1_TOTAL_BITS: usize = Selected::W1_TOTAL_BITS;
pub const SELECTED_SIGN_BITS_OFFSET: usize = Selected::SIGN_BITS_OFFSET;
pub const SELECTED_GAMMA2: u64 = Selected::GAMMA2;
pub const SELECTED_Z_SHIFT: i64 = Selected::Z_SHIFT;
pub const SELECTED_Z_BIT_WEIGHTS: [u64; SELECTED_RESPONSE_PLANES] = *Selected::Z_BIT_WEIGHTS
    .as_array()
    .expect("weight count must match the plane count");
pub const SELECTED_L_BIT_WEIGHTS: [u64; SELECTED_LOW_PLANES] = *Selected::L_BIT_WEIGHTS
    .as_array()
    .expect("weight count must match the plane count");
pub const SELECTED_LIVE_ROW_CELLS: usize = Selected::LIVE_ROW_CELLS;
pub const SELECTED_GAMMA2_I32: i32 = Selected::GAMMA2_I32;
pub const SELECTED_TWO_GAMMA2: i32 = Selected::TWO_GAMMA2;
pub const SELECTED_HIGH_PART_MODULUS: u64 = Selected::HIGH_PART_MODULUS;
pub const SELECTED_TOP_HIGH_PART: i64 = Selected::TOP_HIGH_PART;
pub const SELECTED_HIGH_MASK_U8: u8 = Selected::HIGH_MASK_U8;
pub const SELECTED_HASH_SLICES: usize = Selected::HASH_SLICES;
pub const SELECTED_HASH_SLICE_VARIABLES: usize = Selected::HASH_SLICE_VARIABLES;
pub const SELECTED_HASH_RECORD_VARIABLES: usize = Selected::HASH_RECORD_VARIABLES;
pub const SELECTED_HASH_SOURCE_GF128_WORDS: usize = Selected::HASH_SOURCE_GF128_WORDS;
pub const SELECTED_RESPONSE_START: usize = Selected::ROSTER.response;
pub const SELECTED_HINT_START: usize = Selected::ROSTER.hint;
pub const SELECTED_SLACK_START: usize = Selected::ROSTER.slack;
pub const SELECTED_SAMPLER_START: usize = Selected::ROSTER.sampler;
pub const SELECTED_SAMPLER_END: usize = Selected::ROSTER.slack;
pub const SELECTED_TOTAL_CLAIMS: usize = Selected::TOTAL_CLAIMS;
pub const SELECTED_Z_SHIFT_I32: i32 = Selected::Z_SHIFT_I32;
