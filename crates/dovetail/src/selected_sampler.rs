use crate::params::{ParamSet, Selected};
use dovetail_tables::challenge::derive::layout::SamplerLayout;

/// Candidate bytes after the eight sign bytes.
pub const SELECTED_LIVE_DRAWS: usize = Selected::LIVE_DRAWS;
/// Power-of-two size of the candidate slot cube.
pub const SELECTED_SAMPLER_SLOTS_PADDED: usize = Selected::SAMPLER_SLOTS_PADDED;
/// Coordinates of the candidate slot cube.
pub const SELECTED_SAMPLER_SLOT_VARIABLES: usize = Selected::SAMPLER_SLOT_BITS;
/// Number of nonzero coefficients in the challenge polynomial.
pub const SELECTED_TAU: usize = Selected::TAU;
pub const SELECTED_A_DRAW: usize = Selected::SAMPLER_TABLE.a_draw();
pub const SELECTED_A_ACCEPT: usize = SamplerLayout::A_ACCEPT;
pub const SELECTED_B_SIGN: usize = SamplerLayout::B_SIGN;
pub const SELECTED_B_POSITION: usize = Selected::SAMPLER_TABLE.b_position();
pub const SELECTED_B_VALUE: usize = Selected::SAMPLER_TABLE.b_v();
pub const SELECTED_A_CHALLENGE: usize = SamplerLayout::A_CHALLENGE;
pub const SELECTED_SAMPLER_CELLS: usize = Selected::SAMPLER_TABLE_CELLS;
pub const SELECTED_SIGNATURE_BYTES: usize = Selected::SIGNATURE_BYTES;
pub const SELECTED_SEED_BYTES: usize = Selected::CHALLENGE_SEED_BYTES;
pub const SELECTED_R0_COUNTER_CLASSES: usize = Selected::R0_COUNTER_CLASSES;
pub const SELECTED_R1_COUNTER_CLASSES: usize = Selected::R1_COUNTER_CLASSES;
