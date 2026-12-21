use crate::bit_table::set_roster::SetRoster;
use crate::params::{ParamSet, Selected};

/// Slice roster for this engine's 12-round hash schedule.
pub const SELECTED: SetRoster = Selected::ROSTER;
/// Live rows of the public matrix.
pub const SELECTED_ROWS: usize = Selected::K;
/// Live columns of the public matrix.
pub const SELECTED_COLUMNS: usize = Selected::L;
/// Padded polynomial blocks per record.
pub const SELECTED_BLOCKS: usize = Selected::BLOCKS;
/// Coefficient cells per padded record.
pub const SELECTED_CELLS_PER_RECORD: usize = Selected::CELLS_PER_RECORD;
/// Used slices per record, including alignment and the late pair.
pub const SELECTED_USED_SLICES: usize = Selected::USED_SLICES;
/// Slices in the padded bit-table cube.
pub const SELECTED_CUBE_SLICES: usize = Selected::CUBE_SLICES;
/// Address variables for a padded polynomial block index.
pub const SELECTED_BLOCK_VARIABLES: usize = Selected::BLOCK_VARIABLES;
/// Address variables for a coefficient cell within a padded record.
pub const SELECTED_CELL_VARIABLES: usize = Selected::CELL_VARIABLES;
/// Number of polynomials in the public matrix.
pub const SELECTED_MATRIX_POLYS: usize = Selected::MATRIX_POLYS;
/// Bit planes per response coefficient.
pub const SELECTED_RESPONSE_PLANES: usize = Selected::RESPONSE_PLANES;
/// Bit planes per low-part magnitude.
pub const SELECTED_LOW_PLANES: usize = Selected::LOW_PLANES;
/// Bit planes per high-part coefficient.
pub const SELECTED_HIGH_PLANES: usize = Selected::HIGH_PLANES;
/// Slices occupied by the sampler trace.
pub const SELECTED_SAMPLER_SLICES: usize = Selected::SAMPLER_SLICES;
/// Slice index of the late quotient.
pub const SELECTED_QUOTIENT_SLICE: usize = Selected::QUOTIENT_SLICE;

#[test]
fn selected_shape_matches_selected_set() {
    use crate::params::{MlDsa44, MlDsa65, MlDsa87};
    use dovetail_mldsa::ParameterSet;

    check_shape::<MlDsa44>(ParameterSet::MlDsa44);
    check_shape::<MlDsa65>(ParameterSet::MlDsa65);
    check_shape::<MlDsa87>(ParameterSet::MlDsa87);
}

#[cfg(test)]
fn check_shape<P: ParamSet>(set: dovetail_mldsa::ParameterSet) {
    use crate::bit_table::{set_roster::set_roster, HashSchedule};
    use crate::hash::layout::{BITS_PER_BYTE, LANE_BITS, RATE_BITS};
    use dovetail_mldsa::params::RING_DEGREE;

    assert_eq!(P::SET, set);
    let roster = set_roster(set, HashSchedule::Rounds12);
    let params = set.params();
    let blocks = params.k().max(params.l()).next_power_of_two();
    let draws = (set.challenge_blocks() * RATE_BITS - LANE_BITS) / BITS_PER_BYTE;
    let slots = roster.live_draws.next_power_of_two();
    assert_eq!(P::ROSTER, roster);
    assert_eq!((P::K, P::L), (roster.k, roster.l));
    assert_eq!((P::K, P::L), (params.k(), params.l()));
    assert_eq!(P::BLOCKS, roster.padded_blocks);
    assert_eq!(P::BLOCKS, blocks);
    assert_eq!(P::CELLS_PER_RECORD, RING_DEGREE * blocks);
    assert_eq!(P::LIVE_DRAWS, roster.live_draws);
    assert_eq!(P::LIVE_DRAWS, draws);
    assert_eq!(1_usize << P::SAMPLER_SLOT_BITS, slots);
    assert_eq!(P::USED_SLICES, roster.used);
    assert_eq!(P::CUBE_SLICES, roster.cube);

    assert_eq!(P::SAMPLER_SLOTS_PADDED, slots);
    assert_eq!(P::TAU, params.tau() as usize);
    assert_eq!(1 << P::BLOCK_VARIABLES, blocks);
    assert_eq!(1 << P::CELL_VARIABLES, RING_DEGREE * blocks);
    assert_eq!(P::MATRIX_POLYS, params.k() * params.l());
    assert_eq!(P::RESPONSE_PLANES, roster.response_planes);
    assert_eq!(P::LOW_PLANES, roster.low_planes);
    assert_eq!(P::HIGH_PLANES, roster.high_planes);
    assert_eq!(P::SAMPLER_SLICES, roster.slack - roster.sampler);
    assert_eq!(P::QUOTIENT_SLICE, roster.quotient);
}
