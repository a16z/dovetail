//! Compatibility projections for callers still tied to the build-selected engine.

use crate::bit_table;
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet, Selected};
use dovetail_mldsa::ParameterSet;
use dovetail_tables::challenge::derive::layout::SamplerLayout;

#[path = "selected_shape.rs"]
mod selected_shape;

pub use selected_shape::*;

#[path = "selected_table.rs"]
mod selected_table;

#[path = "selected_sampler.rs"]
mod selected_sampler;

pub use {selected_sampler::*, selected_table::*};

// Keep the square reference independent of the package's commitment and table.
const _: () = {
    use bit_table::layout::{mldsa44 as layout, COEFF_BITS, RING_COEFFICIENTS};
    use dovetail_commitment::mldsa::mldsa44::protocol as commitment;

    assert!(MlDsa44::K == layout::MODULE_K);
    assert!(MlDsa44::BLOCKS == 1 << layout::MODULE_BITS);
    assert!(MlDsa44::MATRIX_POLYS == layout::MODULE_K * layout::MODULE_L);
    assert!(MlDsa44::L == layout::MODULE_L);
    assert!(MlDsa44::BLOCK_VARIABLES == layout::MODULE_BITS);
    assert!(MlDsa44::CELL_VARIABLES == COEFF_BITS + layout::MODULE_BITS);
    assert!(MlDsa44::CELLS_PER_RECORD == layout::MODULE_K * RING_COEFFICIENTS);
    assert!(MlDsa44::LIVE_DRAWS == layout::SAMPLER_SLOTS);
    assert!(MlDsa44::SAMPLER_SLOTS_PADDED == layout::SAMPLER_SLOTS);
    assert!(MlDsa44::SAMPLER_SLOT_BITS == layout::SAMPLER_SLOT_BITS);
    assert!(MlDsa44::TAU == layout::TAU_C);
    assert!(MlDsa44::RESPONSE_PLANES == layout::Z_BITS);
    assert!(MlDsa44::LOW_PLANES == layout::L_BITS);
    assert!(MlDsa44::SAMPLER_SLICES == layout::SAMPLER_SLICES);
    assert!(MlDsa44::USED_SLICES == layout::LAYOUT_ROUNDS_12.live_slices);
    assert!(MlDsa44::CUBE_SLICES == layout::LAYOUT_ROUNDS_12.cube_slices);
    assert!(MlDsa44::QUOTIENT_SLICE == layout::LAYOUT_ROUNDS_12.v_slice);
    assert!(MlDsa44::CUBE_SLICES == commitment::CUBE_SLICES);
    assert!(MlDsa44::QUOTIENT_SLICE == commitment::V_SLICE);
    assert!(MlDsa44::QUOTIENT_SLICE == commitment::G_LIVE_SLICES);
    assert!(MlDsa44::TOTAL_CLAIMS == 212 && MlDsa44::LINEAR_CLAIMS == 46);
    assert!(MlDsa44::F3_OFFSET == 11 && MlDsa44::F4_OFFSET == 34);
    assert!(MlDsa44::HASH_RECORD_VARIABLES == 15);
    assert!(MlDsa44::ROSTER.hint == 261 && MlDsa44::ROSTER.sampler == 269);
    assert!(MlDsa44::ROSTER.slack == 281 && MlDsa44::QUOTIENT_SLICE == 282);
    assert!(MlDsa44::LIVE_ROW_CELLS == 1024);
    assert!(MlDsa44::HIGH_MASK_U8 == 63);
    assert!(MlDsa44::Z_SHIFT_I32 == 130_993);
    assert!(MlDsa44::FOLDED_COLUMNS == 8 && MlDsa44::RECORD_COLUMNS == 10);
    assert!(MlDsa44::ARITHMETIC_LEAVES == 11);
    assert!(MlDsa44::RESPONSE_SLICES == layout::Z_SLICES);
    assert!(MlDsa44::LOW_SLICES == layout::L_SLICES);
    assert!(MlDsa44::USEHINT_SLICES == layout::USEHINT_SLICES);
    assert!(MlDsa44::GAMMA2 == layout::GAMMA2);
    assert!(MlDsa44::Z_SHIFT == layout::Z_SHIFT);
    assert!(MlDsa44::HIGH_PART_MODULUS == layout::HIGH_PART_MODULUS);
    assert!(MlDsa44::HASH_SLICES == layout::H_SLICES_ROUNDS_12);
    assert!(MlDsa44::ROSTER.response == layout::LAYOUT_ROUNDS_12.off_z);
    assert!(MlDsa44::ROSTER.hint == layout::LAYOUT_ROUNDS_12.off_h());
    assert!(MlDsa44::ROSTER.hint == layout::LAYOUT_ROUNDS_12.off_uh + layout::MODULE_K);
    assert!(MlDsa44::ROSTER.slack == layout::LAYOUT_ROUNDS_12.off_misc);
    assert!(MlDsa44::ROSTER.sampler == layout::LAYOUT_ROUNDS_12.off_sampler);
    assert!(MlDsa44::HASH_SLICE_VARIABLES == layout::H_CUBE_BITS_ROUNDS_12);
};

// Check half-open intervals, representation widths and native table bounds
// for every engine, including the unpadded sampler.
const fn check_roster<P: ParamSet>() {
    const fn check_range(weights: &[u64], bits: usize, maximum: u64) {
        assert!(weights.len() == bits);
        let mut total = 0;
        let mut i = 0;
        while i < bits {
            if i + 1 < bits {
                assert!(weights[i] == 1 << i);
            }
            total += weights[i];
            i += 1;
        }
        assert!(total == maximum);
    }

    assert!(P::F6_INDEX == P::F5_INDEX + 1);
    assert!(P::F4_OFFSET - P::F3_OFFSET == bit_table::layout::SAMPLER_COLUMNS);
    assert!(P::F5_INDEX == P::F4_OFFSET + 8);
    assert!(P::F6_INDEX == P::F8_INDEX - 2);
    assert!(P::F7_INDEX == P::F8_INDEX - 1);
    assert!(P::LINEAR_CLAIMS == P::F8_INDEX + 1);
    assert!(P::TOTAL_CLAIMS > P::LINEAR_CLAIMS);
    assert!(P::Z_SHIFT_I32 as i64 == P::Z_SHIFT);

    assert!(P::ROSTER.response == P::HASH_SLICES);
    assert!(P::RESPONSE_SLICES == P::L * P::RESPONSE_PLANES);
    assert!(P::LOW_SLICES == P::K * P::LOW_PLANES);
    assert!(P::USEHINT_SLICES == 3 * P::K);
    assert!(P::ROSTER.hint == P::ROSTER.sign + P::K);
    assert!(P::ROSTER.sampler == P::ROSTER.sign + P::USEHINT_SLICES);
    assert!(P::ROSTER.sampler + P::SAMPLER_SLICES == P::ROSTER.slack);
    assert!(P::ROSTER.slack < P::QUOTIENT_SLICE);

    assert!(P::W1_TOTAL_BITS == P::LIVE_ROW_CELLS * P::HIGH_PLANES);
    assert!(P::W1_TOTAL_BITS <= P::SIGN_BITS_OFFSET);
    assert!(P::SIGN_BITS_OFFSET < P::ROSTER.hash_bits);
    assert!(1 << P::HASH_SLICE_VARIABLES >= P::HASH_SLICES);
    assert!(1 << P::HASH_RECORD_VARIABLES == P::HASH_SOURCE_GF128_WORDS * 128);
    assert!(P::GAMMA2_I32.unsigned_abs() as u64 == P::GAMMA2);
    assert!(P::TWO_GAMMA2.unsigned_abs() as u64 == 2 * P::GAMMA2);
    assert!(P::TOP_HIGH_PART.unsigned_abs() + 1 == P::HIGH_PART_MODULUS);
    assert!(P::TOP_HIGH_PART.unsigned_abs() <= P::HIGH_MASK_U8 as u64);

    check_range(P::SLACK_BIT_WEIGHTS, P::SLACK_BITS, P::OMEGA);
    check_range(
        P::Z_BIT_WEIGHTS,
        P::RESPONSE_PLANES,
        2 * P::Z_SHIFT.unsigned_abs(),
    );
    check_range(P::L_BIT_WEIGHTS, P::LOW_PLANES, P::GAMMA2 - 1);

    let steps = P::TAU.next_power_of_two();
    assert!(SamplerLayout::A_ACCEPT + P::SAMPLER_SLOTS_PADDED <= P::SAMPLER_TABLE.a_draw());
    assert!(P::SAMPLER_TABLE.a_draw() + P::SAMPLER_SLOTS_PADDED <= P::SAMPLER_TABLE_CELLS);
    assert!(SamplerLayout::B_SIGN + steps == P::SAMPLER_TABLE.b_v());
    assert!(P::SAMPLER_TABLE.b_v() + 2 * steps == P::SAMPLER_TABLE.b_position());
    assert!(P::SAMPLER_TABLE.b_position() + steps <= P::SAMPLER_TABLE_CELLS);
    assert!(P::R0_COUNTER_CLASSES < P::R1_COUNTER_CLASSES);
    assert!(P::CHALLENGE_SEED_BYTES < P::SIGNATURE_BYTES);

    // Independent dimensions and native table offsets for each marker.
    let (draws, padded, vars, tau, offset, cells, seed, sig, r0, r1) = match P::SET {
        ParameterSet::MlDsa44 => (128, 128, 7, 39, 896, 1024, 32, 2420, 77, 312),
        ParameterSet::MlDsa65 => (264, 512, 9, 49, 1536, 2048, 48, 3309, 97, 392),
        ParameterSet::MlDsa87 => (264, 512, 9, 60, 1536, 2048, 64, 4627, 119, 480),
    };
    assert!(P::LIVE_DRAWS == draws);
    assert!(P::SAMPLER_SLOTS_PADDED == padded);
    assert!(P::SAMPLER_SLOT_BITS == vars);
    assert!(P::TAU == tau);
    assert!(
        SamplerLayout::A_CHALLENGE == 0
            && SamplerLayout::A_ACCEPT == 512
            && P::SAMPLER_TABLE.a_draw() == offset
    );
    assert!(
        SamplerLayout::B_SIGN == 0
            && P::SAMPLER_TABLE.b_v() == 64
            && P::SAMPLER_TABLE.b_position() == 192
    );
    assert!(P::SAMPLER_TABLE_CELLS == cells);
    assert!(P::CHALLENGE_SEED_BYTES == seed && P::SIGNATURE_BYTES == sig);
    assert!(P::R0_COUNTER_CLASSES == r0 && P::R1_COUNTER_CLASSES == r1);
}

const _: () = {
    assert!(
        SamplerLayout::A_CHALLENGE + dovetail_mldsa::params::RING_DEGREE <= SamplerLayout::A_ACCEPT
    );
    check_roster::<MlDsa44>();
    check_roster::<MlDsa65>();
    check_roster::<MlDsa87>();
};

// Keep the package projections tied to the checked marker while protocol
// callers still consume them. Claim indices and weight arrays are checked in claims.rs.
const _: () = {
    use crate::commitment::protocol as commitment;
    use crate::protocol::bit_test_stage;

    assert!(Selected::SET as usize == crate::SELECTED_SET as usize);
    assert!(SELECTED_CUBE_SLICES == commitment::CUBE_SLICES);
    assert!(SELECTED_QUOTIENT_SLICE == commitment::V_SLICE);
    assert!(SELECTED_QUOTIENT_SLICE == commitment::G_LIVE_SLICES);
    assert!(SELECTED_TOTAL_CLAIMS == bit_test_stage::TOTAL_CLAIMS);
    assert!(SELECTED_BLOCKS == Selected::BLOCKS);
    assert!(SELECTED_MATRIX_POLYS == Selected::MATRIX_POLYS);
    assert!(SELECTED_COLUMNS == Selected::L);
    assert!(SELECTED_BLOCK_VARIABLES == Selected::BLOCK_VARIABLES);
    assert!(SELECTED_CELL_VARIABLES == Selected::CELL_VARIABLES);
    assert!(SELECTED_CELLS_PER_RECORD == Selected::CELLS_PER_RECORD);
    assert!(SELECTED_LIVE_DRAWS == Selected::LIVE_DRAWS);
    assert!(SELECTED_SAMPLER_SLOTS_PADDED == Selected::SAMPLER_SLOTS_PADDED);
    assert!(SELECTED_SAMPLER_SLOT_VARIABLES == Selected::SAMPLER_SLOT_BITS);
    assert!(SELECTED_TAU == Selected::TAU);
    assert!(SELECTED_RESPONSE_PLANES == Selected::RESPONSE_PLANES);
    assert!(SELECTED_LOW_PLANES == Selected::LOW_PLANES);
    assert!(SELECTED_SAMPLER_SLICES == Selected::SAMPLER_SLICES);
    assert!(SELECTED_USED_SLICES == Selected::USED_SLICES);
    assert!(SELECTED_CUBE_SLICES == Selected::CUBE_SLICES);
    assert!(SELECTED_QUOTIENT_SLICE == Selected::QUOTIENT_SLICE);
    assert!(SELECTED_HASH_RECORD_VARIABLES == Selected::HASH_RECORD_VARIABLES);
    assert!(SELECTED_HINT_START == Selected::ROSTER.hint);
    assert!(SELECTED_SAMPLER_START == Selected::ROSTER.sampler);
    assert!(SELECTED_SLACK_START == Selected::ROSTER.slack);
    assert!(SELECTED_LIVE_ROW_CELLS == Selected::LIVE_ROW_CELLS);
    assert!(SELECTED_HIGH_MASK_U8 == Selected::HIGH_MASK_U8);
    {
        assert!(SELECTED_Z_SHIFT_I32 == Selected::Z_SHIFT_I32);
        assert!(LEAVES == Selected::ARITHMETIC_LEAVES);
    }
    assert!(SELECTED_Z_SLICES == Selected::RESPONSE_SLICES);
    assert!(SELECTED_L_SLICES == Selected::LOW_SLICES);
    assert!(SELECTED_USEHINT_SLICES == Selected::USEHINT_SLICES);
    assert!(SELECTED_GAMMA2 == Selected::GAMMA2);
    assert!(SELECTED_Z_SHIFT == Selected::Z_SHIFT);
    assert!(SELECTED_HIGH_PART_MODULUS == Selected::HIGH_PART_MODULUS);
    assert!(SELECTED_HASH_SLICES == Selected::HASH_SLICES);
    assert!(SELECTED_RESPONSE_START == Selected::ROSTER.response);
    assert!(SELECTED_SAMPLER_END == Selected::ROSTER.slack);
    assert!(SELECTED_HASH_SLICE_VARIABLES == Selected::HASH_SLICE_VARIABLES);
    assert!(SELECTED_SIGNATURE_BYTES == Selected::SIGNATURE_BYTES);
    assert!(SELECTED_SEED_BYTES == Selected::CHALLENGE_SEED_BYTES);
    assert!(SELECTED_HASH_SOURCE_GF128_WORDS == Selected::HASH_SOURCE_GF128_WORDS);
    assert!(SELECTED_GAMMA2_I32 == Selected::GAMMA2_I32);
    assert!(SELECTED_TWO_GAMMA2 == Selected::TWO_GAMMA2);
    assert!(SELECTED_TOP_HIGH_PART == Selected::TOP_HIGH_PART);
    assert!(SELECTED_A_CHALLENGE == SamplerLayout::A_CHALLENGE);
    assert!(SELECTED_A_ACCEPT == SamplerLayout::A_ACCEPT);
    assert!(SELECTED_A_DRAW == Selected::SAMPLER_TABLE.a_draw());
    assert!(SELECTED_SAMPLER_CELLS == Selected::SAMPLER_TABLE_CELLS);
    assert!(SELECTED_B_SIGN == SamplerLayout::B_SIGN);
    assert!(SELECTED_B_VALUE == Selected::SAMPLER_TABLE.b_v());
    assert!(SELECTED_B_POSITION == Selected::SAMPLER_TABLE.b_position());
    assert!(SELECTED_R0_COUNTER_CLASSES == Selected::R0_COUNTER_CLASSES);
    assert!(SELECTED_R1_COUNTER_CLASSES == Selected::R1_COUNTER_CLASSES);
    assert!(SELECTED.live_draws == SELECTED_LIVE_DRAWS);
    assert!(SELECTED.sign == Selected::ROSTER.sign);
    assert!(SELECTED.hash_bits == Selected::ROSTER.hash_bits);
    assert!(SELECTED_TOTAL_CLAIMS == Selected::TOTAL_CLAIMS);
};

#[cfg(feature = "prover")]
const _: () = {
    use crate::sampler_memory::layout;

    if matches!(Selected::SET, ParameterSet::MlDsa44) {
        assert!(SELECTED_LIVE_DRAWS == layout::SLOTS);
    }
    assert!(SELECTED_SAMPLER_SLOTS_PADDED == layout::SLOTS);
    assert!(SELECTED_SAMPLER_SLOT_VARIABLES == layout::SLOT_VARIABLES);
    assert!(SELECTED_TAU == layout::STEPS);
    assert!(SELECTED_SIGNATURE_BYTES == layout::SIGNATURE_BYTES);
    assert!(SELECTED_SEED_BYTES == layout::SEED_BYTES);
};

pub(crate) const LEAVES: usize = Selected::ARITHMETIC_LEAVES;
