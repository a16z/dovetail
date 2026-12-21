//! Compile-time dimensions for the three Dovetail v1 parameter sets.

use crate::bit_table::{
    draw_addresses::{draw_byte_bit, sign_word_base},
    layout::{build_roster, TableLayout, SAMPLER_COLUMNS},
    set_roster::{set_roster, SetRoster},
    HashSchedule, F2_OFFSET,
};
use crate::hash::layout::{log_bits_for, BITS_PER_BYTE, LANE_BITS, PACKED_WORD_BITS, RATE_BITS};
use dovetail_mldsa::{params::RING_DEGREE, ParameterSet};
use dovetail_tables::challenge::derive::layout::SamplerLayout;

/// Draw bytes left in the first squeeze after reserving the sign lane.
pub const FIRST_DRAW_COUNT: usize = (RATE_BITS - LANE_BITS) / BITS_PER_BYTE;

mod sealed {
    pub trait Sealed {}
}

/// A supported ML-DSA set and its 12-round bit-table layout.
///
/// Implementations are sealed so callers cannot mix dimensions from different sets.
pub trait ParamSet: sealed::Sealed + Copy + Eq + std::fmt::Debug + Send + Sync + 'static {
    const SET: ParameterSet;

    /// Record counts with an installed catalog for this parameter set.
    #[must_use]
    fn installed_record_counts() -> &'static [usize] {
        use dovetail_commitment::mldsa::{mldsa44, mldsa65, mldsa87};
        match Self::SET {
            ParameterSet::MlDsa44 => mldsa44::protocol::installed_sizes(),
            ParameterSet::MlDsa65 => mldsa65::protocol::installed_sizes(),
            ParameterSet::MlDsa87 => mldsa87::protocol::installed_sizes(),
        }
    }

    /// Whether this set has an installed catalog for the record count.
    #[must_use]
    fn admits_records(records: usize) -> bool {
        Self::installed_record_counts().contains(&records)
    }

    const ROSTER: SetRoster = set_roster(Self::SET, HashSchedule::Rounds12);

    const K: usize = Self::ROSTER.k;
    const L: usize = Self::ROSTER.l;
    /// Padded polynomial blocks per record, including inactive blocks.
    const BLOCKS: usize = Self::ROSTER.padded_blocks;
    const BLOCK_VARIABLES: usize = Self::BLOCKS.ilog2() as usize;
    const CELLS_PER_RECORD: usize = RING_DEGREE * Self::BLOCKS;
    const CELL_VARIABLES: usize = Self::CELLS_PER_RECORD.ilog2() as usize;
    /// Only the K live rows contribute high-part coefficients to the hash.
    const LIVE_ROW_CELLS: usize = RING_DEGREE * Self::K;
    const MATRIX_POLYS: usize = Self::K * Self::L;

    const RESPONSE_PLANES: usize = Self::ROSTER.response_planes;
    const LOW_PLANES: usize = Self::ROSTER.low_planes;
    const HIGH_PLANES: usize = Self::ROSTER.high_planes;

    // Slice starts are the half-open interval boundaries in ROSTER.
    const LAYOUT: TableLayout<Self>;
    /// Number of filler windows in the two committed tables.
    const FILLER_SLICES: usize = 5 + (Self::LAYOUT.v_slice - Self::LAYOUT.off_misc - 1);
    const HASH_SLICES: usize = Self::ROSTER.response - Self::ROSTER.hash;
    const RESPONSE_SLICES: usize = Self::ROSTER.low - Self::ROSTER.response;
    const LOW_SLICES: usize = Self::ROSTER.sign - Self::ROSTER.low;
    const USEHINT_SLICES: usize = Self::ROSTER.sampler - Self::ROSTER.sign;
    const SAMPLER_SLICES: usize = Self::ROSTER.sampler_slices;
    const USED_SLICES: usize = Self::ROSTER.used;
    const CUBE_SLICES: usize = Self::ROSTER.cube;
    const QUOTIENT_SLICE: usize = Self::ROSTER.quotient;

    // Widths of the compact slab, record row and transmitted F1/F2 leaves.
    const FOLDED_COLUMNS: usize = Self::HIGH_PLANES + 2;
    const RECORD_COLUMNS: usize = Self::HIGH_PLANES + 4;
    const ARITHMETIC_LEAVES: usize = F2_OFFSET + Self::HIGH_PLANES;

    // F2 has one claim per high plane. All other family widths are fixed.
    const F3_OFFSET: usize = Self::ARITHMETIC_LEAVES;
    const F4_OFFSET: usize = Self::F3_OFFSET + SAMPLER_COLUMNS;
    const F5_INDEX: usize = Self::F4_OFFSET + 8;
    const F6_INDEX: usize = Self::F5_INDEX + 1;
    const F7_INDEX: usize = Self::F6_INDEX + 1;
    const F8_INDEX: usize = Self::F7_INDEX + 1;
    const LINEAR_CLAIMS: usize = Self::F8_INDEX + 1;

    const TOTAL_CLAIMS: usize = Self::LINEAR_CLAIMS
        + dovetail_mldsa_arith::extension::DEGREE
        + dovetail_bit_test::engine::OUTPUTS;

    /// Concrete markers supply the array length because stable Rust cannot
    /// use an associated constant of a generic type as an array length.
    type Linear<T>: AsRef<[T]> + AsMut<[T]>;
    /// Public keys are inline arrays of exactly the width required by the set.
    type Key: AsRef<[u8]> + for<'a> TryFrom<&'a [u8]> + Clone + Eq + std::fmt::Debug + Send;
    fn linear_array<T: Copy>(value: T) -> Self::Linear<T>;

    const GAMMA2: u64 = Self::SET.params().gamma2() as u64;
    const GAMMA2_I32: i32 = Self::SET.params().gamma2().cast_signed();
    const TWO_GAMMA2: i32 = 2 * Self::GAMMA2_I32;
    const HIGH_PART_MODULUS: u64 = Self::SET.params().high_bits_modulus() as u64;
    const TOP_HIGH_PART: i64 = Self::HIGH_PART_MODULUS.cast_signed() - 1;
    const HIGH_MASK_U8: u8 = (1_u8 << Self::HIGH_PLANES) - 1;
    const Z_SHIFT_I32: i32 =
        (Self::SET.params().gamma1() - Self::SET.params().beta() - 1).cast_signed();
    const Z_SHIFT: i64 = Self::Z_SHIFT_I32 as i64;
    const OMEGA: u64 = Self::SET.params().omega() as u64;
    const SLACK_BITS: usize = Self::OMEGA.ilog2() as usize + 1;
    const Z_BIT_WEIGHTS: &'static [u64];
    const L_BIT_WEIGHTS: &'static [u64];
    const SLACK_BIT_WEIGHTS: &'static [u64];

    const W1_TOTAL_BITS: usize = Self::LIVE_ROW_CELLS * Self::HIGH_PLANES;
    const HASH_SLICE_VARIABLES: usize = log_bits_for(Self::HASH_SLICES);
    const HASH_RECORD_VARIABLES: usize = log_bits_for(Self::ROSTER.hash_bits);
    const HASH_SOURCE_GF128_WORDS: usize = (1 << Self::HASH_RECORD_VARIABLES) / PACKED_WORD_BITS;
    const SIGN_BITS_OFFSET: usize = sign_word_base(Self::SET);
    const DRAW_BYTES_OFFSET: usize = draw_byte_bit(Self::SET, 0, 0);
    // The first squeeze reserves a lane for signs. Remaining draws start
    // at a separate source offset in the two-block layouts.
    const SECOND_DRAW_OFFSET: usize = if Self::ROSTER.squeeze_blocks == 2 {
        draw_byte_bit(Self::SET, FIRST_DRAW_COUNT, 0)
    } else {
        0
    };

    const SAMPLER_TABLE: SamplerLayout = SamplerLayout::for_set(Self::SET);
    /// Candidate bytes after the sign lane, before slot padding.
    const LIVE_DRAWS: usize = Self::ROSTER.live_draws;
    const SAMPLER_SLOTS_PADDED: usize = Self::SAMPLER_TABLE.candidate_slots();
    const SAMPLER_SLOT_BITS: usize = Self::SAMPLER_TABLE.work().candidate_vars();
    /// Packed live draws per trace column, excluding padded candidate slots.
    const SAMPLER_WORDS_PER_COLUMN: usize = Self::LIVE_DRAWS.div_ceil(64);
    const SAMPLER_WORDS_PER_RECORD: usize = SAMPLER_COLUMNS * Self::SAMPLER_WORDS_PER_COLUMN;
    const SAMPLER_TABLE_CELLS: usize = Self::SAMPLER_TABLE.cells_per_table();
    const TAU: usize = Self::SAMPLER_TABLE.tau();
    const R0_COUNTER_CLASSES: usize = 2 * Self::TAU - 1;
    const R1_COUNTER_CLASSES: usize = 8 * Self::TAU;
    const SIGNATURE_BYTES: usize = Self::SET.params().signature_bytes();
    const CHALLENGE_SEED_BYTES: usize = Self::SET.params().c_tilde_bytes();
}

const fn range_weights<const N: usize>(range: u64) -> [u64; N] {
    let mut weights = [0; N];
    let mut i = 0;
    while i + 1 < N {
        weights[i] = 1_u64 << i;
        i += 1;
    }
    weights[N - 1] = range + 1 - (1_u64 << (N - 1));
    weights
}

macro_rules! marker {
    ($name:ident) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub struct $name;

        impl sealed::Sealed for $name {}

        impl ParamSet for $name {
            const SET: ParameterSet = ParameterSet::$name;
            const LAYOUT: TableLayout<Self> =
                TableLayout::<Self>::new(&build_roster::<Self, { Self::CUBE_SLICES }>(
                    Self::ROSTER.hash_bits,
                ));
            type Linear<T> = [T; Self::LINEAR_CLAIMS];
            type Key = [u8; Self::SET.params().public_key_bytes()];
            fn linear_array<T: Copy>(value: T) -> Self::Linear<T> {
                [value; Self::LINEAR_CLAIMS]
            }

            const Z_BIT_WEIGHTS: &'static [u64] =
                &range_weights::<{ Self::RESPONSE_PLANES }>(2 * Self::Z_SHIFT.unsigned_abs());
            const L_BIT_WEIGHTS: &'static [u64] =
                &range_weights::<{ Self::LOW_PLANES }>(Self::GAMMA2 - 1);
            const SLACK_BIT_WEIGHTS: &'static [u64] =
                &range_weights::<{ Self::SLACK_BITS }>(Self::OMEGA);
        }
    };
}

marker!(MlDsa44);
marker!(MlDsa65);
marker!(MlDsa87);

pub type Selected = MlDsa44;
