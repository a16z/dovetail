//! Independent dimensions and layout identities for the square ML-DSA-44 matrix.
use super::{
    build_roster, HashSchedule, SliceDescriptor, TableLayout, KECCAK_STATE_BITS, Q_MODULUS,
    RING_COEFFICIENTS, SAMPLER_COLUMNS, V_SLICES,
};
use crate::params::{MlDsa44, ParamSet};

/// ML-DSA-44 matrix dimensions (`k = l = 4`).
pub const MODULE_K: usize = 4;
const _: () = assert!(MlDsa44::K == MODULE_K);
pub const MODULE_L: usize = 4;
/// Address bits for the module index `j in 0..4`.
pub const MODULE_BITS: usize = 2;

/// ML-DSA-44 `gamma1 = 2^17`.
pub const GAMMA1: u64 = 1 << 17;
/// ML-DSA-44 `gamma2 = 95,232`.
pub const GAMMA2: u64 = 95_232;
/// ML-DSA-44 `tau = 39` (challenge weight).
pub const TAU_C: usize = 39;
/// ML-DSA-44 `beta = 78`.
pub const BETA: u64 = 78;
/// ML-DSA-44 `omega = 80` (hint weight bound).
pub const OMEGA: u64 = 80;
/// ML-DSA-44 high-part modulus `m = (q - 1) / (2 * gamma2) = 44`.
pub const HIGH_PART_MODULUS: u64 = 44;

/// Response `z` bit decomposition: `z + 130,993 in [0, 261,986]` on 18 bits.
pub const Z_BITS: usize = 18;
const _: () = assert!(MlDsa44::RESPONSE_PLANES == Z_BITS);
pub const Z_SHIFT: i64 = (GAMMA1 - BETA - 1) as i64;
pub const Z_RANGE: u64 = 2 * (GAMMA1 - BETA - 1);
pub const Z_TOP_WEIGHT: u64 = Z_RANGE + 1 - (1 << (Z_BITS - 1));
pub const Z_BIT_WEIGHTS: [u64; Z_BITS] = range_weights::<Z_BITS>(Z_RANGE);

/// Low part `L` bit decomposition: `L in [0, 95,231]` on 17 bits.
pub const L_BITS: usize = 17;
const _: () = assert!(MlDsa44::LOW_PLANES == L_BITS);
pub const L_RANGE: u64 = GAMMA2 - 1;
pub const L_TOP_WEIGHT: u64 = L_RANGE + 1 - (1 << (L_BITS - 1));
pub const L_BIT_WEIGHTS: [u64; L_BITS] = range_weights::<L_BITS>(L_RANGE);

/// High part `w1` encoding inside `H`: 6 bits per coefficient, 6,144 bits total.
pub const W1_BITS_PER_COEFF: usize = 6;
pub const W1_TOTAL_BITS: usize = MODULE_K * RING_COEFFICIENTS * W1_BITS_PER_COEFF;
/// SHAKE256 squeeze block inside `H`: 64 sign bits followed by 128 draw bytes.
pub const STREAM_START_BIT: usize = W1_TOTAL_BITS;
pub const SIGN_BITS_OFFSET: usize = STREAM_START_BIT;
pub const DRAW_BYTES_OFFSET: usize = STREAM_START_BIT + 64;
pub const STREAM_TOTAL_BITS: usize = 1088;
/// Challenge seed `c_tilde` inside `H`: 4 lanes (256 bits).
pub const SEED_START_BIT: usize = STREAM_START_BIT + STREAM_TOTAL_BITS;
pub const SEED_TOTAL_BITS: usize = 256;
/// First cut-state bit inside `H`.
pub const CUTS_START_BIT: usize = SEED_START_BIT + SEED_TOTAL_BITS;
/// Hint slack bit decomposition: `slack in [0, 80]` on 7 bits.
pub const SLACK_BITS: usize = 7;
const _: () = assert!(MlDsa44::SLACK_BITS == SLACK_BITS);
pub const SLACK_RANGE: u64 = OMEGA;
pub const SLACK_TOP_WEIGHT: u64 = SLACK_RANGE + 1 - (1 << (SLACK_BITS - 1));
pub const SLACK_BIT_WEIGHTS: [u64; SLACK_BITS] = range_weights::<SLACK_BITS>(SLACK_RANGE);

/// Sampler trace dimensions: 128 draw-byte slots, 16 base + 7 chunk-product columns.
pub const SAMPLER_SLOTS: usize = 128;
pub const SAMPLER_SLOT_BITS: usize = 7;
pub const SAMPLER_SLICES: usize = SAMPLER_COLUMNS.div_ceil(2);
const _: () = assert!(MlDsa44::ROSTER.sampler_slices == SAMPLER_SLICES);

/// Slice counts per class (schedule-independent arithmetic classes).
pub const Z_SLICES: usize = MODULE_L * Z_BITS;
const _: () = assert!(MlDsa44::ROSTER.low - MlDsa44::ROSTER.response == Z_SLICES);
pub const L_SLICES: usize = MODULE_K * L_BITS;
const _: () = assert!(MlDsa44::ROSTER.sign - MlDsa44::ROSTER.low == L_SLICES);
pub const USEHINT_SLICES: usize = 3 * MODULE_K;
const _: () = assert!(MlDsa44::ROSTER.sampler - MlDsa44::ROSTER.sign == USEHINT_SLICES);
pub const MISC_SLICES: usize = 1;
pub const CUTS_ROUNDS_12: usize = 14;
pub const H_BITS_ROUNDS_12: usize = CUTS_START_BIT + CUTS_ROUNDS_12 * KECCAK_STATE_BITS;
pub const H_SLICES_ROUNDS_12: usize = H_BITS_ROUNDS_12.div_ceil(RING_COEFFICIENTS);
pub const H_CUBE_BITS_ROUNDS_12: usize = 7;
pub const LIVE_SLICES_ROUNDS_12: usize = H_SLICES_ROUNDS_12
    + Z_SLICES
    + L_SLICES
    + USEHINT_SLICES
    + SAMPLER_SLICES
    + MISC_SLICES
    + V_SLICES;
pub const SLICE_BITS_ROUNDS_12: usize = 9;
pub const CUBE_SLICES_ROUNDS_12: usize = 1 << SLICE_BITS_ROUNDS_12;

const _: () = assert!(Z_SHIFT == 130_993 && Z_RANGE == 261_986 && Z_TOP_WEIGHT == 130_915);
const _: () = assert!(L_RANGE == 95_231 && L_TOP_WEIGHT == 29_696);
const _: () = assert!(SLACK_RANGE == 80 && SLACK_TOP_WEIGHT == 17);
const _: () =
    assert!(W1_TOTAL_BITS == 6144 && STREAM_START_BIT == 6144 && DRAW_BYTES_OFFSET == 6208);
const _: () = assert!(SEED_START_BIT == 7232 && CUTS_START_BIT == 7488);
const _: () = assert!(H_BITS_ROUNDS_12 == 29_888 && H_SLICES_ROUNDS_12 == 117);
const _: () =
    assert!(Z_SLICES == 72 && L_SLICES == 68 && USEHINT_SLICES == 12 && SAMPLER_SLICES == 12);
const _: () = assert!(LIVE_SLICES_ROUNDS_12 == 284 && CUBE_SLICES_ROUNDS_12 == 512);
const _: () = assert!(LAYOUT_ROUNDS_12.v_slice.is_multiple_of(2));
const _: () = assert!(MlDsa44::SIGN_BITS_OFFSET == SIGN_BITS_OFFSET);
const _: () = assert!(MlDsa44::DRAW_BYTES_OFFSET == DRAW_BYTES_OFFSET);
const _: () = assert!(MlDsa44::TAU == TAU_C);

// The scheme constants of this layout are those the native crate gives for
// ML-DSA-44.
const _: () = {
    let p = dovetail_mldsa::ParameterSet::MlDsa44.params();
    assert!(MODULE_K == p.k() && MODULE_L == p.l());
    assert!(Q_MODULUS == dovetail_mldsa::params::Q as u64);
    assert!(GAMMA1 == p.gamma1() as u64 && GAMMA2 == p.gamma2() as u64);
    assert!(TAU_C == p.tau() as usize);
    assert!(BETA == p.beta() as u64 && OMEGA == p.omega() as u64);
    assert!(HIGH_PART_MODULUS == p.high_bits_modulus() as u64);
    assert!(W1_BITS_PER_COEFF == p.w1_bits() as usize);
    assert!(SEED_TOTAL_BITS == 8 * p.c_tilde_bytes());
    assert!(1 << MODULE_BITS == MODULE_K);
};

const fn range_weights<const B: usize>(range: u64) -> [u64; B] {
    let mut out = [0_u64; B];
    let half = 1_u64 << (B - 1);
    let mut b = 0;
    while b < B {
        out[b] = if b + 1 == B {
            range + 1 - half
        } else {
            1_u64 << b
        };
        b += 1;
    }
    out
}

const ROSTER_ROUNDS_12: [SliceDescriptor; CUBE_SLICES_ROUNDS_12] =
    build_roster::<MlDsa44, CUBE_SLICES_ROUNDS_12>(H_BITS_ROUNDS_12);

/// Compile-time layout for ML-DSA-44 on the 12-round hash schedule (284 live in 512).
pub const LAYOUT_ROUNDS_12: TableLayout<MlDsa44> = TableLayout {
    marker: core::marker::PhantomData,
    schedule: HashSchedule::Rounds12,
    h_bits: H_BITS_ROUNDS_12,
    h_slices: H_SLICES_ROUNDS_12,
    h_cube_slice_bits: H_CUBE_BITS_ROUNDS_12,
    off_z: H_SLICES_ROUNDS_12,
    off_l: H_SLICES_ROUNDS_12 + Z_SLICES,
    off_uh: H_SLICES_ROUNDS_12 + Z_SLICES + L_SLICES,
    off_sampler: H_SLICES_ROUNDS_12 + Z_SLICES + L_SLICES + USEHINT_SLICES,
    off_misc: H_SLICES_ROUNDS_12 + Z_SLICES + L_SLICES + USEHINT_SLICES + SAMPLER_SLICES,
    v_slice: H_SLICES_ROUNDS_12
        + Z_SLICES
        + L_SLICES
        + USEHINT_SLICES
        + SAMPLER_SLICES
        + MISC_SLICES,
    live_slices: LIVE_SLICES_ROUNDS_12,
    slice_bits: SLICE_BITS_ROUNDS_12,
    cube_slices: CUBE_SLICES_ROUNDS_12,
    roster: &ROSTER_ROUNDS_12,
};
