//! Cross-crate tests tying `dovetail-tables`, `dovetail_tables::relation`, and
//! `dovetail-commitment` (ML-DSA-44) directly to `dovetail-mldsa` across
//! ML-DSA-44 (control), ML-DSA-65, and ML-DSA-87.

use dovetail_commitment::mldsa::aggregate::digits::digit_interval;
use dovetail_commitment::mldsa::aggregate::range_bits::{
    BETA, BITS_POLYNOMIALS, BYTES, FAMILIES, GAMMA1, GAMMA2, LOCAL_VARIABLES, LOW, LOW_BITS,
    LOW_TOP, QUOTIENT_DIGIT, QUOTIENT_DIGITS, RESPONSE, RESPONSE_BITS, RESPONSE_BOUND, SLACK,
    TIMES,
};
use dovetail_mldsa::bounded::{BatchSize, BoundedVerifyingKey, PreparedRecord, MAX_BATCH};
use dovetail_mldsa::hint_tuple::{
    hint_slack, hint_slack_for, hint_tuple_for, top_high_part, HintTuple,
};
use dovetail_mldsa::hoisted::ExpandedVerifyingKey;
use dovetail_mldsa::params::{Q, RING_DEGREE};
use dovetail_mldsa::public;
use dovetail_mldsa::scheme::{keygen_internal, sign};
use dovetail_mldsa::Error as NativeError;
use dovetail_mldsa::ParameterSet;
use dovetail_mldsa_arith::quotient_weights::{
    QuotientFunctionals, CHALLENGE_WEIGHTS, QUOTIENT_ROWS as NATIVE_QUOTIENT_ROWS, SQUEEZE_BYTES,
};
use dovetail_proof::field::{Ext2, Fp};
use dovetail_tables::batch_layout::{cube_geometry, padded_dimension, RING};
use dovetail_tables::challenge::derive::layout::{SamplerLayout, OUTPUT_BYTES, SIGN_BYTES};
use dovetail_tables::hint_weight::hint_weight_params;
use dovetail_tables::prime_sources::range::{range_planes_for, sampler_candidate_cap};
use dovetail_tables::profile::{
    az_coefficient_bound, challenge_secret_bound, challenge_t1_shifted_bound, challenge_weight,
    coefficient_quotient_bound, module_coefficient_bound, profile_remainder_bound, response_bound,
    sampler_first_index, t1_bits, t1_max, t1_shifted_max,
};
use dovetail_tables::quotient::quotient_bounds;
use dovetail_tables::relation::descriptor::{RepeatedDescriptor, MAX_BATCH_LOG2};
use dovetail_tables::relation::product_bound;
use dovetail_tables::relation::sampler::{
    default_cap, squeezed_bytes, SIGN_BYTES as STATEMENT_SIGN_BYTES,
};
use dovetail_tables::tuple_constraints::{
    mixed_tuple_for, needs_high_part_range_check, top_high_part_for, tuple_terms_for,
};
use jolt_field::{Ring, Zero};

const GAMMA2_44: i32 = ParameterSet::MlDsa44.params().gamma2().cast_signed();
const GAMMA2_65: i32 = ParameterSet::MlDsa65.params().gamma2().cast_signed();
const OMEGA_44: i32 = ParameterSet::MlDsa44.params().omega().cast_signed();
const OMEGA_65: i32 = ParameterSet::MlDsa65.params().omega().cast_signed();
const OMEGA_87: i32 = ParameterSet::MlDsa87.params().omega().cast_signed();

// Shared constants from FIPS 204 Section 2.3 / Table 1 (`q`, `n`), Algorithms
// 22 & 29 (`t1` width, sign bytes), and FIPS 202 Section 6.2 (SHAKE256
// capacity 512, rate `(1600 - 2 * 256) / 8 = 136` bytes); `FIPS204_TAU_BITS`
// is the bit width covering Table 1 `tau` in `{39, 49, 60}`.
const FIPS204_Q: u32 = 8_380_417;
const FIPS204_RING_DEGREE: usize = 256;
const FIPS204_T1_BITS: u32 = 10;
const FIPS204_SIGN_BYTES: usize = 8;
const FIPS202_SHAKE256_RATE: usize = 136;
const FIPS204_TAU_BITS: u32 = 6;

// Lane `QuotientBounds::challenge_dot_max_ternary` formula (`256 * (q - 1) / 2`)
// evaluated by hand here; pins the formula, not tied to FIPS 204 or to the
// native crate.
const FIPS204_CHALLENGE_DOT_TERNARY: u128 = 1_072_693_248;

/// Per-set test expectations: FIPS 204 Table 1 / Table 2 parameters (`k`, `l`,
/// `tau`, `beta`, `omega`, `c_tilde_bytes`), simple derivations from those
/// tables and Algorithms 22/28/29 (`padded_dim` through `lifted_min`), and
/// hand-evaluated pins of the lane crate's own bound formulas (`az_bound`
/// through `quotient_ternary`; pins the formulas, not tied to FIPS 204 or to
/// the native crate).
struct Fips204Spec {
    set: ParameterSet,
    // FIPS 204 Table 1 dimensions (`k`, `l`) and lane cube sizes from `k`, `l`, `n = 256`.
    k: usize,
    l: usize,
    padded_dim: usize,
    local_vars: u32,
    w_cells: usize,
    z_cells: usize,
    // FIPS 204 Table 1 parameters (`tau`, `beta`, `omega`), Table 2 `c_tilde_bytes`,
    // and one-step derivations from Table 1 / Table 2 / Algorithms 22, 28, 29.
    tau: u32,
    beta: u32,
    omega: u32,
    response_bound: u32,
    z_bits: u32,
    low_top: i64,
    w1_values: u32,
    w1_bits: u32,
    w1_top: i64,
    w1_non_power_of_two: bool,
    c_tilde_bytes: usize,
    sampler_first: usize,
    lifted_min: i64,
    // Lane bound formulas (`profile.rs`, `quotient.rs`) evaluated by hand here
    // at the FIPS 204 Table 1 parameters; pins the formulas, not tied to FIPS 204
    // or to the native crate (`remainder_bound` is the lane's conservative choice
    // `(m - 1) * 2 * gamma2 + gamma2 + q`, not a quantity of the standard).
    az_bound: u128,
    challenge_t1_bound: u128,
    module_bound: u128,
    remainder_bound: u128,
    coeff_quotient_bound: u128,
    challenge_dot_honest: u128,
    lifted_dot: u128,
    row_sum_honest: u128,
    row_sum_ternary: u128,
    quotient_honest: u128,
    quotient_ternary: u128,
}

// FIPS 204 Table 1 and Table 2 parameters (`q = 8_380_417`, `n = 256`, `d = 13`,
// and per-set `k, l, eta, tau, beta, gamma1, gamma2, omega, c_tilde_bytes`), derived
// cube/packing/range values, and hand-evaluated pins of the lane bound formulas.
const FIPS204_SPECS: [Fips204Spec; 3] = [
    Fips204Spec {
        set: ParameterSet::MlDsa44,
        k: 4,
        l: 4,
        padded_dim: 4,
        local_vars: 10,
        w_cells: 1_024,
        z_cells: 1_024,
        tau: 39,
        beta: 78,
        omega: 80,
        response_bound: 130_993,
        z_bits: 18,
        low_top: 95_231,
        w1_values: 44,
        w1_bits: 6,
        w1_top: 43,
        w1_non_power_of_two: true,
        c_tilde_bytes: 32,
        sampler_first: 217,
        lifted_min: -190_464,
        az_bound: 562_061_226_541_056,
        challenge_t1_bound: 326_836_224,
        module_bound: 562_061_553_377_280,
        remainder_bound: 16_665_601,
        coeff_quotient_bound: 67_068_448,
        challenge_dot_honest: 163_418_112,
        lifted_dot: 35_958_466_925_297_664,
        row_sum_honest: 36_520_528_315_256_832,
        row_sum_ternary: 36_520_529_224_531_968,
        quotient_honest: 4_357_841_419,
        quotient_ternary: 4_357_841_527,
    },
    Fips204Spec {
        set: ParameterSet::MlDsa65,
        k: 6,
        l: 5,
        padded_dim: 8,
        local_vars: 11,
        w_cells: 1_536,
        z_cells: 1_280,
        tau: 49,
        beta: 196,
        omega: 55,
        response_bound: 524_091,
        z_bits: 20,
        low_top: 261_887,
        w1_values: 16,
        w1_bits: 4,
        w1_top: 15,
        w1_non_power_of_two: false,
        c_tilde_bytes: 48,
        sampler_first: 207,
        lifted_min: -523_776,
        az_bound: 2_810_944_385_187_840,
        challenge_t1_bound: 410_640_384,
        module_bound: 2_810_944_795_828_224,
        remainder_bound: 16_498_945,
        coeff_quotient_bound: 335_418_250,
        challenge_dot_honest: 205_320_192,
        lifted_dot: 53_937_700_387_946_496,
        row_sum_honest: 56_748_644_978_454_528,
        row_sum_ternary: 56_748_645_845_827_584,
        quotient_honest: 6_771_577_712,
        quotient_ternary: 6_771_577_815,
    },
    Fips204Spec {
        set: ParameterSet::MlDsa87,
        k: 8,
        l: 7,
        padded_dim: 8,
        local_vars: 11,
        w_cells: 2_048,
        z_cells: 1_792,
        tau: 60,
        beta: 120,
        omega: 75,
        response_bound: 524_167,
        z_bits: 20,
        low_top: 261_887,
        w1_values: 16,
        w1_bits: 4,
        w1_top: 15,
        w1_non_power_of_two: false,
        c_tilde_bytes: 64,
        sampler_first: 196,
        lifted_min: -523_776,
        az_bound: 3_935_892_812_070_912,
        challenge_t1_bound: 502_824_960,
        module_bound: 3_935_893_314_895_872,
        remainder_bound: 16_498_945,
        coeff_quotient_bound: 469_653_637,
        challenge_dot_honest: 251_412_480,
        lifted_dot: 71_916_933_850_595_328,
        row_sum_honest: 75_852_826_914_078_720,
        row_sum_ternary: 75_852_827_735_359_488,
        quotient_honest: 9_051_199_589,
        quotient_ternary: 9_051_199_687,
    },
];

fn native_hint_tuple(set: ParameterSet, w: i32, hint: i32) -> HintTuple {
    match set {
        ParameterSet::MlDsa44 => hint_tuple_for::<GAMMA2_44>(w, hint).unwrap(),
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => {
            hint_tuple_for::<GAMMA2_65>(w, hint).unwrap()
        }
    }
}

fn native_lift(set: ParameterSet, tuple: HintTuple) -> i64 {
    match set {
        ParameterSet::MlDsa44 => i64::from(tuple.lift_for::<GAMMA2_44>()),
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => i64::from(tuple.lift_for::<GAMMA2_65>()),
    }
}

fn native_hint_slack(
    set: ParameterSet,
    hints: impl IntoIterator<Item = i32>,
) -> dovetail_mldsa::Result<i32> {
    match set {
        ParameterSet::MlDsa44 => hint_slack_for::<OMEGA_44>(hints),
        ParameterSet::MlDsa65 => hint_slack_for::<OMEGA_65>(hints),
        ParameterSet::MlDsa87 => hint_slack_for::<OMEGA_87>(hints),
    }
}

fn tuple_cell_ext(sign: i64, step: i64, wrap: i64, high: i64) -> [Ext2; 8] {
    let bit = |place: u32| (high >> place) & 1;
    [sign, step, wrap, high, bit(5), bit(4), bit(3), bit(2)].map(Ext2::from_i64)
}

fn arc_boundaries_and_stride(set: ParameterSet, stride: usize) -> Vec<i32> {
    let p = set.params();
    let modulus_i32 = i32::try_from(Q).unwrap();
    let modulus = i64::from(Q);
    let g2 = i64::from(p.gamma2());
    let alpha = 2 * g2;
    let arcs = i64::from(p.high_bits_modulus());

    let mut residues: Vec<i32> = (0..modulus_i32).step_by(stride).collect();
    for arc in 0..=arcs {
        let start = (arc * alpha).rem_euclid(modulus);
        let mid = (start + g2).rem_euclid(modulus);
        for center in [start, mid] {
            for offset in -2..=2 {
                let r = (center + offset).rem_euclid(modulus);
                residues.push(i32::try_from(r).unwrap());
            }
        }
    }
    for offset in -2..=2 {
        let corner = (modulus - g2 + offset).rem_euclid(modulus);
        residues.push(i32::try_from(corner).unwrap());
    }
    residues.sort_unstable();
    residues.dedup();
    residues
}

fn prepare_real_record(
    set: ParameterSet,
    message: &[u8],
) -> (Vec<u8>, Vec<u8>, BoundedVerifyingKey, PreparedRecord) {
    for seed_byte in 1_u8..=32 {
        let (pub_key, sec_key) = keygen_internal(set, &[seed_byte; 32]);
        let Ok(bounded_key) = BoundedVerifyingKey::new(set, &pub_key) else {
            continue;
        };
        let sig = sign(set, &sec_key, message, b"", &[0_u8; 32]).unwrap();
        if let Ok(record) = bounded_key.prepare(message, &sig) {
            return (pub_key, sig, bounded_key, record);
        }
    }
    panic!("no bounded key and signature found for {}", set.name());
}

#[test]
fn native_checks_refuse_both_foreign_sets() {
    let message = b"cross-crate-real-signature";
    for set in ParameterSet::ALL {
        let (_, signature, key, _) = prepare_real_record(set, message);
        let selected = set.params();
        let mut checked = 0;
        for other in ParameterSet::ALL {
            if other == set {
                continue;
            }
            // The helper first verifies each pair under its own parameter set.
            let (foreign_key, foreign_signature, _, _) = prepare_real_record(other, message);
            assert_eq!(
                BoundedVerifyingKey::new(set, &foreign_key).unwrap_err(),
                NativeError::InvalidLength {
                    what: "public key",
                    expected: selected.public_key_bytes(),
                    got: other.params().public_key_bytes(),
                },
                "{other:?} key under {set:?}"
            );
            assert_eq!(
                key.prepare(message, &foreign_signature).unwrap_err(),
                NativeError::InvalidLength {
                    what: "signature",
                    expected: selected.signature_bytes(),
                    got: other.params().signature_bytes(),
                },
                "{other:?} signature under {set:?}"
            );
            checked += 1;
        }
        assert_eq!(checked, 2);
        key.prepare(message, &signature).unwrap();
    }
}

fn pack_z_polys(g1: i32, z_bits: usize, z_polys: &[[i32; RING_DEGREE]], out: &mut Vec<u8>) {
    for poly in z_polys {
        let mut acc = 0_u64;
        let mut nbits = 0_usize;
        for &coeff in poly {
            let encoded = u32::try_from(g1 - coeff).unwrap();
            acc |= u64::from(encoded) << nbits;
            nbits += z_bits;
            while nbits >= 8 {
                out.push(acc.to_le_bytes()[0]);
                acc >>= 8;
                nbits -= 8;
            }
        }
        assert_eq!(nbits, 0);
    }
}

fn check_set_geometry_and_ranges(spec: &Fips204Spec) {
    let set = spec.set;
    let p = set.params();
    let name = set.name();
    let cube = cube_geometry(set);
    let hw = hint_weight_params(set);
    let rp = range_planes_for(set);
    let layout = SamplerLayout::for_set(set);

    // FIPS 204 Table 1 parameters (`k`, `l`, `tau`, `beta`, `omega`) and derived
    // cube, packing, and range bounds.
    assert_eq!(cube.k(), spec.k, "{name}");
    assert_eq!(cube.l(), spec.l, "{name}");
    assert_eq!(cube.padded_dimension(), spec.padded_dim, "{name}");
    assert_eq!(padded_dimension(p), spec.padded_dim, "{name}");
    assert_eq!(cube.w_cells(), spec.w_cells, "{name}");
    assert_eq!(cube.z_cells(), spec.z_cells, "{name}");

    assert_eq!(response_bound(set), spec.response_bound, "{name}");
    assert_eq!(challenge_weight(set), spec.tau, "{name}");
    assert_eq!(challenge_secret_bound(set), spec.beta, "{name}");
    assert_eq!(sampler_first_index(set), spec.sampler_first, "{name}");

    assert_eq!(hw.omega(), spec.omega, "{name}");
    assert_eq!(hw.live_hint_cells(), spec.w_cells, "{name}");
    let expected_z_shift = i64::from(spec.response_bound);
    assert_eq!(rp.response().shift, expected_z_shift, "{name}");
    assert_eq!(rp.response().bits, spec.z_bits, "{name}");
    assert_eq!(rp.low().top, spec.low_top, "{name}");
    // FIPS 204 Algorithm 29: candidate bytes lie in `0..=255`; step counts `tau`
    // in `{39, 49, 60}` fit 6-bit time keys `0..=63`.
    assert_eq!(rp.bytes().shift, 0, "{name}");
    assert_eq!(rp.bytes().top, 255, "{name}");
    assert_eq!(rp.bytes().bits, 8, "{name}");
    assert_eq!(rp.times().shift, 0, "{name}");
    assert_eq!(rp.times().bits, FIPS204_TAU_BITS, "{name}");
    assert!(rp.times().contains(i64::from(spec.tau)), "{name}");
    assert_eq!(rp.local_variables(), spec.local_vars, "{name}");
    assert_eq!(rp.w1_values(), spec.w1_values, "{name}");
    assert_eq!(rp.w1_bits(), spec.w1_bits, "{name}");
    assert_eq!(i64::from(rp.w1_top()), top_high_part(set), "{name}");
    assert_eq!(i64::from(rp.w1_top()), spec.w1_top, "{name}");
    assert_eq!(top_high_part_for(set), top_high_part(set), "{name}");
    assert_eq!(top_high_part_for(set), spec.w1_top, "{name}");
    assert_eq!(
        needs_high_part_range_check(set),
        spec.w1_non_power_of_two,
        "{name}"
    );
    let non_pow2 = spec.w1_non_power_of_two;
    assert_eq!(rp.w1_non_power_of_two(), non_pow2, "{name}");
    assert_eq!(rp.t1_bits(), FIPS204_T1_BITS, "{name}");

    // Encoding-size identities tied directly to native `Params`.
    let pk_t1_bits = usize::try_from(t1_bits()).unwrap();
    let high_w1_bits = usize::try_from(rp.w1_bits()).unwrap();
    let resp_z_bits = usize::try_from(rp.response().bits).unwrap();
    let expected_pk = 32 + p.k() * RING_DEGREE * pk_t1_bits / 8;
    let expected_w1 = p.k() * RING_DEGREE * high_w1_bits / 8;
    let expected_sig = layout.seed_bytes()
        + p.l() * RING_DEGREE * resp_z_bits / 8
        + usize::try_from(hw.omega()).unwrap()
        + p.k();
    assert_eq!(p.public_key_bytes(), expected_pk, "{name}");
    assert_eq!(p.w1_encode_bytes(), expected_w1, "{name}");
    assert_eq!(p.signature_bytes(), expected_sig, "{name}");
}

fn check_set_sampler_and_quotient_params(spec: &Fips204Spec) {
    let set = spec.set;
    let p = set.params();
    let name = set.name();
    let qb = quotient_bounds(set);
    let layout = SamplerLayout::for_set(set);

    // Sampler schedule tied to FIPS 204 Table 1 / Alg. 29 and `dovetail_tables::relation`.
    assert_eq!(layout.tau(), usize::try_from(spec.tau).unwrap(), "{name}");
    let layout_first = usize::try_from(layout.first()).unwrap();
    assert_eq!(layout_first, spec.sampler_first, "{name}");
    assert_eq!(layout.seed_bytes(), spec.c_tilde_bytes, "{name}");
    let padded_dim = layout.padded_module_dimension();
    assert_eq!(padded_dim, spec.padded_dim, "{name}");
    let tau_bits_usize = usize::try_from(FIPS204_TAU_BITS).unwrap();
    assert_eq!(layout.work().step_vars(), tau_bits_usize, "{name}");
    assert_eq!(layout.work().count_bits(), FIPS204_TAU_BITS, "{name}");
    let statement_cap = usize::try_from(default_cap(set)).unwrap();
    assert_eq!(layout.cap(), statement_cap, "{name}");
    assert_eq!(sampler_candidate_cap(set), statement_cap, "{name}");
    let statement_bytes = usize::try_from(squeezed_bytes(default_cap(set))).unwrap();
    assert_eq!(layout.output_bytes(), statement_bytes, "{name}");
    let desc = RepeatedDescriptor::for_batch(set, MAX_BATCH_LOG2).unwrap();
    let desc_cap = usize::try_from(desc.sample_in_ball_cap()).unwrap();
    assert_eq!(desc_cap, layout.cap(), "{name}");

    assert_eq!(padded_dimension(p), spec.padded_dim);
    assert_eq!(
        u32::try_from(cube_geometry(set).local_variables()).unwrap(),
        spec.local_vars
    );
    // Profile and quotient bounds: `k`, `l`, `lifted_min`, `lifted_max` from
    // FIPS 204 Table 1; the remaining `spec.*` and `FIPS204_CHALLENGE_DOT_TERNARY`
    // values are the lane crate's own bound formulas evaluated by hand here
    // (pins the formulas, not tied to FIPS 204 or to the native crate).
    assert_eq!(qb.k(), spec.k, "{name}");
    assert_eq!(qb.l(), spec.l, "{name}");
    assert_eq!(qb.lifted_min(), spec.lifted_min, "{name}");
    assert_eq!(qb.lifted_max(), i64::from(FIPS204_Q), "{name}");
    assert_eq!(az_coefficient_bound(set), spec.az_bound, "{name}");
    assert_eq!(qb.response_dot_max(), spec.az_bound, "{name}");
    let ct1_bound = challenge_t1_shifted_bound(set);
    assert_eq!(ct1_bound, spec.challenge_t1_bound, "{name}");
    assert_eq!(module_coefficient_bound(set), spec.module_bound, "{name}");
    assert!(module_coefficient_bound(set) < product_bound(p), "{name}");
    let rem_bound = profile_remainder_bound(set);
    assert_eq!(rem_bound, spec.remainder_bound, "{name}");
    let coeff_q = coefficient_quotient_bound(set);
    assert_eq!(coeff_q, spec.coeff_quotient_bound, "{name}");
    let chal_honest = qb.challenge_dot_max_honest();
    assert_eq!(chal_honest, spec.challenge_dot_honest, "{name}");
    assert_eq!(
        qb.challenge_dot_max_ternary(),
        FIPS204_CHALLENGE_DOT_TERNARY,
        "{name}"
    );
    assert_eq!(qb.lifted_dot_max(), spec.lifted_dot, "{name}");
    assert_eq!(qb.row_sum_max_honest(), spec.row_sum_honest, "{name}");
    let row_ternary = qb.row_sum_max_ternary();
    assert_eq!(row_ternary, spec.row_sum_ternary, "{name}");
    let q_honest = qb.quotient_max_honest();
    assert_eq!(q_honest, spec.quotient_honest, "{name}");
    let q_ternary = qb.quotient_max_ternary();
    assert_eq!(q_ternary, spec.quotient_ternary, "{name}");

    let lane_digits = range_planes_for(set).quotient_digits();
    let (lo_d, hi_d) = digit_interval(lane_digits).unwrap();
    let (_, hi_prev) = digit_interval(lane_digits - 1).unwrap();
    let q_max = i64::try_from(spec.quotient_ternary).unwrap();
    let fits_minimally =
        hi_prev < q_max && (lo_d..=hi_d).contains(&-q_max) && (lo_d..=hi_d).contains(&q_max);
    assert!(fits_minimally, "{name}");
}

/// Ties per-set constants, packing widths, cube dimensions, range rules,
/// hint budgets and sampler schedules
/// in `dovetail-tables` and `dovetail_tables::relation` to FIPS 204
/// Table 1 / Table 2 / Algorithms 22 & 29, FIPS 202 Section 6.2 (SHAKE256
/// rate), and `dovetail-mldsa` (`Params`, `shifted_t1`, `top_high_part`,
/// `QUOTIENT_ROWS`, `BatchSize`, `MAX_BATCH`) for ML-DSA-44, 65, and 87, and
/// pins the lane crate's own profile/quotient bound formulas to hand-evaluated
/// values at the FIPS 204 parameters (formula pins, not tied to FIPS 204 or
/// to the native crate).
///
/// Not covered: lane-internal cube padding selectors, `sampler_memory_degree`,
/// slack rule equality (both rules
/// are exercised via encode/decode against native `hint_slack_for` in the
/// hint-weight test), `QuotientBounds` `padded_*` and `prover_*` /
/// `max_prover_cell_bound` limits (no native or FIPS 204 counterpart),
/// `integer_no_wrap_bound_for` (uses lane-local `SPLIT_QUOTIENT_BOUND`, no
/// native or FIPS 204 counterpart), `squeeze_blocks` (tied to live
/// `PreparedRecord` traces in the real-signature test), proof transcripts,
/// and `dovetail-commitment` (44-only, covered in its own test).
#[test]
fn params_packing_and_cube_geometry_tie_to_native_for_all_sets() {
    assert_eq!(RING, FIPS204_RING_DEGREE);
    assert_eq!(OUTPUT_BYTES, FIPS202_SHAKE256_RATE);
    assert_eq!(SIGN_BYTES, FIPS204_SIGN_BYTES);
    let stmt_sign = usize::try_from(STATEMENT_SIGN_BYTES).unwrap();
    assert_eq!(stmt_sign, FIPS204_SIGN_BYTES);
    assert_eq!(NATIVE_QUOTIENT_ROWS.next_power_of_two(), 8);
    let max_batch = BatchSize::new(1_usize << MAX_BATCH_LOG2).unwrap().get();
    assert_eq!(max_batch, MAX_BATCH);
    assert_eq!(t1_bits(), FIPS204_T1_BITS);
    assert_eq!(t1_max(), 1_023);
    assert_eq!(t1_shifted_max(), FIPS204_Q - 1);
    let spec_sets = FIPS204_SPECS.each_ref().map(|spec| spec.set);
    assert_eq!(spec_sets, ParameterSet::ALL);

    for spec in &FIPS204_SPECS {
        let set = spec.set;
        check_set_geometry_and_ranges(spec);
        check_set_sampler_and_quotient_params(spec);

        // Native `shifted_t1` extrema on all-zero and all-0xff public keys.
        let p = set.params();
        let name = set.name();
        let zero_pk = vec![0x00_u8; p.public_key_bytes()];
        let max_pk = vec![0xff_u8; p.public_key_bytes()];
        let zero_t1 = public::shifted_t1(set, &zero_pk).unwrap();
        let max_t1 = public::shifted_t1(set, &max_pk).unwrap();
        assert_eq!(zero_t1.polys().len(), p.k(), "{name}");
        assert_eq!(max_t1.polys().len(), p.k(), "{name}");
        let all_zero = zero_t1
            .polys()
            .iter()
            .flat_map(|poly| poly.coeffs().iter())
            .all(|&c| c == 0);
        assert!(all_zero, "{name}");
        let expected_max = i32::try_from(t1_shifted_max()).unwrap();
        let all_max = max_t1
            .polys()
            .iter()
            .flat_map(|poly| poly.coeffs().iter())
            .all(|&c| c == expected_max);
        assert!(all_max, "{name}");
    }
}

fn check_converse_tuple_classes(set: ParameterSet) {
    let p = set.params();
    let name = set.name();
    let g2 = i32::try_from(p.gamma2()).unwrap();
    let modulus_i32 = i32::try_from(Q).unwrap();
    let top = top_high_part(set);
    let corner = modulus_i32 - g2;
    let boundary_lows = [0_i32, 1, g2 - 2, g2 - 1];
    let mut exceptions: Vec<(i32, [i32; 5])> = Vec::new();

    for sign in [0_i64, 1] {
        for step in [-1_i64, 0, 1] {
            for wrap in [-1_i64, 0, 1] {
                for high in 0..=top {
                    let admitted = tuple_terms_for(set, tuple_cell_ext(sign, step, wrap, high))
                        .iter()
                        .all(Zero::is_zero);
                    if !admitted {
                        continue;
                    }
                    let hint = i32::try_from(step * step).unwrap();
                    for low in boundary_lows {
                        let tuple = HintTuple {
                            low,
                            sign: i32::try_from(sign).unwrap(),
                            step: i32::try_from(step).unwrap(),
                            wrap: i32::try_from(wrap).unwrap(),
                            high: i32::try_from(high).unwrap(),
                        };
                        let rem = native_lift(set, tuple).rem_euclid(i64::from(Q));
                        let w = i32::try_from(rem).unwrap();
                        let with_hint_high = native_hint_tuple(set, w, hint).high;
                        if tuple.high != with_hint_high {
                            let unhinted_high = native_hint_tuple(set, w, 0).high;
                            assert_eq!(tuple.high, unhinted_high, "{name} w={w} {tuple:?}");
                            exceptions.push((
                                w,
                                [tuple.low, tuple.sign, tuple.step, tuple.wrap, tuple.high],
                            ));
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        exceptions,
        vec![(g2, [0, 0, -1, 1, 0]), (corner, [g2 - 1, 1, 1, 0, 0])],
        "{name}"
    );
}

/// Ties `tuple_terms_for`, `mixed_tuple_for`, `range_planes_for(set).low()`,
/// and `quotient_bounds(set).{lifted_min, lifted_max}` to `dovetail-mldsa`'s
/// `hint_tuple_for`, `HintTuple::lift_for`, and `public::w1_challenge` for
/// ML-DSA-44, 65, and 87 across every `2 * gamma2` arc boundary, arc midpoint,
/// corner neighborhood, and a `step_by(97)` sweep of `[0, q)`, plus the
/// converse over all admitted `(s, delta, e, w1)` classes on boundary `L`.
/// Does not evaluate every single residue of `[0, q)` (strided at 97).
#[test]
fn tuple_constraints_and_range_planes_tie_to_native_hint_tuple_across_arcs_and_stride() {
    let varsigma = Ext2::new(Fp::from_u64(29), Fp::from_u64(53));
    let mu = [0x42_u8; 64];

    for set in ParameterSet::ALL {
        let p = set.params();
        let name = set.name();
        let rp = range_planes_for(set);
        let low_rule = rp.low();
        let qb = quotient_bounds(set);
        let top = top_high_part(set);

        for w in arc_boundaries_and_stride(set, 97) {
            for hint in [0_i32, 1] {
                let tuple = native_hint_tuple(set, w, hint);
                let cell = tuple_cell_ext(
                    i64::from(tuple.sign),
                    i64::from(tuple.step),
                    i64::from(tuple.wrap),
                    i64::from(tuple.high),
                );
                let terms_zero = tuple_terms_for(set, cell).iter().all(Zero::is_zero);
                assert!(terms_zero, "{name} w={w} hint={hint}");
                let mixed_zero = mixed_tuple_for(set, cell, varsigma).is_zero();
                assert!(mixed_zero, "{name} w={w} hint={hint}");
                assert!(low_rule.contains(i64::from(tuple.low)), "{name} w={w}");
                if tuple.low == 0 || i64::from(tuple.low) == low_rule.top {
                    let word = low_rule.encode(i64::from(tuple.low)).unwrap();
                    assert_eq!(low_rule.decode(word), Some(i64::from(tuple.low)));
                }
                let high_i64 = i64::from(tuple.high);
                assert!((0..=top).contains(&high_i64), "{name} w={w}");
                let lifted = native_lift(set, tuple);
                assert_eq!(lifted.rem_euclid(i64::from(Q)), i64::from(w));
                assert!((qb.lifted_min()..=qb.lifted_max()).contains(&lifted));
            }
        }

        // Exact 6-bit high-part domain agreement with native `public::w1_challenge`.
        let layout = SamplerLayout::for_set(set);
        for high in 0..64_i64 {
            let terms_ok = tuple_terms_for(set, tuple_cell_ext(0, 0, 0, high))
                .iter()
                .all(Zero::is_zero);
            let mut w1 = vec![[0_i32; RING_DEGREE]; p.k()];
            w1[0][0] = i32::try_from(high).unwrap();
            let native_res = public::w1_challenge(set, &mu, &w1);
            assert_eq!(terms_ok, native_res.is_ok(), "{name} high={high}");
            if let Ok(c_tilde) = native_res {
                assert_eq!(c_tilde.len(), layout.seed_bytes(), "{name} high={high}");
            }
        }

        check_converse_tuple_classes(set);
    }
}

/// Exhaustively ties `HintWeightParams::{omega, check_record_weight, slack_rule}`
/// and `range_planes_for(set).slack()` to `dovetail-mldsa`'s
/// `hint_tuple::hint_slack_for` over every hint weight `0..=(omega + 1)` for
/// ML-DSA-44, 65, and 87.
///
/// Not covered: `BitRule` struct equality (`hw.slack_rule() == rp.slack()`;
/// both rules are checked via encode/decode against native `hint_slack_for`
/// across `0..=(omega + 1)`), and hint-weight sum-check transcripts.
#[test]
fn hint_weight_and_slack_rules_tie_to_native_hint_slack_for_all_sets() {
    for set in ParameterSet::ALL {
        let name = set.name();
        let hw = hint_weight_params(set);
        let slack_rule = hw.slack_rule();
        let rp_slack = range_planes_for(set).slack();
        let omega = usize::try_from(hw.omega()).unwrap();

        let mut hints = vec![0_i32; hw.live_hint_cells()];
        let mut delta = vec![0_i64; hw.padded_cells()];

        for count in 0..=omega {
            if count > 0 {
                let idx = count - 1;
                hints[idx] = 1;
                delta[idx] = if count.is_multiple_of(2) { -1 } else { 1 };
            }
            let slack = native_hint_slack(set, hints.iter().copied()).unwrap();
            let slack_i64 = i64::from(slack);
            let expected_slack = i64::from(hw.omega()) - i64::try_from(count).unwrap();
            assert_eq!(slack_i64, expected_slack, "{name}");
            let ok = hw.check_record_weight(&delta, slack_i64);
            assert!(ok, "{name} count={count}");
            assert!(!hw.check_record_weight(&delta, slack_i64 + 1), "{name}");
            for rule in [slack_rule, rp_slack] {
                let word = rule.encode(slack_i64).unwrap();
                assert_eq!(rule.decode(word), Some(slack_i64), "{name}");
            }
        }

        // One hint past omega is refused by native `hint_slack_for` and by lane.
        hints[omega] = 1;
        delta[omega] = 1;
        assert_eq!(
            native_hint_slack(set, hints.iter().copied()),
            Err(NativeError::NonCanonical("hint weight")),
            "{name}"
        );
        assert!(!hw.check_record_weight(&delta, 0), "{name}");
        let past_omega = i64::from(hw.omega()) + 1;
        assert_eq!(slack_rule.encode(past_omega), None, "{name}");
        assert_eq!(rp_slack.encode(past_omega), None, "{name}");
    }
}

/// Ties `profile::response_bound(set)` and `range_planes_for(set).response()`
/// directly to `dovetail-mldsa`'s `ExpandedVerifyingKey::verify` infinity-norm
/// check at `+-response_bound(set)` (accepted) and `+-(response_bound(set) + 1)`
/// (rejected with `Error::VerificationFailed`) for ML-DSA-44, 65, and 87, using
/// canonical `t1 = 0` public keys and zero-hint signatures.
///
/// Not covered: nonzero `t1` or nonzero hints (covered by the real-signature test).
#[test]
fn response_norm_boundary_ties_to_native_verify_for_all_sets() {
    let msg = b"cross-crate-response-boundary";

    for set in ParameterSet::ALL {
        let p = set.params();
        let name = set.name();
        let bound = i32::try_from(response_bound(set)).unwrap();
        let z_rule = range_planes_for(set).response();
        let g1 = i32::try_from(p.gamma1()).unwrap();
        let z_bits = usize::try_from(p.z_bits()).unwrap();
        let modulus = i64::from(Q);

        let mut pub_key = vec![0_u8; p.public_key_bytes()];
        pub_key[..32].fill(79);
        let evk = ExpandedVerifyingKey::new(set, &pub_key).unwrap();
        let t1_all_zero = evk
            .shifted_t1()
            .polys()
            .iter()
            .flat_map(|poly| poly.coeffs().iter())
            .all(|&c| c == 0);
        assert!(t1_all_zero, "{name}");
        let mu = evk.message_representative(msg, b"").unwrap();
        let a_mat = evk.coefficient_matrix();

        for (val, expected_ok) in [
            (bound, true),
            (-bound, true),
            (bound + 1, false),
            (-(bound + 1), false),
        ] {
            let mut z_polys = vec![[0_i32; RING_DEGREE]; p.l()];
            z_polys[0][0] = val;
            let mut w1 = vec![[0_i32; RING_DEGREE]; p.k()];
            for (row_idx, w1_poly) in w1.iter_mut().enumerate() {
                for (coeff_idx, &a_coeff) in a_mat[row_idx][0].coeffs().iter().enumerate() {
                    let prod = (i64::from(val) * i64::from(a_coeff)).rem_euclid(modulus);
                    let w_approx = i32::try_from(prod).unwrap();
                    w1_poly[coeff_idx] = native_hint_tuple(set, w_approx, 0).high;
                }
            }
            let c_tilde = public::w1_challenge(set, &mu, &w1).unwrap();
            let mut sig = Vec::with_capacity(p.signature_bytes());
            sig.extend_from_slice(&c_tilde);
            pack_z_polys(g1, z_bits, &z_polys, &mut sig);
            sig.resize(sig.len() + usize::try_from(p.omega()).unwrap() + p.k(), 0);
            assert_eq!(sig.len(), p.signature_bytes(), "{name}");

            let verdict = evk.verify(msg, b"", &sig);
            let native_ok = verdict.is_ok();
            if expected_ok {
                let verified = verdict.unwrap();
                assert_eq!(verified.z().polys()[0].coeffs()[0], val, "{name}");
            } else {
                let err = verdict.unwrap_err();
                assert_eq!(err, NativeError::VerificationFailed, "{name}");
            }

            let val_i64 = i64::from(val);
            assert_eq!(z_rule.contains(val_i64), native_ok, "{name} val={val}");
            if native_ok {
                let word = z_rule.encode(val_i64).unwrap();
                assert_eq!(z_rule.decode(word), Some(val_i64), "{name} val={val}");
            } else {
                assert_eq!(z_rule.encode(val_i64), None, "{name} val={val}");
            }
        }
    }
}

mod record_checks;
use record_checks::{
    check_real_record_integer_products, check_real_record_quotient_rows,
    check_real_record_sampler_trace,
};

/// Generates and natively verifies a real FIPS 204 signature via
/// `dovetail-mldsa` (`keygen_internal`, `sign`, `BoundedVerifyingKey::prepare`)
/// for ML-DSA-44, 65, and 87, and checks that every exported witness value,
/// hint tuple, hint weight, integer product bound, row-quotient congruence,
/// and `SampleInBall` sponge trace satisfies the `dovetail-tables` and
/// `dovetail_tables::relation` contracts.
///
/// Not covered: proof generation, adversarial witnesses (including
/// `challenge_dot_max_ternary` on a dense ternary challenge, pinned as a
/// formula in the parameter test), `integer_no_wrap_bound_for` (uses
/// lane-local `SPLIT_QUOTIENT_BOUND`, no native or FIPS 204 counterpart),
/// `rp.bytes().contains` on `u8` trace bytes (`rp.bytes()` is pinned to
/// `0..=255` and 8 bits in the parameter test), `QuotientBounds` `padded_*`
/// / `prover_*` / `max_prover_cell_bound` (no native counterpart), and
/// native-only self-consistency checks (`QuotientFunctionals::sample` call
/// count vs `squeeze_blocks`, `challenge_hash().output()` vs `c_tilde`, and
/// `public::challenge` replay vs `verified.challenge()`).
#[test]
fn real_native_verified_signatures_satisfy_lane_and_statement_contracts_for_all_sets() {
    let msg = b"cross-crate-real-signature";

    for set in ParameterSet::ALL {
        let p = set.params();
        let name = set.name();
        let (pub_key, sig, bounded_key, record) = prepare_real_record(set, msg);
        assert_eq!(pub_key.len(), p.public_key_bytes(), "{name}");
        assert_eq!(sig.len(), p.signature_bytes(), "{name}");

        let cube = cube_geometry(set);
        let rp = range_planes_for(set);
        let hw = hint_weight_params(set);
        let qb = quotient_bounds(set);
        let verified = record.verified();

        assert_eq!(verified.z().polys().len(), cube.l(), "{name}");
        assert_eq!(verified.hints().polys().len(), cube.k(), "{name}");
        assert_eq!(verified.w1_prime().polys().len(), cube.k(), "{name}");
        assert_eq!(verified.w_approx().polys().len(), cube.k(), "{name}");

        for poly in verified.z().polys() {
            for &coeff in poly.coeffs() {
                assert!(coeff.unsigned_abs() <= response_bound(set), "{name}");
                let word = rp.response().encode(i64::from(coeff)).unwrap();
                let decoded = rp.response().decode(word);
                assert_eq!(decoded, Some(i64::from(coeff)), "{name}");
            }
        }

        let mut flat_hints = Vec::with_capacity(cube.w_cells());
        let mut padded_delta = vec![0_i64; hw.padded_cells()];
        let mut y_flat = Vec::with_capacity(cube.w_cells());
        let mut w1_arrays = Vec::with_capacity(cube.k());

        for (poly_idx, ((approx_poly, hint_poly), high_poly)) in verified
            .w_approx()
            .polys()
            .iter()
            .zip(verified.hints().polys())
            .zip(verified.w1_prime().polys())
            .enumerate()
        {
            w1_arrays.push(*high_poly.coeffs());
            for (coeff_idx, ((&approx, &hint_bit), &high_val)) in approx_poly
                .coeffs()
                .iter()
                .zip(hint_poly.coeffs())
                .zip(high_poly.coeffs())
                .enumerate()
            {
                let tuple = native_hint_tuple(set, approx, hint_bit);
                assert_eq!(tuple.high, high_val, "{name}");
                let low_word = rp.low().encode(i64::from(tuple.low)).unwrap();
                assert_eq!(rp.low().decode(low_word), Some(i64::from(tuple.low)));
                let cell = tuple_cell_ext(
                    i64::from(tuple.sign),
                    i64::from(tuple.step),
                    i64::from(tuple.wrap),
                    i64::from(tuple.high),
                );
                assert!(tuple_terms_for(set, cell).iter().all(Zero::is_zero));
                let lifted = native_lift(set, tuple);
                assert!((qb.lifted_min()..=qb.lifted_max()).contains(&lifted));
                assert_eq!(lifted.rem_euclid(i64::from(Q)), i64::from(approx));
                flat_hints.push(hint_bit);
                padded_delta[poly_idx * RING_DEGREE + coeff_idx] = i64::from(tuple.step);
                y_flat.push(lifted);
            }
        }

        let native_slack = native_hint_slack(set, flat_hints).unwrap();
        let slack_ok = hw.check_record_weight(&padded_delta, i64::from(native_slack));
        assert!(slack_ok, "{name}");
        let slack_word = hw.slack_rule().encode(i64::from(native_slack)).unwrap();
        let decoded_slack = hw.slack_rule().decode(slack_word);
        assert_eq!(decoded_slack, Some(i64::from(native_slack)), "{name}");
        let rehashed = public::w1_challenge(set, record.mu(), &w1_arrays).unwrap();
        assert_eq!(rehashed, verified.c_tilde(), "{name}");

        check_real_record_integer_products(set, &bounded_key, &record, &y_flat);
        check_real_record_quotient_rows(set, &bounded_key, &record, &y_flat);
        check_real_record_sampler_trace(set, &record);
    }
}

#[test]
fn pcs_config_ml_dsa_44_items_tie_to_native_and_lane() {
    let set = ParameterSet::MlDsa44;
    let p = set.params();
    let cube = cube_geometry(set);
    let rp = range_planes_for(set);
    let qb = quotient_bounds(set);

    assert_eq!(GAMMA1, i64::from(p.gamma1()));
    assert_eq!(BETA, i64::from(p.beta()));
    assert_eq!(GAMMA2, i64::from(p.gamma2()));
    assert_eq!(RESPONSE_BOUND, i64::from(p.gamma1() - p.beta() - 1));
    assert_eq!(LOW_TOP, i64::from(p.gamma2()) - 1);
    assert_eq!(RESPONSE_BITS, usize::try_from(p.z_bits()).unwrap());
    assert_eq!(RESPONSE.bits, p.z_bits());
    assert_eq!(LOW.top, i64::from(p.gamma2()) - 1);
    assert_eq!(LOW_BITS, usize::try_from(rp.low().bits).unwrap());
    assert_eq!(SLACK.top, i64::from(p.omega()));
    assert_eq!(1_usize << LOCAL_VARIABLES, p.k() * RING_DEGREE);
    let local_vars = usize::try_from(LOCAL_VARIABLES).unwrap();
    assert_eq!(local_vars, cube.local_variables());
    assert_eq!(FAMILIES, rp.families());
    assert_eq!(BITS_POLYNOMIALS, rp.bits_polynomials());
    assert_eq!(QUOTIENT_DIGITS, qb.balanced_base8_digits());
    assert_eq!(QUOTIENT_DIGIT, rp.quotient_digit());

    // Native `hint_slack` matches `SLACK` at endpoints.
    let full_hints = vec![1_i32; usize::try_from(p.omega()).unwrap()];
    assert_eq!(hint_slack(full_hints).unwrap(), 0);
    assert!(SLACK.contains(i64::from(hint_slack([]).unwrap())));
    assert!(!SLACK.contains(i64::from(p.omega()) + 1));

    // FIPS 204 Algorithm 29 byte domain (`0..=255`, 8 bits) ties `BYTES`;
    assert_eq!(BYTES.shift, 0);
    assert_eq!(BYTES.top, i64::from(u8::MAX));
    assert_eq!(BYTES.bits, u8::BITS);
    assert_eq!(BYTES.encode(-1), None);
    assert!(BYTES.encode(0).is_some() && BYTES.encode(255).is_some());
    assert_eq!(BYTES.encode(256), None);
    let (_, _, _, record) = prepare_real_record(set, b"pcs-config-44-control");
    let tau_n = record.sampler().draw_ends().len();
    assert!(TIMES.contains(0) && TIMES.contains(i64::try_from(tau_n).unwrap()));
    let times_lo = 1_usize << (TIMES.bits - 1);
    let times_hi = 1_usize << TIMES.bits;
    assert!((times_lo..times_hi).contains(&tau_n));
}
