use super::*;
use dovetail_commitment::mldsa::aggregate::{
    digits::digit_interval,
    range_bits::{QUOTIENT_DIGITS, QUOTIENT_SHIFT_SUM},
};
use jolt_field::{Ring, Zero};

#[test]
fn row_quotient_bounds_and_digit_layout_match_independent_derivation() {
    const Q128: u128 = 8_380_417;
    const HALF128: u128 = (Q128 - 1) / 2;
    let (lo11, hi11) = digit_interval(11).unwrap();
    let (lo12, hi12) = digit_interval(QUOTIENT_DIGITS).unwrap();
    assert_eq!((-lo12) as u64, QUOTIENT_SHIFT_SUM);
    // (set, k, l, eta, tau, gamma1, gamma2_div, signed_bits)
    let cases = [
        (
            ParameterSet::MlDsa44,
            4_u128,
            4_u128,
            2_u32,
            39_u32,
            1_u32 << 17,
            88_u32,
            34_u32,
        ),
        (ParameterSet::MlDsa65, 6, 5, 4, 49, 1 << 19, 32, 34),
        (ParameterSet::MlDsa87, 8, 7, 2, 60, 1 << 19, 32, 35),
    ];
    assert_eq!(cases.len(), ParameterSet::ALL.len());
    for (set, k, l, eta, tau, gamma1, g2_div, signed_bits) in cases {
        let b = quotient_bounds(set);
        let z = u128::from(gamma1 - tau * eta - 1);
        let g2 = (Q - 1) / g2_div;
        let za = l * 256 * HALF128 * z;
        let cb_honest = u128::from(tau) * HALF128;
        let cb_ternary = 256 * HALF128;
        let yl = k * 256 * HALF128 * Q128;
        let y_honest = za + cb_honest + yl;
        let y_ternary = za + cb_ternary + yl;
        let v_honest = y_honest / Q128;
        let v_ternary = y_ternary / Q128;

        assert_eq!(b.response_dot_max(), za, "{}", set.name());
        assert_eq!(b.challenge_dot_max_honest(), cb_honest, "{}", set.name());
        assert_eq!(b.challenge_dot_max_ternary(), cb_ternary, "{}", set.name());
        assert_eq!(b.lifted_min(), -2 * i64::from(g2), "{}", set.name());
        assert_eq!(b.lifted_max(), i64::from(Q), "{}", set.name());
        assert_eq!(b.lifted_dot_max(), yl, "{}", set.name());
        assert_eq!(b.row_sum_max_honest(), y_honest, "{}", set.name());
        assert_eq!(b.row_sum_max_ternary(), y_ternary, "{}", set.name());
        assert_eq!(b.quotient_max_honest(), v_honest, "{}", set.name());
        assert_eq!(b.quotient_max_ternary(), v_ternary, "{}", set.name());
        assert_eq!(b.quotient_signed_bits(), signed_bits, "{}", set.name());
        // 11 balanced base-8 digits do not hold v_honest; 12 digits hold v_ternary.
        assert!(v_honest > hi11 as u128 && (-lo11) as u128 > hi11 as u128);
        assert!(v_ternary <= hi12 as u128 && v_ternary <= (-lo12) as u128);
        assert_eq!(b.balanced_base8_digits(), 12, "{}", set.name());
        assert!(b.fits_existing_digit_layout(), "{}", set.name());
        assert_eq!(
            b.no_wrap_bound_for_digits(QUOTIENT_DIGITS),
            y_ternary + Q128 * u128::from(QUOTIENT_SHIFT_SUM),
            "{}",
            set.name()
        );
        assert!(
            b.no_wrap_bound_for_digits(QUOTIENT_DIGITS) < crate::relation::P64 / 2,
            "{}",
            set.name()
        );
    }
}

#[test]
fn extreme_witness_meets_row_quotient_bound_and_fits_twelve_digits() {
    let half = i128::from(HALF);
    let q = i128::from(Q);
    let (lo12, hi12) = digit_interval(QUOTIENT_DIGITS).unwrap();
    for set in ParameterSet::ALL {
        let p = set.params();
        let b = quotient_bounds(set);
        let z_max = i128::from(p.gamma1() - p.beta() - 1);
        let z = vec![z_max; p.l() * RING];
        let a = vec![half; p.l() * RING];
        let mut c = vec![0_i128; RING];
        c[..p.tau() as usize].fill(-1);
        let mut b_w = vec![half; RING];
        let y = vec![q; p.k() * RING];
        let l_w = vec![-half; p.k() * RING];

        let dot = |lhs: &[i128], rhs: &[i128]| -> i128 {
            lhs.iter().zip(rhs).map(|(&x, &w)| x * w).sum()
        };
        let row_pos = dot(&z, &a) - dot(&c, &b_w) - dot(&y, &l_w);
        assert_eq!(row_pos as u128, b.row_sum_max_honest(), "{}", set.name());

        // Lower `b_w[0]` by `rem = row_pos mod q <= 2 * half`: `b_w[0]` stays
        // in `[-half, half]`, and `Y` becomes an exact multiple of `q`
        // attaining `V = floor(Y_max / q)`.
        let rem = row_pos.rem_euclid(q);
        b_w[0] = half - rem;
        assert!((-half..=half).contains(&b_w[0]));
        let row_congruent = dot(&z, &a) - dot(&c, &b_w) - dot(&y, &l_w);
        assert_eq!(row_congruent % q, 0);
        let v = row_congruent / q;
        assert_eq!(v as u128, b.quotient_max_honest(), "{}", set.name());
        assert!(i128::from(lo12) <= v && v <= i128::from(hi12));
        assert!(i128::from(lo12) <= -v && -v <= i128::from(hi12));

        // Prover first-round `pair_sums` and offset bounds.
        let cell_bound = 1_u64 << 28;
        let expected_offset =
            u128::from(p.gamma2() - 1) * (p.k() * (RING / 2)) as u128 * u128::from(HALF);
        assert_eq!(b.prover_offset_max(), expected_offset, "{}", set.name());
        assert!(b.prover_pair_diff_max(cell_bound) < i64::MAX as u128);
        assert!(b.prover_padded_pair_diff_max(cell_bound) < i64::MAX as u128);
    }
}

#[test]
fn prover_cell_bound_and_64bit_sums_match_exact_u128_arithmetic() {
    const Q128: u128 = 8_380_417;
    const HALF128: u128 = (Q128 - 1) / 2;
    const LIMIT_2_62: u128 = 1_u128 << 62;
    const I64_MAX_U128: u128 = i64::MAX as u128;
    const PADDED_ROW_SUM_2048: u128 = 4_895_131_319_975_018_496;
    const PADDED_PAIR_DIFF_2048: u128 = 9_214_364_837_600_034_816;
    const EXPECTED_44_BOUND: u64 = 1_u64 << 28;
    const EXPECTED_65_87_BOUND: u64 = 1_u64 << 27;

    let cases = [
        (
            ParameterSet::MlDsa44,
            1_024_u128,
            (Q128 - 1) / 88,
            EXPECTED_44_BOUND,
        ),
        (
            ParameterSet::MlDsa65,
            2_048,
            (Q128 - 1) / 32,
            EXPECTED_65_87_BOUND,
        ),
        (
            ParameterSet::MlDsa87,
            2_048,
            (Q128 - 1) / 32,
            EXPECTED_65_87_BOUND,
        ),
    ];
    assert_eq!(cases.len(), ParameterSet::ALL.len());

    let exact_sums = |padded_cells: u128, gamma2: u128, bound: u64| -> (u128, u128, u128) {
        let b = u128::from(bound);
        let row_sum = (2 * padded_cells + 256) * b * HALF128;
        let offset = (gamma2 - 1) * (padded_cells / 2) * HALF128;
        let constant = padded_cells * b * HALF128 + offset;
        let pair_diff = 2 * padded_cells * b * (Q128 - 1);
        (row_sum, constant, pair_diff)
    };

    for (set, padded_cells, gamma2, expected_bound) in cases {
        let bounds = quotient_bounds(set);
        let (row_28, const_28, diff_28) = exact_sums(padded_cells, gamma2, INSTALLED_CELL_BOUND);
        assert_eq!(
            bounds.prover_padded_row_sum_max(INSTALLED_CELL_BOUND),
            row_28,
            "{}",
            set.name()
        );
        assert_eq!(
            bounds.prover_padded_constant_max(INSTALLED_CELL_BOUND),
            const_28,
            "{}",
            set.name()
        );
        assert_eq!(
            bounds.prover_padded_pair_diff_max(INSTALLED_CELL_BOUND),
            diff_28,
            "{}",
            set.name()
        );
        assert!(row_28 < I64_MAX_U128 && const_28 < I64_MAX_U128 && diff_28 < I64_MAX_U128);
        if padded_cells == 2_048 {
            assert_eq!(row_28, PADDED_ROW_SUM_2048, "{}", set.name());
            assert!(row_28 > LIMIT_2_62, "{}", set.name());
            assert_eq!(diff_28, PADDED_PAIR_DIFF_2048, "{}", set.name());
            assert!(diff_28 > LIMIT_2_62, "{}", set.name());
        }

        let max_bound = max_prover_cell_bound(set);
        assert_eq!(max_bound, expected_bound, "{}", set.name());
        assert!(max_bound.is_power_of_two(), "{}", set.name());

        let (row_ok, const_ok, diff_ok) = exact_sums(padded_cells, gamma2, max_bound);
        assert!(row_ok < LIMIT_2_62, "{}", set.name());
        assert!(const_ok < LIMIT_2_62, "{}", set.name());
        assert!(diff_ok < LIMIT_2_62, "{}", set.name());

        let (row_hi, const_hi, diff_hi) = exact_sums(padded_cells, gamma2, max_bound * 2);
        assert!(
            row_hi >= LIMIT_2_62 || const_hi >= LIMIT_2_62 || diff_hi >= LIMIT_2_62,
            "{}",
            set.name()
        );
    }
}

#[test]
fn padded_cube_quotient_bound_matches_independent_u128_arithmetic() {
    const Q128: u128 = 8_380_417;
    const HALF128: u128 = (Q128 - 1) / 2;
    const COEFFICIENTS: u128 = 256;
    // (set, k, l, eta, tau, gamma1, padded row sum, padded quotient)
    let cases = [
        (
            ParameterSet::MlDsa44,
            4_u128,
            4_u128,
            2_u128,
            39_u128,
            1_u128 << 17,
            36_520_529_224_531_968_u128,
            4_357_841_527_u128,
        ),
        (
            ParameterSet::MlDsa65,
            6,
            5,
            4,
            49,
            1 << 19,
            76_414_445_939_589_120,
            9_118_215_231,
        ),
        (
            ParameterSet::MlDsa87,
            8,
            7,
            2,
            60,
            1 << 19,
            76_415_098_137_083_904,
            9_118_293_055,
        ),
    ];
    assert_eq!(cases.len(), ParameterSet::ALL.len());
    let (lo12, hi12) = digit_interval(QUOTIENT_DIGITS).unwrap();
    let (_, hi11) = digit_interval(11).unwrap();
    for (set, k, l, eta, tau, gamma1, row_sum, quotient) in cases {
        let b = quotient_bounds(set);
        let mut modules = 1_u128;
        while modules < k.max(l) {
            modules *= 2;
        }
        let cells = modules * COEFFICIENTS;
        let z = gamma1 - tau * eta - 1;
        let za = cells * HALF128 * z;
        let cb = COEFFICIENTS * HALF128;
        let yl = cells * HALF128 * Q128;
        assert_eq!(za + cb + yl, row_sum, "{}", set.name());
        assert_eq!(row_sum / Q128, quotient, "{}", set.name());
        assert_eq!(b.padded_response_dot_max(), za, "{}", set.name());
        assert_eq!(b.padded_lifted_dot_max(), yl, "{}", set.name());
        assert_eq!(b.padded_row_sum_max(), row_sum, "{}", set.name());
        assert_eq!(b.padded_quotient_max(), quotient, "{}", set.name());
        // The live-cell bound is the padded one with `l` and `k` blocks.
        assert_eq!(
            b.row_sum_max_ternary(),
            l * COEFFICIENTS * HALF128 * z + cb + k * COEFFICIENTS * HALF128 * Q128,
            "{}",
            set.name()
        );
        assert!(b.padded_quotient_max() >= b.quotient_max_ternary());
        // Twelve digits hold the padded quotient; eleven do not.
        assert!(quotient <= hi12 as u128 && quotient <= (-lo12) as u128);
        assert!(quotient > hi11 as u128);
        assert_eq!(b.padded_balanced_base8_digits(), 12, "{}", set.name());
        assert_eq!(
            b.padded_no_wrap_bound_for_digits(QUOTIENT_DIGITS),
            row_sum + Q128 * u128::from(QUOTIENT_SHIFT_SUM),
            "{}",
            set.name()
        );
        assert!(
            row_sum + Q128 * u128::from(QUOTIENT_SHIFT_SUM) < ((1_u128 << 64) - 59) / 2,
            "{}",
            set.name()
        );
    }
}

#[test]
fn extreme_padded_witness_meets_the_padded_cube_bound() {
    let half = i128::from(HALF);
    let q = i128::from(Q);
    for set in ParameterSet::ALL {
        let p = set.params();
        let b = quotient_bounds(set);
        let cells = crate::batch_layout::cube_geometry(set).padded_cells();
        let z = vec![i128::from(p.gamma1() - p.beta() - 1); cells];
        let a = vec![half; cells];
        let c = vec![-1_i128; RING];
        let b_w = vec![half; RING];
        let y = vec![q; cells];
        let l_w = vec![-half; cells];
        let dot = |lhs: &[i128], rhs: &[i128]| -> i128 {
            lhs.iter().zip(rhs).map(|(&x, &w)| x * w).sum()
        };
        let row = dot(&z, &a) - dot(&c, &b_w) - dot(&y, &l_w);
        assert_eq!(row as u128, b.padded_row_sum_max(), "{}", set.name());
    }
}

#[test]
fn padded_quotient_signed_bits_derives_from_padded_bounds_and_exceeds_live_width_for_65() {
    // Minimal two's-complement width w such that [-bound, +bound] fits in
    // [-2^(w - 1), 2^(w - 1) - 1], i.e., |V| <= bound < 2^(w - 1).
    let signed_width = |bound: u128| -> u32 {
        let mut width = 1_u32;
        while bound >= (1_u128 << (width - 1)) {
            width += 1;
        }
        width
    };
    // (set, padded_quotient_max, live quotient_signed_bits, padded_quotient_signed_bits)
    let cases = [
        (ParameterSet::MlDsa44, 4_357_841_527_u128, 34_u32, 34_u32),
        (ParameterSet::MlDsa65, 9_118_215_231, 34, 35),
        (ParameterSet::MlDsa87, 9_118_293_055, 35, 35),
    ];
    assert_eq!(cases.len(), ParameterSet::ALL.len());
    for (set, bound, live_bits, padded_bits) in cases {
        let b = quotient_bounds(set);
        assert_eq!(b.padded_quotient_max(), bound, "{}", set.name());
        let derived = signed_width(bound);
        assert_eq!(derived, padded_bits, "{}", set.name());
        assert_eq!(b.padded_quotient_signed_bits(), derived, "{}", set.name());
        assert_eq!(b.quotient_signed_bits(), live_bits, "{}", set.name());
        // Tightness: fits in w signed bits, does not fit in w - 1 signed bits.
        assert!(bound < (1_u128 << (derived - 1)), "{}", set.name());
        assert!(bound >= (1_u128 << (derived - 2)), "{}", set.name());
    }
    // For ML-DSA-65 the live-cell width (34) cannot hold the padded bound.
    let b65 = quotient_bounds(ParameterSet::MlDsa65);
    assert!(b65.padded_quotient_max() >= (1_u128 << (b65.quotient_signed_bits() - 1)));
    assert!(b65.padded_quotient_signed_bits() > b65.quotient_signed_bits());
}

/// Cell input of `crate::tuple_constraints::tuple_terms_for`:
/// `s`, `delta`, `e`, `w1`, and bits 5 to 2 of `w1`.
fn tuple_cell_ext(tuple: dovetail_mldsa::hint_tuple::HintTuple) -> [Ext2; 8] {
    let bit = |place: u32| i64::from((tuple.high >> place) & 1);
    [
        i64::from(tuple.sign),
        i64::from(tuple.step),
        i64::from(tuple.wrap),
        i64::from(tuple.high),
        bit(5),
        bit(4),
        bit(3),
        bit(2),
    ]
    .map(Ext2::from_i64)
}

/// Scan every `(w1, s, delta, e)` admitted by `tuple_terms_for` with
/// `0 <= w1 <= max_high` and `L` at both ends of `range_planes_for(set).low()`,
/// verifying each lift through `HintTuple::lift_for` and `lifted`.
/// Returns `((min_tuple, min_y), (max_tuple, max_y))`.
fn admitted_lift_extrema(
    set: ParameterSet,
    max_high: i32,
) -> (
    (dovetail_mldsa::hint_tuple::HintTuple, i64),
    (dovetail_mldsa::hint_tuple::HintTuple, i64),
) {
    use crate::{prime_sources::range::range_planes_for, tuple_constraints::tuple_terms_for};
    use dovetail_mldsa::hint_tuple::HintTuple;

    const GAMMA2_LARGE: i32 = ParameterSet::MlDsa65.params().gamma2().cast_signed();
    let params = set.params();
    assert_eq!(params.gamma2().cast_signed(), GAMMA2_LARGE);
    let bounds = quotient_bounds(set);
    let low_rule = range_planes_for(set).low();
    let low_min = i32::try_from(-low_rule.shift).unwrap();
    let low_max = i32::try_from(low_rule.top - low_rule.shift).unwrap();
    let lift_const = Ext2::from_i64(1 - i64::from(params.gamma2()));

    let mut min_entry: Option<(HintTuple, i64)> = None;
    let mut max_entry: Option<(HintTuple, i64)> = None;
    for high in 0..=max_high {
        for sign in 0..=1 {
            for step in -1..=1 {
                for wrap in -1..=1 {
                    for low in [low_min, low_max] {
                        let tuple = HintTuple {
                            low,
                            sign,
                            step,
                            wrap,
                            high,
                        };
                        let admitted = tuple_terms_for(set, tuple_cell_ext(tuple))
                            .iter()
                            .all(Zero::is_zero);
                        if !admitted {
                            continue;
                        }
                        let y = i64::from(tuple.lift_for::<GAMMA2_LARGE>());
                        assert_eq!(
                            lifted(
                                params,
                                [tuple.high, tuple.sign, tuple.low, tuple.step, tuple.wrap]
                                    .map(|v| Ext2::from_i64(i64::from(v)))
                            ) + lift_const,
                            Ext2::from_i64(y),
                            "{} {tuple:?}",
                            set.name()
                        );
                        assert!(
                            (bounds.lifted_min()..=bounds.lifted_max()).contains(&y),
                            "{} {tuple:?}",
                            set.name()
                        );
                        if min_entry.is_none_or(|(_, best)| y < best) {
                            min_entry = Some((tuple, y));
                        }
                        if max_entry.is_none_or(|(_, best)| y > best) {
                            max_entry = Some((tuple, y));
                        }
                    }
                }
            }
        }
    }
    (min_entry.unwrap(), max_entry.unwrap())
}

/// Compute the raw integer row sum `Y = <z, a> - <c, b> - <y, l>`, tune
/// `b[0]` inside `[-HALF, HALF]` so `Y` is divisible by `Q`, return
/// `(Y_raw, V = Y_cong / Q)`, and check that `lifted`
/// and `the field dot product` agree with the integer sum in `Ext2`. The
/// challenge `c` and the constant `kappa` are formed here, not by
/// `constant`; no verifier relation for ML-DSA-65 or ML-DSA-87 is run.
fn padded_row_quotient(
    set: ParameterSet,
    z: &[i64],
    response_weights: &[i32],
    c: &[i64],
    challenge_weights: &[i32],
    tuples: &[dovetail_mldsa::hint_tuple::HintTuple],
    lifted_weights: &[i32],
) -> (i128, i64) {
    const GAMMA2_LARGE: i32 = ParameterSet::MlDsa65.params().gamma2().cast_signed();
    let params = set.params();
    let half = HALF.cast_signed();
    let q = i128::from(Q);
    let y: Vec<i64> = tuples
        .iter()
        .map(|tuple| i64::from(tuple.lift_for::<GAMMA2_LARGE>()))
        .collect();
    let dot = |lhs: &[i64], rhs: &[i32]| -> i128 {
        lhs.iter()
            .zip(rhs)
            .map(|(&x, &w)| i128::from(x) * i128::from(w))
            .sum()
    };
    let y_raw = dot(z, response_weights) - dot(c, challenge_weights) - dot(&y, lifted_weights);
    assert_eq!(c[0], -1);
    let mut adjusted_challenge_weights = challenge_weights.to_vec();
    let rem = i32::try_from(y_raw.unsigned_abs() % u128::from(Q)).unwrap();
    adjusted_challenge_weights[0] = if y_raw >= 0 {
        adjusted_challenge_weights[0] - rem
    } else {
        adjusted_challenge_weights[0] + rem
    };
    assert!((-half..=half).contains(&adjusted_challenge_weights[0]));

    let y_cong =
        dot(z, response_weights) - dot(c, &adjusted_challenge_weights) - dot(&y, lifted_weights);
    assert_eq!(y_cong % q, 0);
    let v = i64::try_from(y_cong / q).unwrap();

    let response_ext: Vec<Ext2> = z.iter().map(|&x| Ext2::from_i64(x)).collect();
    let challenge_ext: Vec<Ext2> = c.iter().map(|&x| Ext2::from_i64(x)).collect();
    let lifted_ext: Vec<Ext2> = tuples
        .iter()
        .map(|tuple| {
            lifted(
                params,
                [tuple.high, tuple.sign, tuple.low, tuple.step, tuple.wrap]
                    .map(|v| Ext2::from_i64(i64::from(v))),
            )
        })
        .collect();
    let lifted_weight_sum: i64 = lifted_weights.iter().map(|&w| i64::from(w)).sum();
    let kappa = Ext2::from_i64(1 - i64::from(params.gamma2())) * Ext2::from_i64(lifted_weight_sum);
    let field_dot = |values: &[Ext2], weights: &[i32]| -> Ext2 {
        assert_eq!(values.len(), weights.len());
        values
            .iter()
            .zip(weights)
            .map(|(&v, &w)| v * Ext2::from_i64(i64::from(w)))
            .sum()
    };
    let field_lhs = field_dot(&response_ext, response_weights)
        - field_dot(&challenge_ext, &adjusted_challenge_weights)
        - field_dot(&lifted_ext, lifted_weights)
        - kappa;
    assert_eq!(field_lhs, Ext2::from_i64(i64::from(Q)) * Ext2::from_i64(v));
    (y_raw, v)
}

fn recompose_digits(
    column: dovetail_commitment::mldsa::aggregate::digits::ColumnDigits,
    value: i64,
) -> i64 {
    use dovetail_commitment::mldsa::aggregate::range_bits::QUOTIENT_DIGIT_BASE;

    let base = i64::try_from(QUOTIENT_DIGIT_BASE).unwrap();
    let mut recomposed = 0_i64;
    let mut power = 1_i64;
    for digit_index in 0..column.depth {
        recomposed += i64::from(column.digit(value, digit_index)) * power;
        if digit_index + 1 < column.depth {
            power *= base;
        }
    }
    recomposed
}

/// Check that `value` is accepted by `column`, that every balanced base-8
/// digit lies in `digit_rule` (`[-4, 3]`) and round-trips through its
/// bit-plane encoding, that `digit` and `digit_planes` agree, and that
/// recomposing `sum_t base^t d_t` equals `value`.
fn assert_balanced_base8_round_trip(
    column: dovetail_commitment::mldsa::aggregate::digits::ColumnDigits,
    digit_rule: dovetail_commitment::mldsa::aggregate::range_bits::BitRule,
    value: i64,
    label: &str,
) {
    use dovetail_commitment::mldsa::aggregate::range_bits::QUOTIENT_DIGIT_BASE;

    assert!(column.contains(value), "{label}: {value} out of interval");
    let depth = column.depth as usize;
    let mut plane_storage = vec![[0_i8; 1]; depth];
    let mut plane_slices: Vec<&mut [i8]> = plane_storage
        .iter_mut()
        .map(<[i8; 1]>::as_mut_slice)
        .collect();
    column.digit_planes(&[value], &mut plane_slices);

    let base = i64::try_from(QUOTIENT_DIGIT_BASE).unwrap();
    let mut recomposed = 0_i64;
    let mut power = 1_i64;
    for (index, plane) in plane_storage.iter().enumerate() {
        let digit_index = u32::try_from(index).unwrap();
        let digit = column.digit(value, digit_index);
        assert_eq!(plane[0], digit, "{label} digit {digit_index}");
        let digit_i64 = i64::from(digit);
        assert!(
            digit_rule.contains(digit_i64),
            "{label} digit {digit_index} out of range: {digit_i64}"
        );
        let word = digit_rule.encode(digit_i64).unwrap();
        assert_eq!(digit_rule.decode(word), Some(digit_i64), "{label}");
        recomposed += digit_i64 * power;
        if index + 1 < depth {
            power *= base;
        }
    }
    assert_eq!(recomposed, value, "{label}");
}

fn derive_padded_extreme_tuples(
    set: ParameterSet,
) -> (
    dovetail_mldsa::hint_tuple::HintTuple,
    dovetail_mldsa::hint_tuple::HintTuple,
    dovetail_mldsa::hint_tuple::HintTuple,
) {
    use crate::{
        prime_sources::range::range_planes_for,
        tuple_constraints::{top_high_part_for, tuple_terms_for},
    };
    use dovetail_mldsa::hint_tuple::HintTuple;

    let name = set.name();
    let params = set.params();
    let bounds = quotient_bounds(set);
    let planes = range_planes_for(set);

    // Pin both ends of `z` and `L` against `Params` rather than reading
    // `shift` and `top` back from the rule being tested.
    let z_bound = i64::from(params.gamma1() - params.beta() - 1);
    let z_rule = planes.response();
    for endpoint in [-z_bound, z_bound] {
        assert!(z_rule.contains(endpoint), "{name}");
        let word = z_rule.encode(endpoint).unwrap();
        assert_eq!(z_rule.decode(word), Some(endpoint), "{name}");
    }

    let low_min = 0_i64;
    let low_max = i64::from(params.gamma2()) - 1;
    let low_rule = planes.low();
    for endpoint in [low_min, low_max] {
        assert!(low_rule.contains(endpoint), "{name}");
        let word = low_rule.encode(endpoint).unwrap();
        assert_eq!(low_rule.decode(word), Some(endpoint), "{name}");
    }

    let w1_top = i32::try_from(top_high_part_for(set)).unwrap();
    assert_eq!(w1_top, planes.w1_top().cast_signed(), "{name}");
    // One step beyond `w1_top` is caught by (T6) in `tuple_terms_for`.
    let over_w1 = HintTuple {
        low: 0,
        sign: 0,
        step: 0,
        wrap: 0,
        high: w1_top + 1,
    };
    assert!(
        !tuple_terms_for(set, tuple_cell_ext(over_w1))[3].is_zero(),
        "{name}"
    );

    let ((min_all_tuple, min_all_y), (max_all_tuple, max_all_y)) =
        admitted_lift_extrema(set, w1_top);
    assert_eq!(min_all_y, bounds.lifted_min(), "{name}");
    assert_eq!(max_all_y, bounds.lifted_max(), "{name}");
    assert_eq!(i64::from(min_all_tuple.low), low_min, "{name}");
    assert_eq!(i64::from(max_all_tuple.low), low_max, "{name}");

    let ((min_r_tuple, min_r_y), (max_r_tuple, max_r_y)) = admitted_lift_extrema(set, 0);
    assert_eq!(min_r_y, bounds.lifted_min(), "{name}");
    assert_eq!(max_r_y, -bounds.lifted_min(), "{name}");
    assert_eq!(i64::from(min_r_tuple.low), low_min, "{name}");
    assert_eq!(i64::from(max_r_tuple.low), low_max, "{name}");

    // Under (R), `w1 = 0` with wrap `e = -1` (admitted at `w1 = w1_top`) is caught by (T7).
    let bad_wrap_at_zero = HintTuple {
        high: 0,
        ..max_all_tuple
    };
    assert!(
        !tuple_terms_for(set, tuple_cell_ext(bad_wrap_at_zero))[4].is_zero(),
        "{name}"
    );

    (max_all_tuple, min_r_tuple, max_r_tuple)
}

fn check_padded_quotient_box_and_r(
    set: ParameterSet,
    max_all_tuple: dovetail_mldsa::hint_tuple::HintTuple,
    min_r_tuple: dovetail_mldsa::hint_tuple::HintTuple,
    max_r_tuple: dovetail_mldsa::hint_tuple::HintTuple,
) -> (i64, i64, i64) {
    use crate::{batch_layout::cube_geometry, prime_sources::range::range_planes_for};

    let name = set.name();
    let bounds = quotient_bounds(set);
    let geometry = cube_geometry(set);
    let planes = range_planes_for(set);
    let cells = geometry.padded_cells();
    let half = HALF.cast_signed();
    let z_rule = planes.response();
    let z_max = z_rule.top - z_rule.shift;

    // Premises of the pinned figures below (imposed by the test, not checked by code here):
    // 1. Challenge `c` is the literal `vec![-1; RING]` (all 256 cells at magnitude 1,
    //    the ternary bound rather than weight `tau`; no sampler range rule is consulted).
    // 2. Every weight has magnitude at most the module constant `HALF = (Q - 1) / 2`
    //    (centered weights).
    // 3. Condition (R) (`w1 = 0` on `w_padding_range`) is imposed by filling the vector
    //    below; no code is asked whether (R) holds.
    // Whole-cube padded box (padded `w1` up to `w1_top = 15`, no (R)).
    let z = vec![z_max; cells];
    let response_weights = vec![half; cells];
    let c = vec![-1_i64; RING];
    let challenge_weights = vec![half; RING];
    let tuples_box = vec![max_all_tuple; cells];
    let lifted_weights = vec![-half; cells];
    let (y_raw_box, v_box_pos) = padded_row_quotient(
        set,
        &z,
        &response_weights,
        &c,
        &challenge_weights,
        &tuples_box,
        &lifted_weights,
    );
    assert_eq!(
        y_raw_box.unsigned_abs(),
        bounds.padded_row_sum_max(),
        "{name}"
    );
    assert_eq!(
        u128::from(v_box_pos.unsigned_abs()),
        bounds.padded_quotient_max(),
        "{name}"
    );

    let neg_response_weights = vec![-half; cells];
    let neg_challenge_weights = vec![-half; RING];
    let neg_lifted_weights = vec![half; cells];
    let (_, v_box_neg) = padded_row_quotient(
        set,
        &z,
        &neg_response_weights,
        &c,
        &neg_challenge_weights,
        &tuples_box,
        &neg_lifted_weights,
    );
    assert_eq!(v_box_neg, -v_box_pos, "{name}");

    let padded_signed_limit = 1_i64 << (bounds.padded_quotient_signed_bits() - 1);
    let narrower_signed_limit = 1_i64 << (bounds.padded_quotient_signed_bits() - 2);
    assert!(
        (-padded_signed_limit..padded_signed_limit).contains(&v_box_pos),
        "{name}"
    );
    assert!(
        (-padded_signed_limit..padded_signed_limit).contains(&v_box_neg),
        "{name}"
    );
    assert!(v_box_pos >= narrower_signed_limit, "{name}");

    // Padded cube with (R) (`w1 = 0` on `w_padding_range`), checking both ends
    // of `L`'s range (`L = gamma2 - 1` giving `+2 * gamma2` and `L = 0` giving `-2 * gamma2`).
    let mut tuples_r_hi = vec![max_all_tuple; cells];
    tuples_r_hi[geometry.w_padding_range()].fill(max_r_tuple);
    let (_, v_r_hi) = padded_row_quotient(
        set,
        &z,
        &response_weights,
        &c,
        &challenge_weights,
        &tuples_r_hi,
        &lifted_weights,
    );
    let mut tuples_r_lo = vec![max_all_tuple; cells];
    tuples_r_lo[geometry.w_padding_range()].fill(min_r_tuple);
    let mut lifted_weights_r_lo = vec![-half; cells];
    lifted_weights_r_lo[geometry.w_padding_range()].fill(half);
    let (_, v_r_lo) = padded_row_quotient(
        set,
        &z,
        &response_weights,
        &c,
        &challenge_weights,
        &tuples_r_lo,
        &lifted_weights_r_lo,
    );
    assert_eq!(v_r_hi, v_r_lo, "{name}");
    assert!(
        (-padded_signed_limit..padded_signed_limit).contains(&v_r_hi),
        "{name}"
    );
    if set == ParameterSet::MlDsa65 {
        assert_eq!(v_r_hi, 7_106_915_375, "{name}");
        let live_signed_limit = 1_i64 << (bounds.quotient_signed_bits() - 1);
        assert!(v_r_hi < live_signed_limit, "{name}");
        assert!(v_box_pos >= live_signed_limit, "{name}");
    } else {
        assert_eq!(geometry.w_padding_cells(), 0, "{name}");
        assert_eq!(v_r_hi, v_box_pos, "{name}");
    }
    (v_box_pos, v_box_neg, v_r_hi)
}

fn check_padded_quotient_digits(set: ParameterSet, v_box_pos: i64, v_box_neg: i64, v_r: i64) {
    use crate::prime_sources::range::range_planes_for;
    use dovetail_commitment::mldsa::aggregate::digits::ColumnDigits;

    let name = set.name();
    let bounds = quotient_bounds(set);
    let planes = range_planes_for(set);
    let depth = bounds.padded_balanced_base8_digits();
    // Balanced base-8 digits in `[-4, 3]` cover
    // `[-4 * (8^d - 1) / 7, 3 * (8^d - 1) / 7]`; the positive end is
    // tighter, so `depth` is minimal iff `depth` digits hold
    // `padded_quotient_max` and `depth - 1` digits do not.
    let bound = bounds.padded_quotient_max();
    let max_pos = |digits: u32| 3 * ((1_u128 << (3 * digits)) - 1) / 7;
    assert!((1..=20).contains(&depth), "{name}");
    assert!(bound <= max_pos(depth), "{name}");
    assert!(bound > max_pos(depth - 1), "{name}");
    assert_eq!(depth, planes.quotient_digits(), "{name}");
    assert_eq!(depth, QUOTIENT_DIGITS, "{name}");

    let digit_rule = planes.quotient_digit();
    // Balanced base-eight representation of the signed quotient.
    let quotient_column = ColumnDigits {
        name: "quotient",
        depth,
        scale: 1,
        offset: 0,
    };
    let (lo_digits, hi_digits) = quotient_column.committed_interval();
    assert_eq!(
        (lo_digits, hi_digits),
        (-39_268_272_420, 29_451_204_315),
        "{name}"
    );

    for value in [v_box_pos, v_box_neg, v_r, -v_r, lo_digits, hi_digits] {
        assert_balanced_base8_round_trip(quotient_column, digit_rule, value, name);
    }

    // One step beyond the balanced base-8 digit interval is refused.
    assert!(!quotient_column.contains(hi_digits + 1), "{name}");
    assert!(!quotient_column.contains(lo_digits - 1), "{name}");
    assert_ne!(
        recompose_digits(quotient_column, hi_digits + 1),
        hi_digits + 1,
        "{name}"
    );
    assert_ne!(
        recompose_digits(quotient_column, lo_digits - 1),
        lo_digits - 1,
        "{name}"
    );
    assert_eq!(digit_rule.encode(-5), None, "{name}");
    assert_eq!(digit_rule.encode(4), None, "{name}");
}

/// Check that values one step beyond the response range `z` or low-part
/// range `L` are refused by `BitRule::{contains, encode}` from
/// `range_planes_for`; separately, that the first cell after the live
/// cells of each padded side is a padding cell by `is_z_padding` /
/// `is_w_padding`. The range rule is one per column and takes no cell
/// index.
///
/// No crate function refuses `V = padded_quotient_max() + 1` (or
/// `7_106_915_376` under (R)): both lie well inside the 12-digit interval
/// `[-39_268_272_420, 29_451_204_315]` and inside 35 signed bits. What
/// refuses an out-of-range cell is the cell's range rule tested here (and
/// `tuple_terms_for` for `w1 > w1_top` and `wrap = -1` at `w1 = 0`, tested
/// in `derive_padded_extreme_tuples`); a quotient one step beyond the
/// 12-digit interval is refused by `ColumnDigits::contains`.
fn check_padded_cell_one_step_beyond(set: ParameterSet) {
    use crate::{batch_layout::cube_geometry, prime_sources::range::range_planes_for};

    let name = set.name();
    let params = set.params();
    let geometry = cube_geometry(set);
    let planes = range_planes_for(set);

    let first_padded_response = geometry.z_cells();
    assert!(geometry.is_z_padding(first_padded_response), "{name}");
    let z_bound = i64::from(params.gamma1() - params.beta() - 1);
    let z_rule = planes.response();
    for out_of_range in [-z_bound - 1, z_bound + 1] {
        assert!(!z_rule.contains(out_of_range), "{name}");
        assert_eq!(z_rule.encode(out_of_range), None, "{name}");
    }

    if geometry.w_padding_cells() > 0 {
        let first_padded_commit = geometry.w_cells();
        assert!(geometry.is_w_padding(first_padded_commit), "{name}");
    }
    let low_max = i64::from(params.gamma2()) - 1;
    let low_rule = planes.low();
    for out_of_range in [-1, low_max + 1] {
        assert!(!low_rule.contains(out_of_range), "{name}");
        assert_eq!(low_rule.encode(out_of_range), None, "{name}");
    }
}

#[test]
fn padded_quotient_65_and_87_extremes_digits_and_range_refusals() {
    for set in [ParameterSet::MlDsa65, ParameterSet::MlDsa87] {
        let (max_all_tuple, min_r_tuple, max_r_tuple) = derive_padded_extreme_tuples(set);
        let (v_box_pos, v_box_neg, v_r) =
            check_padded_quotient_box_and_r(set, max_all_tuple, min_r_tuple, max_r_tuple);
        check_padded_quotient_digits(set, v_box_pos, v_box_neg, v_r);
        check_padded_cell_one_step_beyond(set);
    }
}

/// Ties the `pub(crate)` lift `lifted` and
/// `QuotientBounds::{lifted_min, lifted_max}` to `dovetail-mldsa`'s
/// `hint_tuple_for` and `HintTuple::lift_for` across ML-DSA-44, 65, and 87
/// on every `2 * gamma2` arc boundary, arc midpoint, corner neighborhood,
/// and a strided sweep of `[0, q)` for both hint bits. Does not cover
/// non-canonical `(w, hint)` inputs or end-to-end sum-check transcripts.
#[test]
fn field_lift_matches_native_hint_tuple_lift_across_all_sets() {
    use dovetail_mldsa::hint_tuple::hint_tuple_for;

    const GAMMA2_44: i32 = ParameterSet::MlDsa44.params().gamma2().cast_signed();
    const GAMMA2_65: i32 = ParameterSet::MlDsa65.params().gamma2().cast_signed();
    let modulus_i32 = i32::try_from(Q).unwrap();
    let modulus = i64::from(Q);

    for set in ParameterSet::ALL {
        let params = set.params();
        let name = set.name();
        let bounds = quotient_bounds(set);
        let gamma2 = i32::try_from(params.gamma2()).unwrap();
        let alpha = 2 * i64::from(gamma2);
        let arcs = i64::from(params.high_bits_modulus());
        let lift_const = Ext2::from_i64(1 - i64::from(gamma2));

        let mut residues: Vec<i32> = (0..modulus_i32).step_by(997).collect();
        for arc in 0..=arcs {
            let start = (arc * alpha).rem_euclid(modulus);
            let mid = (start + i64::from(gamma2)).rem_euclid(modulus);
            for center in [start, mid] {
                for delta in -2..=2 {
                    let r = (center + delta).rem_euclid(modulus);
                    residues.push(i32::try_from(r).unwrap());
                }
            }
        }
        for delta in -2..=2 {
            let corner = (modulus - i64::from(gamma2) + delta).rem_euclid(modulus);
            residues.push(i32::try_from(corner).unwrap());
        }
        residues.sort_unstable();
        residues.dedup();

        let mut lowest_lift = i64::MAX;
        let mut highest_lift = i64::MIN;
        for w in residues {
            for hint in [0_i32, 1] {
                let (tuple, native_lift) = match set {
                    ParameterSet::MlDsa44 => {
                        let t = hint_tuple_for::<GAMMA2_44>(w, hint).unwrap();
                        (t, i64::from(t.lift_for::<GAMMA2_44>()))
                    }
                    ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => {
                        let t = hint_tuple_for::<GAMMA2_65>(w, hint).unwrap();
                        (t, i64::from(t.lift_for::<GAMMA2_65>()))
                    }
                };
                let lane_lift = lifted(
                    params,
                    [tuple.high, tuple.sign, tuple.low, tuple.step, tuple.wrap]
                        .map(|v| Ext2::from_i64(i64::from(v))),
                ) + lift_const;
                assert_eq!(
                    lane_lift,
                    Ext2::from_i64(native_lift),
                    "{name} w={w} hint={hint}"
                );
                assert_eq!(native_lift.rem_euclid(modulus), i64::from(w));
                assert!((bounds.lifted_min()..=bounds.lifted_max()).contains(&native_lift));
                lowest_lift = lowest_lift.min(native_lift);
                highest_lift = highest_lift.max(native_lift);
            }
        }
        assert_eq!(lowest_lift, bounds.lifted_min(), "{name}");
        assert_eq!(highest_lift, bounds.lifted_max(), "{name}");
    }
}
