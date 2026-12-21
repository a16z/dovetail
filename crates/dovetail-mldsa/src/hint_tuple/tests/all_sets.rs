use super::cells;
use crate::hint_tuple::{
    hint_slack, hint_slack_for, hint_tuple, hint_tuple_for, top_high_part, HintTuple, HIGH_PARTS,
    OMEGA, TOP_HIGH_PART,
};
use crate::params::{ParameterSet, RING_DEGREE};
use crate::reduce::QI;
use crate::rounding::{decompose_const, use_hint_const, GAMMA2_32, GAMMA2_88};
use crate::{Error, Result};

fn decompose_for(set: ParameterSet, w: i32) -> (i32, i32) {
    match set {
        ParameterSet::MlDsa44 => decompose_const::<GAMMA2_88>(w),
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => decompose_const::<GAMMA2_32>(w),
    }
}

fn use_hint_for(set: ParameterSet, hint: i32, w: i32) -> i32 {
    match set {
        ParameterSet::MlDsa44 => use_hint_const::<GAMMA2_88>(hint, w),
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => use_hint_const::<GAMMA2_32>(hint, w),
    }
}

fn tuple_for_set(set: ParameterSet, w: i32, hint: i32) -> Result<HintTuple> {
    match set {
        ParameterSet::MlDsa44 => hint_tuple_for::<GAMMA2_88>(w, hint),
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => hint_tuple_for::<GAMMA2_32>(w, hint),
    }
}

fn lift_for_set(tuple: HintTuple, set: ParameterSet) -> i32 {
    match set {
        ParameterSet::MlDsa44 => tuple.lift_for::<GAMMA2_88>(),
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => tuple.lift_for::<GAMMA2_32>(),
    }
}

fn slack_for_set(set: ParameterSet, hints: impl IntoIterator<Item = i32>) -> Result<i32> {
    const OMEGA_44: i32 = ParameterSet::MlDsa44.params().omega() as i32;
    const OMEGA_65: i32 = ParameterSet::MlDsa65.params().omega() as i32;
    const OMEGA_87: i32 = ParameterSet::MlDsa87.params().omega() as i32;
    match set {
        ParameterSet::MlDsa44 => hint_slack_for::<OMEGA_44>(hints),
        ParameterSet::MlDsa65 => hint_slack_for::<OMEGA_65>(hints),
        ParameterSet::MlDsa87 => hint_slack_for::<OMEGA_87>(hints),
    }
}

fn wrap_term_for(tuple: HintTuple, set: ParameterSet) -> i64 {
    let (wrap, high) = (i64::from(tuple.wrap), i64::from(tuple.high));
    2 * wrap * high + top_high_part(set) * wrap * (wrap - 1)
}

fn check_every_residue_and_hint_bit(set: ParameterSet) {
    let params = set.params();
    let gamma2 = params.gamma2() as i32;
    let alpha = 2 * gamma2;
    let high_parts = params.high_bits_modulus() as i32;
    let corner = QI - gamma2;
    // Number of cases with a wrap, by sign.
    let mut wraps = [0u32; 2];
    // The high parts reached without a wrap.
    let mut reached = vec![false; usize::try_from(high_parts).unwrap()];
    for w in 0..QI {
        let (r1, r0) = decompose_for(set, w);
        for hint in [0, 1] {
            let tuple = tuple_for_set(set, w, hint).unwrap();
            let [low, sign, step, wrap, high] = cells(tuple);
            let case = (set, w, hint, tuple);
            // (T2): L is a row of [0, gamma2).
            assert!((0..gamma2).contains(&low), "(T2) {case:?}");
            assert_eq!(tuple.low_key(), i64::from(low), "L key {case:?}");
            // (T3): s (s - 1) = 0.
            assert_eq!(sign * (sign - 1), 0, "(T3) {case:?}");
            // (T4): delta (delta - 2s + 1) = 0.
            assert_eq!(step * (step - 2 * sign + 1), 0, "(T4) {case:?}");
            // (T5): e (e - 1) (e - delta) = 0.
            assert_eq!(wrap * (wrap - 1) * (wrap - step), 0, "(T5) {case:?}");
            // (T6) for ML-DSA-44 and (T7) for every set.
            if set == ParameterSet::MlDsa44 {
                assert_eq!(tuple.range_term(), 0, "(T6) {case:?}");
            }
            assert_eq!(wrap_term_for(tuple, set), 0, "(T7) {case:?}");
            if wrap == 0 {
                reached[usize::try_from(high).unwrap()] = true;
            }
            // Stated ranges of the cells, and e = 1 only with w1 = 0,
            // e = -1 only with w1 = m - 1 and delta = -1.
            assert!((-1..=1).contains(&step), "delta range {case:?}");
            assert!((-1..=1).contains(&wrap), "e range {case:?}");
            assert!((0..high_parts).contains(&high), "w1 range {case:?}");
            assert!(wrap != 1 || high == 0, "e = 1 {case:?}");
            assert!(
                wrap != -1 || (high == high_parts - 1 && step == -1),
                "e = -1 {case:?}"
            );
            // The hint is delta^2 and the high part is UseHint.
            assert_eq!(step * step, hint, "delta^2 {case:?}");
            assert_eq!(high, use_hint_for(set, hint, w), "UseHint {case:?}");
            // y is congruent to the coefficient and lies in [-2 gamma2, q].
            let lift = lift_for_set(tuple, set);
            assert_eq!(lift.rem_euclid(QI), w, "y mod q {case:?}");
            assert!((-alpha..=QI).contains(&lift), "y range {case:?}");
            if set == ParameterSet::MlDsa44 {
                assert_eq!(hint_tuple(w, hint), Ok(tuple), "agreement {case:?}");
                assert_eq!(tuple.lift(), lift, "lift agreement {case:?}");
            }
            // The wrap e = 1: a hint stepping up from r1 = m - 1, or the
            // corner residue without a hint. The wrap e = -1: a hint
            // stepping down from r1 = 0, the corner residue excepted.
            let up = (hint == 1 && r1 == high_parts - 1 && r0 > 0) || (hint == 0 && r0 == -gamma2);
            let down = hint == 1 && r1 == 0 && (1 - gamma2..=0).contains(&r0);
            assert_eq!(wrap == 1, up, "e = 1 {case:?}");
            assert_eq!(wrap == -1, down, "e = -1 {case:?}");
            // The same two sets as residues.
            assert_eq!(
                up,
                (hint == 1 && ((high_parts - 1) * alpha + 1..corner).contains(&w))
                    || (hint == 0 && w == corner),
                "e = 1 residues {case:?}"
            );
            assert_eq!(
                down,
                hint == 1 && (w == 0 || w > corner),
                "e = -1 residues {case:?}"
            );
            wraps[0] += u32::from(wrap == 1);
            wraps[1] += u32::from(wrap == -1);
        }
    }
    assert!(reached.iter().all(|&row| row));
    assert_eq!(wraps, [gamma2 as u32 + 1, gamma2 as u32]);
}

#[test]
fn constants_of_all_parameter_sets() {
    assert_eq!(QI, 8_380_417);
    assert_eq!(TOP_HIGH_PART, top_high_part(ParameterSet::MlDsa44));
    assert_eq!(HIGH_PARTS, (QI - 1) / (2 * 95_232));
    assert_eq!(OMEGA, 2420 - 32 - 4 * 32 * 18 - 4);
    let expected = [
        (
            ParameterSet::MlDsa44,
            95_232_u32,
            44_u32,
            43_i64,
            80_u32,
            6_u32,
        ),
        (ParameterSet::MlDsa65, 261_888, 16, 15, 55, 4),
        (ParameterSet::MlDsa87, 261_888, 16, 15, 75, 4),
    ];
    for (set, gamma2, high_parts, top, omega, w1_bits) in expected {
        let params = set.params();
        assert_eq!(params.gamma2(), gamma2, "{}", set.name());
        assert_eq!(params.high_bits_modulus(), high_parts, "{}", set.name());
        assert_eq!(top_high_part(set), top, "{}", set.name());
        assert_eq!(params.omega(), omega, "{}", set.name());
        assert_eq!(
            params.omega() as usize,
            params.signature_bytes()
                - params.c_tilde_bytes()
                - params.l() * RING_DEGREE * params.z_bits() as usize / 8
                - params.k(),
            "{}",
            set.name()
        );
        assert_eq!(params.w1_bits(), w1_bits, "{}", set.name());
        assert_eq!(
            QI,
            high_parts as i32 * (2 * gamma2 as i32) + 1,
            "{}",
            set.name()
        );
    }
}

#[test]
fn every_residue_and_hint_bit_satisfies_the_tuple_checks_ml_dsa_44() {
    check_every_residue_and_hint_bit(ParameterSet::MlDsa44);
}

#[test]
fn every_residue_and_hint_bit_satisfies_the_tuple_checks_ml_dsa_65() {
    check_every_residue_and_hint_bit(ParameterSet::MlDsa65);
}

#[test]
fn every_residue_and_hint_bit_satisfies_the_tuple_checks_ml_dsa_87() {
    check_every_residue_and_hint_bit(ParameterSet::MlDsa87);
}

#[test]
fn boundary_cases_for_all_parameter_sets() {
    for set in ParameterSet::ALL {
        let params = set.params();
        let gamma2 = params.gamma2() as i32;
        let alpha = 2 * gamma2;
        let top = params.high_bits_modulus() as i32 - 1;
        let corner = QI - gamma2;
        let cases = [
            (
                corner - 1,
                (top, gamma2),
                0,
                [gamma2 - 1, 1, 0, 0, top],
                corner - 1,
            ),
            (
                corner - 1,
                (top, gamma2),
                1,
                [gamma2 - 1, 1, 1, 1, 0],
                -gamma2 - 1,
            ),
            (corner, (0, -gamma2), 0, [0, 0, 0, 1, 0], -gamma2),
            (corner, (0, -gamma2), 1, [0, 0, -1, 0, top], corner),
            (corner + 1, (0, 1 - gamma2), 0, [0, 0, 0, 0, 0], 1 - gamma2),
            (
                corner + 1,
                (0, 1 - gamma2),
                1,
                [0, 0, -1, -1, top],
                corner + 1,
            ),
            (0, (0, 0), 0, [gamma2 - 1, 0, 0, 0, 0], 0),
            (0, (0, 0), 1, [gamma2 - 1, 0, -1, -1, top], QI),
            (QI - 1, (0, -1), 0, [gamma2 - 2, 0, 0, 0, 0], -1),
            (QI - 1, (0, -1), 1, [gamma2 - 2, 0, -1, -1, top], QI - 1),
            (gamma2, (0, gamma2), 0, [gamma2 - 1, 1, 0, 0, 0], gamma2),
            (gamma2, (0, gamma2), 1, [gamma2 - 1, 1, 1, 0, 1], gamma2),
            (gamma2 + 1, (1, 1 - gamma2), 0, [0, 0, 0, 0, 1], gamma2 + 1),
            (gamma2 + 1, (1, 1 - gamma2), 1, [0, 0, -1, 0, 0], gamma2 + 1),
            (alpha, (1, 0), 1, [gamma2 - 1, 0, -1, 0, 0], alpha),
            (
                (top - 1) * alpha + 1,
                (top - 1, 1),
                1,
                [0, 1, 1, 0, top],
                (top - 1) * alpha + 1,
            ),
            (top * alpha + 1, (top, 1), 1, [0, 1, 1, 1, 0], -alpha),
        ];
        for (w, dec, hint, expected, expected_lift) in cases {
            assert_eq!(decompose_for(set, w), dec, "{} w={w}", set.name());
            let tuple = tuple_for_set(set, w, hint).unwrap();
            assert_eq!(cells(tuple), expected, "{} ({w}, {hint})", set.name());
            assert_eq!(
                lift_for_set(tuple, set),
                expected_lift,
                "{} lift ({w}, {hint})",
                set.name()
            );
            assert_eq!(
                lift_for_set(tuple, set).rem_euclid(QI),
                w,
                "{} lift mod q ({w}, {hint})",
                set.name()
            );
        }
    }
}

#[test]
fn inputs_outside_their_ranges_are_refused_for_all_sets() {
    for set in ParameterSet::ALL {
        for (w, hint) in [(-1, 0), (QI, 0), (i32::MIN, 1), (i32::MAX, 1)] {
            let result = tuple_for_set(set, w, hint);
            assert_eq!(
                result,
                Err(Error::NonCanonical("approximate commitment coefficient")),
                "{}",
                set.name()
            );
            if set == ParameterSet::MlDsa44 {
                assert_eq!(hint_tuple(w, hint), result);
            }
        }
        for hint in [-1, 2, i32::MIN, i32::MAX] {
            let result = tuple_for_set(set, 0, hint);
            assert_eq!(
                result,
                Err(Error::NonCanonical("hint coefficient")),
                "{}",
                set.name()
            );
            if set == ParameterSet::MlDsa44 {
                assert_eq!(hint_tuple(0, hint), result);
            }
        }
    }
}

#[test]
fn slack_matches_direct_count_for_all_sets() {
    for set in ParameterSet::ALL {
        let params = set.params();
        let omega = params.omega() as usize;
        let record_len = params.k() * RING_DEGREE;
        assert_eq!(slack_for_set(set, []), Ok(omega as i32), "{}", set.name());
        for count in [0, 1, omega / 2, omega - 1, omega] {
            let mut hints = vec![0_i32; record_len];
            if let Some(stride) = record_len.checked_div(count) {
                for slot in hints.iter_mut().step_by(stride).take(count) {
                    *slot = 1;
                }
            }
            let direct: i32 = hints.iter().sum();
            assert_eq!(
                slack_for_set(set, hints.iter().copied()),
                Ok(omega as i32 - direct),
                "{} count={count}",
                set.name()
            );
        }
        let over_bound = (0..record_len).map(|j| i32::from(j <= omega));
        assert_eq!(
            slack_for_set(set, over_bound),
            Err(Error::NonCanonical("hint weight")),
            "{}",
            set.name()
        );
        for bad in [-1, 2, i32::MIN, i32::MAX] {
            assert_eq!(
                slack_for_set(set, [0, bad, 0]),
                Err(Error::NonCanonical("hint coefficient")),
                "{}",
                set.name()
            );
        }
        if set == ParameterSet::MlDsa44 {
            assert_eq!(hint_slack([]), slack_for_set(set, []));
            let record = |count: usize| (0..record_len).map(move |j| i32::from(j < count));
            for count in 0..=omega + 1 {
                assert_eq!(
                    hint_slack(record(count)),
                    slack_for_set(set, record(count)),
                    "ML-DSA-44 count={count}"
                );
            }
            for bad in [-1, 2, i32::MIN, i32::MAX] {
                assert_eq!(
                    hint_slack([0, bad, 0]),
                    slack_for_set(set, [0, bad, 0]),
                    "ML-DSA-44 bad={bad}"
                );
            }
        }
    }
}

/// (T6) and (T7) on every wrap of `{-1, 0, 1}` and every `w1_bits`-bit
/// high part: both vanish exactly on the `top + 3` admitted pairs (for
/// ML-DSA-65 and ML-DSA-87 every four-bit `high` lies in `[0, 16)` and
/// only (T7) constrains `(e, w1)`).
#[test]
fn the_two_identities_hold_exactly_on_the_admitted_pairs_all_sets() {
    for set in ParameterSet::ALL {
        let top = top_high_part(set) as i32;
        let high_limit = 1_i32 << set.params().w1_bits();
        let mut admitted = 0;
        for wrap in -1..=1 {
            for high in 0..high_limit {
                let tuple = HintTuple {
                    low: 0,
                    sign: 0,
                    step: wrap.min(0),
                    wrap,
                    high,
                };
                let expected = (wrap == 0 && high <= top)
                    || (wrap == 1 && high == 0)
                    || (wrap == -1 && high == top);
                let range_ok = match set {
                    ParameterSet::MlDsa44 => {
                        let ok = tuple.range_term() == 0;
                        assert_eq!(ok, high <= top, "{} (T6) {high}", set.name());
                        assert_eq!(
                            tuple.wrap_term(),
                            wrap_term_for(tuple, set),
                            "ML-DSA-44 (T7) ({wrap}, {high})"
                        );
                        ok
                    }
                    ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => true,
                };
                let holds = range_ok && wrap_term_for(tuple, set) == 0;
                assert_eq!(holds, expected, "{} ({wrap}, {high})", set.name());
                admitted += usize::from(holds);
            }
        }
        assert_eq!(
            admitted,
            usize::try_from(top + 3).unwrap(),
            "{}",
            set.name()
        );
    }
}

/// FIPS 204 Algorithm 36, `Decompose(r)`, for a parameter set's `gamma2`.
fn fips_decompose_for(gamma2: i32, r: i32) -> (i32, i32) {
    let alpha = 2 * gamma2;
    let plus = r.rem_euclid(QI);
    let mut low = plus.rem_euclid(alpha);
    if low > gamma2 {
        low -= alpha;
    }
    if plus - low == QI - 1 {
        (0, low - 1)
    } else {
        ((plus - low) / alpha, low)
    }
}

/// FIPS 204 Algorithm 40, `UseHint(h, r)`, for a parameter set's `gamma2`
/// and `high_parts = (q - 1) / (2 gamma2)`.
fn fips_use_hint_for(gamma2: i32, high_parts: i32, hint: i32, r: i32) -> i32 {
    let (high, low) = fips_decompose_for(gamma2, r);
    if hint == 1 && low > 0 {
        return (high + 1).rem_euclid(high_parts);
    }
    if hint == 1 && low <= 0 {
        return (high - 1).rem_euclid(high_parts);
    }
    high
}

/// Check every `(s, delta, e, w1)` class satisfying (T3) to (T7) (with
/// (T6) empty for `gamma2 = (q - 1) / 32`, where every four-bit `w1`
/// lies in `[0, 16)`) against every `L` in `lows`: the lifted residue
/// `w = y mod q` has `w1 == UseHint(delta^2, w)` except at the two
/// boundary assignments, where `w1 == UseHint(0, w)`.
fn check_converse_tuples_for(set: ParameterSet, lows: &[i32]) -> (u64, Vec<(i32, [i32; 5])>) {
    let params = set.params();
    let gamma2 = params.gamma2() as i32;
    let high_parts = params.high_bits_modulus() as i32;
    let mut checked = 0_u64;
    let mut exceptions = Vec::new();
    for sign in [0, 1] {
        for step in [0, 2 * sign - 1] {
            for wrap in -1..=1 {
                if wrap * (wrap - 1) * (wrap - step) != 0 {
                    continue;
                }
                for high in 0..high_parts {
                    let probe = HintTuple {
                        low: 0,
                        sign,
                        step,
                        wrap,
                        high,
                    };
                    if wrap_term_for(probe, set) != 0 {
                        continue;
                    }
                    if set == ParameterSet::MlDsa44 {
                        assert_eq!(probe.range_term(), 0, "(T6) {probe:?}");
                    }
                    let hint = step * step;
                    for &low in lows {
                        let tuple = HintTuple { low, ..probe };
                        let w = lift_for_set(tuple, set).rem_euclid(QI);
                        let expected = fips_use_hint_for(gamma2, high_parts, hint, w);
                        assert_eq!(
                            expected,
                            use_hint_for(set, hint, w),
                            "FIPS UseHint agrees with crate rounding at ({}, {hint}, {w})",
                            set.name()
                        );
                        if high != expected {
                            assert_eq!(
                                high,
                                fips_use_hint_for(gamma2, high_parts, 0, w),
                                "exception must match UseHint(0, w): ({}, {w}, {tuple:?})",
                                set.name()
                            );
                            assert_eq!(
                                high,
                                use_hint_for(set, 0, w),
                                "exception must match crate UseHint(0, w): ({}, {w}, {tuple:?})",
                                set.name()
                            );
                            exceptions.push((w, cells(tuple)));
                        }
                        checked += 1;
                    }
                }
            }
        }
    }
    (checked, exceptions)
}

/// Converse check for `gamma2 = (q - 1) / 32 = 261_888` (ML-DSA-65 and
/// ML-DSA-87: 16 high parts, top high part `15`, empty (T6), and (T7)
/// admitting `e = -1` only with `w1 = 15`) over all 69 `(s, delta, e, w1)`
/// classes (`4 * 16 + 4 + 1 = 69`) and sampled `L` values (including
/// endpoints `0`, `1`, `gamma2 - 2`, `gamma2 - 1` and every 97th value):
/// exactly the two boundary assignments `(0, 0, -1, 1, 0)` at `w = gamma2`
/// and `(gamma2 - 1, 1, 1, 0, 0)` at `w = q - gamma2` disagree with
/// `UseHint(delta^2, y mod q)` (which returns `1` and `15`, respectively),
/// and both equal `UseHint(0, y mod q) = 0`.
#[test]
fn admitted_tuples_match_use_hint_except_two_boundary_assignments_gamma2_32_sampled() {
    let gamma2 = GAMMA2_32;
    let corner = QI - gamma2;
    assert_eq!(fips_use_hint_for(gamma2, 16, 1, gamma2), 1);
    assert_eq!(fips_use_hint_for(gamma2, 16, 1, corner), 15);
    let lows: Vec<i32> = (0..gamma2)
        .filter(|&low| {
            low == 0 || low == 1 || low == gamma2 - 2 || low == gamma2 - 1 || low % 97 == 0
        })
        .collect();
    for set in [ParameterSet::MlDsa65, ParameterSet::MlDsa87] {
        assert_eq!(set.params().gamma2() as i32, gamma2);
        assert_eq!(set.params().high_bits_modulus(), 16);
        assert_eq!(top_high_part(set), 15);
        let (checked, exceptions) = check_converse_tuples_for(set, &lows);
        assert_eq!(checked, 69 * u64::try_from(lows.len()).unwrap());
        assert_eq!(
            exceptions,
            vec![
                (gamma2, [0, 0, -1, 1, 0]),
                (corner, [gamma2 - 1, 1, 1, 0, 0]),
            ],
            "{}",
            set.name()
        );
    }
}

/// Full converse check for `gamma2 = (q - 1) / 32 = 261_888` (ML-DSA-65
/// and ML-DSA-87) over all 69 `(s, delta, e, w1)` classes and all `L` in
/// `[0, gamma2)` (`69 * 261_888 = 18_070_272` assignments).
#[test]
#[ignore = "18,070,272 tuple assignments; fast in --release, slower in debug"]
fn admitted_tuples_match_use_hint_except_two_boundary_assignments_gamma2_32_exhaustive() {
    let gamma2 = GAMMA2_32;
    let corner = QI - gamma2;
    assert_eq!(fips_use_hint_for(gamma2, 16, 1, gamma2), 1);
    assert_eq!(fips_use_hint_for(gamma2, 16, 1, corner), 15);
    assert_eq!(ParameterSet::MlDsa65.params().gamma2() as i32, gamma2);
    assert_eq!(ParameterSet::MlDsa87.params().gamma2() as i32, gamma2);
    assert_eq!(ParameterSet::MlDsa65.params().high_bits_modulus(), 16);
    assert_eq!(ParameterSet::MlDsa87.params().high_bits_modulus(), 16);
    assert_eq!(top_high_part(ParameterSet::MlDsa65), 15);
    assert_eq!(top_high_part(ParameterSet::MlDsa87), 15);
    assert_eq!(ParameterSet::MlDsa65.params().w1_bits(), 4);
    assert_eq!(ParameterSet::MlDsa87.params().w1_bits(), 4);
    let lows: Vec<i32> = (0..gamma2).collect();
    let (checked, exceptions) = check_converse_tuples_for(ParameterSet::MlDsa65, &lows);
    assert_eq!(checked, 18_070_272);
    assert_eq!(
        exceptions,
        vec![
            (gamma2, [0, 0, -1, 1, 0]),
            (corner, [gamma2 - 1, 1, 1, 0, 0]),
        ]
    );
}

/// Default (not ignored) boundary check for `gamma2 = (q - 1) / 32`
/// (ML-DSA-65 and ML-DSA-87): pins `UseHint(1, gamma2) == 1`,
/// `UseHint(1, q - gamma2) == 15`, `UseHint(0, w) == 0` at both
/// residues, `w1_bits() == 4`, and the converse over all 69
/// `(s, delta, e, w1)` classes on the seven boundary and interior `L`
/// values `[0, 1, 2, gamma2 / 2, gamma2 - 3, gamma2 - 2, gamma2 - 1]`
/// (`69 * 7 = 483` assignments per parameter set). This samples `L`:
/// the statement over every `L` in `[0, gamma2)` rests on the ignored
/// exhaustive test above (run on ML-DSA-65; ML-DSA-87 has the same
/// `gamma2` and number of high parts), which a default test run does
/// not execute.
#[test]
fn boundary_assignments_and_use_hint_values_gamma2_32() {
    let gamma2 = GAMMA2_32;
    let corner = QI - gamma2;
    assert_eq!(fips_use_hint_for(gamma2, 16, 1, gamma2), 1);
    assert_eq!(fips_use_hint_for(gamma2, 16, 1, corner), 15);
    assert_eq!(fips_use_hint_for(gamma2, 16, 0, gamma2), 0);
    assert_eq!(fips_use_hint_for(gamma2, 16, 0, corner), 0);
    let lows = [0, 1, 2, gamma2 / 2, gamma2 - 3, gamma2 - 2, gamma2 - 1];
    for set in [ParameterSet::MlDsa65, ParameterSet::MlDsa87] {
        assert_eq!(set.params().gamma2() as i32, gamma2);
        assert_eq!(set.params().high_bits_modulus(), 16);
        assert_eq!(top_high_part(set), 15);
        assert_eq!(set.params().w1_bits(), 4);
        assert_eq!(use_hint_for(set, 1, gamma2), 1);
        assert_eq!(use_hint_for(set, 1, corner), 15);
        assert_eq!(use_hint_for(set, 0, gamma2), 0);
        assert_eq!(use_hint_for(set, 0, corner), 0);
        let (checked, exceptions) = check_converse_tuples_for(set, &lows);
        assert_eq!(checked, 69 * u64::try_from(lows.len()).unwrap());
        assert_eq!(
            exceptions,
            vec![
                (gamma2, [0, 0, -1, 1, 0]),
                (corner, [gamma2 - 1, 1, 1, 0, 0]),
            ],
            "{}",
            set.name()
        );
    }
}
