//! Signed hint tuple of one ML-DSA-44 coefficient.
//!
//! For a coefficient `w` of the approximate commitment and a high part `w1`,
//! the tuple `(L, s, delta, e)` ties `w1` to `w` as the residue modulo `q`
//! of
//!
//! ```text
//! y = 2 gamma2 (w1 - delta) + r0 - e,    r0 = gamma2 s + L + 1 - gamma2,
//! ```
//!
//! with `L` in `[0, gamma2)`, `s` in `{0, 1}`, `delta` in `{0, 2s - 1}`,
//! `e` in `{0, 1, delta}`, `w1` in `[0, 44)`, `e = 1` only with `w1 = 0` and
//! `e = -1` only with `w1 = 43`. For a hint bit `h`, [`hint_tuple`] returns
//! one fixed choice with `delta^2 = h` and `w1 = UseHint(h, w)`. Besides
//! `w1 = UseHint(delta^2, w)`, the conditions admit exactly two assignments:
//! `(L, s, delta, e, w1) = (0, 0, -1, 1, 0)` at `w = gamma2` and
//! `(gamma2 - 1, 1, 1, 0, 0)` at `w = q - gamma2`, with `delta^2 = 1` and
//! `w1 = 0 = UseHint(0, w)` (same two for `gamma2 = (q - 1) / 32`, 4-bit `w1` in `[0, 16)`,
//! no (T6), `15` in (T7)). So `w1` is `UseHint(delta^2, w)` or `UseHint(0, w)`.
//! That suffices since the hint is a witness, not given. On bits `b0..=b5` of
//! `w1`, (T6) `b5 (b4 + b3 b2) = 0` holds exactly when `w1 <= 43`, and (T7)
//! `2 e w1 + 43 e (e - 1) = 0` when `e = 0`, `e = 1, w1 = 0`, or `e = -1, w1 = 43`.
//!
//! They say this only of a `w1` that is six bits and of an `e` in `{-1, 0, 1}`.
//!
//! The constants, [`hint_tuple`], [`HintTuple::lift`] and [`hint_slack`] are ML-DSA-44 only;
//! [`hint_tuple_for`], [`HintTuple::lift_for`] and [`top_high_part`] also cover `gamma2 = (q - 1) / 32`
//! (there `lift` gives a wrong value without error); [`hint_slack_for`] takes the weight as `WEIGHT`.

use crate::params::{high_bits_modulus, ML_DSA_44};
use crate::reduce::QI;
use crate::rounding::{decompose_const, GAMMA2_88};
use crate::{Error, Result};

const GAMMA2: i32 = GAMMA2_88;
/// `2 gamma2`, the spacing of the high parts.
const ALPHA: i32 = 2 * GAMMA2;
/// Number of high parts, `(q - 1) / (2 gamma2) = 44`.
const HIGH_PARTS: i32 = high_bits_modulus(ML_DSA_44.gamma2) as i32;
/// Largest admitted hint weight of a record.
const OMEGA: i32 = ML_DSA_44.omega as i32;

/// The largest high part, `43`: the high part of a wrap `e = -1` and the
/// constant of (T7).
pub const TOP_HIGH_PART: i64 = HIGH_PARTS as i64 - 1;

/// Cells of one coefficient. Fields are plain integers; reduction into a
/// proof field is the caller's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HintTuple {
    /// `L`, the shifted low part, in `[0, gamma2)`.
    pub low: i32,
    /// `s`, the sign bit of the low part `r0 = gamma2 s + L + 1 - gamma2`.
    pub sign: i32,
    /// `delta`, the hint step: `0` without a hint, `2s - 1` with one.
    pub step: i32,
    /// `e`, the wrap, in `{-1, 0, 1}`.
    pub wrap: i32,
    /// High part `w1` in `[0, 44)` (`UseHint(h, w)` for [`hint_tuple`]). The
    /// proof reads it from the hashed content and commits no cell for it.
    pub high: i32,
}

impl HintTuple {
    /// Key of the low-part family: `L` itself.
    #[must_use]
    pub fn low_key(&self) -> i64 {
        i64::from(self.low)
    }

    /// The integer `y = 2 gamma2 w1 + gamma2 s + L - 2 gamma2 delta - e + 1 - gamma2`
    /// that the module congruence reads. For a tuple of [`hint_tuple`] it lies
    /// in `[-2 gamma2, q]` and is congruent to the coefficient modulo `q`; it
    /// is not a canonical residue.
    #[must_use]
    pub fn lift(&self) -> i32 {
        ALPHA * (self.high - self.step) + GAMMA2 * self.sign + self.low - self.wrap + 1 - GAMMA2
    }
}

/// Tuple of the canonical coefficient `w` in `[0, q)` and its hint bit.
///
/// With `(r1, r0) = Decompose(w)`:
/// - if `r0 > -gamma2`: `s = [r0 > 0]`, `L = r0 - 1 + gamma2 (1 - s)`,
///   `delta = h (2s - 1)`, `w1 = (r1 + delta) mod 44` and
///   `e = (r1 + delta - w1) / 44`, which is `1` when the hint steps up from
///   `r1 = 43`, `-1` when it steps down from `r1 = 0`, and `0` otherwise;
/// - if `r0 = -gamma2`, which `Decompose` returns at `w = q - gamma2` only:
///   no `L` in `[0, gamma2)` gives this low part, and the tuple is
///   `(L, s, delta, e, w1) = (0, 0, 0, 1, 0)` without a hint and
///   `(0, 0, -1, 0, 43)` with one. This is the one residue with a wrap and no
///   hint.
///
/// Refuses a coefficient outside `[0, q)` and a hint other than `0` or `1`.
pub fn hint_tuple(w: i32, hint: i32) -> Result<HintTuple> {
    hint_tuple_for::<GAMMA2>(w, hint)
}

/// Hint slack of one record, `80` minus the number of its hints, in `[0, 80]`.
///
/// Refuses a hint other than `0` or `1` and a record with more than `80`
/// hints.
pub fn hint_slack(hints: impl IntoIterator<Item = i32>) -> Result<i32> {
    hint_slack_for::<OMEGA>(hints)
}

/// The largest high part, `(q - 1) / (2 gamma2) - 1`: `43` for ML-DSA-44 and
/// `15` for ML-DSA-65 and ML-DSA-87. It is the high part of a wrap `e = -1`
/// and the constant of (T7).
#[inline]
#[must_use]
pub const fn top_high_part(set: crate::params::ParameterSet) -> i64 {
    set.params().high_bits_modulus() as i64 - 1
}

impl HintTuple {
    /// The integer `y = 2 gamma2 w1 + gamma2 s + L - 2 gamma2 delta - e + 1 - gamma2`
    /// that the module congruence reads, for a compile-time `gamma2 = G2`. For a
    /// tuple of [`hint_tuple_for`] it lies in `[-2 gamma2, q]` and is congruent
    /// to the coefficient modulo `q`; it is not a canonical residue.
    #[must_use]
    pub fn lift_for<const G2: i32>(&self) -> i32 {
        const {
            assert!(G2 == GAMMA2_88 || G2 == crate::rounding::GAMMA2_32);
        }
        let alpha = 2 * G2;
        alpha * (self.high - self.step) + G2 * self.sign + self.low - self.wrap + 1 - G2
    }
}

/// Tuple of the canonical coefficient `w` in `[0, q)` and its hint bit for
/// `gamma2 = G2`.
///
/// The module header describes ML-DSA-44 (`gamma2 = (q - 1) / 88`, `m = 44`)
/// only; this form also covers `gamma2 = (q - 1) / 32` (ML-DSA-65 and
/// ML-DSA-87, `m = 16`), where every four-bit `w1` lies in `[0, 16)` and the
/// range identity (T6) is empty.
///
/// With `m = (q - 1) / (2 gamma2)` and `(r1, r0) = Decompose(w)`:
/// - if `r0 > -gamma2`: `s = [r0 > 0]`, `L = r0 - 1 + gamma2 (1 - s)`,
///   `delta = h (2s - 1)`, `w1 = (r1 + delta) mod m` and
///   `e = (r1 + delta - w1) / m`, which is `1` when the hint steps up from
///   `r1 = m - 1`, `-1` when it steps down from `r1 = 0`, and `0` otherwise;
/// - if `r0 = -gamma2`, which `Decompose` returns at `w = q - gamma2` only:
///   no `L` in `[0, gamma2)` gives this low part, and the tuple is
///   `(L, s, delta, e, w1) = (0, 0, 0, 1, 0)` without a hint and
///   `(0, 0, -1, 0, m - 1)` with one. This is the one residue with a wrap and
///   no hint.
///
/// Refuses a coefficient outside `[0, q)` and a hint other than `0` or `1`.
pub fn hint_tuple_for<const G2: i32>(w: i32, hint: i32) -> Result<HintTuple> {
    const {
        assert!(G2 == GAMMA2_88 || G2 == crate::rounding::GAMMA2_32);
    }
    if !(0..QI).contains(&w) {
        return Err(Error::NonCanonical("approximate commitment coefficient"));
    }
    if hint != 0 && hint != 1 {
        return Err(Error::NonCanonical("hint coefficient"));
    }
    let high_parts = const { high_bits_modulus(G2 as u32) as i32 };
    let (r1, r0) = decompose_const::<G2>(w);
    if r0 == -G2 {
        return Ok(HintTuple {
            low: 0,
            sign: 0,
            step: -hint,
            wrap: 1 - hint,
            high: hint * (high_parts - 1),
        });
    }
    let sign = i32::from(r0 > 0);
    let step = hint * (2 * sign - 1);
    let high = (r1 + step).rem_euclid(high_parts);
    Ok(HintTuple {
        low: r0 - 1 + G2 * (1 - sign),
        sign,
        step,
        wrap: (r1 + step - high) / high_parts,
        high,
    })
}

/// Hint slack of one record, `WEIGHT` minus the number of its hints, in
/// `[0, WEIGHT]`.
///
/// Refuses a hint other than `0` or `1` and a record with more than `WEIGHT`
/// hints.
pub fn hint_slack_for<const WEIGHT: i32>(hints: impl IntoIterator<Item = i32>) -> Result<i32> {
    let mut slack = WEIGHT;
    for hint in hints {
        if hint != 0 && hint != 1 {
            return Err(Error::NonCanonical("hint coefficient"));
        }
        slack -= hint;
        if slack < 0 {
            return Err(Error::NonCanonical("hint weight"));
        }
    }
    Ok(slack)
}

const _: () = {
    let params = crate::params::ParameterSet::MlDsa44.params();
    assert!(GAMMA2 == params.gamma2() as i32);
    assert!(HIGH_PARTS == params.high_bits_modulus() as i32);
    assert!(OMEGA == params.omega() as i32);
    assert!(TOP_HIGH_PART == top_high_part(crate::params::ParameterSet::MlDsa44));
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rounding::use_hint_const;

    impl HintTuple {
        /// Left side of (T6), `b5 (b4 + b3 b2)` on the bits of `w1`.
        fn range_term(&self) -> i64 {
            let bit = |place: u32| i64::from((self.high >> place) & 1);
            bit(5) * (bit(4) + bit(3) * bit(2))
        }

        /// Left side of (T7), `2 e w1 + 43 e (e - 1)`.
        fn wrap_term(&self) -> i64 {
            let (wrap, high) = (i64::from(self.wrap), i64::from(self.high));
            2 * wrap * high + TOP_HIGH_PART * wrap * (wrap - 1)
        }
    }

    /// Residue at which `Decompose` returns the low part `-gamma2`.
    const CORNER: i32 = QI - GAMMA2;

    fn cells(tuple: HintTuple) -> [i32; 5] {
        [tuple.low, tuple.sign, tuple.step, tuple.wrap, tuple.high]
    }

    #[test]
    fn constants_are_those_of_ml_dsa_44() {
        assert_eq!(
            (QI, GAMMA2, ALPHA, HIGH_PARTS, OMEGA),
            (8_380_417, 95_232, 190_464, 44, 80)
        );
        assert_eq!(QI, HIGH_PARTS * ALPHA + 1);
        assert_eq!(TOP_HIGH_PART, 43);
    }

    #[test]
    fn every_residue_and_hint_bit_satisfies_the_tuple_checks() {
        // Number of cases with a wrap, by sign.
        let mut wraps = [0u32; 2];
        // The high parts reached without a wrap.
        let mut reached = [false; HIGH_PARTS as usize];
        for w in 0..QI {
            let (r1, r0) = decompose_const::<GAMMA2_88>(w);
            for hint in [0, 1] {
                let tuple = hint_tuple(w, hint).unwrap();
                let [low, sign, step, wrap, high] = cells(tuple);
                let case = (w, hint, tuple);
                // (T2): L is a row of [0, gamma2).
                assert!((0..GAMMA2).contains(&low), "(T2) {case:?}");
                assert_eq!(tuple.low_key(), i64::from(low), "L key {case:?}");
                // (T3): s (s - 1) = 0.
                assert_eq!(sign * (sign - 1), 0, "(T3) {case:?}");
                // (T4): delta (delta - 2s + 1) = 0.
                assert_eq!(step * (step - 2 * sign + 1), 0, "(T4) {case:?}");
                // (T5): e (e - 1) (e - delta) = 0.
                assert_eq!(wrap * (wrap - 1) * (wrap - step), 0, "(T5) {case:?}");
                // (T6): b5 (b4 + b3 b2) = 0 on the bits of w1.
                assert_eq!(tuple.range_term(), 0, "(T6) {case:?}");
                // (T7): 2 e w1 + 43 e (e - 1) = 0.
                assert_eq!(tuple.wrap_term(), 0, "(T7) {case:?}");
                if wrap == 0 {
                    reached[usize::try_from(high).unwrap()] = true;
                }
                // Stated ranges of the cells, and e = 1 only with w1 = 0,
                // e = -1 only with w1 = 43 and delta = -1.
                assert!((-1..=1).contains(&step), "delta range {case:?}");
                assert!((-1..=1).contains(&wrap), "e range {case:?}");
                assert!((0..HIGH_PARTS).contains(&high), "w1 range {case:?}");
                assert!(wrap != 1 || high == 0, "e = 1 {case:?}");
                assert!(
                    wrap != -1 || (high == HIGH_PARTS - 1 && step == -1),
                    "e = -1 {case:?}"
                );
                // The hint is delta^2 and the high part is UseHint.
                assert_eq!(step * step, hint, "delta^2 {case:?}");
                assert_eq!(
                    high,
                    use_hint_const::<GAMMA2_88>(hint, w),
                    "UseHint {case:?}"
                );
                // y is congruent to the coefficient and lies in [-2 gamma2, q].
                let lift = tuple.lift();
                assert_eq!(lift.rem_euclid(QI), w, "y mod q {case:?}");
                assert!((-ALPHA..=QI).contains(&lift), "y range {case:?}");
                // The wrap e = 1: a hint stepping up from r1 = 43, or the
                // corner residue without a hint. The wrap e = -1: a hint
                // stepping down from r1 = 0, the corner residue excepted.
                let up =
                    (hint == 1 && r1 == HIGH_PARTS - 1 && r0 > 0) || (hint == 0 && r0 == -GAMMA2);
                let down = hint == 1 && r1 == 0 && (1 - GAMMA2..=0).contains(&r0);
                assert_eq!(wrap == 1, up, "e = 1 {case:?}");
                assert_eq!(wrap == -1, down, "e = -1 {case:?}");
                // The same two sets as residues.
                assert_eq!(
                    up,
                    (hint == 1 && ((HIGH_PARTS - 1) * ALPHA + 1..CORNER).contains(&w))
                        || (hint == 0 && w == CORNER),
                    "e = 1 residues {case:?}"
                );
                assert_eq!(
                    down,
                    hint == 1 && (w == 0 || w > CORNER),
                    "e = -1 residues {case:?}"
                );
                wraps[0] += u32::from(wrap == 1);
                wraps[1] += u32::from(wrap == -1);
            }
        }
        assert!(reached.iter().all(|&row| row));
        assert_eq!(wraps, [GAMMA2 as u32 + 1, GAMMA2 as u32]);
    }

    #[test]
    fn corner_residue_and_its_neighbours() {
        // Below the corner: Decompose is (43, gamma2), and a hint steps up
        // across the wrap.
        assert_eq!(
            decompose_const::<GAMMA2_88>(CORNER - 1),
            (HIGH_PARTS - 1, GAMMA2)
        );
        assert_eq!(
            cells(hint_tuple(CORNER - 1, 0).unwrap()),
            [GAMMA2 - 1, 1, 0, 0, 43]
        );
        assert_eq!(
            cells(hint_tuple(CORNER - 1, 1).unwrap()),
            [GAMMA2 - 1, 1, 1, 1, 0]
        );
        // The corner: Decompose is (0, -gamma2), a low part that no L gives.
        assert_eq!(decompose_const::<GAMMA2_88>(CORNER), (0, -GAMMA2));
        assert_eq!(cells(hint_tuple(CORNER, 0).unwrap()), [0, 0, 0, 1, 0]);
        assert_eq!(cells(hint_tuple(CORNER, 1).unwrap()), [0, 0, -1, 0, 43]);
        // Above the corner: Decompose is (0, 1 - gamma2), and a hint steps
        // down across the wrap.
        assert_eq!(decompose_const::<GAMMA2_88>(CORNER + 1), (0, 1 - GAMMA2));
        assert_eq!(cells(hint_tuple(CORNER + 1, 0).unwrap()), [0, 0, 0, 0, 0]);
        assert_eq!(
            cells(hint_tuple(CORNER + 1, 1).unwrap()),
            [0, 0, -1, -1, 43]
        );
        // The two ends of the residues.
        assert_eq!(cells(hint_tuple(0, 0).unwrap()), [GAMMA2 - 1, 0, 0, 0, 0]);
        assert_eq!(
            cells(hint_tuple(0, 1).unwrap()),
            [GAMMA2 - 1, 0, -1, -1, 43]
        );
        assert_eq!(
            cells(hint_tuple(QI - 1, 0).unwrap()),
            [GAMMA2 - 2, 0, 0, 0, 0]
        );
        assert_eq!(
            cells(hint_tuple(QI - 1, 1).unwrap()),
            [GAMMA2 - 2, 0, -1, -1, 43]
        );
    }

    #[test]
    fn inputs_outside_their_ranges_are_refused() {
        for (w, hint) in [(-1, 0), (QI, 0), (i32::MIN, 1), (i32::MAX, 1)] {
            assert_eq!(
                hint_tuple(w, hint),
                Err(Error::NonCanonical("approximate commitment coefficient"))
            );
        }
        for hint in [-1, 2, i32::MIN, i32::MAX] {
            assert_eq!(
                hint_tuple(0, hint),
                Err(Error::NonCanonical("hint coefficient"))
            );
        }
    }

    #[test]
    fn slack_is_eighty_minus_the_hint_count() {
        // One record has 1024 coefficients.
        let record = |hints: usize| (0..1024).map(move |j| i32::from(j < hints));
        assert_eq!(hint_slack(record(0)), Ok(80));
        assert_eq!(hint_slack(record(1)), Ok(79));
        assert_eq!(hint_slack(record(80)), Ok(0));
        assert_eq!(
            hint_slack(record(81)),
            Err(Error::NonCanonical("hint weight"))
        );
        assert_eq!(hint_slack([]), Ok(80));
        for bad in [-1, 2] {
            assert_eq!(
                hint_slack([0, bad, 0]),
                Err(Error::NonCanonical("hint coefficient"))
            );
        }
    }

    /// (T6) and (T7) on every wrap of `{-1, 0, 1}` and every high part of
    /// six bits: both vanish exactly on the 46 pairs with `e = 0` and
    /// `w1 <= 43`, `(e, w1) = (1, 0)` and `(e, w1) = (-1, 43)`.
    #[test]
    fn the_two_identities_hold_exactly_on_the_admitted_pairs() {
        let mut admitted = 0;
        for wrap in -1..=1 {
            for high in 0..64 {
                let tuple = HintTuple {
                    low: 0,
                    sign: 0,
                    step: wrap.min(0),
                    wrap,
                    high,
                };
                let expected = (wrap == 0 && high <= 43)
                    || (wrap == 1 && high == 0)
                    || (wrap == -1 && high == 43);
                let holds = tuple.range_term() == 0 && tuple.wrap_term() == 0;
                assert_eq!(holds, expected, "({wrap}, {high})");
                assert_eq!(tuple.range_term() == 0, high <= 43, "(T6) {high}");
                admitted += usize::from(holds);
            }
        }
        assert_eq!(admitted, 46);
    }

    /// FIPS 204 Algorithm 36, `Decompose(r)`, for ML-DSA-44.
    fn fips_decompose(r: i32) -> (i32, i32) {
        let plus = r.rem_euclid(QI);
        let mut low = plus.rem_euclid(ALPHA);
        if low > GAMMA2 {
            low -= ALPHA;
        }
        if plus - low == QI - 1 {
            (0, low - 1)
        } else {
            ((plus - low) / ALPHA, low)
        }
    }

    /// FIPS 204 Algorithm 40, `UseHint(h, r)`, for ML-DSA-44.
    fn fips_use_hint(hint: i32, r: i32) -> i32 {
        let (high, low) = fips_decompose(r);
        if hint == 1 && low > 0 {
            return (high + 1).rem_euclid(HIGH_PARTS);
        }
        if hint == 1 && low <= 0 {
            return (high - 1).rem_euclid(HIGH_PARTS);
        }
        high
    }

    /// Check every `(s, delta, e, w1)` class satisfying (T3) to (T7) against
    /// every `L` in `lows`: the lifted residue `w = y mod q` has
    /// `w1 == UseHint(delta^2, w)` except at the two boundary assignments,
    /// where `w1 == UseHint(0, w)`.
    fn check_converse_tuples(lows: &[i32]) -> (u64, Vec<(i32, [i32; 5])>) {
        let mut checked = 0_u64;
        let mut exceptions = Vec::new();
        for sign in [0, 1] {
            for step in [0, 2 * sign - 1] {
                for wrap in -1..=1 {
                    if wrap * (wrap - 1) * (wrap - step) != 0 {
                        continue;
                    }
                    for high in 0..HIGH_PARTS {
                        let probe = HintTuple {
                            low: 0,
                            sign,
                            step,
                            wrap,
                            high,
                        };
                        if probe.wrap_term() != 0 {
                            continue;
                        }
                        assert_eq!(probe.range_term(), 0, "(T6) {probe:?}");
                        let hint = step * step;
                        for &low in lows {
                            let tuple = HintTuple { low, ..probe };
                            let w = tuple.lift().rem_euclid(QI);
                            let expected = fips_use_hint(hint, w);
                            assert_eq!(
                                expected,
                                use_hint_const::<GAMMA2_88>(hint, w),
                                "FIPS UseHint agrees with crate rounding at ({hint}, {w})"
                            );
                            if high != expected {
                                assert_eq!(
                                    high,
                                    fips_use_hint(0, w),
                                    "exception must match UseHint(0, w): ({w}, {tuple:?})"
                                );
                                assert_eq!(
                                    high,
                                    use_hint_const::<GAMMA2_88>(0, w),
                                    "exception must match crate UseHint(0, w): ({w}, {tuple:?})"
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

    /// Converse check over all 181 `(s, delta, e, w1)` classes and sampled `L`
    /// values (including endpoints `0`, `1`, `gamma2 - 2`, `gamma2 - 1` and
    /// every 97th value): exactly the two boundary assignments disagree with
    /// `UseHint(delta^2, y mod q)`, and both equal `UseHint(0, y mod q)`.
    #[test]
    fn admitted_tuples_match_use_hint_except_two_boundary_assignments_sampled() {
        let lows: Vec<i32> = (0..GAMMA2)
            .filter(|&low| {
                low == 0 || low == 1 || low == GAMMA2 - 2 || low == GAMMA2 - 1 || low % 97 == 0
            })
            .collect();
        let (checked, exceptions) = check_converse_tuples(&lows);
        assert_eq!(checked, 181 * u64::try_from(lows.len()).unwrap());
        assert_eq!(
            exceptions,
            vec![
                (GAMMA2, [0, 0, -1, 1, 0]),
                (CORNER, [GAMMA2 - 1, 1, 1, 0, 0]),
            ]
        );
    }

    /// Full converse check over all 181 `(s, delta, e, w1)` classes and all
    /// `L` in `[0, gamma2)` (17,236,992 assignments).
    #[test]
    #[ignore = "17,236,992 tuple assignments; fast in --release, slower in debug"]
    fn admitted_tuples_match_use_hint_except_two_boundary_assignments_exhaustive() {
        let lows: Vec<i32> = (0..GAMMA2).collect();
        let (checked, exceptions) = check_converse_tuples(&lows);
        assert_eq!(checked, 17_236_992);
        assert_eq!(
            exceptions,
            vec![
                (GAMMA2, [0, 0, -1, 1, 0]),
                (CORNER, [GAMMA2 - 1, 1, 1, 0, 0]),
            ]
        );
    }

    mod all_sets;
}
