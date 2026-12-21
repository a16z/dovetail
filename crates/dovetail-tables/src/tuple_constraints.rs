//! Signed `UseHint` identities for all three parameter sets.
use dovetail_mldsa::hint_tuple::TOP_HIGH_PART;
use dovetail_proof::field::Ext2;
#[cfg(test)]
use dovetail_proof::field::Fp;
use jolt_field::{One, Ring, Zero};

/// Number of identities of step \[1\], mixed in the order (T3), (T4), (T5),
/// (T6), (T7).
pub const TERMS: usize = 5;
/// Number of tables read, and of values in the terminal message.
pub const COLUMNS: usize = 8;
/// The left sides of (T3) to (T7) at the values
/// `(s, delta, e, w1, b5, b4, b3, b2)`.
#[must_use]
pub fn tuple_terms([s, delta, e, high, b5, b4, b3, b2]: [Ext2; COLUMNS]) -> [Ext2; TERMS] {
    let one = Ext2::one();
    let top = Ext2::from_i64(TOP_HIGH_PART);
    [
        s * (s - one),
        delta * (delta - s - s + one),
        e * (e - one) * (e - delta),
        b5 * (b4 + b3 * b2),
        e * (high + high + top * (e - one)),
    ]
}

/// The mixed cubic of step \[1\] at the eight values:
/// `T3 + varsigma T4 + varsigma^2 T5 + varsigma^3 T6 + varsigma^4 T7`.
#[must_use]
pub fn mixed_tuple(values: [Ext2; COLUMNS], varsigma: Ext2) -> Ext2 {
    tuple_terms(values)
        .into_iter()
        .rev()
        .fold(Ext2::zero(), |sum, term| sum * varsigma + term)
}

/// Whether `set` has a non-power-of-two `w1` domain, which needs the cubic
/// range identity (T6) `b5 (b4 + b3 b2) = 0`: `true` for `MlDsa44`
/// (`44 < 2^6`), `false` for `MlDsa65` and `MlDsa87` (`16 = 2^4`), where
/// the (T6) slot of [`tuple_terms_for`] holds `b5 + b4` instead.
#[inline]
#[must_use]
pub const fn needs_high_part_range_check(set: dovetail_mldsa::ParameterSet) -> bool {
    let p = set.params();
    p.high_bits_modulus() != (1_u32 << p.w1_bits())
}

/// Largest canonical high part `(q - 1) / (2 * gamma2) - 1` of `set`
/// (`43` for `MlDsa44`, `15` for `MlDsa65` and `MlDsa87`).
#[inline]
#[must_use]
pub const fn top_high_part_for(set: dovetail_mldsa::ParameterSet) -> i64 {
    set.params().high_bits_modulus() as i64 - 1
}

/// The left sides of (T3) to (T7) for any FIPS 204 `ParameterSet`.
///
/// For `MlDsa44` this is identical to [`tuple_terms`] (`top = 43` and the
/// cubic (T6)).
///
/// For `MlDsa65` and `MlDsa87` the high part must lie in `[0, 15]` and (T7)
/// uses `top = 15`. The high part is read
/// as the integer of six bit cells, of which the form receives the bits 5,
/// 4, 3 and 2. The (T6) slot holds `b5 + b4`, which for cells that are bits
/// is zero exactly when both top bits are zero, that is when the six-bit
/// integer is at most `15`; the sum of two bits does not wrap in the field.
/// So `(s, delta, e, w1) = (0, 0, 0, 40)` is refused. The bits 3 and 2 do
/// not enter the terms of these two sets.
///
/// Premise, as for [`tuple_terms`]: the cells `b5`, ..., `b0` are bits and
/// `w1` is their integer, which is the predicate of the pass on the hash
/// source and is not proved here. A wiring that commits the high part of
/// these sets as four bit cells `b3`, ..., `b0` and gives no table for the
/// bits 5 and 4 must pass zero in both places and read `high` as the
/// integer of those four bit cells.
#[inline]
#[must_use]
pub fn tuple_terms_for(
    set: dovetail_mldsa::ParameterSet,
    [s, delta, e, high, b5, b4, b3, b2]: [Ext2; COLUMNS],
) -> [Ext2; TERMS] {
    let one = Ext2::one();
    let top = Ext2::from_i64(top_high_part_for(set));
    let t6 = if needs_high_part_range_check(set) {
        b5 * (b4 + b3 * b2)
    } else {
        b5 + b4
    };
    [
        s * (s - one),
        delta * (delta - s - s + one),
        e * (e - one) * (e - delta),
        t6,
        e * (high + high + top * (e - one)),
    ]
}

/// The mixed cubic of step \[1\] for any FIPS 204 `ParameterSet`:
/// `T3 + varsigma T4 + varsigma^2 T5 + varsigma^3 T6 + varsigma^4 T7`.
#[inline]
#[must_use]
pub fn mixed_tuple_for(
    set: dovetail_mldsa::ParameterSet,
    values: [Ext2; COLUMNS],
    varsigma: Ext2,
) -> Ext2 {
    tuple_terms_for(set, values)
        .into_iter()
        .rev()
        .fold(Ext2::zero(), |sum, term| sum * varsigma + term)
}

const _: () = {
    use dovetail_mldsa::ParameterSet;
    assert!(needs_high_part_range_check(ParameterSet::MlDsa44));
    assert!(!needs_high_part_range_check(ParameterSet::MlDsa65));
    assert!(!needs_high_part_range_check(ParameterSet::MlDsa87));
    assert!(top_high_part_for(ParameterSet::MlDsa44) == TOP_HIGH_PART);
    assert!(top_high_part_for(ParameterSet::MlDsa65) == 15);
    assert!(top_high_part_for(ParameterSet::MlDsa87) == 15);
};

/// The eight cell values for a six-bit high part.
#[cfg(test)]
pub(crate) fn cell(s: i64, delta: i64, e: i64, high: i64) -> [Ext2; COLUMNS] {
    let bit = |place: u32| (high >> place) & 1;
    [s, delta, e, high, bit(5), bit(4), bit(3), bit(2)].map(Ext2::from_i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::Field;

    fn element(n: u64) -> Ext2 {
        Ext2::new(Fp::from_u64(n), Fp::from_u64(n * n + 3))
    }

    /// The pins of the tuple: `s` a bit, `delta` zero or `2 s - 1`, `e`
    /// zero, one or `delta`.
    fn pinned(s: i64, delta: i64, e: i64) -> bool {
        (s == 0 || s == 1) && (delta == 0 || delta == 2 * s - 1) && (e == 0 || e == 1 || e == delta)
    }

    #[test]
    fn the_first_three_terms_vanish_exactly_on_the_nine_pinned_tuples() {
        let mut zeros = 0;
        for s in -2..=3 {
            for delta in -3..=3 {
                for e in -3..=3 {
                    let values = cell(s, delta, e, 0);
                    let terms = tuple_terms(values);
                    let vanish = terms[..3].iter().all(Zero::is_zero);
                    assert_eq!(vanish, pinned(s, delta, e), "({s}, {delta}, {e})");
                    zeros += usize::from(vanish);
                    assert_eq!(mixed_tuple(values, Ext2::zero()), terms[0]);
                }
            }
        }
        assert_eq!(zeros, 9);
    }

    /// (T6) and (T7) on every wrap of `{-1, 0, 1}` and every high part of
    /// six bits: both vanish exactly on the 46 pairs with `e = 0` and
    /// `w1 <= 43`, `(e, w1) = (1, 0)` and `(e, w1) = (-1, 43)`; (T6) alone
    /// vanishes exactly when `w1 <= 43`.
    #[test]
    fn the_last_two_terms_vanish_exactly_on_the_admitted_pairs() {
        assert_eq!(check_pairs(43, tuple_terms), 46);
    }

    pub(super) fn check_pairs(top: i64, terms: impl Fn([Ext2; COLUMNS]) -> [Ext2; TERMS]) -> usize {
        let mut admitted = 0;
        for e in -1..=1_i64 {
            for high in 0..64 {
                let values = terms(cell(0, e.min(0), e, high));
                assert!(values[..3].iter().all(Zero::is_zero), "({e}, {high})");
                let expected =
                    (e == 0 && high <= top) || (e == 1 && high == 0) || (e == -1 && high == top);
                let holds = values[3].is_zero() && values[4].is_zero();
                assert_eq!(holds, expected, "({e}, {high})");
                assert_eq!(values[3].is_zero(), high <= top, "(T6) {high}");
                admitted += usize::from(holds);
            }
        }
        admitted
    }

    /// One witness per identity that violates that identity alone, and a
    /// wrap of two, which violates (T5) and (T7).
    #[test]
    fn each_identity_has_a_witness_that_violates_it_alone() {
        let cases: [([Ext2; COLUMNS], &[usize]); 10] = [
            (cell(2, 0, 0, 0), &[0]),
            (cell(0, 1, 0, 0), &[1]),
            (cell(1, -1, 0, 0), &[1]),
            (cell(0, 0, 2, 0), &[2, 4]),
            (cell(0, 0, -1, 43), &[2]),
            (cell(1, 1, -1, 43), &[2]),
            (cell(0, 0, 0, 44), &[3]),
            (cell(0, 0, 0, 63), &[3]),
            (cell(0, 0, 1, 5), &[4]),
            (cell(0, -1, -1, 42), &[4]),
        ];
        for (case, (values, violated)) in cases.into_iter().enumerate() {
            for (index, value) in tuple_terms(values).into_iter().enumerate() {
                assert_eq!(!value.is_zero(), violated.contains(&index), "case {case}");
            }
        }
    }

    /// (T7) alone does not pin the wrap: for a high part of 5 the field
    /// element `e = 1 - 10/43` satisfies it. (T5) is nonzero there for every
    /// pinned `s` and `delta`, so the wrap is pinned before (T7) reads it.
    #[test]
    fn the_term_on_the_wrap_refuses_the_field_root_of_the_last_term() {
        let ten = Ext2::from_u64(10);
        let wrap = Ext2::one() - ten * Ext2::from_u64(43).inverse().unwrap();
        for (s, delta) in [(0, 0), (0, -1), (1, 0), (1, 1)] {
            let mut values = cell(s, delta, 0, 5);
            values[2] = wrap;
            let terms = tuple_terms(values);
            assert!(terms[0].is_zero() && terms[1].is_zero());
            assert!(terms[3].is_zero() && terms[4].is_zero());
            assert!(!terms[2].is_zero());
        }
    }

    /// Term `a` enters the mixed cubic with the power `varsigma^a`, and the
    /// five powers differ.
    #[test]
    fn each_term_enters_with_its_own_power_of_the_scalar() {
        let varsigma = element(23);
        let mut powers = [Ext2::one(); TERMS];
        for index in 1..TERMS {
            powers[index] = powers[index - 1] * varsigma;
        }
        for (index, power) in powers.iter().enumerate() {
            assert!(!powers[..index].contains(power));
        }
        for (values, term) in [
            (cell(2, 0, 0, 0), 0),
            (cell(0, 1, 0, 0), 1),
            (cell(0, 0, -1, 43), 2),
            (cell(0, 0, 0, 44), 3),
            (cell(0, 0, 1, 5), 4),
        ] {
            assert_eq!(
                mixed_tuple(values, varsigma),
                powers[term] * tuple_terms(values)[term]
            );
        }
        for seed in 0..17 {
            let values = std::array::from_fn(|i| element(seed + 5 * i as u64));
            let terms = tuple_terms(values);
            let expected = terms
                .iter()
                .zip(&powers)
                .fold(Ext2::zero(), |sum, (term, power)| sum + *power * *term);
            assert_eq!(mixed_tuple(values, varsigma), expected);
        }
    }
}

#[cfg(test)]
mod tuple_admission_tests {
    use super::*;
    use dovetail_mldsa::{
        hint_tuple::{hint_tuple_for, top_high_part},
        params::Q,
        ParameterSet,
    };

    const GAMMA2_88: i32 = ParameterSet::MlDsa44.params().gamma2().cast_signed();
    const GAMMA2_32: i32 = ParameterSet::MlDsa65.params().gamma2().cast_signed();

    /// Values of a high part read as six bit cells.
    const SIX_BIT_VALUES: i64 = 1 << 6;

    /// The admitted tuples by the text of FIPS 204 `UseHint` and of the
    /// signed tuple, with the largest high part `top` typed by the caller:
    /// `s` a bit, `delta` zero or `2 s - 1`, `e` zero, one or `delta`, and
    /// the high part in `[0, top]` without a wrap, zero at a wrap up and
    /// `top` at a wrap down.
    fn admitted_by_the_rule(s: i64, delta: i64, e: i64, high: i64, top: i64) -> bool {
        let sign = s == 0 || s == 1;
        let step = delta == 0 || delta == 2 * s - 1;
        let wrap = e == 0 || e == 1 || e == delta;
        let part = match e {
            0 => (0..=top).contains(&high),
            1 => high == 0,
            -1 => high == top,
            _ => false,
        };
        sign && step && wrap && part
    }

    #[test]
    fn a_six_bit_high_part_of_forty_is_refused_for_ml_dsa_65_and_87() {
        for set in [ParameterSet::MlDsa65, ParameterSet::MlDsa87] {
            let values = cell(0, 0, 0, 40);
            let terms = tuple_terms_for(set, values);
            assert!(terms[..3].iter().all(Zero::is_zero), "{}", set.name());
            assert!(terms[4].is_zero(), "{}", set.name());
            assert!(!terms[3].is_zero(), "{}", set.name());
            let varsigma = Ext2::new(Fp::from_u64(19), Fp::from_u64(37));
            assert!(
                !mixed_tuple_for(set, values, varsigma).is_zero(),
                "{}",
                set.name()
            );
            // Every six-bit high part above 15 has a top bit and is refused.
            for high in 16..SIX_BIT_VALUES {
                let terms = tuple_terms_for(set, cell(0, 0, 0, high));
                assert!(!terms[3].is_zero(), "{} {high}", set.name());
            }
        }
        // ML-DSA-44 admits 40, as the existing form does.
        let values = cell(0, 0, 0, 40);
        assert!(tuple_terms_for(ParameterSet::MlDsa44, values)
            .iter()
            .all(Zero::is_zero));
        assert!(tuple_terms(values).iter().all(Zero::is_zero));
    }

    #[test]
    fn admitted_tuples_are_exactly_those_of_the_rule_for_all_sets() {
        // (set, largest high part, admitted tuples: 4 (top + 1) + 5)
        let cases = [
            (ParameterSet::MlDsa44, 43_i64, 181_usize),
            (ParameterSet::MlDsa65, 15, 69),
            (ParameterSet::MlDsa87, 15, 69),
        ];
        assert_eq!(cases.len(), ParameterSet::ALL.len());
        for (set, top, expected_count) in cases {
            let mut count = 0;
            for s in -2..=3_i64 {
                for delta in -3..=3_i64 {
                    for e in -3..=3_i64 {
                        for high in 0..SIX_BIT_VALUES {
                            let values = cell(s, delta, e, high);
                            let holds = tuple_terms_for(set, values).iter().all(Zero::is_zero);
                            assert_eq!(
                                holds,
                                admitted_by_the_rule(s, delta, e, high, top),
                                "{} ({s}, {delta}, {e}, {high})",
                                set.name()
                            );
                            if set == ParameterSet::MlDsa44 {
                                assert_eq!(tuple_terms_for(set, values), tuple_terms(values));
                            }
                            count += usize::from(holds);
                        }
                    }
                }
            }
            assert_eq!(count, expected_count, "{}", set.name());
        }
    }

    #[test]
    fn tuple_terms_for_exhaustively_matches_admitted_pairs_for_all_sets() {
        let expected_sets = [
            (ParameterSet::MlDsa44, 6_u32, 43_i64, true, 46_usize),
            (ParameterSet::MlDsa65, 4, 15, false, 18),
            (ParameterSet::MlDsa87, 4, 15, false, 18),
        ];
        for (set, w1_bits, top, needs_t6, expected_admitted) in expected_sets {
            assert_eq!(needs_high_part_range_check(set), needs_t6);
            assert_eq!(top_high_part_for(set), top);
            assert_eq!(top_high_part_for(set), top_high_part(set));
            assert!(top < 1_i64 << w1_bits);
            assert_eq!(needs_t6, top + 1 != 1_i64 << w1_bits);
            let admitted = tests::check_pairs(top, |values| tuple_terms_for(set, values));
            assert_eq!(admitted, expected_admitted, "{}", set.name());
        }
    }

    #[test]
    fn tuple_terms_for_ml_dsa_44_matches_installed_forms_and_native_tuples() {
        let varsigma = Ext2::new(Fp::from_u64(19), Fp::from_u64(37));
        for seed in 0..23_u64 {
            let values = std::array::from_fn(|i| {
                let n = seed + 7 * i as u64;
                Ext2::new(Fp::from_u64(n), Fp::from_u64(n * n + 5))
            });
            assert_eq!(
                tuple_terms_for(ParameterSet::MlDsa44, values),
                tuple_terms(values)
            );
            assert_eq!(
                mixed_tuple_for(ParameterSet::MlDsa44, values, varsigma),
                mixed_tuple(values, varsigma)
            );
        }

        // Native hint_tuple_for outputs at every boundary residue vanish on all 5 terms.
        let qi = i32::try_from(Q).unwrap();
        for set in ParameterSet::ALL {
            let g2 = i32::try_from(set.params().gamma2()).unwrap();
            let residues = [
                0,
                1,
                g2 - 1,
                g2,
                g2 + 1,
                2 * g2 - 1,
                2 * g2,
                qi - g2 - 1,
                qi - g2,
                qi - g2 + 1,
                qi - 1,
            ];
            for w in residues {
                for hint in [0, 1] {
                    let tuple = match set {
                        ParameterSet::MlDsa44 => hint_tuple_for::<GAMMA2_88>(w, hint).unwrap(),
                        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => {
                            hint_tuple_for::<GAMMA2_32>(w, hint).unwrap()
                        }
                    };
                    let values = cell(
                        i64::from(tuple.sign),
                        i64::from(tuple.step),
                        i64::from(tuple.wrap),
                        i64::from(tuple.high),
                    );
                    let terms = tuple_terms_for(set, values);
                    assert!(
                        terms.iter().all(Zero::is_zero),
                        "{} w={w} hint={hint}",
                        set.name()
                    );
                }
            }
        }
    }
}
