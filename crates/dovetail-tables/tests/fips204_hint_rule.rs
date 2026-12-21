//! The signed hint tuple against FIPS 204, with the standard's two
//! algorithms written out from its text and no code of the workspace between
//! the standard and the expectation.
//!
//! Source: FIPS 204 (13 August 2024), Section 7.4. `mod±` is the centred
//! residue of Section 2.3, `-ceil(alpha / 2) < m' <= floor(alpha / 2)`.
//! Algorithm 36, Decompose(r):
//!
//! ```text
//! 1: r+ <- r mod q
//! 2: r0 <- r+ mod± (2 gamma2)
//! 3: if r+ - r0 = q - 1 then
//! 4:     r1 <- 0
//! 5:     r0 <- r0 - 1
//! 6: else r1 <- (r+ - r0) / (2 gamma2)
//! 7: end if
//! 8: return (r1, r0)
//! ```
//!
//! Algorithm 40, UseHint(h, r):
//!
//! ```text
//! 1: m <- (q - 1) / (2 gamma2)
//! 2: (r1, r0) <- Decompose(r)
//! 3: if h = 1 and r0 > 0 return (r1 + 1) mod m
//! 4: if h = 1 and r0 <= 0 return (r1 - 1) mod m
//! 5: return r1
//! ```
//!
//! What the tests show: the high part of the tuple is `UseHint`, the tuple's
//! integer is congruent to the coefficient, and the cells are the ones that
//! the batch writer's tests of degenerate records expect.
use dovetail_mldsa::{
    hint_tuple::{hint_tuple, hint_tuple_for},
    params::Q,
    ParameterSet,
};

/// `q` and the two `gamma2` values of FIPS 204 (Table 1 and Table 2):
/// `95_232` for ML-DSA-44 and `261_888` for ML-DSA-65 and ML-DSA-87.
const MODULUS: i64 = 8_380_417;
const GAMMA2_44: i64 = 95_232;
const GAMMA2_65: i64 = 261_888;

/// Algorithm 36, line by line.
fn decompose(gamma2: i64, r: i64) -> (i64, i64) {
    let alpha = 2 * gamma2;
    let plus = r.rem_euclid(MODULUS);
    let mut low = plus.rem_euclid(alpha);
    if low > alpha / 2 {
        low -= alpha;
    }
    if plus - low == MODULUS - 1 {
        (0, low - 1)
    } else {
        ((plus - low) / alpha, low)
    }
}

/// Algorithm 40, line by line.
fn use_hint(gamma2: i64, hint: i64, r: i64) -> i64 {
    let alpha = 2 * gamma2;
    let m = (MODULUS - 1) / alpha;
    let (high, low) = decompose(gamma2, r);
    if hint == 1 && low > 0 {
        return (high + 1).rem_euclid(m);
    }
    if hint == 1 && low <= 0 {
        return (high - 1).rem_euclid(m);
    }
    high
}

/// The cells `[L, s, delta, e]` and the high part of the workspace's tuple.
fn cells(gamma2: i64, w: i64, hint: i64) -> ([i64; 4], i64) {
    const NATIVE_GAMMA2_44: i32 = ParameterSet::MlDsa44.params().gamma2().cast_signed();
    const NATIVE_GAMMA2_65: i32 = ParameterSet::MlDsa65.params().gamma2().cast_signed();
    let w = i32::try_from(w).unwrap();
    let hint = i32::try_from(hint).unwrap();
    let tuple = match gamma2 {
        GAMMA2_44 => {
            let tuple = hint_tuple_for::<NATIVE_GAMMA2_44>(w, hint).unwrap();
            assert_eq!(hint_tuple(w, hint).unwrap(), tuple);
            tuple
        }
        GAMMA2_65 => hint_tuple_for::<NATIVE_GAMMA2_65>(w, hint).unwrap(),
        other => panic!("unsupported FIPS 204 gamma2: {other}"),
    };
    (
        [tuple.low, tuple.sign, tuple.step, tuple.wrap].map(i64::from),
        i64::from(tuple.high),
    )
}

/// The integer that the module congruence reads from the cells.
fn lift(gamma2: i64, [low, sign, step, wrap]: [i64; 4], high: i64) -> i64 {
    let alpha = 2 * gamma2;
    alpha * (high - step) + gamma2 * sign + low - wrap + 1 - gamma2
}

#[test]
fn the_constants_are_those_of_the_parameter_set() {
    assert_eq!(i64::from(Q), MODULUS);
    for (set, gamma2, high_parts) in [
        (ParameterSet::MlDsa44, GAMMA2_44, 44),
        (ParameterSet::MlDsa65, GAMMA2_65, 16),
        (ParameterSet::MlDsa87, GAMMA2_65, 16),
    ] {
        let params = set.params();
        let alpha = 2 * gamma2;
        assert_eq!(i64::from(params.gamma2()), gamma2, "{}", set.name());
        assert_eq!((MODULUS - 1) % alpha, 0, "{}", set.name());
        assert_eq!((MODULUS - 1) / alpha, high_parts, "{}", set.name());
    }
}

/// The ten literal cases of the batch writer's tests of degenerate records:
/// the residue at which Decompose returns the low part `-gamma2`, its two
/// neighbours and the residue 0, each without and with a hint, and the
/// residue 1 of a plain record without and with a hint. The expected cells
/// are those tests' literals; the expected high part is computed here by
/// Algorithm 40.
#[test]
fn the_ten_degenerate_cases_are_the_standards() {
    let corner = MODULUS - GAMMA2_44;
    // (w, hint, [L, s, delta, e], w1)
    let cases = [
        (corner - 1, 0, [GAMMA2_44 - 1, 1, 0, 0], 43),
        (corner - 1, 1, [GAMMA2_44 - 1, 1, 1, 1], 0),
        (corner, 0, [0, 0, 0, 1], 0),
        (corner, 1, [0, 0, -1, 0], 43),
        (corner + 1, 0, [0, 0, 0, 0], 0),
        (corner + 1, 1, [0, 0, -1, -1], 43),
        (0, 0, [GAMMA2_44 - 1, 0, 0, 0], 0),
        (0, 1, [GAMMA2_44 - 1, 0, -1, -1], 43),
        (1, 0, [0, 1, 0, 0], 0),
        (1, 1, [0, 1, 1, 0], 1),
    ];
    // Decompose at the four residues, by Algorithm 36: the corner is the
    // one residue of line 3 with the low part -gamma2.
    assert_eq!(decompose(GAMMA2_44, corner - 1), (43, GAMMA2_44));
    assert_eq!(decompose(GAMMA2_44, corner), (0, -GAMMA2_44));
    assert_eq!(decompose(GAMMA2_44, corner + 1), (0, 1 - GAMMA2_44));
    assert_eq!(decompose(GAMMA2_44, 0), (0, 0));
    assert_eq!(decompose(GAMMA2_44, 1), (0, 1));
    for (w, hint, expected, high) in cases {
        assert_eq!(use_hint(GAMMA2_44, hint, w), high, "UseHint({hint}, {w})");
        assert_eq!(
            cells(GAMMA2_44, w, hint),
            (expected, high),
            "tuple of ({w}, {hint})"
        );
        assert_eq!(
            lift(GAMMA2_44, expected, high).rem_euclid(MODULUS),
            w,
            "lift of ({w}, {hint})"
        );
    }
}

/// Every residue of `[0, q)` with both hint bits, for both FIPS 204 values of
/// `gamma2` (16,760,834 cases each): the tuple's high part is Algorithm 40's
/// output, its integer is congruent to the residue, the hint is `delta^2`, and
/// away from the corner residue the sign and the low part are those of
/// Algorithm 36's low part.
#[test]
fn every_residue_and_hint_bit_agrees_with_the_standard() {
    for gamma2 in [GAMMA2_44, GAMMA2_65] {
        let mut cases = 0_u64;
        for w in 0..MODULUS {
            let (_, low) = decompose(gamma2, w);
            for hint in [0, 1] {
                let (tuple, high) = cells(gamma2, w, hint);
                assert_eq!(
                    high,
                    use_hint(gamma2, hint, w),
                    "UseHint({hint}, {w}) for gamma2={gamma2}"
                );
                assert_eq!(
                    lift(gamma2, tuple, high).rem_euclid(MODULUS),
                    w,
                    "lift at {w} for gamma2={gamma2}"
                );
                let [shifted, sign, step, _] = tuple;
                assert_eq!(step * step, hint, "hint at {w} for gamma2={gamma2}");
                if low > -gamma2 {
                    assert_eq!(sign, i64::from(low > 0), "sign at {w} for gamma2={gamma2}");
                    assert_eq!(
                        gamma2 * sign + shifted + 1 - gamma2,
                        low,
                        "low part at {w} for gamma2={gamma2}"
                    );
                } else {
                    assert_eq!(
                        w,
                        MODULUS - gamma2,
                        "the corner is one residue for gamma2={gamma2}"
                    );
                }
                cases += 1;
            }
        }
        assert_eq!(cases, 16_760_834);
    }
}
