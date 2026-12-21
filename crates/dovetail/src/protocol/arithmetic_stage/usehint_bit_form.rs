#[cfg(feature = "prover")]
use super::test_support::CELLS;
#[cfg(feature = "prover")]
use super::wide_reference::zero_batch;
use super::wide_reference::{lift, weights_input};
use super::{compute_kappa_for, eval_combined_summand, ColumnWeights, Ext2, Fp, Q};
use crate::bit_table::layout::L_BIT_WEIGHTS;
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
use dovetail_mldsa_arith::extension::Ext6;
use jolt_field::Ring;

const MODULUS: i64 = Q as i64;

// Keep the FIPS reference independent of the engine's gamma2 and gate constants.
// Only the six-plane encoding needs a separate high-part range gate.
trait BitForm<const N: usize>: ParamSet {
    const PARTS: i64;
    const G2: i64 = (MODULUS - 1) / (2 * Self::PARTS);
    fn range_gate(_: [i64; N]) -> i64 {
        0
    }
}

impl BitForm<6> for MlDsa44 {
    const PARTS: i64 = 44;

    fn range_gate([_, _, b2, b3, b4, b5]: [i64; 6]) -> i64 {
        b5 * (b4 + b3 * b2)
    }
}

impl BitForm<4> for MlDsa65 {
    const PARTS: i64 = 16;
}

impl BitForm<4> for MlDsa87 {
    const PARTS: i64 = 16;
}

struct Pattern<const N: usize> {
    s: i64,
    h: i64,
    e: i64,
    w1: i64,
    bits: [i64; N],
}

impl<const N: usize> Pattern<N> {
    fn decode(pattern: i64) -> Self {
        Self {
            s: (pattern >> (N + 2)) & 1,
            h: (pattern >> (N + 1)) & 1,
            e: (pattern >> N) & 1,
            w1: pattern & ((1 << N) - 1),
            bits: core::array::from_fn(|i| (pattern >> i) & 1),
        }
    }

    // Return (y_circ at L = 0, u1, u2). Only y_circ depends on L, with slope one.
    fn terms<P: BitForm<N>>(&self) -> (i64, i64, i64) {
        const { assert!(N == P::HIGH_PLANES) };
        let delta = self.h * (2 * self.s - 1);
        let wrap = self.e * (1 - 2 * self.h * (1 - self.s));
        assert_ne!((delta, wrap), (-1, 1));
        let y0 = 2 * P::G2 * (self.w1 - delta) + P::G2 * self.s - wrap;
        let u1 = P::range_gate(self.bits);
        let u2 = self.e * (self.w1 - (P::PARTS - 1) * self.h * (1 - self.s));
        (y0, u1, u2)
    }

    fn evaluator<P: BitForm<N>>(&self) -> impl Fn(i64, i64, i64, i64) -> Ext2 + '_ {
        let bits = self.bits.map(lift);
        move |low, wy, sigma, mix| {
            eval_combined_summand::<P, N>(
                lift(0),
                lift(low),
                lift(self.s),
                lift(self.h),
                lift(self.e),
                bits,
                lift(0),
                lift(wy),
                lift(1),
                lift(sigma),
                lift(mix),
            )
        }
    }
}

#[test]
fn summand_is_the_integer_bit_form() {
    // The summand takes L by value. The linear claim weights define its bit encoding.
    let mut weights: [u64; 17] = core::array::from_fn(|i| 1 << i);
    weights[16] = 29_696;
    assert_eq!(L_BIT_WEIGHTS, weights);
    assert_eq!(MlDsa44::L_BIT_WEIGHTS, weights);
    let g = MlDsa44::G2;

    // Kappa supplies the constant outside the summand. The transposed transform
    // of 256 ones has only the constant coefficient (256), scaled by two in the lifted
    // weights, so that the lifted and the response weights differ.
    let columns = ColumnWeights::new(&[Ext6::ONE; 256], [Ext6::from_base(2), Ext6::ZERO]);
    let mut row = [lift(0); 6];
    row[0] = lift(1);
    assert_eq!(
        compute_kappa_for::<MlDsa44>(&columns, &row),
        lift(512 * (1 - g))
    );
    check_bit_form::<MlDsa44, 6>();
}

#[test]
fn summand_matches_other_integer_bit_forms() {
    check_bit_form::<MlDsa65, 4>();
    check_bit_form::<MlDsa87, 4>();
}

fn check_bit_form<P: BitForm<N>, const N: usize>() {
    let g = P::G2;
    for pattern in 0..1 << (N + 3) {
        let p = Pattern::<N>::decode(pattern);
        let (y0, u1, u2) = p.terms::<P>();
        let eval = p.evaluator::<P>();
        for low in [0, 1, g - 1] {
            assert_eq!(eval(low, 1, 0, 0), lift(y0 + low), "({pattern}, {low})");
            assert_eq!(eval(low, 0, 0, 1), lift(u1), "({pattern}, {low})");
            assert_eq!(eval(low, 0, 1, 1), lift(u1 + u2), "({pattern}, {low})");
        }
    }
}

// FIPS 204 Algorithms 36 and 40, specialized to canonical residues.
fn fips_use_hint<P: BitForm<N>, const N: usize>(h: i64, w: i64) -> i64 {
    let alpha = 2 * P::G2;
    let mut low = w % alpha;
    if low > P::G2 {
        low -= alpha;
    }
    let high = if w - low == MODULUS - 1 {
        low -= 1;
        0
    } else {
        (w - low) / alpha
    };
    match (h, low > 0) {
        (0, _) => high,
        (_, true) => (high + 1) % P::PARTS,
        (_, false) => (high - 1).rem_euclid(P::PARTS),
    }
}

type Boundary = ([i64; 5], i64, i64, i64, i64);

fn check_assignments<P: BitForm<N>, const N: usize>(
    lows: impl Iterator<Item = i64> + Clone,
    boundary: Boundary,
    mut check_pattern: impl FnMut(&Pattern<N>, i64, i64, i64),
    mut mark_agreement: impl FnMut(i64, i64),
) -> usize {
    let mut admitted = 0;
    let mut disagreements = 0;
    let mut disagreements_without_u2 = 0;
    for pattern in 0..1 << (N + 3) {
        let p = Pattern::decode(pattern);
        let (y0, u1, u2) = p.terms::<P>();
        check_pattern(&p, y0, u1, u2);
        // The six-plane test also counts disagreements with the U2 gate removed.
        // Four-plane tests can discard a failed gate before scanning the lows.
        if u1 != 0 || (N == 4 && u2 != 0) {
            continue;
        }
        for low in lows.clone() {
            let y = y0 + low + 1 - P::G2;
            let w = y.rem_euclid(MODULUS);
            let expected = fips_use_hint::<P, N>(p.h, w);
            if N == 6 && p.w1 != expected {
                disagreements_without_u2 += 1;
            }
            if u2 != 0 {
                continue;
            }
            admitted += 1;
            if p.w1 == expected {
                mark_agreement(p.h, w);
            } else {
                let tuple = [p.s, p.h, p.e, low, p.w1];
                assert_eq!(
                    (tuple, y, w, expected, fips_use_hint::<P, N>(0, w)),
                    boundary
                );
                disagreements += 1;
            }
        }
    }
    assert_eq!(disagreements, 1);
    if N == 6 {
        assert!(disagreements_without_u2 > 1);
    }
    admitted
}

fn check_44_assignments(
    lows: impl Iterator<Item = i64> + Clone,
    mark_agreement: impl FnMut(i64, i64),
) -> usize {
    let boundary = ([1, 1, 0, 95_231, 0], -95_232, 8_285_185, 43, 0);
    check_assignments::<MlDsa44, 6>(lows, boundary, |_, _, _, _| {}, mark_agreement)
}

#[test]
fn bit_form_admits_use_hint_except_one_boundary_assignment_sampled() {
    let lows = (0..MlDsa44::G2)
        .step_by(31)
        .chain([1, MlDsa44::G2 - 2, MlDsa44::G2 - 1]);
    assert_eq!(check_44_assignments(lows, |_, _| {}), 180 * 3_075);
}

#[test]
#[ignore = "17,141,760 admitted assignments plus the control, slower in debug"]
fn bit_form_admits_use_hint_except_one_boundary_assignment_exhaustive() {
    let pairs = (2 * MODULUS) as usize;
    let mut seen = vec![0_u8; pairs.div_ceil(8)];
    let admitted = check_44_assignments(0..MlDsa44::G2, |h, w| {
        let i = (h * MODULUS + w) as usize;
        seen[i / 8] |= 1 << (i % 8);
    });
    assert_eq!(admitted, 17_141_760);
    for i in 0..pairs {
        let h = i / MODULUS as usize;
        let w = i % MODULUS as usize;
        assert_ne!(seen[i / 8] & (1 << (i % 8)), 0, "uncovered ({h}, {w})");
    }
}

#[test]
fn kappa_shifts_only_live_lifted_blocks() {
    fn check<P: ParamSet>() {
        let low = weights_input();
        let pair = [Ext6::from_base(2), Ext6::from_base(3)];
        let columns = ColumnWeights::for_params(P::SET.params(), &low, pair);
        let raw = ColumnWeights::new(&low, pair);
        let rows = i64::try_from(P::SET.params().k()).expect("at most eight rows");
        for u in 0..6 {
            let coord = i64::try_from(u + 1).expect("coordinate tag at most six");
            let mut selector = [lift(0); 6];
            selector[u] = lift(1);
            // The constant slot table transposes to a single coefficient of 256 per block.
            let prefix = 256 * coord * rows * (rows + 1);
            assert_eq!(
                compute_kappa_for::<P>(&columns, &selector),
                lift(-261_887 * prefix)
            );
            let offset = super::quotient_and_residue_offset(&selector);
            assert_eq!(offset, lift(143_974_467_771_564_032));
            let unprojected = compute_kappa_for::<P>(&raw, &selector);
            assert_eq!(unprojected, lift(-261_887 * 256 * coord * 72));
            if rows == 6 {
                assert_ne!(unprojected, compute_kappa_for::<P>(&columns, &selector));
            }
        }
        #[cfg(feature = "prover")]
        {
            let batch = zero_batch(1);
            let row = batch
                .as_ref()
                .project_record::<P, CELLS>(0)
                .expect("valid zero tuple");
            let live = P::SET.params().k() * 256;
            let y = row.lifted::<P, 261_888>();
            assert!(y[..live].iter().all(|&v| v == -261_887));
            assert!(y[live..].iter().all(|&v| v == 0));
        }
    }

    check::<MlDsa65>();
    check::<MlDsa87>();
}

#[test]
fn wide_summand_admits_one_fips_boundary_disagreement() {
    check_wide_summand::<MlDsa65>();
    check_wide_summand::<MlDsa87>();
}

fn check_wide_summand<P: BitForm<4>>() {
    // The gate is independent of low. The lifted residue increases by one with low.
    // Check the actual field gate once per pattern, then exhaust the entire low interval.
    let mass = if P::SET.params().l() == 5 {
        5 * 524_091
    } else {
        -23 * 524_167
    };
    assert_eq!(super::response_shift::<P>(&[2, 3, 4].map(lift)), lift(mass));
    let q = MODULUS;
    let g = P::G2;
    let pairs = usize::try_from(2 * q).expect("two hints times q fits usize");
    let mut covered = vec![false; pairs];
    let exception = ([1, 1, 0, 261_887, 0], -261_888, 8_118_529, 15, 0);
    let admitted = check_assignments::<P, 4>(
        0..g,
        exception,
        |p, y0, u1, u2| {
            let eval = p.evaluator::<P>();
            assert_eq!(eval(0, 0, 0, 1), lift(u1));
            assert_eq!(eval(0, 0, 1, 1), lift(u2));
            for low in [0, 1, g - 1] {
                assert_eq!(eval(low, 1, 0, 0), lift(y0 + low));
            }
        },
        |h, residue| {
            let index = usize::try_from(h * q + residue).expect("index below twice q");
            covered[index] = true;
        },
    );
    assert_eq!(admitted, 17_808_384);
    assert!(covered.into_iter().all(|seen| seen));

    // Separate extensions off the cube. Here w=28, delta=9, wrap=35 and U2=365.
    let z = Ext2::new(Fp::from_u64(7), Fp::from_u64(11));
    let value = eval_combined_summand::<P, _>(
        z,
        lift(13),
        lift(2),
        lift(3),
        lift(5),
        [2, -1, 3, 2].map(lift),
        lift(17),
        lift(19),
        lift(23),
        lift(29),
        lift(31),
    );
    let weighted = 19 * (40 * g - 22) + 31 * 23 * 29 * 365;
    assert_eq!(value, lift(17) * z + lift(weighted));
}
