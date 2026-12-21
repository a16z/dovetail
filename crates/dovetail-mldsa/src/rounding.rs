//! FIPS 204 rounding: `Power2Round`, `Decompose`, `MakeHint`,
//! `UseHint`.
//!
//! `UseHint` branches on public verification data. A literal FIPS oracle, with
//! its natural branches, lives under `#[cfg(test)]`; equality is
//! checked exhaustively over all of `Z_q` for both `gamma2` values.

#[cfg(any(test, feature = "signing"))]
use crate::params::D_DROPPED_BITS;
use crate::params::Q;
use crate::reduce::QI;

/// `gamma2` for ML-DSA-44.
pub const GAMMA2_88: i32 = ((Q - 1) / 88) as i32;
/// `gamma2` for ML-DSA-65 and ML-DSA-87.
pub const GAMMA2_32: i32 = ((Q - 1) / 32) as i32;

/// `Power2Round(r)`: `r = r1 * 2^d + r0` with `r0` centered in
/// `(-2^{d-1}, 2^{d-1}]`. Input canonical `[0, q)`.
#[inline]
#[cfg(any(test, feature = "signing"))]
pub const fn power2round(r: i32) -> (i32, i32) {
    let d = D_DROPPED_BITS;
    let r1 = (r + (1 << (d - 1)) - 1) >> d;
    (r1, r - (r1 << d))
}

/// Branch-free `Decompose(r)` with a compile-time `gamma2`, so the
/// divisions become multiply-shift sequences instead of runtime `div`.
/// Input canonical `[0, q)`; returns `(r1, r0)` with `r1` in `[0, m)`
/// and `r0` centered, including the `q - 1` wraparound case.
#[inline]
pub fn decompose_const<const GAMMA2: i32>(r: i32) -> (i32, i32) {
    let alpha = 2 * GAMMA2;
    let m = (QI - 1) / alpha;

    // r0 = r mod+- alpha, branch-free (const divisor: mul-shift codegen).
    let t = r % alpha;
    let over = (GAMMA2 - t) >> 31; // -1 iff t > gamma2
    let r0 = t - (over & alpha);

    let r1 = (r - r0) / alpha; // exact division, in [0, m]

    // Edge: r - r0 == q - 1 iff r1 == m; then r1 <- 0, r0 <- r0 - 1.
    let neq = ((r1 - m) | (m - r1)) >> 31; // -1 iff r1 != m
    (r1 & neq, r0 + !neq)
}

/// `MakeHint(z, r) = [HighBits(r) != HighBits(r + z)]`, the literal
/// FIPS 204 definition, compile-time `gamma2`. `z` is passed as a
/// canonical representative of the perturbation; `r` canonical.
/// Returns 0 or 1, branch-free.
#[inline]
#[cfg(any(test, feature = "signing"))]
pub fn make_hint_const<const GAMMA2: i32>(z: i32, r: i32) -> i32 {
    let v1 = decompose_const::<GAMMA2>(r).0;
    let sum = {
        // canonical (r + z) mod q for r, z in [0, q)
        let s = r + z - QI;
        s + ((s >> 31) & QI)
    };
    let w1 = decompose_const::<GAMMA2>(sum).0;
    let neq = ((v1 - w1) | (w1 - v1)) >> 31; // -1 iff differ
    neq & 1
}

/// `UseHint(h, r)` with compile-time `gamma2`.
#[inline]
pub fn use_hint_const<const GAMMA2: i32>(h: i32, r: i32) -> i32 {
    let m = crate::params::high_bits_modulus(GAMMA2 as u32) as i32;
    let (r1, r0) = decompose_const::<GAMMA2>(r);
    if h == 0 {
        return r1;
    }
    if r0 > 0 {
        (r1 + 1) % m
    } else {
        (r1 - 1).rem_euclid(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Runtime-`gamma2` wrapper; dispatches once to the const kernels.
    #[inline]
    pub fn decompose(gamma2: i32, r: i32) -> (i32, i32) {
        debug_assert!(gamma2 == GAMMA2_88 || gamma2 == GAMMA2_32);
        if gamma2 == GAMMA2_32 {
            decompose_const::<GAMMA2_32>(r)
        } else {
            decompose_const::<GAMMA2_88>(r)
        }
    }

    /// `HighBits(r)`.
    #[inline]
    pub fn highbits(gamma2: i32, r: i32) -> i32 {
        decompose(gamma2, r).0
    }

    /// Runtime-`gamma2` wrapper for [`make_hint_const`].
    #[inline]
    pub fn make_hint(gamma2: i32, z: i32, r: i32) -> i32 {
        if gamma2 == GAMMA2_32 {
            make_hint_const::<GAMMA2_32>(z, r)
        } else {
            make_hint_const::<GAMMA2_88>(z, r)
        }
    }

    /// Runtime-`gamma2` wrapper for [`use_hint_const`].
    #[inline]
    pub fn use_hint(gamma2: i32, h: i32, r: i32) -> i32 {
        if gamma2 == GAMMA2_32 {
            use_hint_const::<GAMMA2_32>(h, r)
        } else {
            use_hint_const::<GAMMA2_88>(h, r)
        }
    }

    /// Literal FIPS 204 Decompose, branches and all.
    fn decompose_spec(gamma2: i32, r: i32) -> (i32, i32) {
        let alpha = 2 * gamma2;
        let mut r0 = r % alpha;
        if r0 > alpha / 2 {
            r0 -= alpha;
        }
        if r - r0 == QI - 1 {
            (0, r0 - 1)
        } else {
            ((r - r0) / alpha, r0)
        }
    }

    #[test]
    fn power2round_exhaustive() {
        let d = D_DROPPED_BITS;
        let half = 1i32 << (d - 1);
        for r in 0..QI {
            let (r1, r0) = power2round(r);
            assert_eq!(r1 * (1 << d) + r0, r);
            assert!(r0 > -half && r0 <= half, "r={r} r0={r0}");
            assert!((0..=(QI - 1) >> d).contains(&r1));
        }
    }

    #[test]
    fn decompose_exhaustive_matches_spec_both_gamma2() {
        for &g2 in &[GAMMA2_88, GAMMA2_32] {
            let m = crate::params::high_bits_modulus(g2 as u32) as i32;
            for r in 0..QI {
                let got = decompose(g2, r);
                let want = decompose_spec(g2, r);
                assert_eq!(got, want, "g2={g2} r={r}");
                let (r1, r0) = got;
                assert!((0..m).contains(&r1), "r1 range: g2={g2} r={r}");
                // r1*alpha + r0 == r (mod q)
                let recon =
                    (i64::from(r1) * 2 * i64::from(g2) + i64::from(r0)).rem_euclid(i64::from(QI));
                assert_eq!(recon, i64::from(r), "recon: g2={g2} r={r}");
            }
        }
    }

    #[test]
    fn hint_lemma_boundary_sweep_and_random() {
        // Lemma: for |z| <= gamma2, use_hint(make_hint(z, r), r) ==
        // highbits(r + z). Dense sweep near every arc boundary plus
        // random bulk, both gamma2 values.
        let mut lcg = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            lcg = lcg.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            lcg
        };
        for &g2 in &[GAMMA2_88, GAMMA2_32] {
            let alpha = 2 * g2;
            let m = (QI - 1) / alpha;
            let mut cases: Vec<(i32, i32)> = Vec::new();
            // Boundaries of every arc, +-3 around, with extreme z.
            for arc in 0..=m {
                let b = (i64::from(arc) * i64::from(alpha) % i64::from(QI)) as i32;
                for dr in -3..=3 {
                    let r = (b + dr).rem_euclid(QI);
                    for &z in &[-g2, -g2 + 1, -1, 0, 1, g2 - 1, g2] {
                        cases.push((r, z));
                    }
                }
            }
            for _ in 0..200_000 {
                let r = (next() % u64::from(Q)) as i32;
                let z = (next() % (2 * g2 as u64 + 1)) as i32 - g2;
                cases.push((r, z));
            }
            for (r, z) in cases {
                let zc = z.rem_euclid(QI); // canonical representative
                let h = make_hint(g2, zc, r);
                assert!(h == 0 || h == 1);
                let sum = ((i64::from(r) + i64::from(z)).rem_euclid(i64::from(QI))) as i32;
                assert_eq!(use_hint(g2, h, r), highbits(g2, sum), "g2={g2} r={r} z={z}");
            }
        }
    }

    #[test]
    fn use_hint_stays_in_range_for_all_inputs() {
        // Even for adversarial (r, h): output must be in [0, m).
        for &g2 in &[GAMMA2_88, GAMMA2_32] {
            let m = crate::params::high_bits_modulus(g2 as u32) as i32;
            for r in (0..QI).step_by(997) {
                for h in [0, 1] {
                    let v = use_hint(g2, h, r);
                    assert!((0..m).contains(&v), "g2={g2} r={r} h={h}");
                }
            }
        }
    }
}
