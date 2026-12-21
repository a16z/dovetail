//! Reduction arithmetic over `q = 8380417`.
//!
//! Coefficients live in `i32`; products in `i64`. The Montgomery domain
//! uses `R = 2^32`. All functions here are branch-free: coefficient
//! values are secret during signing, so no secret-dependent branches or
//! table indices are permitted in this module.

use crate::params::Q;

/// `q` as `i32` for coefficient arithmetic.
pub const QI: i32 = Q as i32;

/// `q^{-1} mod 2^32`:
/// `q * QINV == 1 mod 2^32` with this constant chosen so that
/// `montgomery_reduce` computes `a * R^{-1} mod q`.
pub const QINV: i32 = 58_728_449; // q^{-1} mod 2^32, as i32 wrap

/// Montgomery reduction: for `|a| <= 2^31 * q`, returns
/// `t == a * 2^{-32} mod q` with `|t| < 2q`.
#[inline]
pub const fn montgomery_reduce(a: i64) -> i32 {
    let t = (a as i32).wrapping_mul(QINV);
    ((a - (t as i64) * (QI as i64)) >> 32) as i32
}

/// Reduce `a` to `r == a mod q` with `-6283009 <= r <= 6283007`,
/// for `|a| <= 2^31 - 2^22 - 1`.
#[inline]
#[must_use]
pub const fn reduce32(a: i32) -> i32 {
    let t = (a + (1 << 22)) >> 23;
    a - t * QI
}

/// Add `q` if `a` is negative (branch-free).
#[inline]
pub const fn caddq(a: i32) -> i32 {
    a + ((a >> 31) & QI)
}

/// Canonical representative in `[0, q)`, for `|a| <= 2^31 - 2^22 - 1`.
#[inline]
#[must_use]
pub const fn freeze(a: i32) -> i32 {
    caddq(reduce32(a))
}

/// Map a canonical `[0, q)` value to the centered representative in
/// `[-(q-1)/2, (q-1)/2]` (branch-free).
#[inline]
#[must_use]
pub const fn center(a: i32) -> i32 {
    // a - q if a > (q-1)/2
    a - (QI & (((QI - 1) / 2 - a) >> 31))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qinv_is_q_inverse_mod_2_32() {
        assert_eq!((QI as u32).wrapping_mul(QINV as u32), 1u32);
    }

    #[test]
    fn montgomery_reduce_matches_definition() {
        // t = a * 2^-32 mod q, checked against i128 arithmetic.
        let inv_r = mod_pow(2, u64::from(Q) - 2, u64::from(Q)); // 2^-1 mod q
        let inv_r32 = mod_pow(inv_r, 32, u64::from(Q)); // 2^-32 mod q
        let cases: [i64; 8] = [
            0,
            1,
            -1,
            i64::from(QI) - 1,
            -i64::from(QI) + 1,
            (1i64 << 40) + 12345,
            -(1i64 << 40) - 98765,
            i64::from(QI) * ((1i64 << 31) - 1),
        ];
        for &a in &cases {
            let t = montgomery_reduce(a);
            assert!(i64::from(t).abs() < 2 * i64::from(QI), "range for {a}");
            let want = ((a % i64::from(QI)) * inv_r32 as i64).rem_euclid(i64::from(QI));
            assert_eq!(
                i64::from(t).rem_euclid(i64::from(QI)),
                want,
                "value for {a}"
            );
        }
    }

    #[test]
    fn reduce32_and_freeze_ranges() {
        let cases = [
            i32::MIN / 2,
            -QI,
            -1,
            0,
            1,
            QI - 1,
            QI,
            2 * QI,
            i32::MAX / 2,
        ];
        for &a in &cases {
            let r = reduce32(a);
            assert_eq!(
                i64::from(r).rem_euclid(i64::from(QI)),
                i64::from(a).rem_euclid(i64::from(QI))
            );
            let f = freeze(a);
            assert!((0..QI).contains(&f), "freeze range for {a}: {f}");
            assert_eq!(
                i64::from(f) % i64::from(QI),
                i64::from(a).rem_euclid(i64::from(QI))
            );
        }
    }

    #[test]
    fn center_is_centered_and_congruent() {
        for a in [0, 1, (QI - 1) / 2, (QI - 1) / 2 + 1, QI - 1] {
            let c = center(a);
            assert!((-(QI - 1) / 2..=(QI - 1) / 2).contains(&c), "{a} -> {c}");
            assert_eq!(i64::from(c).rem_euclid(i64::from(QI)), i64::from(a));
        }
    }

    pub(crate) fn mod_pow(mut b: u64, mut e: u64, m: u64) -> u64 {
        let mut acc = 1u64;
        b %= m;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * b % m;
            }
            b = b * b % m;
            e >>= 1;
        }
        acc
    }
}
