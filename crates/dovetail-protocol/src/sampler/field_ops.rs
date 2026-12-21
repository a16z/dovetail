//! Scalar operations for sampler points in low-bit-first order.

use dovetail_proof::field::{Ext2, Fp};
use jolt_field::{ExtField, One, Ring, Zero};

/// Lift a signed 64-bit integer into `Ext2`.
#[inline]
#[must_use]
pub fn ext_i64(value: i64) -> Ext2 {
    Ext2::lift_base(Fp::from_i64(value))
}

/// `(1 - r)(1 - x) + r x`.
#[inline]
#[must_use]
pub fn eq_one(r: Ext2, x: Ext2) -> Ext2 {
    let rx = r * x;
    Ext2::one() - r - x + rx + rx
}

/// Product of `eq_one` over two points of the same length.
#[must_use]
pub fn eq_point(left: &[Ext2], right: &[Ext2]) -> Ext2 {
    debug_assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .fold(Ext2::one(), |acc, (&l, &r)| acc * eq_one(l, r))
}

/// Multilinear extension of `[x < y]` in both arguments, LSB first.
#[must_use]
pub fn lt_point(x: &[Ext2], y: &[Ext2]) -> Ext2 {
    debug_assert_eq!(x.len(), y.len());
    let mut prefix = Ext2::one();
    let mut sum = Ext2::zero();
    for k in (0..x.len()).rev() {
        sum += prefix * (Ext2::one() - x[k]) * y[k];
        prefix *= eq_one(x[k], y[k]);
    }
    sum
}
