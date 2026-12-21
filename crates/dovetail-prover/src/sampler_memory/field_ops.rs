//! Field, multilinear-equality, prefix-indicator, and Vandermonde
//! interpolation utilities over `Fp` (`2^64 - 59`) and `Ext2 = Fp[u]/(u^2 - 2)`.

use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};
use dovetail_proof::field::{Ext2, Fp};
use dovetail_proof::sumcheck::UnivariatePoly;
use jolt_field::{ExtField, Field, One, Ring, Unreduced, Zero};
#[cfg(not(target_arch = "aarch64"))]
use jolt_field::{Packed, TwoNr, WithPacking};

/// Multiply an `Ext2` value by a small signed integer without extension-by-extension
/// multiplication.
#[inline]
#[must_use]
pub fn scale_i64(value: Ext2, by: i64) -> Ext2 {
    match by {
        0 => Ext2::zero(),
        1 => value,
        -1 => -value,
        2 => value + value,
        -2 => -(value + value),
        other => value.mul_base(Fp::from_i64(other)),
    }
}

/// Write `eq(point, x)` into `out[..1 << point.len()]` without allocating.
pub fn eq_table_into(point: &[Ext2], out: &mut [Ext2]) {
    let target = 1_usize << point.len();
    debug_assert!(out.len() >= target);
    out[0] = Ext2::one();
    let mut len = 1_usize;
    for &r in point {
        for i in (0..len).rev() {
            let value = out[i];
            let high = value * r;
            out[i + len] = high;
            out[i] = value - high;
        }
        len *= 2;
    }
}

/// Write `LT(x, point) = sum_{y > x} eq(point, y)` into `out[..1 << point.len()]`
/// without allocating.
pub fn lt_table_into(point: &[Ext2], out: &mut [Ext2]) {
    let len = 1_usize << point.len();
    eq_table_into(point, out);
    let mut suffix = Ext2::zero();
    for i in (0..len).rev() {
        let cur = out[i];
        out[i] = suffix;
        suffix += cur;
    }
}

/// Fold `slice[0..2 * half]` into `slice[0..half]` in place, returning `half`.
#[inline]
pub fn fold_in_place(slice: &mut [Ext2], r: Ext2) -> usize {
    let half = slice.len() / 2;
    for i in 0..half {
        let lo = slice[2 * i];
        let hi = slice[2 * i + 1];
        slice[i] = lo + r * (hi - lo);
    }
    half
}

/// Precomputed base-field Vandermonde inverse mapping evaluations at
/// `0, 1, ..., degree` to monomial coefficients `[c_0, c_1, ..., c_degree]`.
#[derive(Clone, Debug)]
pub struct Interpolator {
    degree: usize,
    /// Row `m` holds the base-field weights for monomial `X^m` across nodes `0..=degree`.
    matrix: Vec<Vec<Fp>>,
}

impl Interpolator {
    /// Build the exact interpolation matrix for nodes `0, 1, ..., degree`.
    #[must_use]
    pub fn new(degree: usize) -> Self {
        let points = degree + 1;
        let mut matrix = vec![vec![Fp::zero(); points]; points];
        for k in 0..points {
            // Build numerator poly prod_{j != k} (X - j) and denominator prod_{j != k} (k - j).
            let mut poly = vec![Fp::zero(); points];
            poly[0] = Fp::one();
            let mut denom = Fp::one();
            let k_fp = Fp::from_u64(k as u64);
            let mut deg_so_far = 0;
            for j in 0..points {
                if j == k {
                    continue;
                }
                let j_fp = Fp::from_u64(j as u64);
                denom *= k_fp - j_fp;
                for m in (1..=deg_so_far + 1).rev() {
                    poly[m] = poly[m - 1] - poly[m] * j_fp;
                }
                poly[0] = -poly[0] * j_fp;
                deg_so_far += 1;
            }
            let inv_denom = denom
                .inverse()
                .expect("distinct small nodes have invertible Vandermonde denominator");
            for (m, &coeff) in poly.iter().enumerate() {
                matrix[m][k] = coeff * inv_denom;
            }
        }
        Self { degree, matrix }
    }

    /// Convert evaluations `[g(0), g(1), ..., g(degree)]` into `UnivariatePoly<Ext2>`.
    #[must_use]
    pub fn to_poly(&self, evals: &[Ext2]) -> UnivariatePoly<Ext2> {
        debug_assert_eq!(evals.len(), self.degree + 1);
        let mut coeffs = Vec::with_capacity(self.degree + 1);
        for row in &self.matrix {
            let mut acc = Ext2::zero();
            for (&w, &y) in row.iter().zip(evals) {
                acc += y.mul_base(w);
            }
            coeffs.push(acc);
        }
        UnivariatePoly::new(coeffs)
    }
}

// NEON multiplies packed Fp64 values one lane at a time. Keep each
// evaluation in its scalar extension representation throughout instead.
#[cfg(target_arch = "aarch64")]
type SimdExt2 = Ext2;
#[cfg(target_arch = "aarch64")]
type PackedFp = Fp;
#[cfg(target_arch = "aarch64")]
const SIMD_WIDTH: usize = 1;

#[cfg(not(target_arch = "aarch64"))]
use packed::{PackedFp, SimdExt2, SIMD_WIDTH};

#[cfg(not(target_arch = "aarch64"))]
mod packed {
    use super::{
        Add, AddAssign, Ext2, Fp, Mul, Neg, Packed, Sub, SubAssign, TwoNr, WithPacking, Zero,
    };
    /// Target SIMD packing for the base field `Fp`.
    pub type PackedFp = <Fp as WithPacking>::Packing;
    /// Number of `Fp` / `Ext2` lanes per SIMD vector (`8` on AVX-512, `4` on AVX2, `1` scalar).
    pub const SIMD_WIDTH: usize = PackedFp::WIDTH;
    /// `SIMD_WIDTH` parallel `Ext2` elements stored in transposed `(c0, c1)` SIMD vectors.
    #[derive(Clone, Copy)]
    pub(super) struct SimdExt2(pub(super) PackedFp, pub(super) PackedFp);

    impl SimdExt2 {
        #[inline(always)]
        #[must_use]
        pub fn zero() -> Self {
            let z = PackedFp::broadcast(Fp::zero());
            Self(z, z)
        }

        #[inline(always)]
        #[must_use]
        pub fn splat(v: Ext2) -> Self {
            Self(PackedFp::broadcast(v.c0()), PackedFp::broadcast(v.c1()))
        }

        #[inline(always)]
        #[must_use]
        pub fn mul_base(self, rhs: PackedFp) -> Self {
            Self(self.0 * rhs, self.1 * rhs)
        }

        #[inline(always)]
        #[must_use]
        pub fn extract(&self, lane: usize) -> Ext2 {
            Ext2::new(self.0.extract(lane), self.1.extract(lane))
        }
    }

    impl Add for SimdExt2 {
        type Output = Self;
        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            Self(self.0 + rhs.0, self.1 + rhs.1)
        }
    }

    impl AddAssign for SimdExt2 {
        #[inline(always)]
        fn add_assign(&mut self, rhs: Self) {
            self.0 = self.0 + rhs.0;
            self.1 = self.1 + rhs.1;
        }
    }

    impl Sub for SimdExt2 {
        type Output = Self;
        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Self(self.0 - rhs.0, self.1 - rhs.1)
        }
    }

    impl SubAssign for SimdExt2 {
        #[inline(always)]
        fn sub_assign(&mut self, rhs: Self) {
            self.0 = self.0 - rhs.0;
            self.1 = self.1 - rhs.1;
        }
    }

    impl Neg for SimdExt2 {
        type Output = Self;
        #[inline(always)]
        fn neg(self) -> Self {
            let z = PackedFp::broadcast(Fp::zero());
            Self(z - self.0, z - self.1)
        }
    }

    impl Mul for SimdExt2 {
        type Output = Self;
        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            let (c0, c1) = PackedFp::ext2_mul::<TwoNr>(self.0, self.1, rhs.0, rhs.1);
            Self(c0, c1)
        }
    }
}

const EVAL6_CHUNKS: usize = 6_usize.div_ceil(SIMD_WIDTH);
const EVAL8_CHUNKS: usize = 8_usize.div_ceil(SIMD_WIDTH);

/// Batched multi-point evaluation vector over `N * SIMD_WIDTH` lanes.
#[derive(Clone, Copy)]
pub struct EvalVec<const N: usize>([SimdExt2; N]);

/// Six-point evaluation vector (`x = 0..6`) for inner degree <= 5/6 terms.
pub type Eval6 = EvalVec<EVAL6_CHUNKS>;
/// Pre-packed base-field 6-point vector for zero-conversion `mul_base` scaling.
pub type BaseEval6 = [PackedFp; EVAL6_CHUNKS];
/// Eight-point evaluation vector (`x = 0..8`) for degree <= 7 record rounds.
pub type Eval8 = EvalVec<EVAL8_CHUNKS>;

/// Pack six base-field scalars into `EVAL6_CHUNKS` SIMD vectors.
#[inline(always)]
#[must_use]
pub fn base_eval6_from_array(b: [Fp; 6]) -> BaseEval6 {
    #[cfg(target_arch = "aarch64")]
    {
        b
    }
    #[cfg(not(target_arch = "aarch64"))]
    core::array::from_fn(|k| {
        let base = k * SIMD_WIDTH;
        PackedFp::from_fn(|i| {
            let idx = base + i;
            if idx < 6 {
                b[idx]
            } else {
                Fp::zero()
            }
        })
    })
}

impl<const N: usize> EvalVec<N> {
    #[inline(always)]
    #[must_use]
    pub fn zero() -> Self {
        Self([SimdExt2::zero(); N])
    }

    #[inline(always)]
    #[must_use]
    pub fn splat(v: Ext2) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self([v; N])
        }
        #[cfg(not(target_arch = "aarch64"))]
        Self([SimdExt2::splat(v); N])
    }

    /// Multiply every lane by 64 via six doublings (zero multiplications).
    #[inline(always)]
    #[must_use]
    pub fn mul_64(mut self) -> Self {
        for _ in 0..6 {
            self = self + self;
        }
        self
    }

    #[inline(always)]
    #[must_use]
    pub fn mul_pieces(vals: &[Self; 4], count: usize) -> Self {
        match count {
            4 => (vals[0] * vals[1]) * (vals[2] * vals[3]),
            3 => (vals[0] * vals[1]) * vals[2],
            2 => vals[0] * vals[1],
            1 => vals[0],
            _ => Self::splat(Ext2::one()),
        }
    }
}

impl Eval6 {
    #[inline(always)]
    #[must_use]
    pub fn from_array6(v: [Ext2; 6]) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self(v)
        }
        #[cfg(not(target_arch = "aarch64"))]
        Self(core::array::from_fn(|k| {
            let base = k * SIMD_WIDTH;
            SimdExt2(
                PackedFp::from_fn(|i| {
                    let idx = base + i;
                    if idx < 6 {
                        v[idx].c0()
                    } else {
                        Fp::zero()
                    }
                }),
                PackedFp::from_fn(|i| {
                    let idx = base + i;
                    if idx < 6 {
                        v[idx].c1()
                    } else {
                        Fp::zero()
                    }
                }),
            )
        }))
    }

    #[inline(always)]
    #[must_use]
    #[allow(
        clippy::modulo_one,
        reason = "the lane width is one on targets without a vector kernel"
    )]
    pub fn to_array6(&self) -> [Ext2; 6] {
        #[cfg(target_arch = "aarch64")]
        {
            self.0
        }
        #[cfg(not(target_arch = "aarch64"))]
        core::array::from_fn(|idx| self.0[idx / SIMD_WIDTH].extract(idx % SIMD_WIDTH))
    }

    /// Build `[v0 + x * dv for x in 0..6]` using only 6 scalar additions.
    #[inline(always)]
    #[must_use]
    pub fn line6(v0: Ext2, dv: Ext2) -> Self {
        let d2 = dv + dv;
        let v1 = v0 + dv;
        let v2 = v0 + d2;
        let v3 = v1 + d2;
        let v4 = v2 + d2;
        let v5 = v3 + d2;
        Self::from_array6([v0, v1, v2, v3, v4, v5])
    }

    /// Build `[a0 + a1*x + a2*x^2 for x in 0..6]` using only 10 scalar additions.
    #[inline(always)]
    #[must_use]
    pub fn quad6(a0: Ext2, a1: Ext2, a2: Ext2) -> Self {
        let step2 = a2 + a2;
        let d0 = a1 + a2;
        let d1 = d0 + step2;
        let d2 = d1 + step2;
        let d3 = d2 + step2;
        let d4 = d3 + step2;
        let v1 = a0 + d0;
        let v2 = v1 + d1;
        let v3 = v2 + d2;
        let v4 = v3 + d3;
        let v5 = v4 + d4;
        Self::from_array6([a0, v1, v2, v3, v4, v5])
    }

    #[inline(always)]
    #[must_use]
    pub fn mul_base6(self, b: [Fp; 6]) -> Self {
        self.mul_base_prepacked(&base_eval6_from_array(b))
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn mul_base_prepacked(self, b: &BaseEval6) -> Self {
        Self(core::array::from_fn(|k| self.0[k].mul_base(b[k])))
    }
}

impl Eval8 {
    #[inline(always)]
    #[must_use]
    pub fn from_array8(v: [Ext2; 8]) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self(v)
        }
        #[cfg(not(target_arch = "aarch64"))]
        Self(core::array::from_fn(|k| {
            let base = k * SIMD_WIDTH;
            SimdExt2(
                PackedFp::from_fn(|i| {
                    let idx = base + i;
                    if idx < 8 {
                        v[idx].c0()
                    } else {
                        Fp::zero()
                    }
                }),
                PackedFp::from_fn(|i| {
                    let idx = base + i;
                    if idx < 8 {
                        v[idx].c1()
                    } else {
                        Fp::zero()
                    }
                }),
            )
        }))
    }

    #[inline(always)]
    #[must_use]
    #[allow(
        clippy::modulo_one,
        reason = "the lane width is one on targets without a vector kernel"
    )]
    pub fn to_array8(&self) -> [Ext2; 8] {
        #[cfg(target_arch = "aarch64")]
        {
            self.0
        }
        #[cfg(not(target_arch = "aarch64"))]
        core::array::from_fn(|idx| self.0[idx / SIMD_WIDTH].extract(idx % SIMD_WIDTH))
    }

    /// Build `[v0 + x * dv for x in 0..8]` using only 8 scalar additions.
    #[inline(always)]
    #[must_use]
    pub fn line8(v0: Ext2, dv: Ext2) -> Self {
        let d2 = dv + dv;
        let v1 = v0 + dv;
        let v2 = v0 + d2;
        let v3 = v1 + d2;
        let v4 = v2 + d2;
        let v5 = v3 + d2;
        let v6 = v4 + d2;
        let v7 = v5 + d2;
        Self::from_array8([v0, v1, v2, v3, v4, v5, v6, v7])
    }
}

impl<const N: usize> Add for EvalVec<N> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|k| self.0[k] + rhs.0[k]))
    }
}

impl<const N: usize> AddAssign for EvalVec<N> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        for k in 0..N {
            self.0[k] += rhs.0[k];
        }
    }
}

impl<const N: usize> Sub for EvalVec<N> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|k| self.0[k] - rhs.0[k]))
    }
}

impl<const N: usize> SubAssign for EvalVec<N> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        for k in 0..N {
            self.0[k] -= rhs.0[k];
        }
    }
}

impl<const N: usize> Neg for EvalVec<N> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(core::array::from_fn(|k| -self.0[k]))
    }
}

impl<const N: usize> Mul for EvalVec<N> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|k| self.0[k] * rhs.0[k]))
    }
}

// A worker subtotal holds one reduced element, including after a merge.
#[derive(Clone, Copy)]
pub struct Reduced(pub Ext2);

impl Reduced {
    pub fn zero() -> Self {
        Self(Ext2::zero())
    }

    #[cfg(not(target_arch = "aarch64"))]
    pub(super) fn reduce_product(self) -> Ext2 {
        self.0
    }
}

// The product type is named, not projected: with the projection the
// overlap check cannot separate this implementation from the next one.
impl AddAssign<jolt_field::FpExt2Fp64ProductAccum> for Reduced {
    fn add_assign(&mut self, rhs: jolt_field::FpExt2Fp64ProductAccum) {
        self.0 += Ext2::reduce_product(rhs);
    }
}

impl AddAssign for Reduced {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) type ProductSum = Reduced;

#[cfg(target_arch = "aarch64")]
const _: () = assert!(Ext2::SUM_IS_EXACT);

// Each product contributes less than 3 * 2^64 to each u128 limb.
// Even a full u32 count fits below 2^98. Merge counts before adding
// limbs so a parallel reduction cannot exceed that bound.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(super) struct ProductSum {
    limbs: <Ext2 as Unreduced>::Product,
    terms: u32,
}

#[cfg(target_arch = "aarch64")]
impl ProductSum {
    pub(super) fn zero() -> Self {
        Self {
            limbs: Zero::zero(),
            terms: 0,
        }
    }

    #[inline]
    pub(super) fn reduce_product(self) -> Ext2 {
        Ext2::reduce_product(self.limbs)
    }
}

#[cfg(target_arch = "aarch64")]
impl AddAssign for ProductSum {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        if let Some(terms) = self.terms.checked_add(rhs.terms) {
            self.terms = terms;
            self.limbs += rhs.limbs;
        } else {
            let total = self.reduce_product() + rhs.reduce_product();
            self.limbs = total.mul_unreduced(Ext2::one());
            self.terms = 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl AddAssign<jolt_field::FpExt2Fp64ProductAccum> for ProductSum {
    #[inline]
    fn add_assign(&mut self, limbs: jolt_field::FpExt2Fp64ProductAccum) {
        *self += Self { limbs, terms: 1 };
    }
}

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(super) struct MemorySum([ProductSum; 6]);

#[cfg(not(target_arch = "aarch64"))]
pub(super) type MemorySum = Eval6;

#[cfg(target_arch = "aarch64")]
impl MemorySum {
    pub(super) fn zero() -> Self {
        Self([ProductSum::zero(); 6])
    }

    #[inline]
    pub(super) fn add_product(&mut self, a: Eval6, b: Eval6) {
        for i in 0..6 {
            self.0[i] += a.0[i].mul_unreduced(b.0[i]);
        }
    }

    pub(super) fn to_array6(self) -> [Ext2; 6] {
        self.0.map(ProductSum::reduce_product)
    }
}

#[cfg(target_arch = "aarch64")]
impl AddAssign for MemorySum {
    fn add_assign(&mut self, rhs: Self) {
        for i in 0..6 {
            self.0[i] += rhs.0[i];
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
impl Eval6 {
    #[inline]
    pub(super) fn add_product(&mut self, a: Self, b: Self) {
        *self += a * b;
    }
}

impl Eval8 {
    #[inline]
    pub(super) fn dot3(a: Self, b: Self, c: Self, d: Self, e: Self, f: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            // Three terms per coefficient, each limb is below 3 * 2^64.
            Self(core::array::from_fn(|i| {
                Ext2::reduce_product(
                    a.0[i].mul_unreduced(b.0[i])
                        + c.0[i].mul_unreduced(d.0[i])
                        + e.0[i].mul_unreduced(f.0[i]),
                )
            }))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            a * b + c * d + e * f
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Eval6, Eval8, Ext2, Fp, MemorySum, ProductSum};
    use dovetail_proof::field::MODULUS;
    use jolt_field::{Ring, Unreduced, Zero};

    #[test]
    fn product_subtotals_match_scalar_field_sums() {
        let x = Ext2::new(Fp::from_u64(MODULUS - 1), Fp::from_u64(MODULUS - 2));
        let y = Ext2::new(Fp::from_u64(MODULUS - 3), Fp::from_u64(5));
        let a = Eval6::line6(x, y);
        let b = Eval6::quad6(y, x, y);
        let mut sums = [MemorySum::zero(); 2];
        let mut expected = [Ext2::zero(); 6];
        for i in 0..257 {
            sums[i % 2].add_product(a, b);
            for (j, value) in expected.iter_mut().enumerate() {
                let t = Ext2::from_u64(j as u64);
                *value += (x + y * t) * (y + x * t + y * t * t);
            }
        }
        let [mut left, right] = sums;
        left += right;
        assert_eq!(left.to_array6(), expected);
        let a = Eval8::line8(x, y);
        let b = Eval8::line8(y, x);
        let result = Eval8::dot3(a, a, a, b, b, b).to_array8();
        for (i, value) in result.iter().enumerate() {
            let t = Ext2::from_u64(i as u64);
            let u = x + y * t;
            let v = y + x * t;
            assert_eq!(*value, u * u + u * v + v * v);
        }
    }

    #[test]
    fn read_and_sign_lines_match_scalar_evaluation() {
        let table = crate::sampler_memory::slot::Round0ByteLut::build(&[]);
        let w = Ext2::new(Fp::from_u64(MODULUS - 1), Fp::from_u64(37));
        for (a, b) in [(0, 1), (1, 0), (1, 1)] {
            let accepted = Eval6::line6(super::scale_i64(w, a), super::scale_i64(w, b - a));
            for lo in -1..=1 {
                for hi in -1..=1 {
                    let got = table.scale_by_sign_minus_read(accepted, lo, hi).to_array6();
                    for (idx, value) in got.iter().enumerate() {
                        let t = idx as i64;
                        let scale = (a + t * (b - a)) * (lo + t * (hi - lo));
                        assert_eq!(*value, w * Ext2::from_i64(scale));
                    }
                }
            }
        }
    }

    #[test]
    fn repeated_merges_cross_the_term_limit() {
        let x = Ext2::new(Fp::from_u64(MODULUS - 1), Fp::from_u64(MODULUS - 1));
        let mut sum = ProductSum::zero();
        sum += x.mul_unreduced(x);
        let mut expected = x * x;
        for _ in 0..35 {
            sum += sum;
            expected += expected;
            assert_eq!(sum.reduce_product(), expected);
        }
    }
}
