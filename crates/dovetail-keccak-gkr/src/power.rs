// Adapted from leanEthereum/leanVM at 5bd58de3; includes dd51f0f5.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The field in the power basis of a challenge `s`: an element is its 128 coefficients on
//! `1, s, ..., s^127`, and a product is a carry-less one reduced modulo the minimal polynomial
//! of `s`.
//!
//! The rounds after the bit-level ones stay in this basis. Their tables come out of carry-less
//! sums already in it, and moving every entry to the standard basis would cost more than
//! reducing by a dense modulus does.
//!
//! A table row is laid out by word: word `k` of entry `j` at `k * width + j`.

use crate::primitives::field::gf2_64::mul_wide;
use crate::primitives::field::{F, FIELD_WORDS};

use crate::basis::{PolyEval, PowerBasis};

pub type Element = [u64; FIELD_WORDS];

pub struct PowerField {
    pub basis: PowerBasis,
    /// `s^128`, the modulus without its leading term.
    modulus: Element,
    /// `floor(x^256 / modulus)` without its leading term, for Barrett's reduction.
    barrett: Element,
    eval: PolyEval,
}

/// The carry-less product of two elements, four words, via Karatsuba (three products).
#[inline(always)]
pub(crate) fn mul_wide2(a: &Element, b: &Element) -> [u64; 4] {
    let lo = mul_wide(a[0], b[0]);
    let hi = mul_wide(a[1], b[1]);
    let cross = mul_wide(a[0] ^ a[1], b[0] ^ b[1]) ^ lo ^ hi;
    [
        lo as u64,
        (lo >> 64) as u64 ^ cross as u64,
        (cross >> 64) as u64 ^ hi as u64,
        (hi >> 64) as u64,
    ]
}

/// Accumulate the unreduced 6-word product of a 4-word polynomial `q` and a 2-word element `b`
/// into five 128-bit overlapping partial sums `acc[0..5]`.
#[inline(always)]
fn add_mul_4x2(acc: &mut [u128; 5], q: &[u64; 4], b: &Element) {
    let bs = b[0] ^ b[1];
    let lo0 = mul_wide(q[0], b[0]);
    let hi0 = mul_wide(q[1], b[1]);
    let cr0 = mul_wide(q[0] ^ q[1], bs) ^ lo0 ^ hi0;
    let lo1 = mul_wide(q[2], b[0]);
    let hi1 = mul_wide(q[3], b[1]);
    let cr1 = mul_wide(q[2] ^ q[3], bs) ^ lo1 ^ hi1;
    acc[0] ^= lo0;
    acc[1] ^= cr0;
    acc[2] ^= hi0 ^ lo1;
    acc[3] ^= cr1;
    acc[4] ^= hi1;
}

/// Carry five 128-bit overlapping partial sums into six 64-bit polynomial words.
#[inline(always)]
fn carry5(acc: &[u128; 5]) -> [u64; 6] {
    let mut out = [0u64; 6];
    for (i, &x) in acc.iter().enumerate() {
        out[i] ^= x as u64;
        out[i + 1] ^= (x >> 64) as u64;
    }
    out
}

impl PowerField {
    /// `None` when `s` lies in a proper subfield.
    pub fn new(s: F) -> Option<Self> {
        let basis = PowerBasis::new(s)?;
        let mut power = F::ONE;
        for _ in 0..128 {
            power *= s;
        }
        let modulus = basis.to_poly(power);
        // Long division of `x^256` by `x^128 + modulus`.
        let mut dividend = [0u64; 5];
        dividend[4] = 1;
        let mut barrett = [0u64; FIELD_WORDS];
        for bit in (128..=256).rev() {
            if dividend[bit / 64] >> (bit % 64) & 1 == 1 {
                let shift = bit - 128;
                if shift < 128 {
                    barrett[shift / 64] |= 1 << (shift % 64);
                }
                dividend[bit / 64] ^= 1 << (bit % 64);
                for b in (0..128).filter(|b| modulus[b / 64] >> (b % 64) & 1 == 1) {
                    dividend[(b + shift) / 64] ^= 1 << ((b + shift) % 64);
                }
            }
        }
        Some(Self {
            basis,
            modulus,
            barrett,
            eval: PolyEval::new(s, 16),
        })
    }

    pub fn encode(&self, a: F) -> Element {
        self.basis.to_poly(a)
    }

    pub fn to_field(&self, a: &Element) -> F {
        self.eval.eval(a)
    }

    /// A polynomial of at most 256 coefficients, modulo the minimal polynomial.
    /// Uses 3-term partial Barrett reduction (six carry-less multiplies).
    #[inline(always)]
    pub fn reduce(&self, p: &[u64; 4]) -> Element {
        let (h0, h1) = (p[2], p[3]);
        // Only terms (0, 1), (1, 0), (1, 1) of `high * barrett` reach words 2 and 3.
        let m01 = mul_wide(h0, self.barrett[1]);
        let m10 = mul_wide(h1, self.barrett[0]);
        let m11 = mul_wide(h1, self.barrett[1]);
        let cross = m01 ^ m10;
        let q0 = h0 ^ (cross >> 64) as u64 ^ m11 as u64;
        let q1 = h1 ^ (m11 >> 64) as u64;
        // Only terms (0, 0), (0, 1), (1, 0) of `q * modulus` reach words 0 and 1.
        let r00 = mul_wide(q0, self.modulus[0]);
        let r01 = mul_wide(q0, self.modulus[1]);
        let r10 = mul_wide(q1, self.modulus[0]);
        [
            p[0] ^ r00 as u64,
            p[1] ^ (r00 >> 64) as u64 ^ r01 as u64 ^ r10 as u64,
        ]
    }

    /// A polynomial of at most 384 coefficients, modulo the minimal polynomial.
    #[inline(always)]
    pub fn reduce6(&self, p: &[u64; 6]) -> Element {
        let mid = self.reduce(&[p[2], p[3], p[4], p[5]]);
        self.reduce(&[p[0], p[1], mid[0], mid[1]])
    }

    #[inline(always)]
    pub fn mul(&self, a: &Element, b: &Element) -> Element {
        self.reduce(&mul_wide2(a, b))
    }

    /// Product of an element and a polynomial of degree at most 31, reduced modulo the minimal
    /// polynomial.
    #[allow(dead_code)]
    #[inline(always)]
    pub fn mul_poly_u32(&self, a: &Element, b: u32) -> Element {
        let b = u64::from(b);
        let lo = mul_wide(a[0], b);
        let hi = mul_wide(a[1], b);
        self.reduce(&[
            lo as u64,
            (lo >> 64) as u64 ^ hi as u64,
            (hi >> 64) as u64,
            0,
        ])
    }
    #[cfg_attr(any(), rustfmt::skip)] #[cfg(not(all(target_arch = "x86_64", not(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq", target_feature = "gfni")))))]
    /// Accumulate unreduced 6-word three-way chi dot products for one lane of `width` positions:
    /// - `zero += sum_j (w[j] * (a0[j] + kappa) + c[j]) * b0[j]`
    /// - `infinity += sum_j (w[j] * (a0[j] + a1[j])) * (b0[j] + b1[j])`
    /// - if `direct`, `endpoint += sum_j (w[j] * (a1[j] + kappa) + c[j]) * b1[j]`.
    ///
    /// Keeping the inner `w * a` product unreduced eliminates both per-position Barrett reductions
    /// and intermediate scratch buffers.
    #[allow(clippy::too_many_arguments)] // The guard above shares its line with a formatter skip that only rustfmt sees, so that no later line moves.
    pub fn chi_lane_dots(
        zero: &mut [u64; 6],
        infinity: &mut [u64; 6],
        endpoint: &mut [u64; 6],
        weights: (&[u64], &[u64]),
        constant: (&[u64], &[u64]),
        a0: (&[u64], &[u64]),
        a1: (&[u64], &[u64]),
        b0: (&[u64], &[u64]),
        b1: (&[u64], &[u64]),
        kappa: &Element,
        width: usize,
        direct: bool,
    ) {
        assert!(
            weights.0.len() >= width
                && weights.1.len() >= width
                && constant.0.len() >= width
                && constant.1.len() >= width
                && a0.0.len() >= width
                && a0.1.len() >= width
                && a1.0.len() >= width
                && a1.1.len() >= width
                && b0.0.len() >= width
                && b0.1.len() >= width
                && b1.0.len() >= width
                && b1.1.len() >= width
        );
        #[cfg(all(aarch64_neon_le, target_feature = "aes"))]
        if width.is_multiple_of(2) {
            neon::chi_lane_dots(
                zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width, direct,
            );
            return;
        }
        chi_lane_dots_portable(
            zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width, direct,
        );
    }

    /// `sum of a[j] * b[j]` and `sum of (a[j] + a'[j]) * (b[j] + b'[j])` over two pairs of rows,
    /// unreduced.
    #[cfg(test)]
    pub fn dot_pair(a: [&[u64]; 2], b: [&[u64]; 2], width: usize) -> ([u64; 4], [u64; 4]) {
        assert!(a
            .iter()
            .chain(&b)
            .all(|row| width <= row.len() / FIELD_WORDS));
        #[cfg(all(aarch64_neon_le, target_feature = "aes"))]
        if width.is_multiple_of(2) {
            return neon::dot_pair(a, b, width);
        }
        dot_pair_portable(a, b, width)
    }
    #[cfg_attr(any(), rustfmt::skip)] #[cfg(not(all(target_arch = "x86_64", not(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq", target_feature = "gfni")))))]
    /// Fold `len` elements from disjoint word-planar slices `(lo0, lo1)` and `(hi0, hi1)` into
    /// `(dst0, dst1)`: `dst[j] = lo[j] + rho * (lo[j] + hi[j])`.
    #[allow(clippy::too_many_arguments)] // The guard above shares its line with a formatter skip that only rustfmt sees, so that no later line moves.
    pub fn fold_row_planes(
        &self,
        dst: (&mut [u64], &mut [u64]),
        lo: (&[u64], &[u64]),
        hi: (&[u64], &[u64]),
        rho: &Element,
        len: usize,
    ) {
        assert!(
            dst.0.len() >= len
                && dst.1.len() >= len
                && lo.0.len() >= len
                && lo.1.len() >= len
                && hi.0.len() >= len
                && hi.1.len() >= len
        );
        #[cfg(all(aarch64_neon_le, target_feature = "aes"))]
        if len.is_multiple_of(2) {
            neon::fold_row_planes(self, dst, lo, hi, rho, len);
            return;
        }
        self.fold_row_planes_portable(dst, lo, hi, rho, len);
    }

    /// `dst[j] = lo[j] + rho * (lo[j] + hi[j])`.
    pub fn fold_row(&self, dst: &mut [u64], lo: &[u64], hi: &[u64], rho: &Element, width: usize) {
        assert!(
            width <= dst.len() / FIELD_WORDS
                && width <= lo.len() / FIELD_WORDS
                && width <= hi.len() / FIELD_WORDS
        );
        let (dst0, dst1) = dst.split_at_mut(width);
        let (lo0, lo1) = lo.split_at(width);
        let (hi0, hi1) = hi.split_at(width);
        self.fold_row_planes(
            (&mut dst0[..width], &mut dst1[..width]),
            (&lo0[..width], &lo1[..width]),
            (&hi0[..width], &hi1[..width]),
            rho,
            width,
        );
    }

    /// `dst[j] = wide[j]` reduced, for a row of three-word polynomials laid out by word.
    #[cfg(test)]
    pub fn reduce_row(&self, dst: &mut [u64], wide: &[u64], width: usize) {
        self.reduce_row_range(dst, width, 0, wide, width);
    }

    /// Reduce `len` three-word polynomials in `wide` (word stride `len`) into positions
    /// `start..start + len` of word-planar `dst` (word stride `stride`).
    #[cfg(test)]
    pub fn reduce_row_range(
        &self,
        dst: &mut [u64],
        stride: usize,
        start: usize,
        wide: &[u64],
        len: usize,
    ) {
        assert!(
            start + len <= stride
                && stride <= dst.len() / FIELD_WORDS
                && len <= wide.len() / (FIELD_WORDS + 1)
        );
        #[cfg(all(aarch64_neon_le, target_feature = "aes"))]
        if len.is_multiple_of(2) {
            neon::reduce_row_range(self, dst, stride, start, wide, len);
            return;
        }
        self.reduce_row_range_portable(dst, stride, start, wide, len);
    }

    #[cfg(test)]
    pub fn reduce_row_portable(&self, dst: &mut [u64], wide: &[u64], width: usize) {
        self.reduce_row_range_portable(dst, width, 0, wide, width);
    }

    #[cfg(test)]
    pub fn reduce_row_range_portable(
        &self,
        dst: &mut [u64],
        stride: usize,
        start: usize,
        wide: &[u64],
        len: usize,
    ) {
        for j in 0..len {
            // The high half has only one word, so the quotient has only one word too.
            let high = wide[2 * len + j];
            let q = high ^ (mul_wide(high, self.barrett[1]) >> 64) as u64;
            let low = mul_wide(q, self.modulus[0]);
            let high = mul_wide(q, self.modulus[1]);
            dst[start + j] = wide[j] ^ low as u64;
            dst[stride + start + j] = wide[len + j] ^ (low >> 64) as u64 ^ high as u64;
        }
    }

    /// `dst[j] = a[j] * b[j] + c[j]`.
    #[cfg(test)]
    pub fn mul_row(&self, dst: &mut [u64], a: &[u64], b: &[u64], c: &[u64], width: usize) {
        assert!(
            width <= dst.len() / FIELD_WORDS
                && [a, b, c].iter().all(|row| width <= row.len() / FIELD_WORDS)
        );
        #[cfg(all(aarch64_neon_le, target_feature = "aes"))]
        if width.is_multiple_of(2) {
            return neon::mul_row(self, dst, a, b, c, width);
        }
        self.mul_row_portable(dst, a, b, c, width);
    }

    #[cfg(test)]
    pub fn mul_row_portable(&self, dst: &mut [u64], a: &[u64], b: &[u64], c: &[u64], width: usize) {
        for j in 0..width {
            let (p, c) = (
                self.mul(&get(a, width, j), &get(b, width, j)),
                get(c, width, j),
            );
            set(dst, width, j, &[p[0] ^ c[0], p[1] ^ c[1]]);
        }
    }

    #[cfg(test)]
    pub fn fold_row_portable(
        &self,
        dst: &mut [u64],
        lo: &[u64],
        hi: &[u64],
        rho: &Element,
        width: usize,
    ) {
        let (dst0, dst1) = dst.split_at_mut(width);
        let (lo0, lo1) = lo.split_at(width);
        let (hi0, hi1) = hi.split_at(width);
        self.fold_row_planes_portable(
            (&mut dst0[..width], &mut dst1[..width]),
            (&lo0[..width], &lo1[..width]),
            (&hi0[..width], &hi1[..width]),
            rho,
            width,
        );
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "the pair of planes is passed as a tuple"
    )]
    pub fn fold_row_planes_portable(
        &self,
        dst: (&mut [u64], &mut [u64]),
        lo: (&[u64], &[u64]),
        hi: (&[u64], &[u64]),
        rho: &Element,
        len: usize,
    ) {
        for j in 0..len {
            let l = [lo.0[j], lo.1[j]];
            let h = [hi.0[j], hi.1[j]];
            let delta = [l[0] ^ h[0], l[1] ^ h[1]];
            let folded = self.mul(rho, &delta);
            dst.0[j] = l[0] ^ folded[0];
            dst.1[j] = l[1] ^ folded[1];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn chi_lane_dots_portable(
    zero: &mut [u64; 6],
    infinity: &mut [u64; 6],
    endpoint: &mut [u64; 6],
    weights: (&[u64], &[u64]),
    constant: (&[u64], &[u64]),
    a0: (&[u64], &[u64]),
    a1: (&[u64], &[u64]),
    b0: (&[u64], &[u64]),
    b1: (&[u64], &[u64]),
    kappa: &Element,
    width: usize,
    direct: bool,
) {
    let mut z_acc = [0u128; 5];
    let mut i_acc = [0u128; 5];
    let mut e_acc = [0u128; 5];
    for j in 0..width {
        let w = [weights.0[j], weights.1[j]];
        let c = [constant.0[j], constant.1[j]];
        let t0a = [a0.0[j], a0.1[j]];
        let t1a = [a1.0[j], a1.1[j]];
        let t0b = [b0.0[j], b0.1[j]];
        let t1b = [b1.0[j], b1.1[j]];

        let mut q0 = mul_wide2(&w, &[t0a[0] ^ kappa[0], t0a[1] ^ kappa[1]]);
        q0[0] ^= c[0];
        q0[1] ^= c[1];
        add_mul_4x2(&mut z_acc, &q0, &t0b);

        let da = [t0a[0] ^ t1a[0], t0a[1] ^ t1a[1]];
        let db = [t0b[0] ^ t1b[0], t0b[1] ^ t1b[1]];
        let qi = mul_wide2(&w, &da);
        add_mul_4x2(&mut i_acc, &qi, &db);

        if direct {
            let mut q1 = mul_wide2(&w, &[t1a[0] ^ kappa[0], t1a[1] ^ kappa[1]]);
            q1[0] ^= c[0];
            q1[1] ^= c[1];
            add_mul_4x2(&mut e_acc, &q1, &t1b);
        }
    }
    let z = carry5(&z_acc);
    let i = carry5(&i_acc);
    for k in 0..6 {
        zero[k] ^= z[k];
        infinity[k] ^= i[k];
    }
    if direct {
        let e = carry5(&e_acc);
        for k in 0..6 {
            endpoint[k] ^= e[k];
        }
    }
}

/// Entry `j` of a row.
#[inline(always)]
pub fn get(row: &[u64], width: usize, j: usize) -> Element {
    [row[j], row[width + j]]
}

#[inline(always)]
pub fn set(row: &mut [u64], width: usize, j: usize, value: &Element) {
    for k in 0..FIELD_WORDS {
        row[k * width + j] = value[k];
    }
}

#[cfg(test)]
pub fn dot_pair_portable(a: [&[u64]; 2], b: [&[u64]; 2], width: usize) -> ([u64; 4], [u64; 4]) {
    let (mut zero, mut infinity) = ([0u64; 4], [0u64; 4]);
    for j in 0..width {
        let (a0, a1, b0, b1) = (
            get(a[0], width, j),
            get(a[1], width, j),
            get(b[0], width, j),
            get(b[1], width, j),
        );
        let da = [a0[0] ^ a1[0], a0[1] ^ a1[1]];
        let db = [b0[0] ^ b1[0], b0[1] ^ b1[1]];
        for (acc, p) in [
            (&mut zero, mul_wide2(&a0, &b0)),
            (&mut infinity, mul_wide2(&da, &db)),
        ] {
            for (x, y) in acc.iter_mut().zip(p) {
                *x ^= y;
            }
        }
    }
    (zero, infinity)
}

#[cfg(all(aarch64_neon_le, target_feature = "aes"))]
#[allow(unsafe_code, clippy::needless_pass_by_value)] // NEON/PMULL row kernels; tuple planes.
mod neon {
    use core::arch::aarch64::{
        uint64x2_t, vdupq_n_u64, veorq_u64, vgetq_lane_u64, vld1q_u64, vst1q_u64, vzip1q_u64,
        vzip2q_u64,
    };

    use crate::kernels::neon::{mul_hi, mul_lo};

    use super::{Element, PowerField};

    /// Entries `j` and `j + 1` of a row, a lane each, by word.
    #[cfg(test)]
    #[inline(always)]
    unsafe fn load2(row: &[u64], width: usize, j: usize) -> [uint64x2_t; 2] {
        // SAFETY: callers ensure j + 2 <= width and row.len() >= 2 * width.
        // NEON loads accept the slice's u64 alignment.
        unsafe { std::array::from_fn(|k| vld1q_u64(row.as_ptr().add(k * width + j))) }
    }

    #[inline(always)]
    unsafe fn xor2(a: &[uint64x2_t; 2], b: &[uint64x2_t; 2]) -> [uint64x2_t; 2] {
        // SAFETY: NEON is enabled; all inputs are vector values.
        unsafe { std::array::from_fn(|k| veorq_u64(a[k], b[k])) }
    }

    /// The products `a[i] * b[k]` of the listed word pairs, of each lane, as 128-bit sums by
    /// offset `i + k`.
    #[inline(always)]
    unsafe fn partial<const N: usize>(
        a: &[uint64x2_t; 2],
        b: &[uint64x2_t; 2],
        terms: [(usize, usize); N],
    ) -> [[uint64x2_t; 3]; 2] {
        // SAFETY: NEON/PMULL is enabled; callers use word indices below two.
        unsafe {
            let mut out = [[vdupq_n_u64(0); 3]; 2];
            for (i, k) in terms {
                out[0][i + k] = veorq_u64(out[0][i + k], mul_lo(a[i], b[k]));
                out[1][i + k] = veorq_u64(out[1][i + k], mul_hi(a[i], b[k]));
            }
            out
        }
    }

    /// Two products at once, with three PMULLs per lane instead of four.
    #[inline(always)]
    unsafe fn karatsuba(a: &[uint64x2_t; 2], b: &[uint64x2_t; 2]) -> [[uint64x2_t; 3]; 2] {
        // SAFETY: this module requires NEON/PMULL; all operands are vector values.
        unsafe {
            let sa = veorq_u64(a[0], a[1]);
            let sb = veorq_u64(b[0], b[1]);
            let lo = [mul_lo(a[0], b[0]), mul_hi(a[0], b[0])];
            let hi = [mul_lo(a[1], b[1]), mul_hi(a[1], b[1])];
            let cross = [mul_lo(sa, sb), mul_hi(sa, sb)];
            std::array::from_fn(|h| [lo[h], veorq_u64(cross[h], veorq_u64(lo[h], hi[h])), hi[h]])
        }
    }

    /// Word `w` of each lane's product: the low half of its sum `w` and the high half of its
    /// sum `w - 1`.
    #[inline(always)]
    unsafe fn word(sums: &[[uint64x2_t; 3]; 2], w: usize) -> uint64x2_t {
        // SAFETY: NEON is enabled; callers request product words 0 through 3.
        unsafe {
            let low = if w < 3 {
                vzip1q_u64(sums[0][w], sums[1][w])
            } else {
                vdupq_n_u64(0)
            };
            let high = if w > 0 {
                vzip2q_u64(sums[0][w - 1], sums[1][w - 1])
            } else {
                vdupq_n_u64(0)
            };
            veorq_u64(low, high)
        }
    }

    /// Reduce two products, a lane each, given by their four words.
    #[inline(always)]
    unsafe fn reduce(field: &PowerField, p: &[uint64x2_t; 4]) -> [uint64x2_t; 2] {
        // SAFETY: NEON/PMULL is enabled; the four input words and fixed partial indices are in bounds.
        unsafe {
            let barrett: [uint64x2_t; 2] = std::array::from_fn(|k| vdupq_n_u64(field.barrett[k]));
            let modulus: [uint64x2_t; 2] = std::array::from_fn(|k| vdupq_n_u64(field.modulus[k]));
            let high = [p[2], p[3]];
            // The top two words of `high * barrett`, then the low two of `q * modulus`.
            let t = partial(&high, &barrett, [(0, 1), (1, 0), (1, 1)]);
            let q: [uint64x2_t; 2] = std::array::from_fn(|k| veorq_u64(high[k], word(&t, 2 + k)));
            let r = partial(&q, &modulus, [(0, 0), (0, 1), (1, 0)]);
            std::array::from_fn(|k| veorq_u64(p[k], word(&r, k)))
        }
    }

    /// A three-word product has one high word, so its quotient has only one word.
    #[cfg(test)]
    #[inline(always)]
    unsafe fn reduce3(field: &PowerField, p: &[uint64x2_t; 3]) -> [uint64x2_t; 2] {
        // SAFETY: NEON/PMULL is enabled and all operands are initialized vector values.
        unsafe {
            let barrett = vdupq_n_u64(field.barrett[1]);
            let t = vzip2q_u64(mul_lo(p[2], barrett), mul_hi(p[2], barrett));
            let q = veorq_u64(p[2], t);
            let modulus: [uint64x2_t; 2] = std::array::from_fn(|k| vdupq_n_u64(field.modulus[k]));
            let lo = [mul_lo(q, modulus[0]), mul_hi(q, modulus[0])];
            let hi = [mul_lo(q, modulus[1]), mul_hi(q, modulus[1])];
            [
                veorq_u64(p[0], vzip1q_u64(lo[0], lo[1])),
                veorq_u64(
                    p[1],
                    veorq_u64(vzip2q_u64(lo[0], lo[1]), vzip1q_u64(hi[0], hi[1])),
                ),
            ]
        }
    }

    #[cfg(test)]
    #[inline(always)]
    unsafe fn store2(row: &mut [u64], width: usize, j: usize, value: &[uint64x2_t; 2]) {
        // SAFETY: callers ensure j + 2 <= width and row.len() >= 2 * width; stores accept u64 alignment.
        unsafe {
            for (k, &v) in value.iter().enumerate() {
                vst1q_u64(row.as_mut_ptr().add(k * width + j), v);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn dot_pair(a: [&[u64]; 2], b: [&[u64]; 2], width: usize) -> ([u64; 4], [u64; 4]) {
        assert!(width.is_multiple_of(2) && a.iter().chain(&b).all(|r| width <= r.len() / 2));
        // SAFETY: the checked even width bounds every paired load/store; NEON/PMULL
        // is enabled for this module and vector loads require only u64 alignment.
        unsafe {
            let mut acc = [[vdupq_n_u64(0); 3]; 2];
            for j in (0..width).step_by(2) {
                let (a0, a1, b0, b1) = (
                    load2(a[0], width, j),
                    load2(a[1], width, j),
                    load2(b[0], width, j),
                    load2(b[1], width, j),
                );
                for (acc, p) in acc.iter_mut().zip([
                    karatsuba(&a0, &b0),
                    karatsuba(&xor2(&a0, &a1), &xor2(&b0, &b1)),
                ]) {
                    for s in 0..3 {
                        acc[s] = veorq_u64(acc[s], veorq_u64(p[0][s], p[1][s]));
                    }
                }
            }
            let finish = |acc: &[uint64x2_t; 3]| {
                let mut out = [0u64; 4];
                for (s, &sum) in acc.iter().enumerate() {
                    out[s] ^= vgetq_lane_u64(sum, 0);
                    out[s + 1] ^= vgetq_lane_u64(sum, 1);
                }
                out
            };
            (finish(&acc[0]), finish(&acc[1]))
        }
    }

    #[inline(always)]
    unsafe fn load_pair(slices: (&[u64], &[u64]), j: usize) -> [uint64x2_t; 2] {
        // SAFETY: callers ensure j + 2 <= slices.0.len() and j + 2 <= slices.1.len().
        unsafe {
            [
                vld1q_u64(slices.0.as_ptr().add(j)),
                vld1q_u64(slices.1.as_ptr().add(j)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn add_mul_4x2_neon(
        acc: &mut [uint64x2_t; 5],
        q: &[uint64x2_t; 4],
        b: &[uint64x2_t; 2],
    ) {
        // SAFETY: NEON/PMULL is enabled for this module; all inputs are vector values.
        unsafe {
            let p_lo = karatsuba(&[q[0], q[1]], b);
            let p_hi = karatsuba(&[q[2], q[3]], b);
            acc[0] = veorq_u64(acc[0], veorq_u64(p_lo[0][0], p_lo[1][0]));
            acc[1] = veorq_u64(acc[1], veorq_u64(p_lo[0][1], p_lo[1][1]));
            acc[2] = veorq_u64(
                acc[2],
                veorq_u64(
                    veorq_u64(p_lo[0][2], p_lo[1][2]),
                    veorq_u64(p_hi[0][0], p_hi[1][0]),
                ),
            );
            acc[3] = veorq_u64(acc[3], veorq_u64(p_hi[0][1], p_hi[1][1]));
            acc[4] = veorq_u64(acc[4], veorq_u64(p_hi[0][2], p_hi[1][2]));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn chi_lane_dots(
        zero: &mut [u64; 6],
        infinity: &mut [u64; 6],
        endpoint: &mut [u64; 6],
        weights: (&[u64], &[u64]),
        constant: (&[u64], &[u64]),
        a0: (&[u64], &[u64]),
        a1: (&[u64], &[u64]),
        b0: (&[u64], &[u64]),
        b1: (&[u64], &[u64]),
        kappa: &Element,
        width: usize,
        direct: bool,
    ) {
        assert!(
            width.is_multiple_of(2)
                && weights.0.len() >= width
                && weights.1.len() >= width
                && constant.0.len() >= width
                && constant.1.len() >= width
                && a0.0.len() >= width
                && a0.1.len() >= width
                && a1.0.len() >= width
                && a1.1.len() >= width
                && b0.0.len() >= width
                && b0.1.len() >= width
                && b1.0.len() >= width
                && b1.1.len() >= width
        );
        // SAFETY: every slice has at least `width` elements and `width` is even; NEON/PMULL is
        // enabled for this module.
        unsafe {
            let kap = [vdupq_n_u64(kappa[0]), vdupq_n_u64(kappa[1])];
            let mut z_acc = [vdupq_n_u64(0); 5];
            let mut i_acc = [vdupq_n_u64(0); 5];
            let mut e_acc = [vdupq_n_u64(0); 5];
            for j in (0..width).step_by(2) {
                let w = load_pair(weights, j);
                let c = load_pair(constant, j);
                let t0a = load_pair(a0, j);
                let t1a = load_pair(a1, j);
                let t0b = load_pair(b0, j);
                let t1b = load_pair(b1, j);

                let s0 = karatsuba(&w, &xor2(&t0a, &kap));
                let q0 = [
                    veorq_u64(word(&s0, 0), c[0]),
                    veorq_u64(word(&s0, 1), c[1]),
                    word(&s0, 2),
                    word(&s0, 3),
                ];
                add_mul_4x2_neon(&mut z_acc, &q0, &t0b);

                let si = karatsuba(&w, &xor2(&t0a, &t1a));
                let qi: [uint64x2_t; 4] = std::array::from_fn(|k| word(&si, k));
                add_mul_4x2_neon(&mut i_acc, &qi, &xor2(&t0b, &t1b));

                if direct {
                    let s1 = karatsuba(&w, &xor2(&t1a, &kap));
                    let q1 = [
                        veorq_u64(word(&s1, 0), c[0]),
                        veorq_u64(word(&s1, 1), c[1]),
                        word(&s1, 2),
                        word(&s1, 3),
                    ];
                    add_mul_4x2_neon(&mut e_acc, &q1, &t1b);
                }
            }
            let finish = |dst: &mut [u64; 6], acc: &[uint64x2_t; 5]| {
                for (s, &sum) in acc.iter().enumerate() {
                    dst[s] ^= vgetq_lane_u64(sum, 0);
                    dst[s + 1] ^= vgetq_lane_u64(sum, 1);
                }
            };
            finish(zero, &z_acc);
            finish(infinity, &i_acc);
            if direct {
                finish(endpoint, &e_acc);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn reduce_row_range(
        field: &PowerField,
        dst: &mut [u64],
        stride: usize,
        start: usize,
        wide: &[u64],
        len: usize,
    ) {
        assert!(
            len.is_multiple_of(2)
                && start + len <= stride
                && stride <= dst.len() / 2
                && len <= wide.len() / 3
        );
        // SAFETY: the checked even `len` and `start + len <= stride` bound every paired load/store;
        // NEON/PMULL is enabled for this module.
        unsafe {
            for j in (0..len).step_by(2) {
                let w: [uint64x2_t; 3] =
                    std::array::from_fn(|k| vld1q_u64(wide.as_ptr().add(k * len + j)));
                store2(dst, stride, start + j, &reduce3(field, &w));
            }
        }
    }

    #[cfg(test)]
    pub(super) fn mul_row(
        field: &PowerField,
        dst: &mut [u64],
        a: &[u64],
        b: &[u64],
        c: &[u64],
        width: usize,
    ) {
        assert!(
            width.is_multiple_of(2)
                && width <= dst.len() / 2
                && [a, b, c].iter().all(|r| width <= r.len() / 2)
        );
        // SAFETY: the checked even width bounds every paired load/store; NEON/PMULL
        // is enabled for this module and vector loads require only u64 alignment.
        unsafe {
            for j in (0..width).step_by(2) {
                let sums = karatsuba(&load2(a, width, j), &load2(b, width, j));
                let product = reduce(field, &std::array::from_fn(|w| word(&sums, w)));
                store2(dst, width, j, &xor2(&product, &load2(c, width, j)));
            }
        }
    }

    pub(super) fn fold_row_planes(
        field: &PowerField,
        dst: (&mut [u64], &mut [u64]),
        lo: (&[u64], &[u64]),
        hi: (&[u64], &[u64]),
        challenge: &Element,
        len: usize,
    ) {
        assert!(
            len.is_multiple_of(2)
                && dst.0.len() >= len
                && dst.1.len() >= len
                && lo.0.len() >= len
                && lo.1.len() >= len
                && hi.0.len() >= len
                && hi.1.len() >= len
        );
        // SAFETY: the checked even `len` bounds every paired load/store; NEON/PMULL is enabled.
        unsafe {
            let challenge: [uint64x2_t; 2] = std::array::from_fn(|k| vdupq_n_u64(challenge[k]));
            for j in (0..len).step_by(2) {
                let l = load_pair(lo, j);
                let h = load_pair(hi, j);
                let sums = karatsuba(&xor2(&l, &h), &challenge);
                let folded = reduce(field, &std::array::from_fn(|w| word(&sums, w)));
                let out = xor2(&l, &folded);
                vst1q_u64(dst.0.as_mut_ptr().add(j), out[0]);
                vst1q_u64(dst.1.as_mut_ptr().add(j), out[1]);
            }
        }
    }
}

/// The two loops of the rounds after the bit-level ones (the three-way dots and the fold of a
/// row) with their kernels chosen when the program runs: an `x86_64` build that does not enable
/// the wide kernels' features takes them from here in place of the two entries above.
#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))
))]
#[allow(unsafe_code)] // Carry-less multiplication under run-time detection.
mod x86_rt;

#[cfg(test)]
mod tests;
