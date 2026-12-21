//! The extension of degree six of the field of `q` elements, and tables of
//! its elements.
//!
//! The field is `F_q[x] / (x^6 - 7)` with `q = 8380417`. For a prime power
//! `q` and `t >= 2` the binomial `x^t - a` is irreducible over `F_q` exactly
//! when every prime factor of `t` divides the order of `a` and does not
//! divide `(q - 1) / order`, and `q` is `1` modulo `4` when `4` divides `t`
//! (Lidl and Niederreiter, Theorem 3.75). Here `t = 6`,
//! `q - 1 = 2^13 * 3 * 11 * 31`, and `7` is neither a square nor a cube
//! modulo `q`, which a test checks, so its order is divisible by `2^13` and
//! by `3`: the binomial is irreducible.
//!
//! An element is six residues in `[0, q)`, the coefficients of
//! `1, x, ..., x^5`. A table of elements ([`Planes`]) keeps each coordinate
//! in a vector of its own, so that sums of products and folds run over
//! contiguous words.

use core::ops::{Add, Mul, Neg, Sub};
use dovetail_mldsa::params::Q;
use dovetail_mldsa::public::uniform_residue;

/// Degree of the extension.
pub const DEGREE: usize = 6;
/// The constant `a` of the modulus `x^6 - a`.
pub const NON_RESIDUE: u32 = 7;
/// Bytes of an element in a proof: six words of three bytes.
pub const ELEMENT_BYTES: usize = 3 * DEGREE;

const Q64: u64 = Q as u64;
const NON_RESIDUE64: u64 = NON_RESIDUE as u64;
/// `floor(2^46 / q)`, below `2^24`.
const BARRETT: u64 = (1 << 46) / Q64;
/// Coefficients of the plain product of two elements.
const PRODUCT: usize = 2 * DEGREE - 1;
/// Cells between two reductions of the sums of [`pair_sums`] and of the
/// functions like it.
const BLOCK: usize = 256;

const _: () = assert!(BARRETT < 1 << 24);
// Six sums of `BLOCK` products of two words below `2 q` fit 64 bits.
const _: () = assert!(2 * Q64 < 1 << 24 && (DEGREE * BLOCK) as u64 <= 1 << 11);

/// `x mod q` for `x < 2^46`.
///
/// Let `x1 = floor(x / 2^22) < 2^24` and `t = floor(x1 M / 2^24)` with
/// `M = floor(2^46 / q)`. Then `t <= x / q`, and
/// `x1 M / 2^24 > (x / 2^22 - 1)(2^46 / q - 1) / 2^24 > x / q - 1.51`, so
/// `floor(x / q) - 2 <= t <= floor(x / q)` and `x - t q` is in `[0, 3 q)`:
/// two conditional subtractions finish.
#[inline]
#[must_use]
pub fn reduce46(x: u64) -> u32 {
    debug_assert!(x < 1 << 46);
    let high = (x >> 22) & 0xff_ffff;
    let estimate = ((high * BARRETT) >> 24) & 0xffff_ffff;
    let rest = x.wrapping_sub(estimate * Q64) as u32;
    let rest = rest.min(rest.wrapping_sub(Q));
    rest.min(rest.wrapping_sub(Q))
}

/// `x mod q` for `x < 2^55`.
///
/// `2^23 = q + 2^13 - 1`, so `2^23` is `8191` modulo `q`. With
/// `x = h 2^23 + l`, `h < 2^32` and `l < 2^23`, the value `8191 h + l` is
/// congruent to `x` and below `2^45 + 2^23 < 2^46`.
#[inline]
#[must_use]
pub fn reduce55(x: u64) -> u32 {
    debug_assert!(x < 1 << 55);
    let high = x >> 23;
    reduce46(high * 8191 + (x & 0x7f_ffff))
}

/// Sum of two residues.
#[inline]
#[must_use]
pub fn add_residues(a: u32, b: u32) -> u32 {
    let sum = a + b;
    sum.min(sum.wrapping_sub(Q))
}

/// Difference of two residues.
#[inline]
#[must_use]
pub fn sub_residues(a: u32, b: u32) -> u32 {
    let difference = a + Q - b;
    difference.min(difference.wrapping_sub(Q))
}

/// An element `a_0 + a_1 x + ... + a_5 x^5`, every `a_k` in `[0, q)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ext6([u32; DEGREE]);

impl Ext6 {
    /// Zero.
    pub const ZERO: Self = Self([0; DEGREE]);
    /// One.
    pub const ONE: Self = Self([1, 0, 0, 0, 0, 0]);

    /// The element with these coordinates, or `None` when one of them is
    /// not below `q`.
    #[must_use]
    pub fn new(words: [u32; DEGREE]) -> Option<Self> {
        words.iter().all(|&word| word < Q).then_some(Self(words))
    }

    /// The element whose coordinates are these integers modulo `q`.
    #[must_use]
    pub fn reduced(words: [u64; DEGREE]) -> Self {
        Self(words.map(|word| (word % Q64) as u32))
    }

    /// The element whose coordinates are these integers modulo `q`, each
    /// below `2^55`: a sum of at most `2^9` products of two residues.
    #[inline]
    #[must_use]
    pub fn from_sums(sums: &[u64; DEGREE]) -> Self {
        Self(sums.map(reduce55))
    }

    /// The element of the base field with this residue modulo `q`.
    #[must_use]
    pub fn from_base(residue: u32) -> Self {
        let mut words = [0; DEGREE];
        words[0] = residue % Q;
        Self(words)
    }

    /// The coordinates, each in `[0, q)`.
    #[must_use]
    pub const fn words(&self) -> [u32; DEGREE] {
        self.0
    }

    /// The product with a residue of the base field: six products of words.
    /// `residue` is below `q`.
    #[inline]
    #[must_use]
    pub fn mul_base(self, residue: u32) -> Self {
        debug_assert!(residue < Q);
        Self(
            self.0
                .map(|word| reduce46(u64::from(word) * u64::from(residue))),
        )
    }

    /// The element of eleven integers, the coefficients of a plain product
    /// of two polynomials of degree five: coefficient `k + 6` counts seven
    /// times at `k`. Every integer is reduced first, so any are taken.
    #[must_use]
    pub fn from_product(coefficients: &[u64; PRODUCT]) -> Self {
        Self(core::array::from_fn(|k| {
            let low = coefficients[k] % Q64;
            let high = if k + DEGREE < PRODUCT {
                coefficients[k + DEGREE] % Q64
            } else {
                0
            };
            ((low + NON_RESIDUE64 * high) % Q64) as u32
        }))
    }

    /// The eighteen bytes of the element in a proof: every coordinate as
    /// three bytes, least significant first.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; ELEMENT_BYTES] {
        let mut bytes = [0; ELEMENT_BYTES];
        for (chunk, word) in bytes.as_chunks_mut::<3>().0.iter_mut().zip(self.0) {
            chunk.copy_from_slice(&word.to_le_bytes()[..3]);
        }
        bytes
    }

    /// The element of eighteen proof bytes, or `None` when one of its six
    /// words of three bytes is not below `q`. An element has one encoding.
    #[must_use]
    pub fn from_bytes(bytes: &[u8; ELEMENT_BYTES]) -> Option<Self> {
        let mut words = [0; DEGREE];
        for (word, chunk) in words.iter_mut().zip(bytes.as_chunks::<3>().0) {
            *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], 0]);
        }
        Self::new(words)
    }

    /// The element of the first six accepted candidates of `bytes`, read in
    /// order as triples under the rejection rule of the public matrix
    /// ([`dovetail_mldsa::public::uniform_residue`]), or `None` when fewer are accepted. Bytes
    /// beyond the last whole triple are not read. For uniform bytes an
    /// element that is returned is uniform.
    #[must_use]
    pub fn sample(bytes: &[u8]) -> Option<Self> {
        let mut accepted = bytes
            .as_chunks::<3>()
            .0
            .iter()
            .filter_map(|triple| uniform_residue([triple[0], triple[1], triple[2]]));
        let mut words = [0; DEGREE];
        for word in &mut words {
            *word = accepted.next()?;
        }
        Some(Self(words))
    }
}

impl Add for Ext6 {
    type Output = Self;
    #[inline]
    fn add(self, other: Self) -> Self {
        Self(core::array::from_fn(|k| {
            add_residues(self.0[k], other.0[k])
        }))
    }
}

impl Sub for Ext6 {
    type Output = Self;
    #[inline]
    fn sub(self, other: Self) -> Self {
        Self(core::array::from_fn(|k| {
            sub_residues(self.0[k], other.0[k])
        }))
    }
}

impl Neg for Ext6 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::ZERO - self
    }
}

impl Mul for Ext6 {
    type Output = Self;
    /// 36 products of words. A coefficient of the plain product is a sum of
    /// at most six products below `q^2 < 2^46`, and the reduced coefficient
    /// `d_k + 7 d_(k+6)` is a sum of at most `(k + 1) + 7 (5 - k) <= 36`
    /// such products, below `2^52`.
    #[inline]
    fn mul(self, other: Self) -> Self {
        let mut product = [0_u64; PRODUCT];
        for (i, &left) in self.0.iter().enumerate() {
            for (j, &right) in other.0.iter().enumerate() {
                product[i + j] += u64::from(left) * u64::from(right);
            }
        }
        Self(core::array::from_fn(|k| {
            let high = if k + DEGREE < PRODUCT {
                NON_RESIDUE64 * product[k + DEGREE]
            } else {
                0
            };
            reduce55(product[k] + high)
        }))
    }
}

/// Sums of the coefficients of plain products, block after block: the sum
/// of a block is reduced before it is added, so an entry grows by less than
/// `q` a block.
struct Lazy([u64; PRODUCT]);

impl Lazy {
    const fn new() -> Self {
        Self([0; PRODUCT])
    }

    fn absorb(&mut self, block: &[u64; PRODUCT]) {
        for (sum, &term) in self.0.iter_mut().zip(block) {
            *sum += term % Q64;
        }
    }

    fn finish(&self) -> Ext6 {
        Ext6::from_product(&self.0)
    }
}

#[inline]
fn dot_slice(x: &[u32], y: &[u32]) -> u64 {
    let mut sum = 0_u64;
    for (&a, &b) in x.iter().zip(y) {
        sum += u64::from(a) * u64::from(b);
    }
    sum
}

/// `sums[i + j] += sum_c left[i][c] right[j][c]` over the cells `c`: 27
/// dot products of words via 1-level Karatsuba (3 + 3 split) for scalar
/// cells. NEON computes all 36 products directly to reuse the input vectors.
///
/// Preconditions: `left[0].len() <= BLOCK`, every `left[i].len() == count`,
/// every `right[j].len() >= count`, all input words are below `2 q < 2^24`,
/// and `sums` starts at zero.
///
/// Bounds: `l_sum, r_sum < 4 q < 2^25 < 2^32`;
/// `p0[k], p1[k] <= 3 * BLOCK * (2 q - 1)^2 < 2^57.6 < 2^64`;
/// `p2[k] <= 3 * BLOCK * (4 q - 2)^2 < 2^59.6 < 2^64`;
/// `p2[k] >= p0[k] + p1[k]` termwise (no borrow);
/// `sums[e] <= 6 * BLOCK * (2 q - 1)^2 < 2^58.6 < 2^64`.
#[inline]
fn add_products(left: [&[u32]; DEGREE], right: [&[u32]; DEGREE], sums: &mut [u64; PRODUCT]) {
    let count = left[0].len();
    debug_assert!(count <= BLOCK);
    debug_assert!(left.iter().all(|s| s.len() == count));
    debug_assert!(right.iter().all(|s| s.len() >= count));
    #[cfg(all(feature = "prover", target_arch = "aarch64", target_feature = "neon"))]
    let (left, right, count) = {
        let done = neon::products(&left, &right, sums);
        if done == count {
            return;
        }
        (
            left.map(|p| &p[done..]),
            right.map(|p| &p[done..]),
            count - done,
        )
    };
    let mut p0 = [0_u64; 5];
    let mut p1 = [0_u64; 5];
    let mut p2 = [0_u64; 5];
    let mut l_sum = [[0_u32; BLOCK]; 3];
    let mut r_sum = [[0_u32; BLOCK]; 3];
    for i in 0..3 {
        let (la, lb) = (left[i], left[i + 3]);
        let (ra, rb) = (right[i], right[i + 3]);
        let ls = &mut l_sum[i][..count];
        let rs = &mut r_sum[i][..count];
        for c in 0..count {
            ls[c] = la[c] + lb[c];
            rs[c] = ra[c] + rb[c];
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            p0[i + j] += dot_slice(left[i], right[j]);
            p1[i + j] += dot_slice(left[i + 3], right[j + 3]);
            p2[i + j] += dot_slice(&l_sum[i][..count], &r_sum[j][..count]);
        }
    }
    for k in 0..5 {
        sums[k] += p0[k];
        sums[k + 3] += p2[k] - p0[k] - p1[k];
        sums[k + 6] += p1[k];
    }
}

/// `sums[i] += sum_c left[i][c] right[c]`: six products of words a cell,
/// under the bound of [`add_products`].
#[inline]
fn add_base_products(left: [&[u32]; DEGREE], right: &[u32], sums: &mut [u64; PRODUCT]) {
    for (i, x) in left.iter().enumerate() {
        let mut sum = 0_u64;
        for (&a, &b) in x.iter().zip(right) {
            sum += u64::from(a) * u64::from(b);
        }
        sums[i] += sum;
    }
}

/// `out[c] = high[c] - low[c] + q`, in `(0, 2 q)`, for the cells of `low`.
#[inline]
fn difference(high: &[u32], low: &[u32], out: &mut [u32; BLOCK]) {
    for ((out, &high), &low) in out.iter_mut().zip(high).zip(low) {
        *out = high + Q - low;
    }
}

/// The first `cells` words of every plane of `block`.
fn head(block: &[[u32; BLOCK]; DEGREE], cells: usize) -> [&[u32]; DEGREE] {
    core::array::from_fn(|k| &block[k][..cells])
}

/// A table of elements, one vector of residues per coordinate. The live
/// cells are the first [`Planes::len`] of every vector.
#[derive(Clone, Debug)]
pub struct Planes {
    planes: [Vec<u32>; DEGREE],
    len: usize,
}

/// The cells of one task of [`Planes::chunks_mut`]: its words of every
/// coordinate.
pub type PlaneChunk<'a> = [&'a mut [u32]; DEGREE];

mod planes;
pub use planes::CombineTwoTask;

/// One task of [`Planes::folded_base_grouped`].
#[derive(Debug)]
pub struct BaseGroupedTask<'a, const M: usize> {
    src: &'a [u32],
    out: PlaneChunk<'a>,
    stride: usize,
    weights: [Ext6; M],
}
#[cfg_attr(any(), rustfmt::skip)] #[cfg(any(test, target_feature = "avx2", not(all(feature = "prover", target_arch = "x86_64"))))] // Only rustfmt sees the skip. Keep later line numbers stable.
impl<const M: usize> BaseGroupedTask<'_, M> {
    /// Fold `M` contiguous base-residue records per block with `M` extension
    /// weights: `M <= 64` products per coordinate fit below `2^52 < 2^55`.
    pub fn run(self) {
        let Self {
            src,
            mut out,
            stride,
            weights,
        } = self;
        let blocks = out[0].len() / stride;
        let block_src = M * stride;
        for (coord, plane) in out.iter_mut().enumerate() {
            let w: [u64; M] = core::array::from_fn(|m| u64::from(weights[m].0[coord]));
            for b in 0..blocks {
                let s_base = b * block_src;
                let dst = &mut plane[b * stride..(b + 1) * stride];
                #[cfg(all(feature = "prover", target_arch = "aarch64", target_feature = "neon"))]
                let done = neon::linear::<M, false>(
                    core::array::from_fn(|m| &src[s_base + m * stride..]), &w, dst,
                );
                #[cfg(not(all(feature = "prover", target_arch = "aarch64", target_feature = "neon")))]
                let done = 0;
                for i in done..stride {
                    let mut acc = 0_u64;
                    for m in 0..M {
                        acc += w[m] * u64::from(src[s_base + m * stride + i]);
                    }
                    dst[i] = reduce55(acc);
                }
            }
        }
    }
}

/// One task of [`Planes::fold_base_grouped_sum_with`].
#[derive(Debug)]
pub struct BaseGroupedSumTask<'a, const M: usize> {
    src_lo: &'a [u32],
    src_hi: &'a [u32],
    out_lo: PlaneChunk<'a>,
    out_hi: PlaneChunk<'a>,
    w_lo: [&'a [u32]; DEGREE],
    w_hi: [&'a [u32]; DEGREE],
    stride: usize,
    weights: [Ext6; M],
}
#[cfg_attr(any(), rustfmt::skip)] #[cfg(any(test, target_feature = "avx2", not(all(feature = "prover", target_arch = "x86_64"))))] // Only rustfmt sees the skip. Keep later line numbers stable.
impl<const M: usize> BaseGroupedSumTask<'_, M> {
    /// Fold both halves of a grouped block chunk from contiguous base residues
    /// and return their part of the next round's `[c0, c2]` pair sums.
    #[must_use]
    #[allow(
        clippy::needless_range_loop,
        reason = "the loop is written over the index"
    )]
    pub fn run(self) -> [Ext6; 2] {
        let Self {
            src_lo,
            src_hi,
            out_lo,
            out_hi,
            w_lo,
            w_hi,
            stride,
            weights,
        } = self;
        let blocks = out_lo[0].len() / stride;
        let block_src = M * stride;
        let w_coords: [[u64; M]; DEGREE] =
            core::array::from_fn(|coord| core::array::from_fn(|m| u64::from(weights[m].0[coord])));
        let (mut constant, mut leading) = (Lazy::new(), Lazy::new());
        let mut weight_steps = [[0_u32; BLOCK]; DEGREE];
        let mut value_steps = [[0_u32; BLOCK]; DEGREE];

        for b in 0..blocks {
            let s_base = b * block_src;
            let o_base = b * stride;
            let mut offset = 0;
            while offset < stride {
                let count = BLOCK.min(stride - offset);
                let out_start = o_base + offset;
                let out_end = out_start + count;
                for coord in 0..DEGREE {
                    let w = &w_coords[coord];
                    let dst_lo = &mut out_lo[coord][out_start..out_end];
                    let dst_hi = &mut out_hi[coord][out_start..out_end];
                    #[cfg(all(feature = "prover", target_arch = "aarch64", target_feature = "neon"))]
                    let done = {
                        let first = s_base + offset;
                        let lo = core::array::from_fn(|m| &src_lo[first + m * stride..]);
                        let hi = core::array::from_fn(|m| &src_hi[first + m * stride..]);
                        let done = neon::linear::<M, false>(lo, w, dst_lo);
                        neon::linear::<M, false>(hi, w, dst_hi);
                        difference(&dst_hi[..done], &dst_lo[..done], &mut value_steps[coord]);
                        done
                    };
                    #[cfg(not(all(feature = "prover", target_arch = "aarch64", target_feature = "neon")))]
                    let done = 0;
                    for i in done..count {
                        let cell = offset + i;
                        let mut lo_acc = 0_u64;
                        let mut hi_acc = 0_u64;
                        for m in 0..M {
                            let idx = s_base + m * stride + cell;
                            lo_acc += w[m] * u64::from(src_lo[idx]);
                            hi_acc += w[m] * u64::from(src_hi[idx]);
                        }
                        let vlo = reduce55(lo_acc);
                        let vhi = reduce55(hi_acc);
                        dst_lo[i] = vlo;
                        dst_hi[i] = vhi;
                        value_steps[coord][i] = vhi + Q - vlo;
                    }
                    difference(
                        &w_hi[coord][out_start..out_end],
                        &w_lo[coord][out_start..out_end],
                        &mut weight_steps[coord],
                    );
                }
                let wl: [&[u32]; DEGREE] = core::array::from_fn(|k| &w_lo[k][out_start..out_end]);
                let fl: [&[u32]; DEGREE] = core::array::from_fn(|k| &out_lo[k][out_start..out_end]);
                let mut sums = [0_u64; PRODUCT];
                add_products(wl, fl, &mut sums);
                constant.absorb(&sums);
                let mut sums = [0_u64; PRODUCT];
                add_products(
                    head(&weight_steps, count),
                    head(&value_steps, count),
                    &mut sums,
                );
                leading.absorb(&sums);
                offset += count;
            }
        }
        [constant.finish(), leading.finish()]
    }
}
#[cfg_attr(any(), rustfmt::skip)] #[cfg(any(test, target_feature = "avx2", not(all(feature = "prover", target_arch = "x86_64"))))] // Only rustfmt sees the skip. Keep later line numbers stable.
/// Multiply each cell of six coordinate planes `src` by `factor`, writing the
/// reduced words into `dst`.
///
/// Precondition: every `src` and `dst` slice has the same length, and every
/// input word in `src` is below `q`. Each matrix entry is below `q`, so each
/// accumulator satisfies `acc <= 6 * (q - 1)^2 < 2^48.6 < 2^55` before `reduce55`.
pub fn scale_plane_slices(src: &[&[u32]; DEGREE], factor: Ext6, dst: &mut [&mut [u32]; DEGREE]) {
    let len = src[0].len();
    debug_assert!(src.iter().all(|s| s.len() == len));
    debug_assert!(dst.iter().all(|d| d.len() == len));
    let matrix = multiplication_matrix(factor);
    let (s0, s1, s2, s3, s4, s5) = (src[0], src[1], src[2], src[3], src[4], src[5]);
    for (out, row) in dst.iter_mut().zip(&matrix) {
        let (r0, r1, r2, r3, r4, r5) = (row[0], row[1], row[2], row[3], row[4], row[5]);
        #[cfg(all(feature = "prover", target_arch = "aarch64", target_feature = "neon"))]
        let done = neon::linear::<DEGREE, false>(*src, row, &mut out[..len]);
        #[cfg(not(all(feature = "prover", target_arch = "aarch64", target_feature = "neon")))]
        let done = 0;
        for i in done..len {
            let acc = r0 * u64::from(s0[i])
                + r1 * u64::from(s1[i])
                + r2 * u64::from(s2[i])
                + r3 * u64::from(s3[i])
                + r4 * u64::from(s4[i])
                + r5 * u64::from(s5[i]);
            out[i] = reduce55(acc);
        }
    }
}
/// `sum_m M[k][m] d_m` with `M[k][m] = r_(k-m)` for `m <= k` and
/// `7 r_(k-m+6)` otherwise, every entry below `q`.
fn multiplication_matrix(r: Ext6) -> [[u64; DEGREE]; DEGREE] {
    core::array::from_fn(|k| {
        core::array::from_fn(|m| {
            if m <= k {
                u64::from(r.0[k - m])
            } else {
                (NON_RESIDUE64 * u64::from(r.0[k + DEGREE - m])) % Q64
            }
        })
    })
}

/// Write to `out`, coordinate by coordinate, the products of the elements
/// `values` by `factor`: 36 products of words an element, over contiguous
/// words. A word is a sum of six products below `q^2`, below `2^49` before
/// its reduction.
///
/// Panics if a plane of `out` does not hold one word per element.
pub fn scaled_planes(values: &[Ext6], factor: Ext6, out: &mut [&mut [u32]; DEGREE]) {
    assert!(
        out.iter().all(|plane| plane.len() == values.len()),
        "one word per element"
    );
    let matrix = multiplication_matrix(factor);
    let mut words = [[0_u32; BLOCK]; DEGREE];
    for (block, elements) in values.chunks(BLOCK).enumerate() {
        for (cell, element) in elements.iter().enumerate() {
            for (plane, word) in words.iter_mut().zip(element.0) {
                plane[cell] = word;
            }
        }
        let start = block * BLOCK;
        for (plane, row) in out.iter_mut().zip(&matrix) {
            let cells = &mut plane[start..start + elements.len()];
            for (cell, word) in cells.iter_mut().enumerate() {
                let mut value = 0_u64;
                for (factor, block) in row.iter().zip(&words) {
                    value += factor * u64::from(block[cell]);
                }
                *word = reduce55(value);
            }
        }
    }
}

/// One task of [`Planes::fold_with`].
#[derive(Debug)]
pub struct FoldTask<'a> {
    /// For every coordinate, the cells of the lower half, which are
    /// written, and those of the upper half.
    pairs: [(&'a mut [u32], &'a [u32]); DEGREE],
    matrix: [[u64; DEGREE]; DEGREE],
}
#[cfg_attr(any(), rustfmt::skip)] #[cfg(any(test, target_feature = "avx2", not(all(feature = "prover", target_arch = "x86_64"))))] // Only rustfmt sees the skip. Keep later line numbers stable.
impl FoldTask<'_> {
    /// Fold the cells of the task: 36 products of words and six reductions
    /// a pair. A difference is below `2 q` and an entry of the matrix below
    /// `q`, so a new word is below `q + 6 * 2 q^2 < 2^50` before its
    /// reduction.
    pub fn run(self) {
        let Self { mut pairs, matrix } = self;
        let cells = pairs[0].0.len();
        let mut differences = [[0_u32; BLOCK]; DEGREE];
        let mut start = 0;
        while start < cells {
            let end = start + BLOCK.min(cells - start);
            fold_cells(&mut pairs, &matrix, start, end, &mut differences);
            start = end;
        }
    }
}

/// For every coordinate of a table, cells that a fold writes and the cells
/// half the table above them.
type FoldPairs<'a> = [(&'a mut [u32], &'a [u32]); DEGREE];

#[cfg_attr(any(), rustfmt::skip)] #[cfg(any(test, target_feature = "avx2", not(all(feature = "prover", target_arch = "x86_64"))))] // Only rustfmt sees the skip. Keep later line numbers stable.
/// Fold the cells `start..end` of `pairs`, at most [`BLOCK`] of them, by
/// the matrix of a challenge: the lower cell becomes
/// `low + challenge (high - low)`. `differences` is scratch.
#[inline]
fn fold_cells(
    pairs: &mut FoldPairs<'_>,
    matrix: &[[u64; DEGREE]; DEGREE],
    start: usize,
    end: usize,
    differences: &mut [[u32; BLOCK]; DEGREE],
) {
    let count = end - start;
    for (block, pair) in differences.iter_mut().zip(pairs.iter()) {
        difference(&pair.1[start..end], &pair.0[start..end], block);
    }
    let (d0, d1, d2, d3, d4, d5) = (
        &differences[0][..count],
        &differences[1][..count],
        &differences[2][..count],
        &differences[3][..count],
        &differences[4][..count],
        &differences[5][..count],
    );
    for (pair, row) in pairs.iter_mut().zip(matrix) {
        let (r0, r1, r2, r3, r4, r5) = (row[0], row[1], row[2], row[3], row[4], row[5]);
        let low = &mut pair.0[start..end];
        #[cfg(all(feature = "prover", target_arch = "aarch64", target_feature = "neon"))]
        let done = neon::linear::<DEGREE, true>([d0,d1,d2,d3,d4,d5], row, low);
        #[cfg(not(all(feature = "prover", target_arch = "aarch64", target_feature = "neon")))]
        let done = 0;
        for cell in done..count {
            let value = u64::from(low[cell])
                + r0 * u64::from(d0[cell])
                + r1 * u64::from(d1[cell])
                + r2 * u64::from(d2[cell])
                + r3 * u64::from(d3[cell])
                + r4 * u64::from(d4[cell])
                + r5 * u64::from(d5[cell]);
            low[cell] = reduce55(value);
        }
    }
}

/// Write to the cells `start..end` of `out` the fold of the residues `low`
/// and `high` by `challenge`: six products of words a pair, each below
/// `q + 2 q^2 < 2^48` before its reduction.
#[inline]
fn fold_base_cells(
    low: &[u32],
    high: &[u32],
    out: &mut PlaneChunk<'_>,
    challenge: Ext6,
    start: usize,
    end: usize,
) {
    let (low, high) = (&low[start..end], &high[start..end]);
    #[cfg(all(feature = "prover", target_arch = "aarch64", target_feature = "neon"))]
    let done = neon::fold_base(low, high, out, challenge, start);
    #[cfg(not(all(feature = "prover", target_arch = "aarch64", target_feature = "neon")))]
    let done = 0;
    let (low, high) = (&low[done..], &high[done..]);
    let start = start + done;
    for (coordinate, (plane, factor)) in out.iter_mut().zip(challenge.0).enumerate() {
        let factor = u64::from(factor);
        for ((word, &low), &high) in plane[start..end].iter_mut().zip(low).zip(high) {
            let step = u64::from(high + Q - low);
            let constant = if coordinate == 0 { u64::from(low) } else { 0 };
            *word = reduce55(constant + factor * step);
        }
    }
}

/// The values of one task of a fold with the sums of the next round.
#[derive(Debug)]
enum FoldedValues<'a> {
    /// A table of elements, folded in place: its two quarters.
    Bound([FoldPairs<'a>; 2]),
    /// Residues, folded into the two quarters of a new table.
    Base {
        low: [&'a [u32]; 2],
        high: [&'a [u32]; 2],
        out: [PlaneChunk<'a>; 2],
        challenge: Ext6,
    },
}

/// One task of [`Planes::fold_sum_with`] and of
/// [`Planes::fold_sum_base_with`].
#[derive(Debug)]
pub struct FoldSumTask<'a> {
    /// The two quarters of the weights.
    weights: [FoldPairs<'a>; 2],
    values: FoldedValues<'a>,
    matrix: [[u64; DEGREE]; DEGREE],
}
#[cfg_attr(any(), rustfmt::skip)] #[cfg(any(test, target_feature = "avx2", not(all(feature = "prover", target_arch = "x86_64"))))] // Only rustfmt sees the skip. Keep later line numbers stable.
impl FoldSumTask<'_> {
    /// Fold the cells of the task and return their part of the two sums of
    /// the next round: the folds of [`FoldTask::run`] and of
    /// [`BaseFoldTask::run`], then the products of [`pair_sums`] on the
    /// folded words, block by block.
    #[must_use]
    pub fn run(self) -> [Ext6; 2] {
        let Self {
            mut weights,
            mut values,
            matrix,
        } = self;
        let cells = weights[0][0].0.len();
        let (mut constant, mut leading) = (Lazy::new(), Lazy::new());
        let mut weight_steps = [[0_u32; BLOCK]; DEGREE];
        let mut value_steps = [[0_u32; BLOCK]; DEGREE];
        let mut start = 0;
        while start < cells {
            let count = BLOCK.min(cells - start);
            let end = start + count;
            for pairs in &mut weights {
                fold_cells(pairs, &matrix, start, end, &mut weight_steps);
            }
            match &mut values {
                FoldedValues::Bound(quarters) => {
                    for pairs in quarters.iter_mut() {
                        fold_cells(pairs, &matrix, start, end, &mut value_steps);
                    }
                }
                FoldedValues::Base {
                    low,
                    high,
                    out,
                    challenge,
                } => {
                    for ((low, high), out) in low.iter().zip(high.iter()).zip(out.iter_mut()) {
                        fold_base_cells(low, high, out, *challenge, start, end);
                    }
                }
            }
            let w0: [&[u32]; DEGREE] = core::array::from_fn(|k| &weights[0][k].0[start..end]);
            let w1: [&[u32]; DEGREE] = core::array::from_fn(|k| &weights[1][k].0[start..end]);
            let (f0, f1): ([&[u32]; DEGREE], [&[u32]; DEGREE]) = match &values {
                FoldedValues::Bound(quarters) => (
                    core::array::from_fn(|k| &quarters[0][k].0[start..end]),
                    core::array::from_fn(|k| &quarters[1][k].0[start..end]),
                ),
                FoldedValues::Base { out, .. } => (
                    core::array::from_fn(|k| &out[0][k][start..end]),
                    core::array::from_fn(|k| &out[1][k][start..end]),
                ),
            };
            let mut sums = [0_u64; PRODUCT];
            add_products(w0, f0, &mut sums);
            constant.absorb(&sums);
            for k in 0..DEGREE {
                difference(w1[k], w0[k], &mut weight_steps[k]);
                difference(f1[k], f0[k], &mut value_steps[k]);
            }
            let mut sums = [0_u64; PRODUCT];
            add_products(
                head(&weight_steps, count),
                head(&value_steps, count),
                &mut sums,
            );
            leading.absorb(&sums);
            start = end;
        }
        [constant.finish(), leading.finish()]
    }
}

/// One task of [`Planes::folded_base`].
#[derive(Debug)]
pub struct BaseFoldTask<'a> {
    low: &'a [u32],
    high: &'a [u32],
    out: PlaneChunk<'a>,
    challenge: Ext6,
}

impl BaseFoldTask<'_> {
    /// Fold the cells of the task: six products of words a pair, each
    /// below `q + 2 q^2 < 2^48` before its reduction.
    pub fn run(self) {
        let Self {
            low,
            high,
            mut out,
            challenge,
        } = self;
        fold_base_cells(low, high, &mut out, challenge, 0, low.len());
    }
}
#[cfg_attr(any(), rustfmt::skip)] #[cfg(any(test, target_feature = "avx2", not(all(feature = "prover", target_arch = "x86_64"))))] // Only rustfmt sees the skip. Keep later line numbers stable.
/// The two sums of a round of a sum-check over a product `W f` of two
/// tables of one length, for the pairs `start..end` of the top variable:
/// `sum_c W_c f_c` over the lower half, and
/// `sum_c (W_(h+c) - W_c)(f_(h+c) - f_c)` with `h` half the length. They
/// are the value at zero and the leading coefficient of the round
/// polynomial. 72 products of words a pair.
#[must_use]
pub fn pair_sums(weights: &Planes, values: &Planes, start: usize, end: usize) -> [Ext6; 2] {
    assert_eq!(weights.len, values.len, "tables of one product");
    let half = weights.len / 2;
    assert!(start <= end && end <= half, "pairs of the top variable");
    let (mut constant, mut leading) = (Lazy::new(), Lazy::new());
    let mut weight_steps = [[0_u32; BLOCK]; DEGREE];
    let mut value_steps = [[0_u32; BLOCK]; DEGREE];
    let mut at = start;
    while at < end {
        let count = BLOCK.min(end - at);
        let (w0, w1) = (
            weights.range(at, at + count),
            weights.range(half + at, half + at + count),
        );
        let (f0, f1) = (
            values.range(at, at + count),
            values.range(half + at, half + at + count),
        );
        let mut sums = [0_u64; PRODUCT];
        add_products(w0, f0, &mut sums);
        constant.absorb(&sums);
        for k in 0..DEGREE {
            difference(w1[k], w0[k], &mut weight_steps[k]);
            difference(f1[k], f0[k], &mut value_steps[k]);
        }
        let mut sums = [0_u64; PRODUCT];
        add_products(
            head(&weight_steps, count),
            head(&value_steps, count),
            &mut sums,
        );
        leading.absorb(&sums);
        at += count;
    }
    [constant.finish(), leading.finish()]
}

/// [`pair_sums`] for values in the base field, residues below `q`: twelve
/// products of words a pair.
#[must_use]
pub fn pair_sums_base(weights: &Planes, values: &[u32], start: usize, end: usize) -> [Ext6; 2] {
    assert_eq!(weights.len, values.len(), "tables of one product");
    let half = weights.len / 2;
    assert!(start <= end && end <= half, "pairs of the top variable");
    let (mut constant, mut leading) = (Lazy::new(), Lazy::new());
    let mut weight_steps = [[0_u32; BLOCK]; DEGREE];
    let mut value_steps = [0_u32; BLOCK];
    let mut at = start;
    while at < end {
        let count = BLOCK.min(end - at);
        let (w0, w1) = (
            weights.range(at, at + count),
            weights.range(half + at, half + at + count),
        );
        let (f0, f1) = (
            &values[at..at + count],
            &values[half + at..half + at + count],
        );
        let mut sums = [0_u64; PRODUCT];
        add_base_products(w0, f0, &mut sums);
        constant.absorb(&sums);
        for k in 0..DEGREE {
            difference(w1[k], w0[k], &mut weight_steps[k]);
        }
        difference(f1, f0, &mut value_steps);
        let mut sums = [0_u64; PRODUCT];
        add_base_products(head(&weight_steps, count), &value_steps[..count], &mut sums);
        leading.absorb(&sums);
        at += count;
    }
    [constant.finish(), leading.finish()]
}

mod rows;
pub use rows::{row_sums, row_sums_base};

#[cfg_attr(any(), rustfmt::skip)] #[cfg(any(test, target_feature = "avx2", not(all(feature = "prover", target_arch = "x86_64"))))] // Only rustfmt sees the skip. Keep later line numbers stable.
/// `sum_c W_c f_c` over the live cells of two tables of one length.
#[must_use]
pub fn inner_product(weights: &Planes, values: &Planes) -> Ext6 {
    assert_eq!(weights.len, values.len, "tables of one product");
    let mut total = Lazy::new();
    let mut at = 0;
    while at < weights.len {
        let count = BLOCK.min(weights.len - at);
        let mut sums = [0_u64; PRODUCT];
        add_products(
            weights.range(at, at + count),
            values.range(at, at + count),
            &mut sums,
        );
        total.absorb(&sums);
        at += count;
    }
    total.finish()
}

/// `sum_c chunk_c values_c` for the cells of one run of a table of elements
/// and as many residues `values` below `q`: six products of words a cell.
///
/// Panics if a plane of the run holds fewer words than `values`.
#[must_use]
pub fn chunk_inner(chunk: &PlaneChunk<'_>, values: &[u32]) -> Ext6 {
    let mut total = Ext6::ZERO;
    let mut start = 0;
    while start < values.len() {
        let end = values.len().min(start + BLOCK);
        // `BLOCK` products below `q^2 < 2^46` meet in a coordinate.
        let mut sums = [0_u64; DEGREE];
        for (sum, plane) in sums.iter_mut().zip(chunk.iter()) {
            for (&word, &value) in plane[start..end].iter().zip(&values[start..end]) {
                *sum += u64::from(word) * u64::from(value);
            }
        }
        total = total + Ext6::from_sums(&sums);
        start = end;
    }
    total
}

mod tables;
pub use tables::{equality_table, joint_table, product_table};

/// Dimensions of the native quotient's wide round, checked by the aggregate on every target.
#[cfg(feature = "prover")]
pub mod wide_round {
    /// Records folded at once.
    pub const WIDE_FOLD: usize = 4;
    /// Rows of the public matrix.
    pub const MODULE_K: usize = 4;
}

/// NEON kernels for the native prover on AArch64.
#[cfg(all(feature = "prover", target_arch = "aarch64", target_feature = "neon"))]
#[allow(unsafe_code)] // Checked loads and stores on builds with NEON enabled.
pub mod neon;

/// The kernels of this module over the words of a table at the level of the CPU, chosen when
/// the program runs: in a build that holds the module, the entries of this module that it
/// names are its functions.
#[cfg(all(
    feature = "prover",
    target_arch = "x86_64",
    not(target_feature = "avx2")
))]
#[allow(unsafe_code)] // Entry into kernels compiled for CPU features, after their detection.
pub mod x86_rt;
#[cfg(all(
    not(test),
    feature = "prover",
    target_arch = "x86_64",
    not(target_feature = "avx2")
))]
pub use x86_rt::{inner_product, pair_sums, scale_plane_slices};

#[cfg(test)]
mod tests;
