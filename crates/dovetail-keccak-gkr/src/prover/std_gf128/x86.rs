#![allow(
    clippy::similar_names,
    clippy::cast_ptr_alignment,
    clippy::wildcard_imports,
    clippy::large_stack_arrays,
    clippy::needless_range_loop,
    clippy::needless_pass_by_value
)]
use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm256_bslli_epi128, _mm256_bsrli_epi128, _mm256_clmulepi64_epi128,
    _mm256_extracti128_si256, _mm256_set1_epi64x, _mm256_set_m128i, _mm256_setzero_si256,
    _mm256_xor_si256, _mm512_castsi512_si128, _mm512_castsi512_si256, _mm512_clmulepi64_epi128,
    _mm512_extracti32x4_epi32, _mm512_extracti64x4_epi64, _mm512_gf2p8affine_epi64_epi8,
    _mm512_loadu_si512, _mm512_set1_epi64, _mm512_setzero_si512, _mm512_storeu_si512,
    _mm512_ternarylogic_epi64, _mm512_unpackhi_epi64, _mm512_unpackhi_epi8, _mm512_unpacklo_epi64,
    _mm512_unpacklo_epi8, _mm512_xor_si512, _mm_bslli_si128, _mm_bsrli_si128, _mm_clmulepi64_si128,
    _mm_loadu_si128, _mm_set1_epi64x, _mm_set_epi64x, _mm_setzero_si128, _mm_storeu_si128,
    _mm_unpackhi_epi64, _mm_unpacklo_epi64, _mm_xor_si128,
};

use crate::kernels::{GROUP, GROUPS_PER_BLOCK};
use crate::primitives::field::{Unreduced, F};
use crate::x86_level::Level;

use super::{chi_lane_dots_portable, fold_row_planes_portable, Element, FoldTables, ROW_BITS};

const TILE_BITS: usize = 64;
const GF128_POLY: i64 = 0x87;

/// [`super::fold_keccak_row_groups`] with the kernels of `level`.
///
/// # Safety
/// The CPU must support `level`. `block` must hold positions `start..start + ROW_BITS`, eight
/// words each, and every `dst` slice at least `ROW_BITS` words. No pointer needs more than
/// `u64` alignment.
pub(super) unsafe fn fold_keccak_row_groups(
    level: Level,
    block: &[u64],
    start: usize,
    tables: &FoldTables,
    dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
) {
    match level {
        Level::Avx512 => {
            // SAFETY: the caller provides the level's features and the lengths.
            unsafe { fold_rows_gfni(block, start, &tables.matrices, dst) }
        }
        Level::Avx2 | Level::Pclmul | Level::Portable => {
            // SAFETY: every x86-64 CPU has SSE2, and the caller provides the lengths.
            unsafe { fold_rows_sse2(block, start, &tables.bytes, dst) }
        }
    }
}

/// The sixteen output bytes of a row fold, each as the sixteen `vgf2p8affineqb` matrices that
/// take the input bytes to it.
pub(super) type Matrices = [[u64; 16]; 16];

/// The matrices of the map whose byte tables are `tables`.
pub(super) fn matrices(tables: &[[Element; 256]; 2 * GROUP]) -> Matrices {
    let mut matrices = [[0; 16]; 16];
    for (input, table) in tables.iter().enumerate() {
        let images: [[u8; 16]; 8] = std::array::from_fn(|bit| {
            let [lo, hi] = table[1 << bit];
            (u128::from(lo) | u128::from(hi) << 64).to_le_bytes()
        });
        for (output, matrix) in matrices.iter_mut().enumerate() {
            // Byte `i` is the image of input bit `i`. The instruction wants byte `7 - o` to
            // select the input bits that output bit `o` sums.
            let columns = u64::from_le_bytes(images.map(|image| image[output]));
            matrix[input] = transpose_bits(columns).swap_bytes();
        }
    }
    matrices
}

/// Move bit `8 * i + j` to bit `8 * j + i`.
fn transpose_bits(mut x: u64) -> u64 {
    for (shift, mask) in [
        (7, 0x00aa_00aa_00aa_00aa),
        (14, 0x0000_cccc_0000_cccc),
        (28, 0x0000_0000_f0f0_f0f0),
    ] {
        let swap = (x ^ x >> shift) & mask;
        x ^= swap ^ swap << shift;
    }
    x
}

/// Interleave, in each 128-bit lane, the bytes of the first eight registers with those of the
/// last eight. The byte at place `p` of register `r` has the index `16 * r + p`, and this rotates
/// the eight bits of that index by one.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn interleave_bytes(r: &[__m512i; 16]) -> [__m512i; 16] {
    [
        _mm512_unpacklo_epi8(r[0], r[8]),
        _mm512_unpackhi_epi8(r[0], r[8]),
        _mm512_unpacklo_epi8(r[1], r[9]),
        _mm512_unpackhi_epi8(r[1], r[9]),
        _mm512_unpacklo_epi8(r[2], r[10]),
        _mm512_unpackhi_epi8(r[2], r[10]),
        _mm512_unpacklo_epi8(r[3], r[11]),
        _mm512_unpackhi_epi8(r[3], r[11]),
        _mm512_unpacklo_epi8(r[4], r[12]),
        _mm512_unpackhi_epi8(r[4], r[12]),
        _mm512_unpacklo_epi8(r[5], r[13]),
        _mm512_unpackhi_epi8(r[5], r[13]),
        _mm512_unpacklo_epi8(r[6], r[14]),
        _mm512_unpackhi_epi8(r[6], r[14]),
        _mm512_unpacklo_epi8(r[7], r[15]),
        _mm512_unpackhi_epi8(r[7], r[15]),
    ]
}

/// Transpose, in each 128-bit lane, the 16 x 16 bytes whose row `i` is register `i`: rotate the
/// index bits by four.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn transpose_bytes(rows: &[__m512i; 16]) -> [__m512i; 16] {
    interleave_bytes(&interleave_bytes(&interleave_bytes(&interleave_bytes(
        rows,
    ))))
}

/// Row fold by bit matrices. A block position is one register with a group in each 128-bit lane,
/// so sixteen positions are transposed to a register per input byte, mapped, and transposed back.
///
/// # Safety
/// The CPU must support AVX-512F, AVX-512BW and GFNI. `block` must hold positions
/// `start..start + ROW_BITS`, eight words each, and every `dst` slice at least `ROW_BITS`
/// words. No pointer needs more than `u64` alignment.
#[target_feature(enable = "avx512f,avx512bw,gfni")]
unsafe fn fold_rows_gfni(
    block: &[u64],
    start: usize,
    matrices: &Matrices,
    mut dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
) {
    const _: () = assert!(ROW_BITS.is_multiple_of(16) && GROUPS_PER_BLOCK == 4);
    for tile in (0..ROW_BITS).step_by(16) {
        let mut positions = [_mm512_setzero_si512(); 16];
        for (k, position) in positions.iter_mut().enumerate() {
            // SAFETY: `tile + k < ROW_BITS`, and the caller provides eight words at each of
            // the row's positions.
            *position =
                unsafe { _mm512_loadu_si512(block.as_ptr().add((start + tile + k) * 8).cast()) };
        }
        let inputs = transpose_bytes(&positions);
        let mut outputs = [_mm512_setzero_si512(); 16];
        for (output, matrices) in outputs.iter_mut().zip(matrices) {
            for i in (0..16).step_by(2) {
                let image = |i: usize| {
                    let matrix = _mm512_set1_epi64(matrices[i].cast_signed());
                    _mm512_gf2p8affine_epi64_epi8::<0>(inputs[i], matrix)
                };
                *output = _mm512_ternarylogic_epi64::<0x96>(*output, image(i), image(i + 1));
            }
        }
        let folded = transpose_bytes(&outputs);
        for k in (0..16).step_by(2) {
            let lo = _mm512_unpacklo_epi64(folded[k], folded[k + 1]);
            let hi = _mm512_unpackhi_epi64(folded[k], folded[k + 1]);
            let lanes = [
                [_mm512_castsi512_si128(lo), _mm512_castsi512_si128(hi)],
                [
                    _mm512_extracti32x4_epi32::<1>(lo),
                    _mm512_extracti32x4_epi32::<1>(hi),
                ],
                [
                    _mm512_extracti32x4_epi32::<2>(lo),
                    _mm512_extracti32x4_epi32::<2>(hi),
                ],
                [
                    _mm512_extracti32x4_epi32::<3>(lo),
                    _mm512_extracti32x4_epi32::<3>(hi),
                ],
            ];
            for ((dst_lo, dst_hi), [lo, hi]) in dst.iter_mut().zip(lanes) {
                // SAFETY: `tile + k + 2 <= ROW_BITS`, which the caller provides in every slice.
                unsafe {
                    _mm_storeu_si128(dst_lo.as_mut_ptr().add(tile + k).cast(), lo);
                    _mm_storeu_si128(dst_hi.as_mut_ptr().add(tile + k).cast(), hi);
                }
            }
        }
    }
}

/// 16 KiB L1D-tiled table fold (4 byte tables = 16 KiB + 4 KiB tile buffer = 20 KiB < 32 KiB L1D)
/// using baseline SSE2 128-bit loads/XORs.
///
/// # Safety
/// `block` must hold positions `start..start + ROW_BITS`, eight words each, and every `dst`
/// slice at least `ROW_BITS` words. No pointer needs more than `u64` alignment.
#[target_feature(enable = "sse2")]
unsafe fn fold_rows_sse2(
    block: &[u64],
    start: usize,
    tables: &[[Element; 256]; 2 * GROUP],
    mut dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
) {
    const _: () = assert!(ROW_BITS.is_multiple_of(TILE_BITS));
    // SAFETY: the caller provides the lengths; `start + tile + off` stays below
    // `start + ROW_BITS`, `tile + k + 2` stays within `ROW_BITS`, and a byte indexes a table of
    // 256 two-word entries.
    unsafe {
        let mut tmp = [[_mm_setzero_si128(); TILE_BITS]; GROUPS_PER_BLOCK];
        for tile in (0..ROW_BITS).step_by(TILE_BITS) {
            for pass in 0..4 {
                let wi = pass >> 1;
                let shift = (pass & 1) * 32;
                let t = &tables[4 * pass..4 * pass + 4];
                let t0 = t[0].as_ptr().cast::<__m128i>();
                let t1 = t[1].as_ptr().cast::<__m128i>();
                let t2 = t[2].as_ptr().cast::<__m128i>();
                let t3 = t[3].as_ptr().cast::<__m128i>();
                for off in 0..TILE_BITS {
                    let base = (start + tile + off) * 8;
                    for grp in 0..GROUPS_PER_BLOCK {
                        let w = (*block.get_unchecked(base + 2 * grp + wi) >> shift) as u32;
                        let v0 = _mm_loadu_si128(t0.add((w & 0xff) as usize));
                        let v1 = _mm_loadu_si128(t1.add(((w >> 8) & 0xff) as usize));
                        let v2 = _mm_loadu_si128(t2.add(((w >> 16) & 0xff) as usize));
                        let v3 = _mm_loadu_si128(t3.add((w >> 24) as usize));
                        let pair = _mm_xor_si128(_mm_xor_si128(v0, v1), _mm_xor_si128(v2, v3));
                        let slot = tmp.get_unchecked_mut(grp).get_unchecked_mut(off);
                        *slot = if pass == 0 {
                            pair
                        } else {
                            _mm_xor_si128(*slot, pair)
                        };
                    }
                }
            }
            for (grp, (lo, hi)) in dst.iter_mut().enumerate() {
                let lp = lo.as_mut_ptr().add(tile).cast::<__m128i>();
                let hp = hi.as_mut_ptr().add(tile).cast::<__m128i>();
                for k in (0..TILE_BITS).step_by(2) {
                    let a = *tmp.get_unchecked(grp).get_unchecked(k);
                    let b = *tmp.get_unchecked(grp).get_unchecked(k + 1);
                    _mm_storeu_si128(lp.add(k / 2), _mm_unpacklo_epi64(a, b));
                    _mm_storeu_si128(hp.add(k / 2), _mm_unpackhi_epi64(a, b));
                }
            }
        }
    }
}

/// [`super::fold_row_planes`] with the kernels of `level`.
///
/// # Safety
/// The CPU must support `level`, and `len` must be at most the length of each of the six planes.
pub(super) unsafe fn fold_row_planes(
    level: Level,
    dst: (&mut [u64], &mut [u64]),
    lo: (&[u64], &[u64]),
    hi: (&[u64], &[u64]),
    rho: F,
    len: usize,
) {
    match level {
        Level::Avx512 => {
            // SAFETY: the caller provides the level's features and bounds the length.
            unsafe { avx512::fold_row_planes(dst, lo, hi, rho, len) }
        }
        Level::Avx2 if level.multiplies_on_ymm() => {
            // SAFETY: the caller provides AVX2 and bounds the length; the guard found VPCLMULQDQ.
            unsafe { avx2_vpclmul::fold_row_planes(dst, lo, hi, rho, len) }
        }
        Level::Avx2 | Level::Pclmul => {
            // SAFETY: both levels include PCLMULQDQ, and the caller bounds the length.
            unsafe { pclmul::fold_row_planes(dst, lo, hi, rho, len) }
        }
        Level::Portable => fold_row_planes_portable(dst, lo, hi, rho, len),
    }
}

/// [`super::chi_lane_dots`] with the kernels of `level`.
///
/// # Safety
/// The CPU must support `level`, and `width` must be at most the length of each of the twelve planes.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn chi_lane_dots(
    level: Level,
    zero: &mut Unreduced,
    infinity: &mut Unreduced,
    endpoint: &mut Unreduced,
    weights: (&[u64], &[u64]),
    constant: (&[u64], &[u64]),
    a0: (&[u64], &[u64]),
    a1: (&[u64], &[u64]),
    b0: (&[u64], &[u64]),
    b1: (&[u64], &[u64]),
    kappa: F,
    width: usize,
    direct: bool,
) {
    match level {
        Level::Avx512 => {
            // SAFETY: the caller provides the level's features and bounds the length.
            unsafe {
                avx512::chi_lane_dots(
                    zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width,
                    direct,
                );
            }
        }
        Level::Avx2 if level.multiplies_on_ymm() => {
            // SAFETY: the caller provides AVX2 and bounds the length; the guard found VPCLMULQDQ.
            unsafe {
                avx2_vpclmul::chi_lane_dots(
                    zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width,
                    direct,
                );
            }
        }
        Level::Avx2 | Level::Pclmul => {
            // SAFETY: both levels include PCLMULQDQ, and the caller bounds the length.
            unsafe {
                pclmul::chi_lane_dots(
                    zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width,
                    direct,
                );
            }
        }
        Level::Portable => chi_lane_dots_portable(
            zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width, direct,
        ),
    }
}

/// 8-wide AVX-512 `GF(2^128)` kernels, with a register for the low words of eight elements and
/// one for their high words. Karatsuba multiplies three pairs of words per product and the
/// reduction two, so eight reduced products take ten `vpclmulqdq`.
mod avx512 {
    use super::*;

    /// Eight elements, by word.
    type Elements = [__m512i; 2];

    /// Products of eight pairs of elements, unreduced: those of the even positions, then those of
    /// the odd ones. Each is `[a0 * b0, (a0 + a1) * (b0 + b1), a1 * b1]`, 128 bits a lane.
    type Products = [[__m512i; 3]; 2];

    /// # Safety
    /// The CPU must support AVX-512F, AVX-512BW, AVX-512VL and VPCLMULQDQ. Both planes must
    /// hold `j + 8` words.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    unsafe fn load8(slices: (&[u64], &[u64]), j: usize) -> Elements {
        // SAFETY: the caller bounds `j + 8` by both planes; the loads are unaligned.
        unsafe {
            [
                _mm512_loadu_si512(slices.0.as_ptr().add(j).cast()),
                _mm512_loadu_si512(slices.1.as_ptr().add(j).cast()),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    fn splat(a: F) -> Elements {
        [
            _mm512_set1_epi64(a.c0.cast_signed()),
            _mm512_set1_epi64(a.c1.cast_signed()),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    fn xor(a: Elements, b: Elements) -> Elements {
        [_mm512_xor_si512(a[0], b[0]), _mm512_xor_si512(a[1], b[1])]
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        _mm512_ternarylogic_epi64::<0x96>(a, b, c)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    fn mul_wide(a: Elements, b: Elements) -> Products {
        let sa = _mm512_xor_si512(a[0], a[1]);
        let sb = _mm512_xor_si512(b[0], b[1]);
        [
            [
                _mm512_clmulepi64_epi128::<0x00>(a[0], b[0]),
                _mm512_clmulepi64_epi128::<0x00>(sa, sb),
                _mm512_clmulepi64_epi128::<0x00>(a[1], b[1]),
            ],
            [
                _mm512_clmulepi64_epi128::<0x11>(a[0], b[0]),
                _mm512_clmulepi64_epi128::<0x11>(sa, sb),
                _mm512_clmulepi64_epi128::<0x11>(a[1], b[1]),
            ],
        ]
    }

    /// The products of eight words and `poly`, by word.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    fn mul_poly(a: __m512i, poly: __m512i) -> Elements {
        let even = _mm512_clmulepi64_epi128::<0x00>(a, poly);
        let odd = _mm512_clmulepi64_epi128::<0x11>(a, poly);
        [
            _mm512_unpacklo_epi64(even, odd),
            _mm512_unpackhi_epi64(even, odd),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    fn mul(a: Elements, b: Elements, poly: __m512i) -> Elements {
        let [even, odd] = mul_wide(a, b);
        // The partial products that start at word 1.
        let even_mid = xor3(even[1], even[0], even[2]);
        let odd_mid = xor3(odd[1], odd[0], odd[2]);
        let words = [
            _mm512_unpacklo_epi64(even[0], odd[0]),
            _mm512_xor_si512(
                _mm512_unpackhi_epi64(even[0], odd[0]),
                _mm512_unpacklo_epi64(even_mid, odd_mid),
            ),
            _mm512_xor_si512(
                _mm512_unpacklo_epi64(even[2], odd[2]),
                _mm512_unpackhi_epi64(even_mid, odd_mid),
            ),
            _mm512_unpackhi_epi64(even[2], odd[2]),
        ];
        // Word 3 folds into words 1 and 2, then word 2 into words 0 and 1.
        let top = mul_poly(words[3], poly);
        let next = mul_poly(_mm512_xor_si512(words[2], top[1]), poly);
        [
            _mm512_xor_si512(words[0], next[0]),
            xor3(words[1], top[0], next[1]),
        ]
    }

    /// Add eight products to a running sum of the three partial products.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    fn add_products(acc: &mut [__m512i; 3], a: Elements, b: Elements) {
        let [even, odd] = mul_wide(a, b);
        for (acc, (even, odd)) in acc.iter_mut().zip(even.into_iter().zip(odd)) {
            *acc = xor3(*acc, even, odd);
        }
    }

    /// The XOR of the four 128-bit lanes.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    fn xor_lanes(v: __m512i) -> u128 {
        let half = _mm256_xor_si256(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
        let lane = _mm_xor_si128(
            _mm256_extracti128_si256::<0>(half),
            _mm256_extracti128_si256::<1>(half),
        );
        // SAFETY: `__m128i` and `u128` have identical 16-byte layout on LE x86_64.
        unsafe { core::mem::transmute::<__m128i, u128>(lane) }
    }

    /// The sum that [`add_products`] accumulated.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    fn finish(acc: [__m512i; 3]) -> Unreduced {
        let [lo, cross, hi] = acc.map(|acc| xor_lanes(acc));
        let mid = cross ^ lo ^ hi;
        Unreduced::from_limbs([lo ^ mid << 64, hi ^ mid >> 64])
    }

    /// # Safety
    /// The CPU must support AVX-512F, AVX-512BW, AVX-512VL and VPCLMULQDQ. `len` must be at most
    /// the length of each of the six planes. No pointer needs more than `u64` alignment.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    pub(super) unsafe fn fold_row_planes(
        dst: (&mut [u64], &mut [u64]),
        lo: (&[u64], &[u64]),
        hi: (&[u64], &[u64]),
        rho: F,
        len: usize,
    ) {
        let challenge = splat(rho);
        let poly = _mm512_set1_epi64(GF128_POLY);
        let main = len & !7;
        // SAFETY: `j + 8 <= main <= len`, and the caller bounds `len` by every plane.
        unsafe {
            for j in (0..main).step_by(8) {
                let l = load8(lo, j);
                let folded = xor(l, mul(xor(l, load8(hi, j)), challenge, poly));
                _mm512_storeu_si512(dst.0.as_mut_ptr().add(j).cast(), folded[0]);
                _mm512_storeu_si512(dst.1.as_mut_ptr().add(j).cast(), folded[1]);
            }
        }
        if main < len {
            fold_row_planes_portable(
                (&mut dst.0[main..], &mut dst.1[main..]),
                (&lo.0[main..], &lo.1[main..]),
                (&hi.0[main..], &hi.1[main..]),
                rho,
                len - main,
            );
        }
    }

    /// # Safety
    /// The CPU must support AVX-512F, AVX-512BW, AVX-512VL and VPCLMULQDQ. `width` must be at
    /// most the length of each of the twelve planes. No pointer needs more than `u64`
    /// alignment.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    pub(super) unsafe fn chi_lane_dots(
        zero: &mut Unreduced,
        infinity: &mut Unreduced,
        endpoint: &mut Unreduced,
        weights: (&[u64], &[u64]),
        constant: (&[u64], &[u64]),
        a0: (&[u64], &[u64]),
        a1: (&[u64], &[u64]),
        b0: (&[u64], &[u64]),
        b1: (&[u64], &[u64]),
        kappa: F,
        width: usize,
        direct: bool,
    ) {
        let kap = splat(kappa);
        let poly = _mm512_set1_epi64(GF128_POLY);
        let (mut z_acc, mut i_acc, mut e_acc) = (
            [_mm512_setzero_si512(); 3],
            [_mm512_setzero_si512(); 3],
            [_mm512_setzero_si512(); 3],
        );
        let main = width & !7;
        // SAFETY: `j + 8 <= main <= width`, and the caller bounds `width` by every plane.
        unsafe {
            for j in (0..main).step_by(8) {
                let w = load8(weights, j);
                let c = load8(constant, j);
                let t0a = load8(a0, j);
                let t1a = load8(a1, j);
                let t0b = load8(b0, j);
                let t1b = load8(b1, j);
                add_products(&mut z_acc, xor(mul(xor(t0a, kap), w, poly), c), t0b);
                add_products(&mut i_acc, mul(xor(t0a, t1a), w, poly), xor(t0b, t1b));
                if direct {
                    add_products(&mut e_acc, xor(mul(xor(t1a, kap), w, poly), c), t1b);
                }
            }
        }
        *zero ^= finish(z_acc);
        *infinity ^= finish(i_acc);
        if direct {
            *endpoint ^= finish(e_acc);
        }
        if main < width {
            chi_lane_dots_portable(
                zero,
                infinity,
                endpoint,
                (&weights.0[main..], &weights.1[main..]),
                (&constant.0[main..], &constant.1[main..]),
                (&a0.0[main..], &a0.1[main..]),
                (&a1.0[main..], &a1.1[main..]),
                (&b0.0[main..], &b0.1[main..]),
                (&b1.0[main..], &b1.1[main..]),
                kappa,
                width - main,
                direct,
            );
        }
    }
}

/// 2-wide AVX2 + VPCLMULQDQ YMM `GF(2^128)` kernels (for AVX2-only CPUs with VPCLMULQDQ).
mod avx2_vpclmul {
    use super::*;

    /// # Safety
    /// The CPU must support AVX2 and VPCLMULQDQ. Both planes must
    /// hold `j + 2` words.
    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    unsafe fn load2(slices: (&[u64], &[u64]), j: usize) -> __m256i {
        // SAFETY: the caller bounds `j + 2` by both planes; the loads are unaligned.
        unsafe {
            let lo = _mm_loadu_si128(slices.0.as_ptr().add(j).cast());
            let hi = _mm_loadu_si128(slices.1.as_ptr().add(j).cast());
            _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi))
        }
    }

    /// # Safety
    /// The CPU must support AVX2 and VPCLMULQDQ. Both planes must
    /// hold `j + 2` words.
    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    unsafe fn store2(dst: (&mut [u64], &mut [u64]), j: usize, v: __m256i) {
        // SAFETY: the caller bounds `j + 2` by both planes; the stores are unaligned.
        unsafe {
            let a = _mm256_extracti128_si256::<0>(v);
            let b = _mm256_extracti128_si256::<1>(v);
            _mm_storeu_si128(dst.0.as_mut_ptr().add(j).cast(), _mm_unpacklo_epi64(a, b));
            _mm_storeu_si128(dst.1.as_mut_ptr().add(j).cast(), _mm_unpackhi_epi64(a, b));
        }
    }

    /// # Safety
    /// The CPU must support AVX2 and VPCLMULQDQ.
    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    unsafe fn mul2_wide(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
        let p00 = _mm256_clmulepi64_epi128::<0x00>(a, b);
        let p11 = _mm256_clmulepi64_epi128::<0x11>(a, b);
        let p01 = _mm256_clmulepi64_epi128::<0x01>(a, b);
        let p10 = _mm256_clmulepi64_epi128::<0x10>(a, b);
        let mid = _mm256_xor_si256(p01, p10);
        let lo = _mm256_xor_si256(p00, _mm256_bslli_epi128::<8>(mid));
        let hi = _mm256_xor_si256(p11, _mm256_bsrli_epi128::<8>(mid));
        (lo, hi)
    }

    /// # Safety
    /// The CPU must support AVX2 and VPCLMULQDQ.
    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    unsafe fn reduce2(lo: __m256i, hi: __m256i, poly: __m256i) -> __m256i {
        let t1 = _mm256_clmulepi64_epi128::<0x11>(hi, poly);
        let lo_p = _mm256_xor_si256(lo, _mm256_bslli_epi128::<8>(t1));
        let h0_p = _mm256_xor_si256(hi, _mm256_bsrli_epi128::<8>(t1));
        let t0 = _mm256_clmulepi64_epi128::<0x00>(h0_p, poly);
        _mm256_xor_si256(lo_p, t0)
    }

    /// # Safety
    /// The CPU must support AVX2 and VPCLMULQDQ.
    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    unsafe fn mul2(a: __m256i, b: __m256i, poly: __m256i) -> __m256i {
        let (lo, hi) = mul2_wide(a, b);
        reduce2(lo, hi, poly)
    }

    /// # Safety
    /// The CPU must support AVX2 and VPCLMULQDQ.
    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    unsafe fn hxor_ymm(v: __m256i) -> u128 {
        let x128 = _mm_xor_si128(
            _mm256_extracti128_si256::<0>(v),
            _mm256_extracti128_si256::<1>(v),
        );
        // SAFETY: `__m128i` and `u128` have identical 16-byte layout on LE x86_64.
        unsafe { core::mem::transmute::<__m128i, u128>(x128) }
    }

    /// # Safety
    /// The CPU must support AVX2 and VPCLMULQDQ. `len` must be at most the
    /// length of each of the six planes. No pointer needs more than `u64` alignment.
    #[target_feature(enable = "avx2,vpclmulqdq")]
    pub(super) unsafe fn fold_row_planes(
        dst: (&mut [u64], &mut [u64]),
        lo: (&[u64], &[u64]),
        hi: (&[u64], &[u64]),
        rho: F,
        len: usize,
    ) {
        let ch128 = _mm_set_epi64x(rho.c1.cast_signed(), rho.c0.cast_signed());
        let ch = _mm256_set_m128i(ch128, ch128);
        let poly = _mm256_set1_epi64x(GF128_POLY);
        let main = len & !1;
        // SAFETY: `j + 2 <= main <= len`, and the caller bounds `len` by every plane.
        unsafe {
            for j in (0..main).step_by(2) {
                let l = load2(lo, j);
                let h = load2(hi, j);
                let folded = mul2(_mm256_xor_si256(l, h), ch, poly);
                store2((dst.0, dst.1), j, _mm256_xor_si256(l, folded));
            }
        }
        if main < len {
            fold_row_planes_portable(
                (&mut dst.0[main..], &mut dst.1[main..]),
                (&lo.0[main..], &lo.1[main..]),
                (&hi.0[main..], &hi.1[main..]),
                rho,
                len - main,
            );
        }
    }

    /// # Safety
    /// The CPU must support AVX2 and VPCLMULQDQ. `width` must be at most the
    /// length of each of the twelve planes. No pointer needs more than `u64` alignment.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    pub(super) unsafe fn chi_lane_dots(
        zero: &mut Unreduced,
        infinity: &mut Unreduced,
        endpoint: &mut Unreduced,
        weights: (&[u64], &[u64]),
        constant: (&[u64], &[u64]),
        a0: (&[u64], &[u64]),
        a1: (&[u64], &[u64]),
        b0: (&[u64], &[u64]),
        b1: (&[u64], &[u64]),
        kappa: F,
        width: usize,
        direct: bool,
    ) {
        let kap128 = _mm_set_epi64x(kappa.c1.cast_signed(), kappa.c0.cast_signed());
        let kap = _mm256_set_m128i(kap128, kap128);
        let poly = _mm256_set1_epi64x(GF128_POLY);
        let (mut z_lo, mut z_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut i_lo, mut i_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut e_lo, mut e_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let main = width & !1;
        // SAFETY: `j + 2 <= main <= width`, and the caller bounds `width` by every plane.
        unsafe {
            for j in (0..main).step_by(2) {
                let w = load2(weights, j);
                let c = load2(constant, j);
                let t0a = load2(a0, j);
                let t1a = load2(a1, j);
                let t0b = load2(b0, j);
                let t1b = load2(b1, j);

                let q0 = _mm256_xor_si256(mul2(w, _mm256_xor_si256(t0a, kap), poly), c);
                let (pz_lo, pz_hi) = mul2_wide(q0, t0b);
                z_lo = _mm256_xor_si256(z_lo, pz_lo);
                z_hi = _mm256_xor_si256(z_hi, pz_hi);

                let qi = mul2(w, _mm256_xor_si256(t0a, t1a), poly);
                let (pi_lo, pi_hi) = mul2_wide(qi, _mm256_xor_si256(t0b, t1b));
                i_lo = _mm256_xor_si256(i_lo, pi_lo);
                i_hi = _mm256_xor_si256(i_hi, pi_hi);

                if direct {
                    let q1 = _mm256_xor_si256(mul2(w, _mm256_xor_si256(t1a, kap), poly), c);
                    let (pe_lo, pe_hi) = mul2_wide(q1, t1b);
                    e_lo = _mm256_xor_si256(e_lo, pe_lo);
                    e_hi = _mm256_xor_si256(e_hi, pe_hi);
                }
            }
        }
        *zero ^= Unreduced::from_limbs([hxor_ymm(z_lo), hxor_ymm(z_hi)]);
        *infinity ^= Unreduced::from_limbs([hxor_ymm(i_lo), hxor_ymm(i_hi)]);
        if direct {
            *endpoint ^= Unreduced::from_limbs([hxor_ymm(e_lo), hxor_ymm(e_hi)]);
        }
        if main < width {
            chi_lane_dots_portable(
                zero,
                infinity,
                endpoint,
                (&weights.0[main..], &weights.1[main..]),
                (&constant.0[main..], &constant.1[main..]),
                (&a0.0[main..], &a0.1[main..]),
                (&a1.0[main..], &a1.1[main..]),
                (&b0.0[main..], &b0.1[main..]),
                (&b1.0[main..], &b1.1[main..]),
                kappa,
                width - main,
                direct,
            );
        }
    }
}

/// 1-wide PCLMULQDQ XMM `GF(2^128)` kernels (for pure AVX2/SSE CPUs without VPCLMULQDQ).
mod pclmul {
    use super::*;

    /// # Safety
    /// The CPU must support PCLMULQDQ.
    #[inline]
    #[target_feature(enable = "pclmulqdq")]
    unsafe fn mul1_wide(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
        let p00 = _mm_clmulepi64_si128::<0x00>(a, b);
        let p11 = _mm_clmulepi64_si128::<0x11>(a, b);
        let p01 = _mm_clmulepi64_si128::<0x01>(a, b);
        let p10 = _mm_clmulepi64_si128::<0x10>(a, b);
        let mid = _mm_xor_si128(p01, p10);
        let lo = _mm_xor_si128(p00, _mm_bslli_si128::<8>(mid));
        let hi = _mm_xor_si128(p11, _mm_bsrli_si128::<8>(mid));
        (lo, hi)
    }

    /// # Safety
    /// The CPU must support PCLMULQDQ.
    #[inline]
    #[target_feature(enable = "pclmulqdq")]
    unsafe fn reduce1(lo: __m128i, hi: __m128i, poly: __m128i) -> __m128i {
        let t1 = _mm_clmulepi64_si128::<0x11>(hi, poly);
        let lo_p = _mm_xor_si128(lo, _mm_bslli_si128::<8>(t1));
        let h0_p = _mm_xor_si128(hi, _mm_bsrli_si128::<8>(t1));
        let t0 = _mm_clmulepi64_si128::<0x00>(h0_p, poly);
        _mm_xor_si128(lo_p, t0)
    }

    /// # Safety
    /// The CPU must support PCLMULQDQ.
    #[inline]
    #[target_feature(enable = "pclmulqdq")]
    unsafe fn mul1(a: __m128i, b: __m128i, poly: __m128i) -> __m128i {
        let (lo, hi) = mul1_wide(a, b);
        reduce1(lo, hi, poly)
    }

    /// # Safety
    /// The CPU must support PCLMULQDQ.
    #[inline]
    #[target_feature(enable = "pclmulqdq")]
    unsafe fn to_u128(v: __m128i) -> u128 {
        // SAFETY: `__m128i` and `u128` have identical 16-byte layout on LE x86_64.
        unsafe { core::mem::transmute::<__m128i, u128>(v) }
    }

    /// # Safety
    /// The CPU must support PCLMULQDQ. `len` must be at most the
    /// length of each of the six planes. The accesses are checked.
    #[target_feature(enable = "pclmulqdq")]
    pub(super) unsafe fn fold_row_planes(
        dst: (&mut [u64], &mut [u64]),
        lo: (&[u64], &[u64]),
        hi: (&[u64], &[u64]),
        rho: F,
        len: usize,
    ) {
        let ch = _mm_set_epi64x(rho.c1.cast_signed(), rho.c0.cast_signed());
        let poly = _mm_set1_epi64x(GF128_POLY);
        for j in 0..len {
            let l = _mm_set_epi64x(lo.1[j].cast_signed(), lo.0[j].cast_signed());
            let h = _mm_set_epi64x(hi.1[j].cast_signed(), hi.0[j].cast_signed());
            let out = _mm_xor_si128(l, mul1(_mm_xor_si128(l, h), ch, poly));
            let bits = to_u128(out);
            dst.0[j] = bits as u64;
            dst.1[j] = (bits >> 64) as u64;
        }
    }

    /// # Safety
    /// The CPU must support PCLMULQDQ. `width` must be at most the
    /// length of each of the twelve planes. The accesses are checked.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "pclmulqdq")]
    pub(super) unsafe fn chi_lane_dots(
        zero: &mut Unreduced,
        infinity: &mut Unreduced,
        endpoint: &mut Unreduced,
        weights: (&[u64], &[u64]),
        constant: (&[u64], &[u64]),
        a0: (&[u64], &[u64]),
        a1: (&[u64], &[u64]),
        b0: (&[u64], &[u64]),
        b1: (&[u64], &[u64]),
        kappa: F,
        width: usize,
        direct: bool,
    ) {
        let kap = _mm_set_epi64x(kappa.c1.cast_signed(), kappa.c0.cast_signed());
        let poly = _mm_set1_epi64x(GF128_POLY);
        let (mut z_lo, mut z_hi) = (_mm_setzero_si128(), _mm_setzero_si128());
        let (mut i_lo, mut i_hi) = (_mm_setzero_si128(), _mm_setzero_si128());
        let (mut e_lo, mut e_hi) = (_mm_setzero_si128(), _mm_setzero_si128());
        for j in 0..width {
            let w = _mm_set_epi64x(weights.1[j].cast_signed(), weights.0[j].cast_signed());
            let c = _mm_set_epi64x(constant.1[j].cast_signed(), constant.0[j].cast_signed());
            let t0a = _mm_set_epi64x(a0.1[j].cast_signed(), a0.0[j].cast_signed());
            let t1a = _mm_set_epi64x(a1.1[j].cast_signed(), a1.0[j].cast_signed());
            let t0b = _mm_set_epi64x(b0.1[j].cast_signed(), b0.0[j].cast_signed());
            let t1b = _mm_set_epi64x(b1.1[j].cast_signed(), b1.0[j].cast_signed());

            let q0 = _mm_xor_si128(mul1(w, _mm_xor_si128(t0a, kap), poly), c);
            let (pz_lo, pz_hi) = mul1_wide(q0, t0b);
            z_lo = _mm_xor_si128(z_lo, pz_lo);
            z_hi = _mm_xor_si128(z_hi, pz_hi);

            let qi = mul1(w, _mm_xor_si128(t0a, t1a), poly);
            let (pi_lo, pi_hi) = mul1_wide(qi, _mm_xor_si128(t0b, t1b));
            i_lo = _mm_xor_si128(i_lo, pi_lo);
            i_hi = _mm_xor_si128(i_hi, pi_hi);

            if direct {
                let q1 = _mm_xor_si128(mul1(w, _mm_xor_si128(t1a, kap), poly), c);
                let (pe_lo, pe_hi) = mul1_wide(q1, t1b);
                e_lo = _mm_xor_si128(e_lo, pe_lo);
                e_hi = _mm_xor_si128(e_hi, pe_hi);
            }
        }
        *zero ^= Unreduced::from_limbs([to_u128(z_lo), to_u128(z_hi)]);
        *infinity ^= Unreduced::from_limbs([to_u128(i_lo), to_u128(i_hi)]);
        if direct {
            *endpoint ^= Unreduced::from_limbs([to_u128(e_lo), to_u128(e_hi)]);
        }
    }
}
