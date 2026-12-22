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
    _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set1_epi64x, _mm256_set_m128i,
    _mm256_setzero_si256, _mm256_storeu_si256, _mm256_xor_si256, _mm512_bslli_epi128,
    _mm512_bsrli_epi128, _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_clmulepi64_epi128,
    _mm512_extracti64x4_epi64, _mm512_permutex2var_epi64, _mm512_permutexvar_epi64,
    _mm512_set1_epi64, _mm512_setr_epi64, _mm512_setzero_si512, _mm512_xor_si512, _mm_bslli_si128,
    _mm_bsrli_si128, _mm_clmulepi64_si128, _mm_loadu_si128, _mm_set1_epi64x, _mm_set_epi64x,
    _mm_setzero_si128, _mm_storeu_si128, _mm_ternarylogic_epi64, _mm_unpackhi_epi64,
    _mm_unpacklo_epi64, _mm_xor_si128,
};
use std::sync::OnceLock;

use crate::kernels::{GROUP, GROUPS_PER_BLOCK};
use crate::primitives::field::{Unreduced, F};

use super::{chi_lane_dots_portable, fold_row_planes_portable, Element, ROW_BITS};

const TILE_BITS: usize = 64;
const GF128_POLY: i64 = 0x87;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StdLevel {
    Portable,
    Pclmul,
    Avx2Pclmul,
    Avx2Vpclmul,
    Avx512,
}

fn detect_level() -> StdLevel {
    static LEVEL: OnceLock<StdLevel> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let has_pclmul = std::arch::is_x86_feature_detected!("pclmulqdq");
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        let has_vpclmul = std::arch::is_x86_feature_detected!("vpclmulqdq");
        let has_avx512 = has_pclmul
            && has_vpclmul
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl");
        match std::env::var("DOVETAIL_KECCAK_GKR_KERNELS").ok().as_deref() {
            Some("portable") => StdLevel::Portable,
            Some("pclmul") if has_pclmul => StdLevel::Pclmul,
            Some("avx2") if has_avx2 && has_vpclmul => StdLevel::Avx2Vpclmul,
            Some("avx2") if has_avx2 && has_pclmul => StdLevel::Avx2Pclmul,
            Some("avx512") if has_avx512 => StdLevel::Avx512,
            _ => {
                if has_avx512 {
                    StdLevel::Avx512
                } else if has_avx2 && has_vpclmul {
                    StdLevel::Avx2Vpclmul
                } else if has_avx2 && has_pclmul {
                    StdLevel::Avx2Pclmul
                } else if has_pclmul {
                    StdLevel::Pclmul
                } else {
                    StdLevel::Portable
                }
            }
        }
    })
}

/// [`super::fold_keccak_row_groups`] on the detected level.
///
/// # Safety
/// `block` must hold positions `start..start + ROW_BITS`, eight words each, and every `dst`
/// slice at least `ROW_BITS` words. No pointer needs more than `u64` alignment.
pub(super) unsafe fn fold_keccak_row_groups(
    block: &[u64],
    start: usize,
    tables: &[[Element; 256]; 2 * GROUP],
    dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
) {
    match detect_level() {
        StdLevel::Avx512 => {
            // SAFETY: `detect_level` found AVX-512F and AVX-512VL, and the caller provides the
            // lengths.
            unsafe { fold_rows_avx512vl(block, start, tables, dst) }
        }
        StdLevel::Avx2Vpclmul | StdLevel::Avx2Pclmul | StdLevel::Pclmul | StdLevel::Portable => {
            // SAFETY: every x86-64 CPU has SSE2, and the caller provides the lengths.
            unsafe { fold_rows_sse2(block, start, tables, dst) }
        }
    }
}

/// 16 KiB L1D-tiled table fold (4 byte tables = 16 KiB + 4 KiB tile buffer = 20 KiB < 32 KiB L1D)
/// using AVX-512VL 3-way `_mm_ternarylogic_epi64::<0x96>`.
///
/// # Safety
/// The CPU must support AVX-512F and AVX-512VL. `block` must hold positions
/// `start..start + ROW_BITS`, eight words each, and every `dst` slice at least `ROW_BITS`
/// words. No pointer needs more than `u64` alignment.
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn fold_rows_avx512vl(
    block: &[u64],
    start: usize,
    tables: &[[Element; 256]; 2 * GROUP],
    mut dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
) {
    const _: () = assert!(ROW_BITS.is_multiple_of(TILE_BITS));
    // SAFETY: the caller provides AVX-512F/VL and the lengths; `start + tile + off` stays below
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
                        let slot = tmp.get_unchecked_mut(grp).get_unchecked_mut(off);
                        let x012 = _mm_ternarylogic_epi64::<0x96>(v0, v1, v2);
                        *slot = if pass == 0 {
                            _mm_xor_si128(x012, v3)
                        } else {
                            _mm_ternarylogic_epi64::<0x96>(*slot, x012, v3)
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

/// 16 KiB L1D-tiled table fold using baseline SSE2 128-bit loads/XORs.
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

/// [`super::fold_row_planes`] on the detected level.
///
/// # Safety
/// `len` must be at most the length of each of the six planes.
pub(super) unsafe fn fold_row_planes(
    dst: (&mut [u64], &mut [u64]),
    lo: (&[u64], &[u64]),
    hi: (&[u64], &[u64]),
    rho: F,
    len: usize,
) {
    match detect_level() {
        StdLevel::Avx512 => {
            // SAFETY: `detect_level` found AVX-512F + BW + VL + VPCLMULQDQ, and the caller bounds the length.
            unsafe { avx512::fold_row_planes(dst, lo, hi, rho, len) }
        }
        StdLevel::Avx2Vpclmul => {
            // SAFETY: `detect_level` found AVX2 + VPCLMULQDQ, and the caller bounds the length.
            unsafe { avx2_vpclmul::fold_row_planes(dst, lo, hi, rho, len) }
        }
        StdLevel::Avx2Pclmul | StdLevel::Pclmul => {
            // SAFETY: `detect_level` found PCLMULQDQ, and the caller bounds the length.
            unsafe { pclmul::fold_row_planes(dst, lo, hi, rho, len) }
        }
        StdLevel::Portable => fold_row_planes_portable(dst, lo, hi, rho, len),
    }
}

/// [`super::chi_lane_dots`] on the detected level.
///
/// # Safety
/// `width` must be at most the length of each of the twelve planes.
#[allow(clippy::too_many_arguments)]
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
    match detect_level() {
        StdLevel::Avx512 => {
            // SAFETY: `detect_level` found AVX-512F + BW + VL + VPCLMULQDQ, and the caller bounds the length.
            unsafe {
                avx512::chi_lane_dots(
                    zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width,
                    direct,
                );
            }
        }
        StdLevel::Avx2Vpclmul => {
            // SAFETY: `detect_level` found AVX2 + VPCLMULQDQ, and the caller bounds the length.
            unsafe {
                avx2_vpclmul::chi_lane_dots(
                    zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width,
                    direct,
                );
            }
        }
        StdLevel::Avx2Pclmul | StdLevel::Pclmul => {
            // SAFETY: `detect_level` found PCLMULQDQ, and the caller bounds the length.
            unsafe {
                pclmul::chi_lane_dots(
                    zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width,
                    direct,
                );
            }
        }
        StdLevel::Portable => chi_lane_dots_portable(
            zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width, direct,
        ),
    }
}

/// 4-wide AVX-512 ZMM `GF(2^128)` kernels (`vpclmulqdq` + `vpternlogq`, 1.5 `vpclmulqdq`/elem).
mod avx512 {
    use super::*;

    /// # Safety
    /// The CPU must support AVX-512F, AVX-512BW, AVX-512VL and VPCLMULQDQ. Both planes must
    /// hold `j + 4` words.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    unsafe fn load4(slices: (&[u64], &[u64]), j: usize, idx: __m512i) -> __m512i {
        // SAFETY: the caller bounds `j + 4` by both planes; the loads are unaligned.
        unsafe {
            let lo = _mm512_castsi256_si512(_mm256_loadu_si256(slices.0.as_ptr().add(j).cast()));
            let hi = _mm512_castsi256_si512(_mm256_loadu_si256(slices.1.as_ptr().add(j).cast()));
            _mm512_permutex2var_epi64(lo, idx, hi)
        }
    }

    /// # Safety
    /// The CPU must support AVX-512F, AVX-512BW, AVX-512VL and VPCLMULQDQ. Both planes must
    /// hold `j + 4` words.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    unsafe fn store4(dst: (&mut [u64], &mut [u64]), j: usize, v: __m512i, deinterleave: __m512i) {
        // SAFETY: the caller bounds `j + 4` by both planes; the stores are unaligned.
        unsafe {
            let split = _mm512_permutexvar_epi64(deinterleave, v);
            _mm256_storeu_si256(
                dst.0.as_mut_ptr().add(j).cast(),
                _mm512_castsi512_si256(split),
            );
            _mm256_storeu_si256(
                dst.1.as_mut_ptr().add(j).cast(),
                _mm512_extracti64x4_epi64::<1>(split),
            );
        }
    }

    /// # Safety
    /// The CPU must support AVX-512F, AVX-512BW, AVX-512VL and VPCLMULQDQ.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    unsafe fn mul4_wide(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
        let p00 = _mm512_clmulepi64_epi128::<0x00>(a, b);
        let p11 = _mm512_clmulepi64_epi128::<0x11>(a, b);
        let p01 = _mm512_clmulepi64_epi128::<0x01>(a, b);
        let p10 = _mm512_clmulepi64_epi128::<0x10>(a, b);
        let mid = _mm512_xor_si512(p01, p10);
        let lo = _mm512_xor_si512(p00, _mm512_bslli_epi128::<8>(mid));
        let hi = _mm512_xor_si512(p11, _mm512_bsrli_epi128::<8>(mid));
        (lo, hi)
    }

    /// # Safety
    /// The CPU must support AVX-512F, AVX-512BW, AVX-512VL and VPCLMULQDQ.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    unsafe fn reduce4(lo: __m512i, hi: __m512i, poly: __m512i) -> __m512i {
        let t1 = _mm512_clmulepi64_epi128::<0x11>(hi, poly);
        let lo_p = _mm512_xor_si512(lo, _mm512_bslli_epi128::<8>(t1));
        let h0_p = _mm512_xor_si512(hi, _mm512_bsrli_epi128::<8>(t1));
        let t0 = _mm512_clmulepi64_epi128::<0x00>(h0_p, poly);
        _mm512_xor_si512(lo_p, t0)
    }

    /// # Safety
    /// The CPU must support AVX-512F, AVX-512BW, AVX-512VL and VPCLMULQDQ.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    unsafe fn mul4(a: __m512i, b: __m512i, poly: __m512i) -> __m512i {
        let (lo, hi) = mul4_wide(a, b);
        reduce4(lo, hi, poly)
    }

    /// # Safety
    /// The CPU must support AVX-512F, AVX-512BW, AVX-512VL and VPCLMULQDQ.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    unsafe fn hxor_zmm(v: __m512i) -> u128 {
        let lo256 = _mm512_castsi512_si256(v);
        let hi256 = _mm512_extracti64x4_epi64::<1>(v);
        let x256 = _mm256_xor_si256(lo256, hi256);
        let x128 = _mm_xor_si128(
            _mm256_extracti128_si256::<0>(x256),
            _mm256_extracti128_si256::<1>(x256),
        );
        // SAFETY: `__m128i` and `u128` have identical 16-byte layout on LE x86_64.
        unsafe { core::mem::transmute::<__m128i, u128>(x128) }
    }

    /// # Safety
    /// The CPU must support AVX-512F, AVX-512BW, AVX-512VL and VPCLMULQDQ. `len` must be at most the
    /// length of each of the six planes. No pointer needs more than `u64` alignment.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
    pub(super) unsafe fn fold_row_planes(
        dst: (&mut [u64], &mut [u64]),
        lo: (&[u64], &[u64]),
        hi: (&[u64], &[u64]),
        rho: F,
        len: usize,
    ) {
        let interleave = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
        let deinterleave = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
        let ch = _mm512_setr_epi64(
            rho.c0.cast_signed(),
            rho.c1.cast_signed(),
            rho.c0.cast_signed(),
            rho.c1.cast_signed(),
            rho.c0.cast_signed(),
            rho.c1.cast_signed(),
            rho.c0.cast_signed(),
            rho.c1.cast_signed(),
        );
        let poly = _mm512_set1_epi64(GF128_POLY);
        let main = len & !3;
        // SAFETY: `j + 4 <= main <= len`, and the caller bounds `len` by every plane.
        unsafe {
            for j in (0..main).step_by(4) {
                let l = load4(lo, j, interleave);
                let h = load4(hi, j, interleave);
                let delta = _mm512_xor_si512(l, h);
                let folded = mul4(delta, ch, poly);
                store4((dst.0, dst.1), j, _mm512_xor_si512(l, folded), deinterleave);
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
    /// The CPU must support AVX-512F, AVX-512BW, AVX-512VL and VPCLMULQDQ. `width` must be at most the
    /// length of each of the twelve planes. No pointer needs more than `u64` alignment.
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
        let interleave = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
        let kap = _mm512_setr_epi64(
            kappa.c0.cast_signed(),
            kappa.c1.cast_signed(),
            kappa.c0.cast_signed(),
            kappa.c1.cast_signed(),
            kappa.c0.cast_signed(),
            kappa.c1.cast_signed(),
            kappa.c0.cast_signed(),
            kappa.c1.cast_signed(),
        );
        let poly = _mm512_set1_epi64(GF128_POLY);
        let (mut z_lo, mut z_hi) = (_mm512_setzero_si512(), _mm512_setzero_si512());
        let (mut i_lo, mut i_hi) = (_mm512_setzero_si512(), _mm512_setzero_si512());
        let (mut e_lo, mut e_hi) = (_mm512_setzero_si512(), _mm512_setzero_si512());
        let main = width & !3;
        // SAFETY: `j + 4 <= main <= width`, and the caller bounds `width` by every plane.
        unsafe {
            for j in (0..main).step_by(4) {
                let w = load4(weights, j, interleave);
                let c = load4(constant, j, interleave);
                let t0a = load4(a0, j, interleave);
                let t1a = load4(a1, j, interleave);
                let t0b = load4(b0, j, interleave);
                let t1b = load4(b1, j, interleave);

                let q0 = _mm512_xor_si512(mul4(w, _mm512_xor_si512(t0a, kap), poly), c);
                let (pz_lo, pz_hi) = mul4_wide(q0, t0b);
                z_lo = _mm512_xor_si512(z_lo, pz_lo);
                z_hi = _mm512_xor_si512(z_hi, pz_hi);

                let qi = mul4(w, _mm512_xor_si512(t0a, t1a), poly);
                let (pi_lo, pi_hi) = mul4_wide(qi, _mm512_xor_si512(t0b, t1b));
                i_lo = _mm512_xor_si512(i_lo, pi_lo);
                i_hi = _mm512_xor_si512(i_hi, pi_hi);

                if direct {
                    let q1 = _mm512_xor_si512(mul4(w, _mm512_xor_si512(t1a, kap), poly), c);
                    let (pe_lo, pe_hi) = mul4_wide(q1, t1b);
                    e_lo = _mm512_xor_si512(e_lo, pe_lo);
                    e_hi = _mm512_xor_si512(e_hi, pe_hi);
                }
            }
        }
        *zero ^= Unreduced::from_limbs([hxor_zmm(z_lo), hxor_zmm(z_hi)]);
        *infinity ^= Unreduced::from_limbs([hxor_zmm(i_lo), hxor_zmm(i_hi)]);
        if direct {
            *endpoint ^= Unreduced::from_limbs([hxor_zmm(e_lo), hxor_zmm(e_hi)]);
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
