//! `x86_64` AVX-512F (16-wide) and AVX2 (8-wide) ML-DSA NTT, inverse NTT, and
//! pointwise Montgomery multiply-accumulate kernels.
//!
//! Every entry point returns the exact same `i32` coefficients bit for bit as
//! the scalar reference in the parent module (not merely congruent mod `q`).

use core::arch::x86_64::{
    __m256i, __m512i, _mm256_add_epi32, _mm256_blend_epi32, _mm256_loadu_si256,
    _mm256_mul_epi32, _mm256_permute2x128_si256, _mm256_permutevar8x32_epi32, _mm256_set1_epi32,
    _mm256_setr_epi32, _mm256_srli_epi64, _mm256_storeu_si256, _mm256_sub_epi32,
    _mm256_sub_epi64, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi32,
    _mm256_unpacklo_epi64, _mm512_add_epi32, _mm512_loadu_si512, _mm512_mask_mov_epi32,
    _mm512_mul_epi32, _mm512_permutex2var_epi32, _mm512_permutexvar_epi32, _mm512_set1_epi32,
    _mm512_setr_epi32, _mm512_srli_epi64, _mm512_storeu_si512, _mm512_sub_epi32, _mm512_sub_epi64,
};
use std::sync::OnceLock;

use super::{
    add_products_scalar, add_reversed_products_scalar, invntt_tomont_scalar, ntt_scalar, F, ZETAS,
};
use crate::params::RING_DEGREE;
use crate::reduce::{QI, QINV};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Scalar,
    Avx2,
    Avx512,
}

fn level() -> Level {
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        let has_avx512 = std::arch::is_x86_feature_detected!("avx512f");
        match std::env::var("DOVETAIL_MLDSA_NTT").ok().as_deref() {
            Some("scalar") => Level::Scalar,
            Some("avx2") if has_avx2 => Level::Avx2,
            Some("avx512") if has_avx512 => Level::Avx512,
            _ => {
                if has_avx512 {
                    Level::Avx512
                } else if has_avx2 {
                    Level::Avx2
                } else {
                    Level::Scalar
                }
            }
        }
    })
}

pub(super) fn forward(a: &mut [i32; RING_DEGREE]) {
    match level() {
        // SAFETY: `level()` verified AVX-512F.
        Level::Avx512 => unsafe { avx512::forward(a) },
        // SAFETY: `level()` verified AVX2.
        Level::Avx2 => unsafe { avx2::forward(a) },
        Level::Scalar => ntt_scalar(a),
    }
}

pub(super) fn inverse(a: &mut [i32; RING_DEGREE]) {
    match level() {
        // SAFETY: `level()` verified AVX-512F.
        Level::Avx512 => unsafe { avx512::inverse(a) },
        // SAFETY: `level()` verified AVX2.
        Level::Avx2 => unsafe { avx2::inverse(a) },
        Level::Scalar => invntt_tomont_scalar(a),
    }
}

pub(super) fn add_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    match level() {
        // SAFETY: `level()` verified AVX-512F.
        Level::Avx512 => unsafe { avx512::add_products(sum, x, y) },
        // SAFETY: `level()` verified AVX2.
        Level::Avx2 => unsafe { avx2::add_products(sum, x, y) },
        Level::Scalar => add_products_scalar(sum, x, y),
    }
}

pub(super) fn add_reversed_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    match level() {
        // SAFETY: `level()` verified AVX-512F.
        Level::Avx512 => unsafe { avx512::add_reversed_products(sum, x, y) },
        // SAFETY: `level()` verified AVX2.
        Level::Avx2 => unsafe { avx2::add_reversed_products(sum, x, y) },
        Level::Scalar => add_reversed_products_scalar(sum, x, y),
    }
}

/// Precomputed `(zeta, zeta * QINV mod 2^32)` for every index `0..256`.
const fn build_zeta_qinv() -> [i32; RING_DEGREE] {
    let mut out = [0_i32; RING_DEGREE];
    let mut i = 0;
    while i < RING_DEGREE {
        out[i] = ZETAS[i].wrapping_mul(QINV);
        i += 1;
    }
    out
}

const fn build_neg_zeta() -> [i32; RING_DEGREE] {
    let mut out = [0_i32; RING_DEGREE];
    let mut i = 0;
    while i < RING_DEGREE {
        out[i] = -ZETAS[i];
        i += 1;
    }
    out
}

const fn build_neg_zeta_qinv() -> [i32; RING_DEGREE] {
    let mut out = [0_i32; RING_DEGREE];
    let mut i = 0;
    while i < RING_DEGREE {
        out[i] = (-ZETAS[i]).wrapping_mul(QINV);
        i += 1;
    }
    out
}

static TWIDDLES: [i32; RING_DEGREE] = ZETAS;
static TWIDDLES_QINV: [i32; RING_DEGREE] = build_zeta_qinv();
static NEG_TWIDDLES: [i32; RING_DEGREE] = build_neg_zeta();
static NEG_TWIDDLES_QINV: [i32; RING_DEGREE] = build_neg_zeta_qinv();

#[allow(clippy::wildcard_imports, clippy::too_many_lines)]
mod avx512 {
    use super::*;

    #[derive(Clone, Copy)]
    struct NearBlock512 {
        z8: [i32; 16],
        z8q: [i32; 16],
        z4: [i32; 16],
        z4q: [i32; 16],
        z2: [i32; 16],
        z2q: [i32; 16],
        z1: [i32; 16],
        z1q: [i32; 16],
    }

    const fn build_fwd_near_512() -> [NearBlock512; 8] {
        let zero = [0_i32; 16];
        let mut out = [NearBlock512 {
            z8: zero,
            z8q: zero,
            z4: zero,
            z4q: zero,
            z2: zero,
            z2q: zero,
            z1: zero,
            z1q: zero,
        }; 8];
        let mut b = 0;
        while b < 8 {
            let mut lane = 0;
            while lane < 16 {
                let z8 = ZETAS[16 + 2 * b + (lane / 8)];
                let z4 = ZETAS[32 + 4 * b + (lane / 4)];
                let z2 = ZETAS[64 + 8 * b + (lane / 2)];
                let z1 = ZETAS[128 + 16 * b + lane];
                out[b].z8[lane] = z8;
                out[b].z8q[lane] = z8.wrapping_mul(QINV);
                out[b].z4[lane] = z4;
                out[b].z4q[lane] = z4.wrapping_mul(QINV);
                out[b].z2[lane] = z2;
                out[b].z2q[lane] = z2.wrapping_mul(QINV);
                out[b].z1[lane] = z1;
                out[b].z1q[lane] = z1.wrapping_mul(QINV);
                lane += 1;
            }
            b += 1;
        }
        out
    }

    const fn build_inv_near_512() -> [NearBlock512; 8] {
        let zero = [0_i32; 16];
        let mut out = [NearBlock512 {
            z8: zero,
            z8q: zero,
            z4: zero,
            z4q: zero,
            z2: zero,
            z2q: zero,
            z1: zero,
            z1q: zero,
        }; 8];
        let mut b = 0;
        while b < 8 {
            let mut lane = 0;
            while lane < 16 {
                let z1 = -ZETAS[255 - (16 * b + lane)];
                let z2 = -ZETAS[127 - (8 * b + (lane / 2))];
                let z4 = -ZETAS[63 - (4 * b + (lane / 4))];
                let z8 = -ZETAS[31 - (2 * b + (lane / 8))];
                out[b].z1[lane] = z1;
                out[b].z1q[lane] = z1.wrapping_mul(QINV);
                out[b].z2[lane] = z2;
                out[b].z2q[lane] = z2.wrapping_mul(QINV);
                out[b].z4[lane] = z4;
                out[b].z4q[lane] = z4.wrapping_mul(QINV);
                out[b].z8[lane] = z8;
                out[b].z8q[lane] = z8.wrapping_mul(QINV);
                lane += 1;
            }
            b += 1;
        }
        out
    }

    static FWD_NEAR_512: [NearBlock512; 8] = build_fwd_near_512();
    static INV_NEAR_512: [NearBlock512; 8] = build_inv_near_512();

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn mont_mul_const(x: __m512i, z: __m512i, zq: __m512i, vq: __m512i) -> __m512i {
        let x_odd = _mm512_srli_epi64::<32>(x);
        let p_even = _mm512_mul_epi32(x, z);
        let p_odd = _mm512_mul_epi32(x_odd, z);
        let t_even = _mm512_mul_epi32(x, zq);
        let t_odd = _mm512_mul_epi32(x_odd, zq);
        let r_even = _mm512_sub_epi64(p_even, _mm512_mul_epi32(t_even, vq));
        let r_odd = _mm512_sub_epi64(p_odd, _mm512_mul_epi32(t_odd, vq));
        _mm512_mask_mov_epi32(_mm512_srli_epi64::<32>(r_even), 0xaaaa, r_odd)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn mont_mul_lanes(x: __m512i, z: __m512i, zq: __m512i, vq: __m512i) -> __m512i {
        let x_odd = _mm512_srli_epi64::<32>(x);
        let z_odd = _mm512_srli_epi64::<32>(z);
        let zq_odd = _mm512_srli_epi64::<32>(zq);
        let p_even = _mm512_mul_epi32(x, z);
        let p_odd = _mm512_mul_epi32(x_odd, z_odd);
        let t_even = _mm512_mul_epi32(x, zq);
        let t_odd = _mm512_mul_epi32(x_odd, zq_odd);
        let r_even = _mm512_sub_epi64(p_even, _mm512_mul_epi32(t_even, vq));
        let r_odd = _mm512_sub_epi64(p_odd, _mm512_mul_epi32(t_odd, vq));
        _mm512_mask_mov_epi32(_mm512_srli_epi64::<32>(r_even), 0xaaaa, r_odd)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn mont_prod(x: __m512i, y: __m512i, vqinv: __m512i, vq: __m512i) -> __m512i {
        let x_odd = _mm512_srli_epi64::<32>(x);
        let y_odd = _mm512_srli_epi64::<32>(y);
        let p_even = _mm512_mul_epi32(x, y);
        let p_odd = _mm512_mul_epi32(x_odd, y_odd);
        let t_even = _mm512_mul_epi32(p_even, vqinv);
        let t_odd = _mm512_mul_epi32(p_odd, vqinv);
        let r_even = _mm512_sub_epi64(p_even, _mm512_mul_epi32(t_even, vq));
        let r_odd = _mm512_sub_epi64(p_odd, _mm512_mul_epi32(t_odd, vq));
        _mm512_mask_mov_epi32(_mm512_srli_epi64::<32>(r_even), 0xaaaa, r_odd)
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn forward(a: &mut [i32; RING_DEGREE]) {
        let vq = _mm512_set1_epi32(QI);
        let ptr = a.as_mut_ptr();
        // SAFETY: `a` has 256 `i32`s; all offsets stay within `0..256`.
        unsafe {
            for len in [128usize, 64, 32, 16] {
                let first = RING_DEGREE / 2 / len;
                let blocks = RING_DEGREE / (2 * len);
                for b in 0..blocks {
                    let z = _mm512_set1_epi32(TWIDDLES[first + b]);
                    let zq = _mm512_set1_epi32(TWIDDLES_QINV[first + b]);
                    let base = b * 2 * len;
                    let mut j = 0;
                    while j < len {
                        let p_lo = ptr.add(base + j);
                        let p_hi = ptr.add(base + len + j);
                        let x = _mm512_loadu_si512(p_lo.cast());
                        let y = _mm512_loadu_si512(p_hi.cast());
                        let t = mont_mul_const(y, z, zq, vq);
                        _mm512_storeu_si512(p_lo.cast(), _mm512_add_epi32(x, t));
                        _mm512_storeu_si512(p_hi.cast(), _mm512_sub_epi32(x, t));
                        j += 16;
                    }
                }
            }
            // Fused in-register layers: len = 8, 4, 2, 1 over 8 blocks of 32 coefficients.
            let lo8 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
            let hi8 =
                _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31);
            let inv8_0 =
                _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
            let inv8_1 =
                _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31);

            let lo4 =
                _mm512_setr_epi32(0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27);
            let hi4 =
                _mm512_setr_epi32(4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31);
            let inv4_0 =
                _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
            let inv4_1 =
                _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);

            let lo2 =
                _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
            let hi2 =
                _mm512_setr_epi32(2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31);
            let inv2_0 =
                _mm512_setr_epi32(0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23);
            let inv2_1 =
                _mm512_setr_epi32(8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31);

            let lo1 =
                _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            let hi1 =
                _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
            let inv1_0 =
                _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let inv1_1 =
                _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);

            for (b, near) in FWD_NEAR_512.iter().enumerate() {
                let p0 = ptr.add(32 * b);
                let p1 = ptr.add(32 * b + 16);
                let v0 = _mm512_loadu_si512(p0.cast());
                let v1 = _mm512_loadu_si512(p1.cast());

                // len = 8
                let x = _mm512_permutex2var_epi32(v0, lo8, v1);
                let y = _mm512_permutex2var_epi32(v0, hi8, v1);
                let t = mont_mul_lanes(
                    y,
                    _mm512_loadu_si512(near.z8.as_ptr().cast()),
                    _mm512_loadu_si512(near.z8q.as_ptr().cast()),
                    vq,
                );
                let a8 = _mm512_add_epi32(x, t);
                let b8 = _mm512_sub_epi32(x, t);
                let v0 = _mm512_permutex2var_epi32(a8, inv8_0, b8);
                let v1 = _mm512_permutex2var_epi32(a8, inv8_1, b8);

                // len = 4
                let x = _mm512_permutex2var_epi32(v0, lo4, v1);
                let y = _mm512_permutex2var_epi32(v0, hi4, v1);
                let t = mont_mul_lanes(
                    y,
                    _mm512_loadu_si512(near.z4.as_ptr().cast()),
                    _mm512_loadu_si512(near.z4q.as_ptr().cast()),
                    vq,
                );
                let a4 = _mm512_add_epi32(x, t);
                let b4 = _mm512_sub_epi32(x, t);
                let v0 = _mm512_permutex2var_epi32(a4, inv4_0, b4);
                let v1 = _mm512_permutex2var_epi32(a4, inv4_1, b4);

                // len = 2
                let x = _mm512_permutex2var_epi32(v0, lo2, v1);
                let y = _mm512_permutex2var_epi32(v0, hi2, v1);
                let t = mont_mul_lanes(
                    y,
                    _mm512_loadu_si512(near.z2.as_ptr().cast()),
                    _mm512_loadu_si512(near.z2q.as_ptr().cast()),
                    vq,
                );
                let a2 = _mm512_add_epi32(x, t);
                let b2 = _mm512_sub_epi32(x, t);
                let v0 = _mm512_permutex2var_epi32(a2, inv2_0, b2);
                let v1 = _mm512_permutex2var_epi32(a2, inv2_1, b2);

                // len = 1
                let x = _mm512_permutex2var_epi32(v0, lo1, v1);
                let y = _mm512_permutex2var_epi32(v0, hi1, v1);
                let t = mont_mul_lanes(
                    y,
                    _mm512_loadu_si512(near.z1.as_ptr().cast()),
                    _mm512_loadu_si512(near.z1q.as_ptr().cast()),
                    vq,
                );
                let a1 = _mm512_add_epi32(x, t);
                let b1 = _mm512_sub_epi32(x, t);
                _mm512_storeu_si512(p0.cast(), _mm512_permutex2var_epi32(a1, inv1_0, b1));
                _mm512_storeu_si512(p1.cast(), _mm512_permutex2var_epi32(a1, inv1_1, b1));
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn inverse(a: &mut [i32; RING_DEGREE]) {
        let vq = _mm512_set1_epi32(QI);
        let ptr = a.as_mut_ptr();
        // SAFETY: `a` has 256 `i32`s; all offsets stay within `0..256`.
        unsafe {
            // Fused in-register layers: len = 1, 2, 4, 8 over 8 blocks of 32 coefficients.
            let lo1 =
                _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            let hi1 =
                _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
            let inv1_0 =
                _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let inv1_1 =
                _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);

            let lo2 =
                _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
            let hi2 =
                _mm512_setr_epi32(2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31);
            let inv2_0 =
                _mm512_setr_epi32(0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23);
            let inv2_1 =
                _mm512_setr_epi32(8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31);

            let lo4 =
                _mm512_setr_epi32(0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27);
            let hi4 =
                _mm512_setr_epi32(4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31);
            let inv4_0 =
                _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
            let inv4_1 =
                _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);

            let lo8 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
            let hi8 =
                _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31);
            let inv8_0 =
                _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
            let inv8_1 =
                _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31);

            for (b, near) in INV_NEAR_512.iter().enumerate() {
                let p0 = ptr.add(32 * b);
                let p1 = ptr.add(32 * b + 16);
                let v0 = _mm512_loadu_si512(p0.cast());
                let v1 = _mm512_loadu_si512(p1.cast());

                // len = 1
                let x = _mm512_permutex2var_epi32(v0, lo1, v1);
                let y = _mm512_permutex2var_epi32(v0, hi1, v1);
                let s = _mm512_add_epi32(x, y);
                let d = mont_mul_lanes(
                    _mm512_sub_epi32(x, y),
                    _mm512_loadu_si512(near.z1.as_ptr().cast()),
                    _mm512_loadu_si512(near.z1q.as_ptr().cast()),
                    vq,
                );
                let v0 = _mm512_permutex2var_epi32(s, inv1_0, d);
                let v1 = _mm512_permutex2var_epi32(s, inv1_1, d);

                // len = 2
                let x = _mm512_permutex2var_epi32(v0, lo2, v1);
                let y = _mm512_permutex2var_epi32(v0, hi2, v1);
                let s = _mm512_add_epi32(x, y);
                let d = mont_mul_lanes(
                    _mm512_sub_epi32(x, y),
                    _mm512_loadu_si512(near.z2.as_ptr().cast()),
                    _mm512_loadu_si512(near.z2q.as_ptr().cast()),
                    vq,
                );
                let v0 = _mm512_permutex2var_epi32(s, inv2_0, d);
                let v1 = _mm512_permutex2var_epi32(s, inv2_1, d);

                // len = 4
                let x = _mm512_permutex2var_epi32(v0, lo4, v1);
                let y = _mm512_permutex2var_epi32(v0, hi4, v1);
                let s = _mm512_add_epi32(x, y);
                let d = mont_mul_lanes(
                    _mm512_sub_epi32(x, y),
                    _mm512_loadu_si512(near.z4.as_ptr().cast()),
                    _mm512_loadu_si512(near.z4q.as_ptr().cast()),
                    vq,
                );
                let v0 = _mm512_permutex2var_epi32(s, inv4_0, d);
                let v1 = _mm512_permutex2var_epi32(s, inv4_1, d);

                // len = 8
                let x = _mm512_permutex2var_epi32(v0, lo8, v1);
                let y = _mm512_permutex2var_epi32(v0, hi8, v1);
                let s = _mm512_add_epi32(x, y);
                let d = mont_mul_lanes(
                    _mm512_sub_epi32(x, y),
                    _mm512_loadu_si512(near.z8.as_ptr().cast()),
                    _mm512_loadu_si512(near.z8q.as_ptr().cast()),
                    vq,
                );
                _mm512_storeu_si512(p0.cast(), _mm512_permutex2var_epi32(s, inv8_0, d));
                _mm512_storeu_si512(p1.cast(), _mm512_permutex2var_epi32(s, inv8_1, d));
            }

            // Whole-vector layers: len = 16, 32, 64.
            for len in [16usize, 32, 64] {
                let top = RING_DEGREE / len;
                let blocks = RING_DEGREE / (2 * len);
                for b in 0..blocks {
                    let idx = top - 1 - b;
                    let z = _mm512_set1_epi32(NEG_TWIDDLES[idx]);
                    let zq = _mm512_set1_epi32(NEG_TWIDDLES_QINV[idx]);
                    let base = b * 2 * len;
                    let mut j = 0;
                    while j < len {
                        let p_lo = ptr.add(base + j);
                        let p_hi = ptr.add(base + len + j);
                        let x = _mm512_loadu_si512(p_lo.cast());
                        let y = _mm512_loadu_si512(p_hi.cast());
                        _mm512_storeu_si512(p_lo.cast(), _mm512_add_epi32(x, y));
                        _mm512_storeu_si512(
                            p_hi.cast(),
                            mont_mul_const(_mm512_sub_epi32(x, y), z, zq, vq),
                        );
                        j += 16;
                    }
                }
            }

            // Final layer len = 128 fused with final `F` scaling.
            let z = _mm512_set1_epi32(NEG_TWIDDLES[1]);
            let zq = _mm512_set1_epi32(NEG_TWIDDLES_QINV[1]);
            let f_val = F as i32;
            let vf = _mm512_set1_epi32(f_val);
            let vfq = _mm512_set1_epi32(f_val.wrapping_mul(QINV));
            let mut j = 0;
            while j < 128 {
                let p_lo = ptr.add(j);
                let p_hi = ptr.add(128 + j);
                let x = _mm512_loadu_si512(p_lo.cast());
                let y = _mm512_loadu_si512(p_hi.cast());
                let lo = mont_mul_const(_mm512_add_epi32(x, y), vf, vfq, vq);
                let hi_t = mont_mul_const(_mm512_sub_epi32(x, y), z, zq, vq);
                let hi = mont_mul_const(hi_t, vf, vfq, vq);
                _mm512_storeu_si512(p_lo.cast(), lo);
                _mm512_storeu_si512(p_hi.cast(), hi);
                j += 16;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn add_products(
        sum: &mut [i32; RING_DEGREE],
        x: &[i32; RING_DEGREE],
        y: &[i32; RING_DEGREE],
    ) {
        let vq = _mm512_set1_epi32(QI);
        let vqinv = _mm512_set1_epi32(QINV);
        // SAFETY: all slices have 256 `i32`s (`16 * 16`).
        unsafe {
            let mut i = 0;
            while i < RING_DEGREE {
                let vx = _mm512_loadu_si512(x.as_ptr().add(i).cast());
                let vy = _mm512_loadu_si512(y.as_ptr().add(i).cast());
                let ps = sum.as_mut_ptr().add(i);
                let vs = _mm512_loadu_si512(ps.cast());
                _mm512_storeu_si512(ps.cast(), _mm512_add_epi32(vs, mont_prod(vx, vy, vqinv, vq)));
                i += 16;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn add_reversed_products(
        sum: &mut [i32; RING_DEGREE],
        x: &[i32; RING_DEGREE],
        y: &[i32; RING_DEGREE],
    ) {
        let vq = _mm512_set1_epi32(QI);
        let vqinv = _mm512_set1_epi32(QINV);
        let rev = _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        // SAFETY: all slices have 256 `i32`s (`16 * 16`).
        unsafe {
            let mut i = 0;
            while i < RING_DEGREE {
                let vx = _mm512_permutexvar_epi32(
                    rev,
                    _mm512_loadu_si512(x.as_ptr().add(RING_DEGREE - 16 - i).cast()),
                );
                let vy = _mm512_loadu_si512(y.as_ptr().add(i).cast());
                let ps = sum.as_mut_ptr().add(i);
                let vs = _mm512_loadu_si512(ps.cast());
                _mm512_storeu_si512(ps.cast(), _mm512_add_epi32(vs, mont_prod(vx, vy, vqinv, vq)));
                i += 16;
            }
        }
    }
}

#[allow(clippy::wildcard_imports, clippy::too_many_lines)]
mod avx2 {
    use super::*;

    #[derive(Clone, Copy)]
    struct NearBlock256 {
        z4: [i32; 8],
        z4q: [i32; 8],
        z2: [i32; 8],
        z2q: [i32; 8],
        z1: [i32; 8],
        z1q: [i32; 8],
    }

    const fn build_fwd_near_256() -> [NearBlock256; 16] {
        let zero = [0_i32; 8];
        let mut out = [NearBlock256 {
            z4: zero,
            z4q: zero,
            z2: zero,
            z2q: zero,
            z1: zero,
            z1q: zero,
        }; 16];
        let mut b = 0;
        while b < 16 {
            // len = 4: x = [0,1,2,3 | 8,9,10,11], y = [4,5,6,7 | 12,13,14,15]
            // lanes 0..4 use ZETAS[32 + 2*b], lanes 4..8 use ZETAS[32 + 2*b + 1]
            let z4_0 = ZETAS[32 + 2 * b];
            let z4_1 = ZETAS[32 + 2 * b + 1];
            let mut lane = 0;
            while lane < 8 {
                let z4 = if lane < 4 { z4_0 } else { z4_1 };
                out[b].z4[lane] = z4;
                out[b].z4q[lane] = z4.wrapping_mul(QINV);
                lane += 1;
            }
            // len = 2 after unpacklo/hi_epi64 on (a4=[0..4, 8..12], b4=[4..8, 12..16]):
            // x = [0,1, 4,5 | 8,9, 12,13], y = [2,3, 6,7 | 10,11, 14,15]
            let z2s = [
                ZETAS[64 + 4 * b],
                ZETAS[64 + 4 * b],
                ZETAS[64 + 4 * b + 1],
                ZETAS[64 + 4 * b + 1],
                ZETAS[64 + 4 * b + 2],
                ZETAS[64 + 4 * b + 2],
                ZETAS[64 + 4 * b + 3],
                ZETAS[64 + 4 * b + 3],
            ];
            // len = 1 after unpacklo/hi_epi32 on (a2=[0,1,4,5|8,9,12,13], b2=[2,3,6,7|10,11,14,15]):
            // x = [0, 2, 4, 6 | 8, 10, 12, 14], y = [1, 3, 5, 7 | 9, 11, 13, 15]
            //Wait: unpacklo_epi32([0,1,4,5], [2,3,6,7]) = [0,2,1,3]! Check below!
            // Instead we use permute/unpack exact lane order:
            // On lane0: a2=[0,1,4,5], b2=[2,3,6,7].
            // After unpacklo_epi64(a2, b2) = [0,1, 2,3] and unpackhi_epi64(a2, b2) = [4,5, 6,7]!
            // That restores linear order v0=[0..4, 8..12]? No, [0,1,2,3 | 8,9,10,11] and [4,5,6,7 | 12,13,14,15]!
            // Then unpacklo/hi_epi32 gives pairs:
            //   p0 = unpacklo_epi32(u0, u1) = [0,4, 1,5 | 8,12, 9,13] -- no!
            // Better: for len=1 on linear u0=[0,1,2,3 | 8,9,10,11] and u1=[4,5,6,7 | 12,13,14,15]:
            //   even = [0,2,4,6 | 8,10,12,14] via _mm256_shuffle_ps / permute!
            // Let's keep z1 in exact linear pair order [0,1,2,3, 4,5,6,7]:
            let mut l = 0;
            while l < 8 {
                out[b].z2[l] = z2s[l];
                out[b].z2q[l] = z2s[l].wrapping_mul(QINV);
                let z1 = ZETAS[128 + 8 * b + l];
                out[b].z1[l] = z1;
                out[b].z1q[l] = z1.wrapping_mul(QINV);
                l += 1;
            }
            b += 1;
        }
        out
    }

    const fn build_inv_near_256() -> [NearBlock256; 16] {
        let zero = [0_i32; 8];
        let mut out = [NearBlock256 {
            z4: zero,
            z4q: zero,
            z2: zero,
            z2q: zero,
            z1: zero,
            z1q: zero,
        }; 16];
        let mut b = 0;
        while b < 16 {
            let mut l = 0;
            while l < 8 {
                let z1 = -ZETAS[255 - (8 * b + l)];
                let z2 = -ZETAS[127 - (4 * b + (l / 2))];
                let z4 = -ZETAS[63 - (2 * b + (l / 4))];
                out[b].z1[l] = z1;
                out[b].z1q[l] = z1.wrapping_mul(QINV);
                out[b].z2[l] = z2;
                out[b].z2q[l] = z2.wrapping_mul(QINV);
                out[b].z4[l] = z4;
                out[b].z4q[l] = z4.wrapping_mul(QINV);
                l += 1;
            }
            b += 1;
        }
        out
    }

    static FWD_NEAR_256: [NearBlock256; 16] = build_fwd_near_256();
    static INV_NEAR_256: [NearBlock256; 16] = build_inv_near_256();

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn mont_mul_const(x: __m256i, z: __m256i, zq: __m256i, vq: __m256i) -> __m256i {
        let x_odd = _mm256_srli_epi64::<32>(x);
        let p_even = _mm256_mul_epi32(x, z);
        let p_odd = _mm256_mul_epi32(x_odd, z);
        let t_even = _mm256_mul_epi32(x, zq);
        let t_odd = _mm256_mul_epi32(x_odd, zq);
        let r_even = _mm256_sub_epi64(p_even, _mm256_mul_epi32(t_even, vq));
        let r_odd = _mm256_sub_epi64(p_odd, _mm256_mul_epi32(t_odd, vq));
        _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(r_even), r_odd)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn mont_mul_lanes(x: __m256i, z: __m256i, zq: __m256i, vq: __m256i) -> __m256i {
        let x_odd = _mm256_srli_epi64::<32>(x);
        let z_odd = _mm256_srli_epi64::<32>(z);
        let zq_odd = _mm256_srli_epi64::<32>(zq);
        let p_even = _mm256_mul_epi32(x, z);
        let p_odd = _mm256_mul_epi32(x_odd, z_odd);
        let t_even = _mm256_mul_epi32(x, zq);
        let t_odd = _mm256_mul_epi32(x_odd, zq_odd);
        let r_even = _mm256_sub_epi64(p_even, _mm256_mul_epi32(t_even, vq));
        let r_odd = _mm256_sub_epi64(p_odd, _mm256_mul_epi32(t_odd, vq));
        _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(r_even), r_odd)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn mont_prod(x: __m256i, y: __m256i, vqinv: __m256i, vq: __m256i) -> __m256i {
        let x_odd = _mm256_srli_epi64::<32>(x);
        let y_odd = _mm256_srli_epi64::<32>(y);
        let p_even = _mm256_mul_epi32(x, y);
        let p_odd = _mm256_mul_epi32(x_odd, y_odd);
        let t_even = _mm256_mul_epi32(p_even, vqinv);
        let t_odd = _mm256_mul_epi32(p_odd, vqinv);
        let r_even = _mm256_sub_epi64(p_even, _mm256_mul_epi32(t_even, vq));
        let r_odd = _mm256_sub_epi64(p_odd, _mm256_mul_epi32(t_odd, vq));
        _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(r_even), r_odd)
    }

    /// Extract even (`[0,2,4,6, 8,10,12,14]`) and odd (`[1,3,5,7, 9,11,13,15]`) lanes from `(v0, v1)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn split_even_odd(v0: __m256i, v1: __m256i) -> (__m256i, __m256i) {
        let idx = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        let p0 = _mm256_permutevar8x32_epi32(v0, idx); // [0,2,4,6 | 1,3,5,7]
        let p1 = _mm256_permutevar8x32_epi32(v1, idx); // [8,10,12,14 | 9,11,13,15]
        let even = _mm256_permute2x128_si256::<0x20>(p0, p1);
        let odd = _mm256_permute2x128_si256::<0x31>(p0, p1);
        (even, odd)
    }

    /// Merge even (`[0,2,4,6, 8,10,12,14]`) and odd (`[1,3,5,7, 9,11,13,15]`) back into `(v0, v1)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn merge_even_odd(even: __m256i, odd: __m256i) -> (__m256i, __m256i) {
        let lo = _mm256_unpacklo_epi32(even, odd); // [0,1,2,3 | 8,9,10,11]
        let hi = _mm256_unpackhi_epi32(even, odd); // [4,5,6,7 | 12,13,14,15]
        let v0 = _mm256_permute2x128_si256::<0x20>(lo, hi); // [0..8]
        let v1 = _mm256_permute2x128_si256::<0x31>(lo, hi); // [8..16]
        (v0, v1)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn forward(a: &mut [i32; RING_DEGREE]) {
        let vq = _mm256_set1_epi32(QI);
        let ptr = a.as_mut_ptr();
        // SAFETY: `a` has 256 `i32`s; all offsets stay within `0..256`.
        unsafe {
            for len in [128usize, 64, 32, 16, 8] {
                let first = RING_DEGREE / 2 / len;
                let blocks = RING_DEGREE / (2 * len);
                for b in 0..blocks {
                    let z = _mm256_set1_epi32(TWIDDLES[first + b]);
                    let zq = _mm256_set1_epi32(TWIDDLES_QINV[first + b]);
                    let base = b * 2 * len;
                    let mut j = 0;
                    while j < len {
                        let p_lo = ptr.add(base + j);
                        let p_hi = ptr.add(base + len + j);
                        let x = _mm256_loadu_si256(p_lo.cast());
                        let y = _mm256_loadu_si256(p_hi.cast());
                        let t = mont_mul_const(y, z, zq, vq);
                        _mm256_storeu_si256(p_lo.cast(), _mm256_add_epi32(x, t));
                        _mm256_storeu_si256(p_hi.cast(), _mm256_sub_epi32(x, t));
                        j += 8;
                    }
                }
            }
            // Fused in-register layers: len = 4, 2, 1 over 16 blocks of 16 coefficients.
            for (b, near) in FWD_NEAR_256.iter().enumerate() {
                let p0 = ptr.add(16 * b);
                let p1 = ptr.add(16 * b + 8);
                let v0 = _mm256_loadu_si256(p0.cast()); // [0..4 | 4..8]
                let v1 = _mm256_loadu_si256(p1.cast()); // [8..12 | 12..16]

                // len = 4
                let x4 = _mm256_permute2x128_si256::<0x20>(v0, v1); // [0..4 | 8..12]
                let y4 = _mm256_permute2x128_si256::<0x31>(v0, v1); // [4..8 | 12..16]
                let t4 = mont_mul_lanes(
                    y4,
                    _mm256_loadu_si256(near.z4.as_ptr().cast()),
                    _mm256_loadu_si256(near.z4q.as_ptr().cast()),
                    vq,
                );
                let a4 = _mm256_add_epi32(x4, t4); // [0..4 | 8..12]
                let b4 = _mm256_sub_epi32(x4, t4); // [4..8 | 12..16]

                // len = 2: unpacklo_epi64 -> [0,1, 4,5 | 8,9, 12,13], unpackhi_epi64 -> [2,3, 6,7 | 10,11, 14,15]
                let x2 = _mm256_unpacklo_epi64(a4, b4);
                let y2 = _mm256_unpackhi_epi64(a4, b4);
                let t2 = mont_mul_lanes(
                    y2,
                    _mm256_loadu_si256(near.z2.as_ptr().cast()),
                    _mm256_loadu_si256(near.z2q.as_ptr().cast()),
                    vq,
                );
                let a2 = _mm256_add_epi32(x2, t2); // [0,1, 4,5 | 8,9, 12,13]
                let b2 = _mm256_sub_epi32(x2, t2); // [2,3, 6,7 | 10,11, 14,15]
                // Restore linear order into (u0=[0..8], u1=[8..16])
                let u_lo = _mm256_unpacklo_epi64(a2, b2); // [0,1,2,3 | 8,9,10,11]
                let u_hi = _mm256_unpackhi_epi64(a2, b2); // [4,5,6,7 | 12,13,14,15]
                let v0 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
                let v1 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);

                // len = 1
                let (x1, y1) = split_even_odd(v0, v1);
                let t1 = mont_mul_lanes(
                    y1,
                    _mm256_loadu_si256(near.z1.as_ptr().cast()),
                    _mm256_loadu_si256(near.z1q.as_ptr().cast()),
                    vq,
                );
                let (out0, out1) = merge_even_odd(_mm256_add_epi32(x1, t1), _mm256_sub_epi32(x1, t1));
                _mm256_storeu_si256(p0.cast(), out0);
                _mm256_storeu_si256(p1.cast(), out1);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn inverse(a: &mut [i32; RING_DEGREE]) {
        let vq = _mm256_set1_epi32(QI);
        let ptr = a.as_mut_ptr();
        // SAFETY: `a` has 256 `i32`s; all offsets stay within `0..256`.
        unsafe {
            // Fused in-register layers: len = 1, 2, 4 over 16 blocks of 16 coefficients.
            for (b, near) in INV_NEAR_256.iter().enumerate() {
                let p0 = ptr.add(16 * b);
                let p1 = ptr.add(16 * b + 8);
                let v0 = _mm256_loadu_si256(p0.cast());
                let v1 = _mm256_loadu_si256(p1.cast());

                // len = 1
                let (x1, y1) = split_even_odd(v0, v1);
                let s1 = _mm256_add_epi32(x1, y1);
                let d1 = mont_mul_lanes(
                    _mm256_sub_epi32(x1, y1),
                    _mm256_loadu_si256(near.z1.as_ptr().cast()),
                    _mm256_loadu_si256(near.z1q.as_ptr().cast()),
                    vq,
                );
                // Reorder into u_lo=[0,1,2,3 | 8,9,10,11], u_hi=[4,5,6,7 | 12,13,14,15]
                let u_lo = _mm256_unpacklo_epi32(s1, d1);
                let u_hi = _mm256_unpackhi_epi32(s1, d1);

                // len = 2
                let x2 = _mm256_unpacklo_epi64(u_lo, u_hi); // [0,1, 4,5 | 8,9, 12,13]
                let y2 = _mm256_unpackhi_epi64(u_lo, u_hi); // [2,3, 6,7 | 10,11, 14,15]
                let s2 = _mm256_add_epi32(x2, y2);
                let d2 = mont_mul_lanes(
                    _mm256_sub_epi32(x2, y2),
                    _mm256_loadu_si256(near.z2.as_ptr().cast()),
                    _mm256_loadu_si256(near.z2q.as_ptr().cast()),
                    vq,
                );
                // a4 = [0,1,2,3 | 8,9,10,11], b4 = [4,5,6,7 | 12,13,14,15]
                let x4 = _mm256_unpacklo_epi64(s2, d2);
                let y4 = _mm256_unpackhi_epi64(s2, d2);

                // len = 4
                let s4 = _mm256_add_epi32(x4, y4); // [0..4 | 8..12]
                let d4 = mont_mul_lanes(
                    _mm256_sub_epi32(x4, y4),
                    _mm256_loadu_si256(near.z4.as_ptr().cast()),
                    _mm256_loadu_si256(near.z4q.as_ptr().cast()),
                    vq,
                );
                _mm256_storeu_si256(p0.cast(), _mm256_permute2x128_si256::<0x20>(s4, d4));
                _mm256_storeu_si256(p1.cast(), _mm256_permute2x128_si256::<0x31>(s4, d4));
            }

            // Whole-vector layers: len = 8, 16, 32, 64.
            for len in [8usize, 16, 32, 64] {
                let top = RING_DEGREE / len;
                let blocks = RING_DEGREE / (2 * len);
                for b in 0..blocks {
                    let idx = top - 1 - b;
                    let z = _mm256_set1_epi32(NEG_TWIDDLES[idx]);
                    let zq = _mm256_set1_epi32(NEG_TWIDDLES_QINV[idx]);
                    let base = b * 2 * len;
                    let mut j = 0;
                    while j < len {
                        let p_lo = ptr.add(base + j);
                        let p_hi = ptr.add(base + len + j);
                        let x = _mm256_loadu_si256(p_lo.cast());
                        let y = _mm256_loadu_si256(p_hi.cast());
                        _mm256_storeu_si256(p_lo.cast(), _mm256_add_epi32(x, y));
                        _mm256_storeu_si256(
                            p_hi.cast(),
                            mont_mul_const(_mm256_sub_epi32(x, y), z, zq, vq),
                        );
                        j += 8;
                    }
                }
            }

            // Final layer len = 128 fused with final `F` scaling.
            let z = _mm256_set1_epi32(NEG_TWIDDLES[1]);
            let zq = _mm256_set1_epi32(NEG_TWIDDLES_QINV[1]);
            let f_val = F as i32;
            let vf = _mm256_set1_epi32(f_val);
            let vfq = _mm256_set1_epi32(f_val.wrapping_mul(QINV));
            let mut j = 0;
            while j < 128 {
                let p_lo = ptr.add(j);
                let p_hi = ptr.add(128 + j);
                let x = _mm256_loadu_si256(p_lo.cast());
                let y = _mm256_loadu_si256(p_hi.cast());
                let lo = mont_mul_const(_mm256_add_epi32(x, y), vf, vfq, vq);
                let hi_t = mont_mul_const(_mm256_sub_epi32(x, y), z, zq, vq);
                let hi = mont_mul_const(hi_t, vf, vfq, vq);
                _mm256_storeu_si256(p_lo.cast(), lo);
                _mm256_storeu_si256(p_hi.cast(), hi);
                j += 8;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_products(
        sum: &mut [i32; RING_DEGREE],
        x: &[i32; RING_DEGREE],
        y: &[i32; RING_DEGREE],
    ) {
        let vq = _mm256_set1_epi32(QI);
        let vqinv = _mm256_set1_epi32(QINV);
        // SAFETY: all slices have 256 `i32`s (`32 * 8`).
        unsafe {
            let mut i = 0;
            while i < RING_DEGREE {
                let vx = _mm256_loadu_si256(x.as_ptr().add(i).cast());
                let vy = _mm256_loadu_si256(y.as_ptr().add(i).cast());
                let ps = sum.as_mut_ptr().add(i);
                let vs = _mm256_loadu_si256(ps.cast());
                _mm256_storeu_si256(ps.cast(), _mm256_add_epi32(vs, mont_prod(vx, vy, vqinv, vq)));
                i += 8;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_reversed_products(
        sum: &mut [i32; RING_DEGREE],
        x: &[i32; RING_DEGREE],
        y: &[i32; RING_DEGREE],
    ) {
        let vq = _mm256_set1_epi32(QI);
        let vqinv = _mm256_set1_epi32(QINV);
        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        // SAFETY: all slices have 256 `i32`s (`32 * 8`).
        unsafe {
            let mut i = 0;
            while i < RING_DEGREE {
                let vx = _mm256_permutevar8x32_epi32(
                    _mm256_loadu_si256(x.as_ptr().add(RING_DEGREE - 8 - i).cast()),
                    rev,
                );
                let vy = _mm256_loadu_si256(y.as_ptr().add(i).cast());
                let ps = sum.as_mut_ptr().add(i);
                let vs = _mm256_loadu_si256(ps.cast());
                _mm256_storeu_si256(ps.cast(), _mm256_add_epi32(vs, mont_prod(vx, vy, vqinv, vq)));
                i += 8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_poly(seed: u64, bound: i32) -> [i32; RING_DEGREE] {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut p = [0_i32; RING_DEGREE];
        for c in &mut p {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let mag = ((s >> 33) % (bound as u64)) as i32;
            *c = if (s & 1) == 0 { mag } else { -mag };
        }
        p
    }

    #[test]
    fn avx2_and_avx512_match_scalar_bit_for_bit() {
        let cases = [
            test_poly(1, QI),
            test_poly(2, 6_283_008),
            [0; RING_DEGREE],
            [QI - 1; RING_DEGREE],
            [-(QI - 1); RING_DEGREE],
        ];
        for (idx, &orig) in cases.iter().enumerate() {
            let mut ref_fwd = orig;
            ntt_scalar(&mut ref_fwd);
            let mut ref_inv = test_poly(10 + idx as u64, 6_283_008);
            let inv_orig = ref_inv;
            invntt_tomont_scalar(&mut ref_inv);

            let x = test_poly(20 + idx as u64, 8 * QI);
            let y = test_poly(30 + idx as u64, 8 * QI);
            let s0 = test_poly(40 + idx as u64, QI);
            let mut ref_add = s0;
            add_products_scalar(&mut ref_add, &x, &y);
            let mut ref_rev = s0;
            add_reversed_products_scalar(&mut ref_rev, &x, &y);

            if std::arch::is_x86_feature_detected!("avx2") {
                let mut f = orig;
                let mut i = inv_orig;
                let mut p = s0;
                let mut r = s0;
                // SAFETY: AVX2 checked above.
                unsafe {
                    avx2::forward(&mut f);
                    avx2::inverse(&mut i);
                    avx2::add_products(&mut p, &x, &y);
                    avx2::add_reversed_products(&mut r, &x, &y);
                }
                assert_eq!(f, ref_fwd, "avx2 forward case {idx}");
                assert_eq!(i, ref_inv, "avx2 inverse case {idx}");
                assert_eq!(p, ref_add, "avx2 add_products case {idx}");
                assert_eq!(r, ref_rev, "avx2 add_reversed_products case {idx}");
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                let mut f = orig;
                let mut i = inv_orig;
                let mut p = s0;
                let mut r = s0;
                // SAFETY: AVX-512F checked above.
                unsafe {
                    avx512::forward(&mut f);
                    avx512::inverse(&mut i);
                    avx512::add_products(&mut p, &x, &y);
                    avx512::add_reversed_products(&mut r, &x, &y);
                }
                assert_eq!(f, ref_fwd, "avx512 forward case {idx}");
                assert_eq!(i, ref_inv, "avx512 inverse case {idx}");
                assert_eq!(p, ref_add, "avx512 add_products case {idx}");
                assert_eq!(r, ref_rev, "avx512 add_reversed_products case {idx}");
            }
        }
    }
}
