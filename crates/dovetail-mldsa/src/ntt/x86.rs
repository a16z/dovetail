//! `x86_64` AVX-512F (16-wide) and AVX2 (8-wide) ML-DSA NTT, inverse NTT, and
//! pointwise Montgomery multiply-accumulate kernels.
//!
//! Every entry point returns the exact same `i32` coefficients bit for bit as
//! the scalar reference in the parent module (not merely congruent mod `q`).

use core::arch::x86_64::{
    __m256i, __m512i, _mm256_add_epi32, _mm256_blend_epi32, _mm256_loadu_si256, _mm256_mul_epi32,
    _mm256_permute2x128_si256, _mm256_permutevar8x32_epi32, _mm256_set1_epi32, _mm256_setr_epi32,
    _mm256_srli_epi64, _mm256_storeu_si256, _mm256_sub_epi32, _mm256_sub_epi64,
    _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
    _mm512_add_epi32, _mm512_loadu_si512, _mm512_mask_mov_epi32, _mm512_mul_epi32,
    _mm512_permutex2var_epi32, _mm512_permutexvar_epi32, _mm512_set1_epi32, _mm512_setr_epi32,
    _mm512_srli_epi64, _mm512_storeu_si512, _mm512_sub_epi32, _mm512_sub_epi64,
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

mod avx512;

mod avx2;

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
