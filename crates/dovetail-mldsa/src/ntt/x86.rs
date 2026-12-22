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
    _mm512_add_epi32, _mm512_castps_si512, _mm512_castsi512_ps, _mm512_loadu_si512,
    _mm512_mask_mov_epi32, _mm512_mul_epi32, _mm512_mullo_epi32, _mm512_permutex2var_epi32,
    _mm512_permutexvar_epi32, _mm512_set1_epi32, _mm512_setr_epi32, _mm512_shuffle_i32x4,
    _mm512_shuffle_ps, _mm512_srli_epi64, _mm512_storeu_si512, _mm512_sub_epi32, _mm512_sub_epi64,
    _mm512_unpackhi_epi64, _mm512_unpacklo_epi64,
};

use super::{
    add_products_scalar, add_reversed_products_scalar, invntt_tomont_scalar, ntt_scalar, F, ZETAS,
};
use crate::params::RING_DEGREE;
use crate::reduce::{QI, QINV};
use crate::x86_level::{Dispatcher, Level};

static KERNELS: Dispatcher = Dispatcher::new(
    "DOVETAIL_MLDSA_NTT",
    || std::arch::is_x86_feature_detected!("avx2"),
    || std::arch::is_x86_feature_detected!("avx512f"),
);

pub(super) fn forward(a: &mut [i32; RING_DEGREE]) {
    // SAFETY: the dispatcher returns only levels that this CPU supports.
    unsafe { forward_at(KERNELS.level(), a) }
}

pub(super) fn inverse(a: &mut [i32; RING_DEGREE]) {
    // SAFETY: the dispatcher returns only levels that this CPU supports.
    unsafe { inverse_at(KERNELS.level(), a) }
}

pub(super) fn add_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    // SAFETY: the dispatcher returns only levels that this CPU supports.
    unsafe { add_products_at(KERNELS.level(), sum, x, y) }
}

pub(super) fn add_reversed_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    // SAFETY: the dispatcher returns only levels that this CPU supports.
    unsafe { add_reversed_products_at(KERNELS.level(), sum, x, y) }
}

/// # Safety
/// The CPU must support `level` as [`KERNELS`] defines it.
#[inline]
unsafe fn forward_at(level: Level, a: &mut [i32; RING_DEGREE]) {
    match level {
        // SAFETY: the caller guarantees AVX-512F.
        Level::Avx512 => unsafe { avx512::forward(a) },
        // SAFETY: the caller guarantees AVX2.
        Level::Avx2 => unsafe { avx2::forward(a) },
        Level::Portable => ntt_scalar(a),
    }
}

/// # Safety
/// The CPU must support `level` as [`KERNELS`] defines it.
#[inline]
unsafe fn inverse_at(level: Level, a: &mut [i32; RING_DEGREE]) {
    match level {
        // SAFETY: the caller guarantees AVX-512F.
        Level::Avx512 => unsafe { avx512::inverse(a) },
        // SAFETY: the caller guarantees AVX2.
        Level::Avx2 => unsafe { avx2::inverse(a) },
        Level::Portable => invntt_tomont_scalar(a),
    }
}

/// # Safety
/// The CPU must support `level` as [`KERNELS`] defines it.
#[inline]
unsafe fn add_products_at(
    level: Level,
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    match level {
        // SAFETY: the caller guarantees AVX-512F.
        Level::Avx512 => unsafe { avx512::add_products(sum, x, y) },
        // SAFETY: the caller guarantees AVX2.
        Level::Avx2 => unsafe { avx2::add_products(sum, x, y) },
        Level::Portable => add_products_scalar(sum, x, y),
    }
}

/// # Safety
/// The CPU must support `level` as [`KERNELS`] defines it.
#[inline]
unsafe fn add_reversed_products_at(
    level: Level,
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    match level {
        // SAFETY: the caller guarantees AVX-512F.
        Level::Avx512 => unsafe { avx512::add_reversed_products(sum, x, y) },
        // SAFETY: the caller guarantees AVX2.
        Level::Avx2 => unsafe { avx2::add_reversed_products(sum, x, y) },
        Level::Portable => add_reversed_products_scalar(sum, x, y),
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

/// The transforms and sums of products at every level that this CPU supports.
#[cfg(test)]
pub(super) fn forms() -> Vec<super::tests::Form> {
    KERNELS
        .supported_levels()
        .into_iter()
        .map(|level| super::tests::Form {
            name: format!("{level:?}"),
            // SAFETY: `supported_levels` returns only levels that this CPU supports.
            forward: Box::new(move |a| unsafe { forward_at(level, a) }),
            // SAFETY: as for the forward transform.
            inverse: Box::new(move |a| unsafe { inverse_at(level, a) }),
            // SAFETY: as for the forward transform.
            add_products: Box::new(move |sum, x, y| unsafe { add_products_at(level, sum, x, y) }),
            // SAFETY: as for the forward transform.
            add_reversed_products: Box::new(move |sum, x, y| unsafe {
                add_reversed_products_at(level, sum, x, y);
            }),
        })
        .collect()
}
