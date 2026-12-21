//! Standard-basis `GF(2^128) = GF(2)[x] / (x^128 + x^7 + x^2 + x + 1)` row kernels
//! for Keccak GKR `Tables` and `Tail` rounds (`SKIP = 3`, `GROUP = 8`, `GROUPS_PER_BLOCK = 4`).
//!
//! Uses carry-less multiply against `0x87` (`1 + x + x^2 + x^7`) for 2-`clmul`/element
//! reduction (3x fewer carry-less multiplies than dense `PowerField` Barrett reduction):
//! - `AArch64`: 2-wide NEON `pmull` + 32 KiB L1-tiled `veor3q_u64` table folding.
//! - `x86_64`: 4-wide AVX-512 `vpclmulqdq` + `vpternlogq`, 2-wide AVX2 `vpclmulqdq`,
//!   1-wide PCLMUL `0x87`, and 16 KiB L1-tiled `Tables` folding (fits Zen 4's 32 KiB L1D).

#![allow(
    clippy::similar_names,
    clippy::cast_ptr_alignment,
    clippy::wildcard_imports,
    clippy::large_stack_arrays,
    clippy::needless_range_loop
)]

use crate::basis::PolyEval;
use crate::kernels::{GROUP, GROUPS_PER_BLOCK};
use crate::primitives::field::{Unreduced, F};
use crate::primitives::multilinear::eq_table;
use crate::rmfe::RMFE;

pub(super) type Element = [u64; 2];

/// Precompute standard-basis byte lookup tables (`16` tables = 64 KiB total) for
/// `sum_{q=0}^{GROUP-1} eval(embed(u16_q), s) * fold[q]`.
pub(super) fn build_table_fold_bytes(s: F, rhos: &[F]) -> Vec<[Element; 256]> {
    let fold = eq_table(rhos);
    let eval = PolyEval::new(s, 4);
    let mut tables = vec![[[0_u64; 2]; 256]; 2 * GROUP];
    for (q, &weight) in fold.iter().enumerate() {
        for half_byte in 0..2 {
            let table = &mut tables[2 * q + half_byte];
            for bit in 0..8 {
                let emb_s = eval.eval(&[u64::from(RMFE.emb[8 * half_byte + bit])]);
                let basis = (weight * emb_s).limbs();
                let step = 1_usize << bit;
                for idx in 0..step {
                    let prev = table[idx];
                    table[step + idx] = [prev[0] ^ basis[0], prev[1] ^ basis[1]];
                }
            }
        }
    }
    tables
}

/// L1-tiled fold of a 320-position Keccak row (all 4 groups of a block) into planar `(lo, hi)` slices.
#[allow(clippy::too_many_arguments)]
pub(super) fn fold_keccak_row_groups(
    block: &[u64],
    start: usize,
    tables: &[[Element; 256]; 2 * GROUP],
    dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
) {
    const ROW_BITS: usize = 320;
    const _: () = assert!(GROUP == 8 && GROUPS_PER_BLOCK == 4);
    for (lo, hi) in &dst {
        debug_assert_eq!(lo.len(), ROW_BITS);
        debug_assert_eq!(hi.len(), ROW_BITS);
    }

    #[cfg(aarch64_neon_le)]
    {
        if std::arch::is_aarch64_feature_detected!("sha3") {
            // SAFETY: `sha3` verified above; slice lengths checked.
            unsafe {
                neon::fold_keccak_row_groups_sha3(block, start, tables, dst);
            }
            return;
        }
        // SAFETY: NEON is baseline on AArch64; slice lengths checked.
        unsafe {
            neon::fold_keccak_row_groups_neon(block, start, tables, dst);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        x86::fold_keccak_row_groups(block, start, tables, dst);
    }

    #[cfg(not(any(aarch64_neon_le, target_arch = "x86_64")))]
    fold_keccak_row_groups_portable(block, start, tables, dst);
}

#[cfg(any(test, not(any(aarch64_neon_le, target_arch = "x86_64"))))]
fn fold_keccak_row_groups_portable(
    block: &[u64],
    start: usize,
    tables: &[[Element; 256]; 2 * GROUP],
    dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
) {
    const ROW_BITS: usize = 320;
    let mut tmp = [[[0_u64; 2]; ROW_BITS]; GROUPS_PER_BLOCK];
    for wi in 0..2 {
        let t = &tables[8 * wi..8 * wi + 8];
        for j_off in 0..ROW_BITS {
            let base = (start + j_off) * 8;
            for grp in 0..GROUPS_PER_BLOCK {
                let b = block[base + 2 * grp + wi].to_le_bytes();
                let mut a = tmp[grp][j_off];
                for k in 0..8 {
                    let e = t[k][usize::from(b[k])];
                    a[0] ^= e[0];
                    a[1] ^= e[1];
                }
                tmp[grp][j_off] = a;
            }
        }
    }
    for (grp, (lo, hi)) in dst.into_iter().enumerate() {
        for j_off in 0..ROW_BITS {
            lo[j_off] = tmp[grp][j_off][0];
            hi[j_off] = tmp[grp][j_off][1];
        }
    }
}

/// Fold `len` standard-basis elements from `(lo0, lo1)` and `(hi0, hi1)` into `(dst0, dst1)`:
/// `dst[j] = lo[j] + rho * (lo[j] + hi[j])`.
#[allow(clippy::needless_pass_by_value)]
pub(super) fn fold_row_planes(
    dst: (&mut [u64], &mut [u64]),
    lo: (&[u64], &[u64]),
    hi: (&[u64], &[u64]),
    rho: F,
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
        // SAFETY: AES/PMULL enabled at compile time; even `len` and bounds checked.
        unsafe { neon::fold_row_planes_pmull(dst, lo, hi, rho, len) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::fold_row_planes(dst, lo, hi, rho, len);
    }
    #[cfg(not(target_arch = "x86_64"))]
    fold_row_planes_portable(dst, lo, hi, rho, len);
}

#[inline]
#[allow(clippy::needless_pass_by_value)]
fn fold_row_planes_portable(
    dst: (&mut [u64], &mut [u64]),
    lo: (&[u64], &[u64]),
    hi: (&[u64], &[u64]),
    rho: F,
    len: usize,
) {
    for j in 0..len {
        let l = F::new(lo.0[j], lo.1[j]);
        let h = F::new(hi.0[j], hi.1[j]);
        let out = l + rho * (l + h);
        dst.0[j] = out.c0;
        dst.1[j] = out.c1;
    }
}

/// Accumulate unreduced standard-basis `GF(2^128)` three-way chi dot products for one lane.
#[allow(clippy::too_many_arguments)]
pub(super) fn chi_lane_dots(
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
        // SAFETY: AES/PMULL enabled at compile time; even `width` and bounds checked.
        unsafe {
            neon::chi_lane_dots_pmull(
                zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width, direct,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::chi_lane_dots(
            zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width, direct,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    chi_lane_dots_portable(
        zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width, direct,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn chi_lane_dots_portable(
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
    for j in 0..width {
        let w = F::new(weights.0[j], weights.1[j]);
        let c = F::new(constant.0[j], constant.1[j]);
        let t0a = F::new(a0.0[j], a0.1[j]);
        let t1a = F::new(a1.0[j], a1.1[j]);
        let t0b = F::new(b0.0[j], b0.1[j]);
        let t1b = F::new(b1.0[j], b1.1[j]);
        zero.add_product(w * (t0a + kappa) + c, t0b);
        infinity.add_product(w * (t0a + t1a), t0b + t1b);
        if direct {
            endpoint.add_product(w * (t1a + kappa) + c, t1b);
        }
    }
}

#[cfg(aarch64_neon_le)]
#[allow(clippy::needless_pass_by_value)]
mod neon {
    use core::arch::aarch64::{
        uint64x2_t, vdupq_n_u64, veor3q_u64, veorq_u64, vgetq_lane_u64, vld1q_u64, vld2q_u64,
        vst1q_u64, vzip1q_u64, vzip2q_u64,
    };

    #[cfg(target_feature = "aes")]
    use crate::kernels::neon::{mul_hi, mul_lo};
    use crate::kernels::{GROUP, GROUPS_PER_BLOCK};
    use crate::primitives::field::{Unreduced, F};

    use super::Element;

    const ROW_BITS: usize = 320;
    #[cfg(target_feature = "aes")]
    const GF128_POLY: u64 = 0x87; // x^7 + x^2 + x + 1

    #[target_feature(enable = "sha3")]
    #[inline]
    pub(super) unsafe fn fold_keccak_row_groups_sha3(
        block: &[u64],
        start: usize,
        tables: &[[Element; 256]; 2 * GROUP],
        dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
    ) {
        // SAFETY: Caller verified `sha3`; `block` has 8 words per position; each `dst` slice has 320 elements.
        unsafe {
            let mut tmp = [[vdupq_n_u64(0); ROW_BITS]; GROUPS_PER_BLOCK];
            for wi in 0..2 {
                let t = &tables[8 * wi..8 * wi + 8];
                let t0 = t[0].as_ptr().cast::<u64>();
                let t1 = t[1].as_ptr().cast::<u64>();
                let t2 = t[2].as_ptr().cast::<u64>();
                let t3 = t[3].as_ptr().cast::<u64>();
                let t4 = t[4].as_ptr().cast::<u64>();
                let t5 = t[5].as_ptr().cast::<u64>();
                let t6 = t[6].as_ptr().cast::<u64>();
                let t7 = t[7].as_ptr().cast::<u64>();
                for j_off in 0..ROW_BITS {
                    let base = (start + j_off) * 8;
                    for grp in 0..GROUPS_PER_BLOCK {
                        let w = *block.get_unchecked(base + 2 * grp + wi);
                        let b = w.to_le_bytes();
                        let p0 = veor3q_u64(
                            vld1q_u64(t0.add(2 * usize::from(b[0]))),
                            vld1q_u64(t1.add(2 * usize::from(b[1]))),
                            vld1q_u64(t2.add(2 * usize::from(b[2]))),
                        );
                        let p1 = veor3q_u64(
                            vld1q_u64(t3.add(2 * usize::from(b[3]))),
                            vld1q_u64(t4.add(2 * usize::from(b[4]))),
                            vld1q_u64(t5.add(2 * usize::from(b[5]))),
                        );
                        let p2 = veor3q_u64(
                            vld1q_u64(t6.add(2 * usize::from(b[6]))),
                            vld1q_u64(t7.add(2 * usize::from(b[7]))),
                            p0,
                        );
                        let slot = tmp.get_unchecked_mut(grp).get_unchecked_mut(j_off);
                        *slot = if wi == 0 {
                            veorq_u64(p1, p2)
                        } else {
                            veor3q_u64(*slot, p1, p2)
                        };
                    }
                }
            }
            for (grp, (lo, hi)) in dst.into_iter().enumerate() {
                let src = tmp[grp].as_ptr().cast::<u64>();
                for j in (0..ROW_BITS).step_by(2) {
                    let v = vld2q_u64(src.add(2 * j));
                    vst1q_u64(lo.as_mut_ptr().add(j), v.0);
                    vst1q_u64(hi.as_mut_ptr().add(j), v.1);
                }
            }
        }
    }

    #[inline]
    pub(super) unsafe fn fold_keccak_row_groups_neon(
        block: &[u64],
        start: usize,
        tables: &[[Element; 256]; 2 * GROUP],
        dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
    ) {
        // SAFETY: NEON is baseline on AArch64; lengths checked by caller.
        unsafe {
            let mut tmp = [[vdupq_n_u64(0); ROW_BITS]; GROUPS_PER_BLOCK];
            for wi in 0..2 {
                let t = &tables[8 * wi..8 * wi + 8];
                for j_off in 0..ROW_BITS {
                    let base = (start + j_off) * 8;
                    for grp in 0..GROUPS_PER_BLOCK {
                        let b = block[base + 2 * grp + wi].to_le_bytes();
                        let mut a = if wi == 0 {
                            vdupq_n_u64(0)
                        } else {
                            tmp[grp][j_off]
                        };
                        for k in 0..8 {
                            a = veorq_u64(a, vld1q_u64(t[k][usize::from(b[k])].as_ptr()));
                        }
                        tmp[grp][j_off] = a;
                    }
                }
            }
            for (grp, (lo, hi)) in dst.into_iter().enumerate() {
                let src = tmp[grp].as_ptr().cast::<u64>();
                for j in (0..ROW_BITS).step_by(2) {
                    let v = vld2q_u64(src.add(2 * j));
                    vst1q_u64(lo.as_mut_ptr().add(j), v.0);
                    vst1q_u64(hi.as_mut_ptr().add(j), v.1);
                }
            }
        }
    }

    #[cfg(target_feature = "aes")]
    #[inline(always)]
    unsafe fn load_pair(slices: (&[u64], &[u64]), j: usize) -> [uint64x2_t; 2] {
        // SAFETY: callers ensure `j + 2 <= slices.0.len()` and `slices.1.len()`.
        unsafe {
            [
                vld1q_u64(slices.0.as_ptr().add(j)),
                vld1q_u64(slices.1.as_ptr().add(j)),
            ]
        }
    }

    #[cfg(target_feature = "aes")]
    #[inline(always)]
    unsafe fn xor2(a: &[uint64x2_t; 2], b: &[uint64x2_t; 2]) -> [uint64x2_t; 2] {
        // SAFETY: NEON is enabled.
        unsafe { [veorq_u64(a[0], b[0]), veorq_u64(a[1], b[1])] }
    }

    #[cfg(target_feature = "aes")]
    #[inline(always)]
    unsafe fn karatsuba(a: &[uint64x2_t; 2], b: &[uint64x2_t; 2]) -> [[uint64x2_t; 3]; 2] {
        // SAFETY: AES/PMULL is enabled.
        unsafe {
            let sa = veorq_u64(a[0], a[1]);
            let sb = veorq_u64(b[0], b[1]);
            let lo = [mul_lo(a[0], b[0]), mul_hi(a[0], b[0])];
            let hi = [mul_lo(a[1], b[1]), mul_hi(a[1], b[1])];
            let cross = [mul_lo(sa, sb), mul_hi(sa, sb)];
            [
                [lo[0], veorq_u64(cross[0], veorq_u64(lo[0], hi[0])), hi[0]],
                [lo[1], veorq_u64(cross[1], veorq_u64(lo[1], hi[1])), hi[1]],
            ]
        }
    }

    #[cfg(target_feature = "aes")]
    #[inline(always)]
    unsafe fn karatsuba_words(sums: &[[uint64x2_t; 3]; 2]) -> [uint64x2_t; 4] {
        // SAFETY: NEON is enabled.
        unsafe {
            let w0 = vzip1q_u64(sums[0][0], sums[1][0]);
            let w1 = veorq_u64(
                vzip1q_u64(sums[0][1], sums[1][1]),
                vzip2q_u64(sums[0][0], sums[1][0]),
            );
            let w2 = veorq_u64(
                vzip1q_u64(sums[0][2], sums[1][2]),
                vzip2q_u64(sums[0][1], sums[1][1]),
            );
            let w3 = vzip2q_u64(sums[0][2], sums[1][2]);
            [w0, w1, w2, w3]
        }
    }

    /// Reduce two 256-bit carry-less products modulo `x^128 + x^7 + x^2 + x + 1`
    /// using 4 `pmull` instructions against `0x87` (2 `pmull`/element).
    #[cfg(target_feature = "aes")]
    #[inline(always)]
    unsafe fn reduce_gf128_pmull(w: [uint64x2_t; 4], poly: uint64x2_t) -> [uint64x2_t; 2] {
        // SAFETY: AES/PMULL is enabled.
        unsafe {
            let [w0, w1, h0, h1] = w;
            let t1_lo = mul_lo(h1, poly);
            let t1_hi = mul_hi(h1, poly);
            let w1_p = veorq_u64(w1, vzip1q_u64(t1_lo, t1_hi));
            let h0_p = veorq_u64(h0, vzip2q_u64(t1_lo, t1_hi));
            let t0_lo = mul_lo(h0_p, poly);
            let t0_hi = mul_hi(h0_p, poly);
            [
                veorq_u64(w0, vzip1q_u64(t0_lo, t0_hi)),
                veorq_u64(w1_p, vzip2q_u64(t0_lo, t0_hi)),
            ]
        }
    }

    #[cfg(target_feature = "aes")]
    #[inline]
    pub(super) unsafe fn fold_row_planes_pmull(
        dst: (&mut [u64], &mut [u64]),
        lo: (&[u64], &[u64]),
        hi: (&[u64], &[u64]),
        rho: F,
        len: usize,
    ) {
        // SAFETY: Caller checked lengths and even `len`; AES/PMULL enabled.
        unsafe {
            let ch = [vdupq_n_u64(rho.c0), vdupq_n_u64(rho.c1)];
            let poly = vdupq_n_u64(GF128_POLY);
            for j in (0..len).step_by(2) {
                let l = load_pair(lo, j);
                let h = load_pair(hi, j);
                let sums = karatsuba(&xor2(&l, &h), &ch);
                let folded = reduce_gf128_pmull(karatsuba_words(&sums), poly);
                let out = xor2(&l, &folded);
                vst1q_u64(dst.0.as_mut_ptr().add(j), out[0]);
                vst1q_u64(dst.1.as_mut_ptr().add(j), out[1]);
            }
        }
    }

    #[cfg(target_feature = "aes")]
    #[inline(always)]
    unsafe fn finish_unreduced(dst: &mut Unreduced, acc: &[uint64x2_t; 3]) {
        // SAFETY: NEON is enabled.
        unsafe {
            let w0 = vgetq_lane_u64::<0>(acc[0]);
            let w1 = vgetq_lane_u64::<1>(acc[0]) ^ vgetq_lane_u64::<0>(acc[1]);
            let w2 = vgetq_lane_u64::<1>(acc[1]) ^ vgetq_lane_u64::<0>(acc[2]);
            let w3 = vgetq_lane_u64::<1>(acc[2]);
            let lo = u128::from(w0) | (u128::from(w1) << 64);
            let hi = u128::from(w2) | (u128::from(w3) << 64);
            *dst ^= Unreduced::from_limbs([lo, hi]);
        }
    }

    #[cfg(target_feature = "aes")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) unsafe fn chi_lane_dots_pmull(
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
        // SAFETY: Caller checked lengths and even `width`; AES/PMULL enabled.
        unsafe {
            let kap = [vdupq_n_u64(kappa.c0), vdupq_n_u64(kappa.c1)];
            let poly = vdupq_n_u64(GF128_POLY);
            let mut z_acc = [vdupq_n_u64(0); 3];
            let mut i_acc = [vdupq_n_u64(0); 3];
            let mut e_acc = [vdupq_n_u64(0); 3];
            for j in (0..width).step_by(2) {
                let w = load_pair(weights, j);
                let c = load_pair(constant, j);
                let t0a = load_pair(a0, j);
                let t1a = load_pair(a1, j);
                let t0b = load_pair(b0, j);
                let t1b = load_pair(b1, j);

                let q0 = xor2(
                    &reduce_gf128_pmull(karatsuba_words(&karatsuba(&w, &xor2(&t0a, &kap))), poly),
                    &c,
                );
                let pz = karatsuba(&q0, &t0b);
                for s in 0..3 {
                    z_acc[s] = veorq_u64(z_acc[s], veorq_u64(pz[0][s], pz[1][s]));
                }

                let qi = reduce_gf128_pmull(
                    karatsuba_words(&karatsuba(&w, &xor2(&t0a, &t1a))),
                    poly,
                );
                let pi = karatsuba(&qi, &xor2(&t0b, &t1b));
                for s in 0..3 {
                    i_acc[s] = veorq_u64(i_acc[s], veorq_u64(pi[0][s], pi[1][s]));
                }

                if direct {
                    let q1 = xor2(
                        &reduce_gf128_pmull(
                            karatsuba_words(&karatsuba(&w, &xor2(&t1a, &kap))),
                            poly,
                        ),
                        &c,
                    );
                    let pe = karatsuba(&q1, &t1b);
                    for s in 0..3 {
                        e_acc[s] = veorq_u64(e_acc[s], veorq_u64(pe[0][s], pe[1][s]));
                    }
                }
            }
            finish_unreduced(zero, &z_acc);
            finish_unreduced(infinity, &i_acc);
            if direct {
                finish_unreduced(endpoint, &e_acc);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_pass_by_value)]
mod x86 {
    use core::arch::x86_64::{
        __m128i, __m256i, __m512i, _mm256_bslli_epi128, _mm256_bsrli_epi128,
        _mm256_clmulepi64_epi128, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_set_m128i, _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_storeu_si256,
        _mm256_xor_si256, _mm512_bslli_epi128, _mm512_bsrli_epi128, _mm512_castsi256_si512,
        _mm512_castsi512_si256, _mm512_clmulepi64_epi128, _mm512_extracti64x4_epi64,
        _mm512_permutex2var_epi64, _mm512_permutexvar_epi64, _mm512_set1_epi64, _mm512_setr_epi64,
        _mm512_setzero_si512, _mm512_xor_si512, _mm_bslli_si128, _mm_bsrli_si128,
        _mm_clmulepi64_si128, _mm_loadu_si128, _mm_set_epi64x, _mm_set1_epi64x,
        _mm_setzero_si128, _mm_storeu_si128, _mm_ternarylogic_epi64, _mm_unpackhi_epi64,
        _mm_unpacklo_epi64, _mm_xor_si128,
    };
    use std::sync::OnceLock;

    use crate::kernels::{GROUP, GROUPS_PER_BLOCK};
    use crate::primitives::field::{Unreduced, F};

    use super::{chi_lane_dots_portable, fold_row_planes_portable, Element};

    const ROW_BITS: usize = 320;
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

    pub(super) fn fold_keccak_row_groups(
        block: &[u64],
        start: usize,
        tables: &[[Element; 256]; 2 * GROUP],
        dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
    ) {
        match detect_level() {
            StdLevel::Avx512 => {
                // SAFETY: `detect_level` verified AVX-512F + AVX-512VL.
                unsafe { fold_rows_avx512vl(block, start, tables, dst) }
            }
            StdLevel::Avx2Vpclmul | StdLevel::Avx2Pclmul | StdLevel::Pclmul | StdLevel::Portable => {
                // SAFETY: SSE2 is baseline on x86_64.
                unsafe { fold_rows_sse2(block, start, tables, dst) }
            }
        }
    }

    /// 16 KiB L1D-tiled table fold (4 byte tables = 16 KiB + 4 KiB tile buffer = 20 KiB < 32 KiB L1D)
    /// using AVX-512VL 3-way `_mm_ternarylogic_epi64::<0x96>`.
    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn fold_rows_avx512vl(
        block: &[u64],
        start: usize,
        tables: &[[Element; 256]; 2 * GROUP],
        mut dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
    ) {
        // SAFETY: AVX-512F/VL verified by caller; `ROW_BITS == 320 == 5 * TILE_BITS`.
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
    #[target_feature(enable = "sse2")]
    unsafe fn fold_rows_sse2(
        block: &[u64],
        start: usize,
        tables: &[[Element; 256]; 2 * GROUP],
        mut dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
    ) {
        // SAFETY: SSE2 is baseline on x86_64; `ROW_BITS == 320 == 5 * TILE_BITS`.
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

    pub(super) fn fold_row_planes(
        dst: (&mut [u64], &mut [u64]),
        lo: (&[u64], &[u64]),
        hi: (&[u64], &[u64]),
        rho: F,
        len: usize,
    ) {
        match detect_level() {
            StdLevel::Avx512 => {
                // SAFETY: `detect_level` verified AVX-512F + BW + VL + VPCLMULQDQ.
                unsafe { avx512::fold_row_planes(dst, lo, hi, rho, len) }
            }
            StdLevel::Avx2Vpclmul => {
                // SAFETY: `detect_level` verified AVX2 + VPCLMULQDQ.
                unsafe { avx2_vpclmul::fold_row_planes(dst, lo, hi, rho, len) }
            }
            StdLevel::Avx2Pclmul | StdLevel::Pclmul => {
                // SAFETY: `detect_level` verified PCLMULQDQ.
                unsafe { pclmul::fold_row_planes(dst, lo, hi, rho, len) }
            }
            StdLevel::Portable => fold_row_planes_portable(dst, lo, hi, rho, len),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn chi_lane_dots(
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
                // SAFETY: `detect_level` verified AVX-512F + BW + VL + VPCLMULQDQ.
                unsafe {
                    avx512::chi_lane_dots(
                        zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width,
                        direct,
                    );
                }
            }
            StdLevel::Avx2Vpclmul => {
                // SAFETY: `detect_level` verified AVX2 + VPCLMULQDQ.
                unsafe {
                    avx2_vpclmul::chi_lane_dots(
                        zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width,
                        direct,
                    );
                }
            }
            StdLevel::Avx2Pclmul | StdLevel::Pclmul => {
                // SAFETY: `detect_level` verified PCLMULQDQ.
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

        #[inline]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
        unsafe fn load4(slices: (&[u64], &[u64]), j: usize, idx: __m512i) -> __m512i {
            // SAFETY: Caller ensures `j + 4 <= slices.{0,1}.len()`.
            unsafe {
                let lo = _mm512_castsi256_si512(_mm256_loadu_si256(slices.0.as_ptr().add(j).cast()));
                let hi = _mm512_castsi256_si512(_mm256_loadu_si256(slices.1.as_ptr().add(j).cast()));
                _mm512_permutex2var_epi64(lo, idx, hi)
            }
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
        unsafe fn store4(dst: (&mut [u64], &mut [u64]), j: usize, v: __m512i, deinterleave: __m512i) {
            // SAFETY: Caller ensures `j + 4 <= dst.{0,1}.len()`.
            unsafe {
                let split = _mm512_permutexvar_epi64(deinterleave, v);
                _mm256_storeu_si256(dst.0.as_mut_ptr().add(j).cast(), _mm512_castsi512_si256(split));
                _mm256_storeu_si256(
                    dst.1.as_mut_ptr().add(j).cast(),
                    _mm512_extracti64x4_epi64::<1>(split),
                );
            }
        }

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

        #[inline]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
        unsafe fn reduce4(lo: __m512i, hi: __m512i, poly: __m512i) -> __m512i {
            let t1 = _mm512_clmulepi64_epi128::<0x11>(hi, poly);
            let lo_p = _mm512_xor_si512(lo, _mm512_bslli_epi128::<8>(t1));
            let h0_p = _mm512_xor_si512(hi, _mm512_bsrli_epi128::<8>(t1));
            let t0 = _mm512_clmulepi64_epi128::<0x00>(h0_p, poly);
            _mm512_xor_si512(lo_p, t0)
        }

        #[inline]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq")]
        unsafe fn mul4(a: __m512i, b: __m512i, poly: __m512i) -> __m512i {
            let (lo, hi) = mul4_wide(a, b);
            reduce4(lo, hi, poly)
        }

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
            // SAFETY: `j + 4 <= main <= len`; slice lengths verified by caller.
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
            // SAFETY: `j + 4 <= main <= width`; slice lengths verified by caller.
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

        #[inline]
        #[target_feature(enable = "avx2,vpclmulqdq")]
        unsafe fn load2(slices: (&[u64], &[u64]), j: usize) -> __m256i {
            // SAFETY: Caller ensures `j + 2 <= slices.{0,1}.len()`.
            unsafe {
                let lo = _mm_loadu_si128(slices.0.as_ptr().add(j).cast());
                let hi = _mm_loadu_si128(slices.1.as_ptr().add(j).cast());
                _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi))
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,vpclmulqdq")]
        unsafe fn store2(dst: (&mut [u64], &mut [u64]), j: usize, v: __m256i) {
            // SAFETY: Caller ensures `j + 2 <= dst.{0,1}.len()`.
            unsafe {
                let a = _mm256_extracti128_si256::<0>(v);
                let b = _mm256_extracti128_si256::<1>(v);
                _mm_storeu_si128(dst.0.as_mut_ptr().add(j).cast(), _mm_unpacklo_epi64(a, b));
                _mm_storeu_si128(dst.1.as_mut_ptr().add(j).cast(), _mm_unpackhi_epi64(a, b));
            }
        }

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

        #[inline]
        #[target_feature(enable = "avx2,vpclmulqdq")]
        unsafe fn reduce2(lo: __m256i, hi: __m256i, poly: __m256i) -> __m256i {
            let t1 = _mm256_clmulepi64_epi128::<0x11>(hi, poly);
            let lo_p = _mm256_xor_si256(lo, _mm256_bslli_epi128::<8>(t1));
            let h0_p = _mm256_xor_si256(hi, _mm256_bsrli_epi128::<8>(t1));
            let t0 = _mm256_clmulepi64_epi128::<0x00>(h0_p, poly);
            _mm256_xor_si256(lo_p, t0)
        }

        #[inline]
        #[target_feature(enable = "avx2,vpclmulqdq")]
        unsafe fn mul2(a: __m256i, b: __m256i, poly: __m256i) -> __m256i {
            let (lo, hi) = mul2_wide(a, b);
            reduce2(lo, hi, poly)
        }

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
            // SAFETY: `j + 2 <= main <= len`.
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
            // SAFETY: `j + 2 <= main <= width`.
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

        #[inline]
        #[target_feature(enable = "pclmulqdq")]
        unsafe fn reduce1(lo: __m128i, hi: __m128i, poly: __m128i) -> __m128i {
            let t1 = _mm_clmulepi64_si128::<0x11>(hi, poly);
            let lo_p = _mm_xor_si128(lo, _mm_bslli_si128::<8>(t1));
            let h0_p = _mm_xor_si128(hi, _mm_bsrli_si128::<8>(t1));
            let t0 = _mm_clmulepi64_si128::<0x00>(h0_p, poly);
            _mm_xor_si128(lo_p, t0)
        }

        #[inline]
        #[target_feature(enable = "pclmulqdq")]
        unsafe fn mul1(a: __m128i, b: __m128i, poly: __m128i) -> __m128i {
            let (lo, hi) = mul1_wide(a, b);
            reduce1(lo, hi, poly)
        }

        #[inline]
        #[target_feature(enable = "pclmulqdq")]
        unsafe fn to_u128(v: __m128i) -> u128 {
            // SAFETY: `__m128i` and `u128` have identical 16-byte layout on LE x86_64.
            unsafe { core::mem::transmute::<__m128i, u128>(v) }
        }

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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::test_rng::Rng;

    #[test]
    fn std_gf128_fold_and_chi_match_portable_across_lengths() {
        let mut rng = Rng::new(7781);
        for n in [0, 1, 2, 3, 4, 5, 7, 16, 63, 64, 65, 320] {
            let input: [Vec<u64>; 12] =
                std::array::from_fn(|_| (0..n).map(|_| rng.next_u64()).collect());
            let [w, c, a0, a1, b0, b1]: [(&[u64], &[u64]); 6] =
                std::array::from_fn(|j| (input[2 * j].as_slice(), input[2 * j + 1].as_slice()));
            let rho = rng.ext();
            let kappa = rng.ext();

            let (mut g0, mut g1) = (vec![0u64; n], vec![0u64; n]);
            let (mut e0, mut e1) = (vec![0u64; n], vec![0u64; n]);
            fold_row_planes((&mut g0, &mut g1), a0, a1, rho, n);
            fold_row_planes_portable((&mut e0, &mut e1), a0, a1, rho, n);
            assert_eq!((&g0, &g1), (&e0, &e1), "fold mismatch at len {n}");

            for direct in [false, true] {
                let (mut gz, mut gi, mut ge) = (Unreduced::ZERO, Unreduced::ZERO, Unreduced::ZERO);
                let (mut ez, mut ei, mut ee) = (Unreduced::ZERO, Unreduced::ZERO, Unreduced::ZERO);
                chi_lane_dots(
                    &mut gz, &mut gi, &mut ge, w, c, a0, a1, b0, b1, kappa, n, direct,
                );
                chi_lane_dots_portable(
                    &mut ez, &mut ei, &mut ee, w, c, a0, a1, b0, b1, kappa, n, direct,
                );
                assert_eq!(gz.reduce(), ez.reduce(), "chi zero len {n} direct {direct}");
                assert_eq!(gi.reduce(), ei.reduce(), "chi inf len {n} direct {direct}");
                assert_eq!(ge.reduce(), ee.reduce(), "chi end len {n} direct {direct}");
            }
        }
    }

    #[test]
    fn std_gf128_fold_keccak_row_groups_matches_portable() {
        let mut rng = Rng::new(7789);
        let s = rng.ext();
        let rhos = rng.ext_vec(3);
        let tables_vec = build_table_fold_bytes(s, &rhos);
        let tables: &[[Element; 256]; 2 * GROUP] = tables_vec.as_slice().try_into().unwrap();
        let block: Vec<u64> = (0..1600 * 8).map(|_| rng.next_u64()).collect();
        let mut got_lo = [[0u64; 320]; GROUPS_PER_BLOCK];
        let mut got_hi = [[0u64; 320]; GROUPS_PER_BLOCK];
        let mut want_lo = [[0u64; 320]; GROUPS_PER_BLOCK];
        let mut want_hi = [[0u64; 320]; GROUPS_PER_BLOCK];
        for row in 0..5 {
            let start = row * 320;
            let [gl0, gl1, gl2, gl3] = &mut got_lo;
            let [gh0, gh1, gh2, gh3] = &mut got_hi;
            fold_keccak_row_groups(
                &block,
                start,
                tables,
                [
                    (gl0.as_mut_slice(), gh0.as_mut_slice()),
                    (gl1.as_mut_slice(), gh1.as_mut_slice()),
                    (gl2.as_mut_slice(), gh2.as_mut_slice()),
                    (gl3.as_mut_slice(), gh3.as_mut_slice()),
                ],
            );
            let [wl0, wl1, wl2, wl3] = &mut want_lo;
            let [wh0, wh1, wh2, wh3] = &mut want_hi;
            fold_keccak_row_groups_portable(
                &block,
                start,
                tables,
                [
                    (wl0.as_mut_slice(), wh0.as_mut_slice()),
                    (wl1.as_mut_slice(), wh1.as_mut_slice()),
                    (wl2.as_mut_slice(), wh2.as_mut_slice()),
                    (wl3.as_mut_slice(), wh3.as_mut_slice()),
                ],
            );
            assert_eq!(got_lo, want_lo, "row {row} lo mismatch");
            assert_eq!(got_hi, want_hi, "row {row} hi mismatch");
        }
    }
}
