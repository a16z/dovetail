#![allow(
    clippy::needless_pass_by_value,
    clippy::large_stack_arrays,
    clippy::needless_range_loop
)]
#[cfg(target_feature = "aes")]
use core::arch::aarch64::{uint64x2_t, vgetq_lane_u64, vzip1q_u64, vzip2q_u64};
use core::arch::aarch64::{vdupq_n_u64, veor3q_u64, veorq_u64, vld1q_u64, vld2q_u64, vst1q_u64};

#[cfg(target_feature = "aes")]
use crate::kernels::neon::{mul_hi, mul_lo};
use crate::kernels::{GROUP, GROUPS_PER_BLOCK};
#[cfg(target_feature = "aes")]
use crate::primitives::field::{Unreduced, F};

use super::{Element, ROW_BITS};

#[cfg(target_feature = "aes")]
const GF128_POLY: u64 = 0x87; // x^7 + x^2 + x + 1

/// Fold one row of a block, all four groups, by lookups in the sixteen byte tables, with
/// three-way XOR.
///
/// # Safety
/// The CPU must support SHA3 (`eor3`). `block` must hold positions `start..start + ROW_BITS`, eight words each, and every
/// `dst` slice at least `ROW_BITS` words. No pointer needs more than `u64` alignment.
#[target_feature(enable = "sha3")]
#[inline]
pub(super) unsafe fn fold_keccak_row_groups_sha3(
    block: &[u64],
    start: usize,
    tables: &[[Element; 256]; 2 * GROUP],
    dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
) {
    // SAFETY: the caller provides SHA3 and the lengths. A byte indexes a table of 256
    // two-word entries, and `tmp` is ours.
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

/// Fold one row of a block, all four groups, by lookups in the sixteen byte tables.
///
/// # Safety
/// The target must enable NEON. `block` must hold positions `start..start + ROW_BITS`, eight words each, and every
/// `dst` slice at least `ROW_BITS` words. No pointer needs more than `u64` alignment.
#[inline]
pub(super) unsafe fn fold_keccak_row_groups_neon(
    block: &[u64],
    start: usize,
    tables: &[[Element; 256]; 2 * GROUP],
    dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
) {
    // SAFETY: the target enables NEON and the caller provides the lengths of `dst`. The other
    // accesses are checked, and a table entry is two words.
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

/// Elements `j` and `j + 1`, a register per plane.
///
/// # Safety
/// The target must enable NEON, and both planes must hold `j + 2` words.
#[cfg(target_feature = "aes")]
#[inline(always)]
unsafe fn load_pair(slices: (&[u64], &[u64]), j: usize) -> [uint64x2_t; 2] {
    // SAFETY: the caller bounds `j + 2` by both planes; the loads need `u64` alignment only.
    unsafe {
        [
            vld1q_u64(slices.0.as_ptr().add(j)),
            vld1q_u64(slices.1.as_ptr().add(j)),
        ]
    }
}

/// # Safety
/// The target must enable NEON.
#[cfg(target_feature = "aes")]
#[inline(always)]
unsafe fn xor2(a: &[uint64x2_t; 2], b: &[uint64x2_t; 2]) -> [uint64x2_t; 2] {
    // SAFETY: the caller provides NEON; no memory is read.
    unsafe { [veorq_u64(a[0], b[0]), veorq_u64(a[1], b[1])] }
}

/// The products of two pairs of elements, per element as `[low, middle, high]` 128-bit terms at
/// words 0, 1 and 2.
///
/// # Safety
/// The CPU must support AES/PMULL.
#[cfg(target_feature = "aes")]
#[inline(always)]
unsafe fn karatsuba(a: &[uint64x2_t; 2], b: &[uint64x2_t; 2]) -> [[uint64x2_t; 3]; 2] {
    // SAFETY: the caller provides AES/PMULL; no memory is read.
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

/// The four words of two products, a register per word.
///
/// # Safety
/// The target must enable NEON.
#[cfg(target_feature = "aes")]
#[inline(always)]
unsafe fn karatsuba_words(sums: &[[uint64x2_t; 3]; 2]) -> [uint64x2_t; 4] {
    // SAFETY: the caller provides NEON; no memory is read.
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
///
/// # Safety
/// The CPU must support AES/PMULL.
#[cfg(target_feature = "aes")]
#[inline(always)]
unsafe fn reduce_gf128_pmull(w: [uint64x2_t; 4], poly: uint64x2_t) -> [uint64x2_t; 2] {
    // SAFETY: the caller provides AES/PMULL; no memory is read.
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

/// `dst[j] = lo[j] + rho * (lo[j] + hi[j])` for `j < len`.
///
/// # Safety
/// The CPU must support AES/PMULL. `len` must be even and at most the length of each of the
/// six planes. No pointer needs more than `u64` alignment.
#[cfg(target_feature = "aes")]
#[inline]
pub(super) unsafe fn fold_row_planes_pmull(
    dst: (&mut [u64], &mut [u64]),
    lo: (&[u64], &[u64]),
    hi: (&[u64], &[u64]),
    rho: F,
    len: usize,
) {
    // SAFETY: the caller provides AES/PMULL and an even `len` within every plane, so each pair
    // `j..j + 2` is in bounds.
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

/// Add a sum of `[low, middle, high]` terms to `dst`.
///
/// # Safety
/// The target must enable NEON.
#[cfg(target_feature = "aes")]
#[inline(always)]
unsafe fn finish_unreduced(dst: &mut Unreduced, acc: &[uint64x2_t; 3]) {
    // SAFETY: the caller provides NEON; no memory is read.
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

/// The sums of [`super::chi_lane_dots`].
///
/// # Safety
/// The CPU must support AES/PMULL. `width` must be even and at most the length of each of the
/// twelve planes. No pointer needs more than `u64` alignment.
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
    // SAFETY: the caller provides AES/PMULL and an even `width` within every plane, so each
    // pair `j..j + 2` is in bounds.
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

            let qi = reduce_gf128_pmull(karatsuba_words(&karatsuba(&w, &xor2(&t0a, &t1a))), poly);
            let pi = karatsuba(&qi, &xor2(&t0b, &t1b));
            for s in 0..3 {
                i_acc[s] = veorq_u64(i_acc[s], veorq_u64(pi[0][s], pi[1][s]));
            }

            if direct {
                let q1 = xor2(
                    &reduce_gf128_pmull(karatsuba_words(&karatsuba(&w, &xor2(&t1a, &kap))), poly),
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
