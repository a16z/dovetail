//! Standard-basis `GF(2^128) = GF(2)[x] / (x^128 + x^7 + x^2 + x + 1)` row kernels
//! for Keccak GKR `Tables` and `Tail` rounds (`SKIP = 3`, `GROUP = 8`, `GROUPS_PER_BLOCK = 4`).
//!
//! Reduction folds the high half with carry-less multiplies by `0x87` (`1 + x + x^2 + x^7`),
//! two per element:
//! - `AArch64`: 2-wide NEON `pmull` + 32 KiB L1-tiled `veor3q_u64` table folding.
//! - `x86_64`: 8-wide AVX-512 `vpclmulqdq`, 2-wide AVX2 `vpclmulqdq`, 1-wide `pclmulqdq`, and
//!   `Tables` folding by GFNI bit matrices on AVX-512, else by 16 KiB L1-tiled byte tables.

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
use crate::witness::BLOCK_WORDS;
#[cfg(target_arch = "x86_64")]
use crate::x86_level::level;

use super::KECCAK_ROW_BITS as ROW_BITS;

pub(super) type Element = [u64; 2];

/// The `GF(2)`-linear map that folds a group's sixteen bytes to
/// `sum_{q=0}^{GROUP-1} eval(embed(u16_q), s) * fold[q]`.
pub(super) struct FoldTables {
    /// The image of every value of each input byte, in the standard basis: 64 KiB in all.
    bytes: Box<[[Element; 256]; 2 * GROUP]>,
    /// The same map as bit matrices.
    #[cfg(target_arch = "x86_64")]
    matrices: x86::Matrices,
}

impl FoldTables {
    pub(super) fn new(s: F, rhos: &[F]) -> Self {
        let bytes = fold_bytes(s, rhos);
        Self {
            #[cfg(target_arch = "x86_64")]
            matrices: x86::matrices(&bytes),
            bytes,
        }
    }
}

fn fold_bytes(s: F, rhos: &[F]) -> Box<[[Element; 256]; 2 * GROUP]> {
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
    tables.try_into().expect("2 * GROUP byte tables")
}

/// Fold positions `start..start + ROW_BITS` of a block, all four groups, into planar `(lo, hi)`
/// slices.
///
/// # Panics
/// Panics unless `block` holds every position read and each of the eight `dst` slices has
/// exactly `ROW_BITS` words.
pub(super) fn fold_keccak_row_groups(
    block: &[u64],
    start: usize,
    tables: &FoldTables,
    dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
) {
    const _: () = assert!(GROUP == 8 && GROUPS_PER_BLOCK == 4 && BLOCK_WORDS == 8);
    // The kernels read and write through raw pointers, so these checks hold in every build.
    // The subtraction cannot wrap, whatever `start` is.
    assert!(
        (block.len() / BLOCK_WORDS)
            .checked_sub(start)
            .is_some_and(|rest| rest >= ROW_BITS),
        "the block ends before the row"
    );
    assert!(
        dst.iter()
            .all(|(lo, hi)| lo.len() == ROW_BITS && hi.len() == ROW_BITS),
        "a destination plane is not one row long"
    );

    #[cfg(aarch64_neon_le)]
    {
        if std::arch::is_aarch64_feature_detected!("sha3") {
            // SAFETY: `sha3` was detected above, and the assertions above establish the
            // lengths of `block` and `dst`.
            unsafe {
                neon::fold_keccak_row_groups_sha3(block, start, &tables.bytes, dst);
            }
            return;
        }
        // SAFETY: this cfg enables NEON, and the assertions above establish the lengths of
        // `block` and `dst`.
        unsafe {
            neon::fold_keccak_row_groups_neon(block, start, &tables.bytes, dst);
        }
    }

    #[cfg(target_arch = "x86_64")]
    // SAFETY: the CPU supports the level that `level` returns, and the assertions above
    // establish the lengths of `block` and `dst`.
    unsafe {
        x86::fold_keccak_row_groups(level(), block, start, tables, dst);
    }

    #[cfg(not(any(aarch64_neon_le, target_arch = "x86_64")))]
    fold_keccak_row_groups_portable(block, start, tables, dst);
}

#[cfg(any(test, not(any(aarch64_neon_le, target_arch = "x86_64"))))]
fn fold_keccak_row_groups_portable(
    block: &[u64],
    start: usize,
    tables: &FoldTables,
    dst: [(&mut [u64], &mut [u64]); GROUPS_PER_BLOCK],
) {
    let mut tmp = [[[0_u64; 2]; ROW_BITS]; GROUPS_PER_BLOCK];
    for wi in 0..2 {
        let t = &tables.bytes[8 * wi..8 * wi + 8];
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
    #[cfg(aarch64_neon_le)]
    if len.is_multiple_of(2) && std::arch::is_aarch64_feature_detected!("aes") {
        // SAFETY: AES/PMULL was detected, `len` is even and the assertion above bounds it by
        // every slice.
        unsafe { neon::fold_row_planes_pmull(dst, lo, hi, rho, len) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the CPU supports the level that `level` returns, and the assertion above bounds
    // `len` by every slice.
    unsafe {
        x86::fold_row_planes(level(), dst, lo, hi, rho, len);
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
    #[cfg(aarch64_neon_le)]
    if width.is_multiple_of(2) && std::arch::is_aarch64_feature_detected!("aes") {
        // SAFETY: AES/PMULL was detected, `width` is even and the assertion above bounds it by
        // every slice.
        unsafe {
            neon::chi_lane_dots_pmull(
                zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width, direct,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the CPU supports the level that `level` returns, and the assertion above bounds
    // `width` by every slice.
    unsafe {
        x86::chi_lane_dots(
            level(),
            zero,
            infinity,
            endpoint,
            weights,
            constant,
            a0,
            a1,
            b0,
            b1,
            kappa,
            width,
            direct,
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
mod neon;

#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(test)]
mod tests;
