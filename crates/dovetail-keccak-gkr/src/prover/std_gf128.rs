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

pub(super) const LANE_BITS: usize = 64;
const KECCAK_ROWS: usize = 5;

/// `x^{2^{127}}` (the unique square root in `GF(2^128)`), via a cached 16x256 byte LUT.
fn sqrt_f(x: F) -> F {
    use std::sync::OnceLock;
    static LUT: OnceLock<[[F; 256]; 16]> = OnceLock::new();
    let lut = LUT.get_or_init(|| {
        std::array::from_fn(|byte_idx| {
            let mut basis = [F::ZERO; 8];
            for (bit, slot) in basis.iter_mut().enumerate() {
                let mut bytes = [0u8; 16];
                bytes[byte_idx] = 1u8 << bit;
                let mut v = F::from_le_bytes(bytes);
                for _ in 0..127 {
                    v = v.square();
                }
                *slot = v;
            }
            let mut table = [F::ZERO; 256];
            for mask in 1..256usize {
                let low = mask.trailing_zeros() as usize;
                table[mask] = table[mask & (mask - 1)] + basis[low];
            }
            table
        })
    });
    let bytes = x.to_le_bytes();
    let mut acc = F::ZERO;
    for (&b, table) in bytes.iter().zip(lut) {
        acc += table[usize::from(b)];
    }
    acc
}

/// Planar 64-element lane of standard `GF(2^128)` constants.
pub(super) type Plane64 = ([u64; LANE_BITS], [u64; LANE_BITS]);

/// Precomputed Dickson 2-product + linear-square coefficients for one Keccak row (64 bit slices).
pub(super) struct DicksonRowTile {
    pub(super) k: [Plane64; 5],
    pub(super) alpha: [Plane64; 2],
    pub(super) beta: [Plane64; 2],
    pub(super) sigma: Plane64,
    pub(super) l4: Plane64,
}

/// Precomputed Dickson coefficients for all 5 Keccak rows of a layer.
pub(super) struct DicksonPlan {
    pub(super) rows: [DicksonRowTile; KECCAK_ROWS],
    pub(super) delta: F,
}

impl DicksonPlan {
    /// Precompute Dickson coefficients for the 5 Keccak rows, or `None` if any `w0`, `w1`, or `w4`
    /// lane weight is zero.
    pub(super) fn try_new(weights: &[F], kappa: F) -> Option<Self> {
        const TOTAL: usize = KECCAK_ROWS * LANE_BITS;
        assert!(weights.len() >= 5 * TOTAL);
        let mut denoms = [F::ZERO; 3 * TOTAL];
        for r in 0..KECCAK_ROWS {
            let row_base = 5 * r * LANE_BITS;
            for z in 0..LANE_BITS {
                let w0 = weights[row_base + z];
                let w1 = weights[row_base + LANE_BITS + z];
                let w4 = weights[row_base + 4 * LANE_BITS + z];
                if w0 == F::ZERO || w1 == F::ZERO || w4 == F::ZERO {
                    return None;
                }
                let idx = r * LANE_BITS + z;
                denoms[3 * idx] = w0;
                denoms[3 * idx + 1] = w1;
                denoms[3 * idx + 2] = w4;
            }
        }
        // Montgomery batch inversion: 1 field inversion for all 960 denominators.
        let mut prefix = [F::ONE; 3 * TOTAL];
        let mut prod = F::ONE;
        for (p, &d) in prefix.iter_mut().zip(&denoms) {
            *p = prod;
            prod *= d;
        }
        let mut inv_prod = prod.inv();
        let mut invs = [F::ZERO; 3 * TOTAL];
        for i in (0..3 * TOTAL).rev() {
            invs[i] = inv_prod * prefix[i];
            inv_prod *= denoms[i];
        }

        let mut delta_sum = F::ZERO;
        let rows = std::array::from_fn(|r| {
            let row_base = 5 * r * LANE_BITS;
            let mut k: [Plane64; 5] = [([0; LANE_BITS], [0; LANE_BITS]); 5];
            let mut alpha: [Plane64; 2] = [([0; LANE_BITS], [0; LANE_BITS]); 2];
            let mut beta: [Plane64; 2] = [([0; LANE_BITS], [0; LANE_BITS]); 2];
            let mut sigma: Plane64 = ([0; LANE_BITS], [0; LANE_BITS]);
            let mut l4: Plane64 = ([0; LANE_BITS], [0; LANE_BITS]);
            let store = |dst: &mut Plane64, z: usize, v: F| {
                dst.0[z] = v.c0;
                dst.1[z] = v.c1;
            };
            for z in 0..LANE_BITS {
                let idx = r * LANE_BITS + z;
                let w: [F; 5] = std::array::from_fn(|x| weights[row_base + x * LANE_BITS + z]);
                // c[x] = kappa * (w[x] + w[(x + 2) % 5]); lam[x] = c[(x + 3) % 5].
                let c: [F; 5] = std::array::from_fn(|x| kappa * (w[x] + w[(x + 2) % 5]));
                let lam: [F; 5] = std::array::from_fn(|x| c[(x + 3) % 5]);

                let inv_w0 = invs[3 * idx];
                let inv_w1 = invs[3 * idx + 1];
                let inv_w4 = invs[3 * idx + 2];

                let k0 = w[4] * inv_w0;
                let k1 = w[0];
                let k2 = w[1];
                let k3 = w[2] * inv_w1;
                let k4 = w[0] * w[3] * inv_w4;
                let sqrt_gamma = sqrt_f(k3 * k4);

                let b0 = lam[0] * w[0] * inv_w4;
                let a0 = lam[1] * inv_w0;
                let b1 = lam[2] + b0;
                let a1 = lam[3] * inv_w1;
                let lin4 = lam[4] + (a0 + a1) * k4 + b1 * k3;
                delta_sum += a0 * b0 + a1 * b1;

                for (dst, val) in k.iter_mut().zip([k0, k1, k2, k3, k4]) {
                    store(dst, z, val);
                }
                store(&mut alpha[0], z, a0);
                store(&mut alpha[1], z, a1);
                store(&mut beta[0], z, b0);
                store(&mut beta[1], z, b1);
                store(&mut sigma, z, sqrt_gamma);
                store(&mut l4, z, lin4);
            }
            DicksonRowTile {
                k,
                alpha,
                beta,
                sigma,
                l4,
            }
        });
        Some(Self {
            rows,
            delta: delta_sum,
        })
    }
}

/// Fold four planar rows into one: `dst = r0 + w[0]*(r0+r1) + w[1]*(r0+r2) + w[2]*(r0+r3)`.
#[allow(clippy::needless_pass_by_value)]
pub(super) fn fold4_row_planes(
    dst: (&mut [u64], &mut [u64]),
    rows: [(&[u64], &[u64]); 4],
    w: [F; 3],
    len: usize,
) {
    assert!(
        dst.0.len() >= len
            && dst.1.len() >= len
            && rows.iter().all(|(lo, hi)| lo.len() >= len && hi.len() >= len)
    );
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the CPU supports `level()`, and the assertion above bounds `len` by every plane.
    unsafe {
        x86::fold4_row_planes(level(), dst, rows, w, len);
    }
    #[cfg(not(target_arch = "x86_64"))]
    fold4_row_planes_portable(dst, rows, w, len);
}

#[inline]
#[allow(clippy::needless_pass_by_value)]
pub(super) fn fold4_row_planes_portable(
    dst: (&mut [u64], &mut [u64]),
    rows: [(&[u64], &[u64]); 4],
    w: [F; 3],
    len: usize,
) {
    for j in 0..len {
        let r0 = F::new(rows[0].0[j], rows[0].1[j]);
        let r1 = F::new(rows[1].0[j], rows[1].1[j]);
        let r2 = F::new(rows[2].0[j], rows[2].1[j]);
        let r3 = F::new(rows[3].0[j], rows[3].1[j]);
        let mut sum = (r0 + r1).mul_unreduced(w[0]);
        sum ^= (r0 + r2).mul_unreduced(w[1]);
        sum ^= (r0 + r3).mul_unreduced(w[2]);
        let out = r0 + sum.reduce();
        dst.0[j] = out.c0;
        dst.1[j] = out.c1;
    }
}

/// Accumulate the 8 quad sums (`F(t0), Q(t0+t1), F(t2), Q(t2+t3), F(t1), Q(t0+t2), Q(t1+t3),
/// Q(t0+t1+t2+t3)`) and 4 linear square-root sums (`sigma * t4[i]`) for one Keccak row (`320`
/// elements = 5 lanes x 64 bits) using Dickson's 2-product factorization.
pub(super) fn chi_row_quad_dickson(
    acc: &mut [Unreduced; 8],
    sq_acc: &mut [Unreduced; 4],
    tile: &DicksonRowTile,
    rows: [(&[u64], &[u64]); 4],
) {
    assert!(rows
        .iter()
        .all(|(lo, hi)| lo.len() >= ROW_BITS && hi.len() >= ROW_BITS));
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the CPU supports `level()`, and the assertion above bounds all rows to `ROW_BITS`.
    unsafe {
        x86::chi_row_quad_dickson(level(), acc, sq_acc, tile, rows);
    }
    #[cfg(not(target_arch = "x86_64"))]
    chi_row_quad_dickson_portable(acc, sq_acc, tile, rows);
}

#[inline]
pub(super) fn quad_terms_affine<T: Copy>(
    u: [T; 4],
    v: [T; 4],
    alpha: T,
    beta: T,
    add: impl Fn(T, T) -> T,
) -> [(T, T); 8] {
    let (u02, u13, v02, v13) = (
        add(u[0], u[2]),
        add(u[1], u[3]),
        add(v[0], v[2]),
        add(v[1], v[3]),
    );
    [
        (add(u[0], alpha), add(v[0], beta)),
        (add(u[0], u[1]), add(v[0], v[1])),
        (add(u[2], alpha), add(v[2], beta)),
        (add(u[2], u[3]), add(v[2], v[3])),
        (add(u[1], alpha), add(v[1], beta)),
        (u02, v02),
        (u13, v13),
        (add(u02, u13), add(v02, v13)),
    ]
}

#[inline]
pub(super) fn chi_row_quad_dickson_portable(
    acc: &mut [Unreduced; 8],
    sq_acc: &mut [Unreduced; 4],
    tile: &DicksonRowTile,
    rows: [(&[u64], &[u64]); 4],
) {
    let load = |p: &Plane64, z: usize| F::new(p.0[z], p.1[z]);
    for z in 0..LANE_BITS {
        let k: [F; 5] = std::array::from_fn(|i| load(&tile.k[i], z));
        let sigma = load(&tile.sigma, z);
        let l4 = load(&tile.l4, z);
        let alpha = [load(&tile.alpha[0], z), load(&tile.alpha[1], z)];
        let beta = [load(&tile.beta[0], z), load(&tile.beta[1], z)];
        let t: [[F; 4]; 5] = std::array::from_fn(|x| {
            std::array::from_fn(|i| {
                let idx = x * LANE_BITS + z;
                F::new(rows[i].0[idx], rows[i].1[idx])
            })
        });
        for i in 0..4 {
            sq_acc[i].add_product(sigma, t[4][i]);
        }
        acc[0].add_product(l4, t[4][0]);
        acc[2].add_product(l4, t[4][2]);
        acc[4].add_product(l4, t[4][1]);

        let m4: [F; 4] = std::array::from_fn(|i| k[4] * t[4][i]);
        let u0: [F; 4] = std::array::from_fn(|i| k[0] * t[0][i] + t[2][i]);
        let v0: [F; 4] = std::array::from_fn(|i| k[1] * t[1][i] + m4[i]);
        let u1: [F; 4] = std::array::from_fn(|i| t[2][i] + k[3] * t[4][i]);
        let v1: [F; 4] = std::array::from_fn(|i| k[2] * t[3][i] + m4[i]);

        for (dst, (u, v)) in acc
            .iter_mut()
            .zip(quad_terms_affine(u0, v0, alpha[0], beta[0], |a, b| a + b))
        {
            dst.add_product(u, v);
        }
        for (dst, (u, v)) in acc
            .iter_mut()
            .zip(quad_terms_affine(u1, v1, alpha[1], beta[1], |a, b| a + b))
        {
            dst.add_product(u, v);
        }
    }
}

/// Fallback 8-term quad accumulation for one Keccak row when any weight is zero.
pub(super) fn chi_row_quad_fallback(
    acc: &mut [Unreduced; 8],
    tiles: &[([u64; 2 * LANE_BITS], [u64; 2 * LANE_BITS])],
    rows: [(&[u64], &[u64]); 4],
    kappa: F,
) {
    for x in 0..5 {
        let (weights, constant) = &tiles[x];
        let s1 = ((x + 1) % 5) * LANE_BITS;
        let s2 = ((x + 2) % 5) * LANE_BITS;
        for z in 0..LANE_BITS {
            let w = F::new(weights[z], weights[LANE_BITS + z]);
            let c = F::new(constant[z], constant[LANE_BITS + z]);
            let c_eff = w * kappa + c;
            let b: [F; 4] = std::array::from_fn(|i| w * F::new(rows[i].0[s1 + z], rows[i].1[s1 + z]));
            let y: [F; 4] = std::array::from_fn(|i| F::new(rows[i].0[s2 + z], rows[i].1[s2 + z]));
            let (b02, b13, y02, y13) = (b[0] + b[2], b[1] + b[3], y[0] + y[2], y[1] + y[3]);
            let terms = [
                (b[0] + c_eff, y[0]),
                (b[0] + b[1], y[0] + y[1]),
                (b[2] + c_eff, y[2]),
                (b[2] + b[3], y[2] + y[3]),
                (b[1] + c_eff, y[1]),
                (b02, y02),
                (b13, y13),
                (b02 + b13, y02 + y13),
            ];
            for (dst, (bv, yv)) in acc.iter_mut().zip(terms) {
                dst.add_product(bv, yv);
            }
        }
    }
}

/// Single-row `F(t)` evaluation for one Keccak row (only needed for `F(t3)` on zero coordinates).
pub(super) fn chi_row_single(
    acc: &mut Unreduced,
    tiles: &[([u64; 2 * LANE_BITS], [u64; 2 * LANE_BITS])],
    row: (&[u64], &[u64]),
    kappa: F,
) {
    for x in 0..5 {
        let (weights, constant) = &tiles[x];
        let s1 = ((x + 1) % 5) * LANE_BITS;
        let s2 = ((x + 2) % 5) * LANE_BITS;
        for z in 0..LANE_BITS {
            let w = F::new(weights[z], weights[LANE_BITS + z]);
            let c = F::new(constant[z], constant[LANE_BITS + z]);
            let t1 = F::new(row.0[s1 + z], row.1[s1 + z]);
            let t2 = F::new(row.0[s2 + z], row.1[s2 + z]);
            acc.add_product(w * (t1 + kappa) + c, t2);
        }
    }
}

#[cfg(aarch64_neon_le)]
mod neon;

#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(test)]
mod tests;
