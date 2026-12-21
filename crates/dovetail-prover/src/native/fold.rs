use super::{
    reduce55, sub_residues, Columns, Ext6, ParamSet, PreparedLambda, DEGREE, Q, RING_DEGREE,
    WIDE_FOLD,
};
use dovetail_mldsa_arith::extension::{add_residues, scale_plane_slices, wide_round};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use dovetail_mldsa_arith::extension::neon as wide_kernels;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use dovetail_mldsa_arith::extension::x86_rt as wide_kernels;

// Check the dimensions even on targets that never compile the x86 kernels.
const _: () = {
    assert!(WIDE_FOLD == wide_round::WIDE_FOLD);
    assert!(<dovetail_types::MlDsa44 as ParamSet>::K == wide_round::MODULE_K);
};

/// Records of one task when the lifted commitment is bound to the record point.
pub const BIND_TASK_RECORDS: usize = 512;

/// Residue in `[0, q)` of one lifted-commitment cell from its integer parts.
/// ML-DSA-44 bounds the non-low terms by `60_853_375`. Wider sets accept
/// a full backing word and first take its congruent representative.
#[inline]
#[must_use]
pub fn y_cell_residue<P: ParamSet>(high: i8, step: i8, sign: i8, low: i32, wrap: i8) -> i32 {
    const Q_I32: i32 = Q as i32;
    const {
        assert!(P::TWO_GAMMA2 == 2 * P::GAMMA2_I32);
        assert!(P::GAMMA2_I32 <= (i32::MAX - Q_I32 - 127) / 639);
    }
    let low = if P::K == P::L {
        debug_assert!(
            low.unsigned_abs() <= i32::MAX as u32 - 60_853_375,
            "y_cell_residue low out of i32 no-wrap range"
        );
        low
    } else {
        low % Q_I32
    };
    let v =
        P::TWO_GAMMA2 * (i32::from(high) - i32::from(step)) + P::GAMMA2_I32 * i32::from(sign) + low
            - i32::from(wrap)
            + (1 - P::GAMMA2_I32);
    if v >= 0 {
        if v < Q_I32 {
            v
        } else if v < 2 * Q_I32 {
            v - Q_I32
        } else {
            v.rem_euclid(Q_I32)
        }
    } else {
        let r = v + Q_I32;
        if r >= 0 {
            r
        } else {
            v.rem_euclid(Q_I32)
        }
    }
}

/// Convert `d[0..M]` holding `f(0), ..., f(M - 1)` in place into backward
/// differences at `M - 1`: `d[M - 1 - k] = nabla^k f(M - 1)` for `k = 0..M`.
#[inline]
pub(super) fn dispatch_init_backward_diffs<const K: usize, const DISPATCH: bool>(
    d: &mut [[u32; RING_DEGREE]; WIDE_FOLD],
) {
    #[cfg(any(
        all(target_arch = "x86_64", not(target_feature = "avx2")),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    if DISPATCH && K == wide_round::MODULE_K {
        return wide_kernels::init_backward_diffs(d);
    }
    init_backward_diffs::<K>(d);
}

#[inline]
pub fn init_backward_diffs<const K: usize>(d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
    for k in 1..WIDE_FOLD {
        for j in 0..(WIDE_FOLD - k) {
            let (left, right) = d.split_at_mut(j + 1);
            let dst = &mut left[j];
            let src = &right[0];
            for s in 0..RING_DEGREE {
                dst[s] = sub_residues(src[s], dst[s]);
            }
        }
    }
}

/// Advance backward-difference table `d` by `+1`, updating `d[M - 1]` to
/// `f(x + 1)` using `M - 1` contiguous `add_residues` passes (zero muls).
#[inline]
pub(super) fn dispatch_step_backward_diffs<const K: usize, const DISPATCH: bool>(
    d: &mut [[u32; RING_DEGREE]; WIDE_FOLD],
) {
    #[cfg(any(
        all(target_arch = "x86_64", not(target_feature = "avx2")),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    if DISPATCH && K == wide_round::MODULE_K {
        return wide_kernels::step_backward_diffs(d);
    }
    step_backward_diffs::<K>(d);
}

#[inline]
pub fn step_backward_diffs<const K: usize>(d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
    for j in 1..WIDE_FOLD {
        let (left, right) = d.split_at_mut(j);
        let prev = &left[j - 1];
        let cur = &mut right[0];
        for s in 0..RING_DEGREE {
            cur[s] = add_residues(cur[s], prev[s]);
        }
    }
}

/// L1-tiled `M`-record accumulation for one 256-slot block: accumulates all
/// `M = 4` records into a 2 KiB stack buffer with one reduction per slot and
/// plane (16, 24 or 32 products for ML-DSA-44, ML-DSA-65 or ML-DSA-87),
/// then scales by `eq_scale` directly into `dst`.
/// A lambda residue times a 24-bit unpacked word is at most
/// `(q - 1) * (2^24 - 1) < 2^47`, so even 32 products sum to less than
/// `2^52`, within the `2^55` limit of `reduce55`.
#[inline]
pub(super) fn dispatch_fold_block_wide<const K: usize, const DISPATCH: bool>(
    polys: &[[[u32; RING_DEGREE]; K]; WIDE_FOLD],
    lam_fold: &[PreparedLambda; WIDE_FOLD],
    eq_scale: Ext6,
    negate: bool,
    dst: &mut [&mut [u32]; DEGREE],
) {
    #[cfg(any(
        all(target_arch = "x86_64", not(target_feature = "avx2")),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    if DISPATCH && K == wide_round::MODULE_K {
        // Reborrow the same four records at the fixed row width of the SIMD kernel.
        let records = polys
            .as_flattened()
            .as_chunks::<{ wide_round::MODULE_K }>()
            .0;
        return wide_kernels::fold_block_wide(
            records.try_into().expect("four records of four rows"),
            lam_fold,
            eq_scale,
            negate,
            dst,
        );
    }
    fold_block_wide::<K>(polys, lam_fold, eq_scale, negate, dst);
}

#[inline]
pub fn fold_block_wide<const K: usize>(
    polys: &[[[u32; RING_DEGREE]; K]; WIDE_FOLD],
    lam_fold: &[PreparedLambda; WIDE_FOLD],
    eq_scale: Ext6,
    negate: bool,
    dst: &mut [&mut [u32]; DEGREE],
) {
    const {
        assert!(K >= 4 && K <= 8);
    }
    let mut raw = [[0_u32; RING_DEGREE]; DEGREE];
    for k in 0..DEGREE {
        let mut acc = fold_upper_rows(polys, lam_fold, k);
        for m in 0..WIDE_FOLD {
            let (l0, l1, l2, l3) = (
                lam_fold[m].row_plane(0, k),
                lam_fold[m].row_plane(1, k),
                lam_fold[m].row_plane(2, k),
                lam_fold[m].row_plane(3, k),
            );
            let (p0, p1, p2, p3) = (&polys[m][0], &polys[m][1], &polys[m][2], &polys[m][3]);
            for s in 0..RING_DEGREE {
                acc[s] += u64::from(l0[s]) * u64::from(p0[s])
                    + u64::from(l1[s]) * u64::from(p1[s])
                    + u64::from(l2[s]) * u64::from(p2[s])
                    + u64::from(l3[s]) * u64::from(p3[s]);
            }
        }
        let out = &mut raw[k];
        if negate {
            for s in 0..RING_DEGREE {
                out[s] = sub_residues(0, reduce55(acc[s]));
            }
        } else {
            for s in 0..RING_DEGREE {
                out[s] = reduce55(acc[s]);
            }
        }
    }
    let raw_refs: [&[u32]; DEGREE] = core::array::from_fn(|k| raw[k].as_slice());
    scale_plane_slices(&raw_refs, eq_scale, dst);
}

// Seed each slot with the rows above the shared four-row unroll. The combined
// four-record sum fits reduce55 even when unpack_poly_3b returns 24-bit words.
#[inline]
fn fold_upper_rows<const K: usize>(
    polys: &[[[u32; RING_DEGREE]; K]; WIDE_FOLD],
    lam_fold: &[PreparedLambda; WIDE_FOLD],
    k: usize,
) -> [u64; RING_DEGREE] {
    let mut acc = [0_u64; RING_DEGREE];
    for (record, weights) in polys.iter().zip(lam_fold) {
        for (row, poly) in record.iter().enumerate().skip(4) {
            let plane = weights.row_plane(row, k);
            for s in 0..RING_DEGREE {
                acc[s] += u64::from(plane[s]) * u64::from(poly[s]);
            }
        }
    }
    acc
}

pub(super) fn lift_prepared_rows<P: ParamSet>(witness: &Columns<'_>, base: usize, out: &mut [u32]) {
    for (j, cell) in out[..P::LIVE_ROW_CELLS].iter_mut().enumerate() {
        let i = base + j;
        let residue = y_cell_residue::<P>(
            witness.hints.high[i],
            witness.hints.step[i],
            witness.hints.sign[i],
            witness.low[i],
            witness.hints.wrap[i],
        );
        // Both the fast paths and rem_euclid return a residue in [0, q).
        *cell = residue.cast_unsigned();
    }
}
