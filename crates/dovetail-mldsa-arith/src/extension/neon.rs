//! Four independent cells per vector. This module is compiled only for
//! AArch64 provers with NEON enabled. Inputs and outputs use ordinary
//! residues, so the reduction matches the scalar Barrett operations.

use super::wide_round::{MODULE_K, WIDE_FOLD};
use super::{scale_plane_slices, Ext6, BARRETT, DEGREE, PRODUCT, Q};
use crate::quotient_native::PreparedLambda;
use core::arch::aarch64::{
    uint32x4_t as Words, uint64x2_t as Double, vaddq_u32, vaddvq_u64, vaddw_u32, vand_u32,
    vcombine_u32, vdup_n_u32, vdupq_n_s32, vdupq_n_u32, vdupq_n_u64, vget_low_u32, vld1q_u32,
    vminq_u32, vmlal_high_u32, vmlal_u32, vmlsq_n_u32, vmovn_u64, vmull_n_u32, vqdmulhq_s32,
    vreinterpretq_s32_u32, vreinterpretq_u32_s32, vshrn_n_u64, vst1q_u32, vsubq_u32,
};
use dovetail_mldsa::params::RING_DEGREE;

const LANES: usize = 4;
const _: () = assert!(RING_DEGREE.is_multiple_of(LANES));

#[inline]
fn load(src: &[u32], i: usize) -> Words {
    let words = &src[i..i + LANES];
    // SAFETY: NEON is enabled and the checked slice holds four words.
    // LD1 requires no alignment beyond that of u32.
    unsafe { vld1q_u32(words.as_ptr()) }
}

#[inline]
fn store(dst: &mut [u32], i: usize, value: Words) {
    let words = &mut dst[i..i + LANES];
    // SAFETY: NEON is enabled and the checked slice exclusively borrows
    // four words. ST1 requires no alignment beyond that of u32.
    unsafe { vst1q_u32(words.as_mut_ptr(), value) }
}

#[inline]
#[target_feature(enable = "neon")]
fn subtract_q(x: Words) -> Words {
    vminq_u32(x, vsubq_u32(x, vdupq_n_u32(Q)))
}

#[inline]
#[target_feature(enable = "neon")]
fn accumulate(acc: &mut [Double; 2], a: Words, b: Words) {
    acc[0] = vmlal_u32(acc[0], vget_low_u32(a), vget_low_u32(b));
    acc[1] = vmlal_high_u32(acc[1], a, b);
}

// For x < 2^55 the high part fits u32. Fold using 2^23 = 8191 mod q,
// keeping the low 32 bits of the folded number for the final subtraction.
// As in reduce46, the estimate uses the folded number shifted right 22.
// SQDMULH computes floor(high * BARRETT / 2^24) exactly because both
// high (< 2^24) and BARRETT * 128 are positive signed words or zero.
#[inline]
#[target_feature(enable = "neon")]
fn reduce([a, b]: [Double; 2]) -> Words {
    let fold = |x| {
        let high = vshrn_n_u64::<23>(x);
        let low = vand_u32(vmovn_u64(x), vdup_n_u32(0x7f_ffff));
        vaddw_u32(vmull_n_u32(high, 8191), low)
    };
    let (x, y) = (fold(a), fold(b));
    let high = vcombine_u32(vshrn_n_u64::<22>(x), vshrn_n_u64::<22>(y));
    let low = vcombine_u32(vmovn_u64(x), vmovn_u64(y));
    let estimate = vqdmulhq_s32(
        vreinterpretq_s32_u32(high),
        vdupq_n_s32((BARRETT << 7) as i32),
    );
    subtract_q(subtract_q(vmlsq_n_u32(
        low,
        vreinterpretq_u32_s32(estimate),
        Q,
    )))
}

// Accumulate all eleven coefficients in registers. Each lane holds a
// subset of a nonnegative sum bounded by add_products. The caller handles
// the last zero to three cells in scalar code.
#[inline]
pub(super) fn products(
    left: &[&[u32]; DEGREE],
    right: &[&[u32]; DEGREE],
    sums: &mut [u64; PRODUCT],
) -> usize {
    // SAFETY: the module requires NEON at compile time. All memory
    // accesses use checked slices through load and store.
    unsafe {
        let end = left[0].len() / LANES * LANES;
        let mut acc = [vdupq_n_u64(0); PRODUCT];
        for cell in (0..end).step_by(LANES) {
            let rhs = right.map(|plane| load(plane, cell));
            for (i, plane) in left.iter().enumerate() {
                let x = load(plane, cell);
                for (j, &y) in rhs.iter().enumerate() {
                    let z = vmlal_u32(acc[i + j], vget_low_u32(x), vget_low_u32(y));
                    acc[i + j] = vmlal_high_u32(z, x, y);
                }
            }
        }
        for (sum, lanes) in sums.iter_mut().zip(acc) {
            *sum += vaddvq_u64(lanes);
        }
        end
    }
}

// The six matrix terms in a fold or scale, or up to 64 terms of a grouped
// fold, fit the same 55-bit bound as in the scalar loops. The addend of
// a fold is already canonical, so we can add it after reduction.
#[inline]
pub(super) fn linear<const M: usize, const ADD: bool>(
    src: [&[u32]; M],
    row: &[u64; M],
    dst: &mut [u32],
) -> usize {
    debug_assert!(row.iter().all(|&factor| factor < u64::from(Q)));
    // SAFETY: the module requires NEON at compile time. All memory
    // accesses use checked slices through load and store.
    unsafe {
        let end = dst.len() / LANES * LANES;
        for i in (0..end).step_by(LANES) {
            let mut acc = [vdupq_n_u64(0); 2];
            for (plane, &factor) in src.iter().zip(row) {
                accumulate(&mut acc, load(plane, i), vdupq_n_u32(factor as u32));
            }
            let mut value = reduce(acc);
            if ADD {
                value = subtract_q(vaddq_u32(value, load(dst, i)));
            }
            store(dst, i, value);
        }
        end
    }
}

// The constant term of an embedded base element is its only nonzero
// coordinate. Reuse the same four differences for all six outputs.
pub(super) fn fold_base(
    low: &[u32],
    high: &[u32],
    out: &mut super::PlaneChunk<'_>,
    challenge: Ext6,
    start: usize,
) -> usize {
    // SAFETY: the module requires NEON at compile time. All memory
    // accesses use checked slices through load and store.
    unsafe {
        let end = low.len() / LANES * LANES;
        for i in (0..end).step_by(LANES) {
            let base = load(low, i);
            let diff = vsubq_u32(vaddq_u32(load(high, i), vdupq_n_u32(Q)), base);
            for (k, (plane, factor)) in out.iter_mut().zip(challenge.0).enumerate() {
                let mut acc = [vdupq_n_u64(0); 2];
                accumulate(&mut acc, diff, vdupq_n_u32(factor));
                let mut value = reduce(acc);
                if k == 0 {
                    value = subtract_q(vaddq_u32(value, base));
                }
                store(plane, start + i, value);
            }
        }
        end
    }
}

/// Convert four evaluations into backward differences at the last point.
pub fn init_backward_diffs(d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
    // SAFETY: the module requires NEON at compile time. All memory
    // accesses use checked slices through load and store.
    unsafe {
        for i in (0..RING_DEGREE).step_by(LANES) {
            let mut values = d.each_ref().map(|row| load(row, i));
            for end in (1..WIDE_FOLD).rev() {
                for j in 0..end {
                    let high = vaddq_u32(values[j + 1], vdupq_n_u32(Q));
                    values[j] = subtract_q(vsubq_u32(high, values[j]));
                }
            }
            for (row, value) in d.iter_mut().zip(values) {
                store(row, i, value);
            }
        }
    }
}

/// Advance a table of backward differences by one point.
pub fn step_backward_diffs(d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
    // SAFETY: the module requires NEON at compile time. All memory
    // accesses use checked slices through load and store.
    unsafe {
        for i in (0..RING_DEGREE).step_by(LANES) {
            let mut prev = load(&d[0], i);
            for row in &mut d[1..] {
                prev = subtract_q(vaddq_u32(prev, load(row, i)));
                store(row, i, prev);
            }
        }
    }
}

/// Fold four records of four rows, then apply the equality factor.
/// Sixteen products of a 24-bit word and a residue sum to less than 2^51.
pub fn fold_block_wide(
    polys: &[[[u32; RING_DEGREE]; MODULE_K]; WIDE_FOLD],
    lam_fold: &[PreparedLambda; WIDE_FOLD],
    eq_scale: Ext6,
    negate: bool,
    dst: &mut [&mut [u32]; DEGREE],
) {
    // SAFETY: the module requires NEON at compile time. All memory
    // accesses use checked slices through load and store.
    unsafe {
        let mut raw = [[0_u32; RING_DEGREE]; DEGREE];
        for (k, out) in raw.iter_mut().enumerate() {
            let weights = lam_fold.each_ref().map(|lambda| {
                core::array::from_fn::<_, MODULE_K, _>(|row| lambda.row_plane(row, k))
            });
            for i in (0..RING_DEGREE).step_by(LANES) {
                let mut acc = [vdupq_n_u64(0); 2];
                for (record, rows) in polys.iter().zip(&weights) {
                    for (poly, w) in record.iter().zip(rows) {
                        accumulate(&mut acc, load(poly, i), load(*w, i));
                    }
                }
                let mut value = reduce(acc);
                if negate {
                    value = subtract_q(vsubq_u32(vdupq_n_u32(Q), value));
                }
                store(out, i, value);
            }
        }
        #[cfg(test)]
        assert!(raw.iter().flatten().all(|&value| value < Q));
        scale_plane_slices(
            &raw.each_ref().map(<[u32; RING_DEGREE]>::as_slice),
            eq_scale,
            dst,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extension::Q64;

    #[test]
    fn wide_reduction_matches_integer_remainder() {
        use core::arch::aarch64::vsetq_lane_u64;
        // SAFETY: this test only builds with NEON enabled. Lane 1 is in range.
        let pair = |x, y| unsafe { vsetq_lane_u64::<1>(y, vdupq_n_u64(x)) };
        let mut state = 731_u64;
        let check = |[a, b, c, d]: [u64; LANES]| {
            let mut words = [0; LANES];
            // SAFETY: this test only builds with NEON enabled.
            let reduced = unsafe { reduce([pair(a, b), pair(c, d)]) };
            store(&mut words, 0, reduced);
            assert_eq!(words, [a, b, c, d].map(|x| (x % Q64) as u32));
        };
        check([0, Q64 - 1, Q64, (1 << 55) - 1]);
        for _ in 0..1024 {
            check(core::array::from_fn(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                state >> 9
            }));
        }
    }

    #[test]
    fn backward_differences_extrapolate_cubics() {
        let at = |i: usize, x: u64| {
            let n = i as u64 + 1;
            ((Q64 - 1 + n * x + (Q64 - n) * x.pow(2) + n * n * x.pow(3)) % Q64) as u32
        };
        let mut rows = core::array::from_fn(|x| core::array::from_fn(|i| at(i, x as u64)));
        init_backward_diffs(&mut rows);
        for x in 4..20 {
            step_backward_diffs(&mut rows);
            assert_eq!(rows[3], core::array::from_fn(|i| at(i, x)));
        }
    }

    #[test]
    fn wide_fold_matches_element_arithmetic() {
        let lambda: [Vec<Ext6>; WIDE_FOLD] = core::array::from_fn(|m| {
            (0..MODULE_K * RING_DEGREE)
                .map(|i| {
                    Ext6(core::array::from_fn(|k| {
                        Q - 1 - (i * (m + 1) * (k + 1)) as u32
                    }))
                })
                .collect()
        });
        let prepared = lambda.each_ref().map(|v| PreparedLambda::new(MODULE_K, v));
        let polys = core::array::from_fn(|m| {
            core::array::from_fn(|r| {
                // Keep the maximum input in lane 0 and exercise negation of zero in lane 1.
                core::array::from_fn(|i| match i {
                    1 => 0,
                    _ => 0xff_ffff - (i * (m * MODULE_K + r + 1)) as u32,
                })
            })
        });
        let scale = Ext6([Q - 1, 0, 17, 8, Q - 2, 4]);
        for negate in [false, true] {
            let mut dst = [[0; RING_DEGREE]; DEGREE];
            fold_block_wide(
                &polys,
                &prepared,
                scale,
                negate,
                &mut dst.each_mut().map(<[u32; RING_DEGREE]>::as_mut_slice),
            );
            for i in 0..RING_DEGREE {
                let mut sum = Ext6::ZERO;
                for (record, weights) in polys.iter().zip(&lambda) {
                    for (r, poly) in record.iter().enumerate() {
                        sum = sum + weights[r * RING_DEGREE + i].mul_base(poly[i] % Q);
                    }
                }
                let expected = if negate { -sum } else { sum } * scale;
                assert_eq!(dst.each_ref().map(|p| p[i]), expected.words());
            }
        }
    }
}
