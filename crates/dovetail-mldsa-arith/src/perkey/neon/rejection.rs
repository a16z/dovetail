use super::{mac_quad_planes, Coefficients, DEGREE, Q, RING_DEGREE};
use core::arch::aarch64::{
    uint32x4_t, uint64x2_t, uint8x16_t, vaddvq_u64, vandq_u32, vcgeq_u32, vdupq_n_u32, vdupq_n_u64,
    vget_low_u32, vld1q_u32, vld1q_u64, vld1q_u8, vmaxq_u32, vmaxvq_u32, vmaxvq_u8, vmlal_high_u32,
    vmlal_u32, vorrq_u32, vqtbl1q_u8, vreinterpretq_s32_u32, vreinterpretq_u32_u8,
    vreinterpretq_u8_u32, vreinterpretq_u8_u64, vst1q_s32, vst1q_u32, vtrn1q_u64, vtrn2q_u64,
};

const IDX_LO: [u8; 16] = [0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255];
const IDX_HI: [u8; 16] = [4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255, 13, 14, 15, 255];

/// Multiply-accumulate four accepted coefficients `wa` into `acc0` and four
/// accepted coefficients `wb` into `acc1` against the same shared weight slice
/// `planes[0..6][offset..offset + 4]`, loading each weight vector once.
///
/// # Safety
/// Caller must guarantee `offset + 4 <= RING_DEGREE` and NEON availability.
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn mac_quad_pair_same_planes(
    acc0: &mut [uint64x2_t; DEGREE],
    acc1: &mut [uint64x2_t; DEGREE],
    wa: uint32x4_t,
    wb: uint32x4_t,
    planes: &[[u32; RING_DEGREE]; DEGREE],
    offset: usize,
) {
    debug_assert!(offset + 4 <= RING_DEGREE);
    let wa_lo = vget_low_u32(wa);
    let wb_lo = vget_low_u32(wb);
    // SAFETY: Caller guarantees `offset + 4 <= RING_DEGREE` and NEON target.
    unsafe {
        for c in 0..DEGREE {
            let p = vld1q_u32(planes[c].as_ptr().add(offset));
            let p_lo = vget_low_u32(p);
            acc0[c] = vmlal_u32(acc0[c], wa_lo, p_lo);
            acc0[c] = vmlal_high_u32(acc0[c], wa, p);
            acc1[c] = vmlal_u32(acc1[c], wb_lo, p_lo);
            acc1[c] = vmlal_high_u32(acc1[c], wb, p);
        }
    }
}

/// Decode eight 23-bit `SHAKE128` candidates from 24 sequential bytes at `base`
/// and build the combined rejection mask (`fail != 0` iff any candidate `>= Q`).
///
/// # Safety
/// Caller must guarantee `base..base + 24` is readable and NEON is enabled.
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn decode_group8(
    base: *const u8,
    idx_lo: uint8x16_t,
    idx_hi: uint8x16_t,
    v_mask: uint32x4_t,
    v_q: uint32x4_t,
) -> (uint32x4_t, uint32x4_t, uint32x4_t) {
    // SAFETY: Caller guarantees 24 readable bytes at `base` and NEON target.
    unsafe {
        let b0 = vld1q_u8(base);
        let b1 = vld1q_u8(base.add(8));
        let c0 = vandq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b0, idx_lo)), v_mask);
        let c1 = vandq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b1, idx_hi)), v_mask);
        let fail = vorrq_u32(vcgeq_u32(c0, v_q), vcgeq_u32(c1, v_q));
        (c0, c1, fail)
    }
}

/// Decode eight 23-bit candidates for both streams directly from three aligned
/// lane-interleaved `uint64x2_t` words at `rate_pair[6 * g..6 * g + 6]`.
///
/// Every load is 16-byte aligned and matches the `stp q, q` stores of the
/// interleaved permutation exactly, avoiding store-to-load forwarding misses.
///
/// # Safety
/// Caller must guarantee `g < 7` and NEON is enabled.
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn decode_group8_pair_interleaved(
    rate_pair: &[u64; 42],
    g: usize,
    idx_lo: uint8x16_t,
    idx_hi: uint8x16_t,
    v_mask: uint32x4_t,
) -> (uint32x4_t, uint32x4_t, uint32x4_t, uint32x4_t) {
    debug_assert!(g < 7);
    // SAFETY: `rate_pair` has 42 `u64` words; for `g < 7`, `6 * g + 6 <= 42`.
    unsafe {
        let ptr = rate_pair.as_ptr().add(6 * g);
        let w0 = vld1q_u64(ptr);
        let w1 = vld1q_u64(ptr.add(2));
        let w2 = vld1q_u64(ptr.add(4));

        let a_b0 = vreinterpretq_u8_u64(vtrn1q_u64(w0, w1));
        let a_b1 = vreinterpretq_u8_u64(vtrn1q_u64(w1, w2));
        let a0 = vandq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(a_b0, idx_lo)), v_mask);
        let a1 = vandq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(a_b1, idx_hi)), v_mask);

        let b_b0 = vreinterpretq_u8_u64(vtrn2q_u64(w0, w1));
        let b_b1 = vreinterpretq_u8_u64(vtrn2q_u64(w1, w2));
        let b0 = vandq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b_b0, idx_lo)), v_mask);
        let b1 = vandq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b_b1, idx_hi)), v_mask);

        (a0, a1, b0, b1)
    }
}

/// Decode eight 23-bit candidates for one selected lane (`LANE` = 0 or 1)
/// directly from three aligned lane-interleaved `uint64x2_t` words.
///
/// # Safety
/// Caller must guarantee `g < 7` and NEON is enabled.
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn decode_group8_lane_interleaved<const LANE: usize>(
    rate_pair: &[u64; 42],
    g: usize,
    idx_lo: uint8x16_t,
    idx_hi: uint8x16_t,
    v_mask: uint32x4_t,
) -> (uint32x4_t, uint32x4_t) {
    debug_assert!(g < 7 && LANE < 2);
    // SAFETY: `rate_pair` has 42 `u64` words; for `g < 7`, `6 * g + 6 <= 42`.
    unsafe {
        let ptr = rate_pair.as_ptr().add(6 * g);
        let w0 = vld1q_u64(ptr);
        let w1 = vld1q_u64(ptr.add(2));
        let w2 = vld1q_u64(ptr.add(4));
        let (b0, b1) = if LANE == 0 {
            (
                vreinterpretq_u8_u64(vtrn1q_u64(w0, w1)),
                vreinterpretq_u8_u64(vtrn1q_u64(w1, w2)),
            )
        } else {
            (
                vreinterpretq_u8_u64(vtrn2q_u64(w0, w1)),
                vreinterpretq_u8_u64(vtrn2q_u64(w1, w2)),
            )
        };
        let c0 = vandq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b0, idx_lo)), v_mask);
        let c1 = vandq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b1, idx_hi)), v_mask);
        (c0, c1)
    }
}

/// Scalar/tail fold of eight decoded candidates `(c0, c1)` into `sums`,
/// advancing `filled` up to `RING_DEGREE` and discarding any accepted
/// candidates beyond `RING_DEGREE`.
///
/// # Safety
/// Caller must guarantee `filled < RING_DEGREE` and NEON is enabled.
#[cold]
#[inline(never)]
unsafe fn fold_group8_scalar(
    c0: uint32x4_t,
    c1: uint32x4_t,
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums: &mut [u64; DEGREE],
    mut filled: usize,
) -> usize {
    debug_assert!(filled < RING_DEGREE);
    let mut cands = [0_u32; 8];
    // SAFETY: `cands` holds 8 `u32` elements; stores at offsets 0 and 4 are in bounds.
    unsafe {
        vst1q_u32(cands.as_mut_ptr(), c0);
        vst1q_u32(cands.as_mut_ptr().add(4), c1);
    }
    for cand in cands {
        if cand < Q {
            let w = u64::from(cand);
            for (sum, plane) in sums.iter_mut().zip(planes) {
                *sum += w * u64::from(plane[filled]);
            }
            filled += 1;
            if filled == RING_DEGREE {
                break;
            }
        }
    }
    filled
}

/// Inline scalar fold for four candidates `c` (used on block-5 partial tails
/// after a 4-wide vector MAC so block-5 tails avoid a cold function call).
///
/// # Safety
/// Caller must guarantee `filled <= RING_DEGREE` and NEON is enabled.
#[inline]
unsafe fn fold_quad_tail_scalar(
    c: uint32x4_t,
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums: &mut [u64; DEGREE],
    mut filled: usize,
) -> usize {
    let mut cands = [0_u32; 4];
    // SAFETY: `cands` holds 4 `u32` elements.
    unsafe {
        vst1q_u32(cands.as_mut_ptr(), c);
    }
    for cand in cands {
        if filled == RING_DEGREE {
            break;
        }
        if cand < Q {
            let w = u64::from(cand);
            for (sum, plane) in sums.iter_mut().zip(planes) {
                *sum += w * u64::from(plane[filled]);
            }
            filled += 1;
        }
    }
    filled
}

/// Fold one decoded group `(c0, c1, fail)` into either NEON `acc` (fast path:
/// all eight candidates `< Q` and `filled + 8 <= RING_DEGREE`) or `sums`
/// (slow/tail path).
///
/// # Safety
/// Caller must guarantee `filled < RING_DEGREE` and NEON is enabled.
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn fold_group8_one(
    c0: uint32x4_t,
    c1: uint32x4_t,
    fail: uint32x4_t,
    planes: &[[u32; RING_DEGREE]; DEGREE],
    acc: &mut [uint64x2_t; DEGREE],
    sums: &mut [u64; DEGREE],
    filled: usize,
) -> usize {
    debug_assert!(filled < RING_DEGREE);
    // SAFETY: Fast path guards `filled + 8 <= RING_DEGREE`; slow path checks
    // `filled < RING_DEGREE` via caller invariant and early break.
    unsafe {
        if filled + 8 <= RING_DEGREE && vmaxvq_u8(vreinterpretq_u8_u32(fail)) == 0 {
            mac_quad_planes(acc, c0, planes, filled);
            mac_quad_planes(acc, c1, planes, filled + 4);
            filled + 8
        } else {
            fold_group8_scalar(c0, c1, planes, sums, filled)
        }
    }
}

/// Fold one decoded group `(c0, c1)` using `umax`/`umaxv` `< Q` check, with an
/// inline 4-wide vector tail for block-5 completions (`filled + 4 <= 256`).
///
/// # Safety
/// Caller must guarantee `filled <= RING_DEGREE` and NEON is enabled.
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn fold_group8_one_umax(
    c0: uint32x4_t,
    c1: uint32x4_t,
    planes: &[[u32; RING_DEGREE]; DEGREE],
    acc: &mut [uint64x2_t; DEGREE],
    sums: &mut [u64; DEGREE],
    filled: usize,
) -> usize {
    // SAFETY: Bounds checks guard every `mac_quad_planes` call and NEON is enabled.
    unsafe {
        if filled + 8 <= RING_DEGREE && vmaxvq_u32(vmaxq_u32(c0, c1)) < Q {
            mac_quad_planes(acc, c0, planes, filled);
            mac_quad_planes(acc, c1, planes, filled + 4);
            filled + 8
        } else if filled + 4 <= RING_DEGREE && vmaxvq_u32(c0) < Q {
            mac_quad_planes(acc, c0, planes, filled);
            fold_quad_tail_scalar(c1, planes, sums, filled + 4)
        } else {
            fold_group8_scalar(c0, c1, planes, sums, filled)
        }
    }
}

/// Streamed NEON `SHAKE128` rejection parse + immediate dot fold for one
/// 168-byte sequential rate block, folding every accepted candidate into `sums`
/// using `planes[0..6][filled..]` with zero polynomial buffer.
#[inline]
pub(in crate::perkey) fn consume_and_dot_block_neon(
    words: &[u64; 21],
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums: &mut [u64; DEGREE],
    mut filled: usize,
) -> usize {
    debug_assert!(filled <= RING_DEGREE);
    // SAFETY: Little-endian `aarch64` with NEON enabled. `words` has 21 `u64`
    // words (168 bytes); for `g in 0..7`, `24 * g + 24 <= 168`.
    unsafe {
        let idx_lo = vld1q_u8(IDX_LO.as_ptr());
        let idx_hi = vld1q_u8(IDX_HI.as_ptr());
        let v_mask = vdupq_n_u32(0x7f_ffff);
        let v_q = vdupq_n_u32(Q);
        let mut acc: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];
        let bytes_ptr = words.as_ptr().cast::<u8>();

        for g in 0..7 {
            if filled == RING_DEGREE {
                break;
            }
            let (c0, c1, fail) = decode_group8(bytes_ptr.add(24 * g), idx_lo, idx_hi, v_mask, v_q);
            filled = fold_group8_one(c0, c1, fail, planes, &mut acc, sums, filled);
        }
        for c in 0..DEGREE {
            sums[c] += vaddvq_u64(acc[c]);
        }
    }
    filled
}

/// Streamed NEON `SHAKE128` rejection parse + immediate dot fold for one lane
/// (`LANE` = 0 or 1) of a lane-interleaved rate block (`42` `u64` words =
/// `21` interleaved `uint64x2_t` registers).
#[inline]
pub(in crate::perkey) fn consume_and_dot_lane_interleaved_neon<const LANE: usize>(
    rate_pair: &[u64; 42],
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums: &mut [u64; DEGREE],
    mut filled: usize,
) -> usize {
    debug_assert!(filled <= RING_DEGREE && LANE < 2);
    // SAFETY: Little-endian `aarch64` with NEON enabled; `g < 7` stays inside `rate_pair`.
    unsafe {
        let idx_lo = vld1q_u8(IDX_LO.as_ptr());
        let idx_hi = vld1q_u8(IDX_HI.as_ptr());
        let v_mask = vdupq_n_u32(0x7f_ffff);
        let mut acc: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];

        for g in 0..7 {
            if filled == RING_DEGREE {
                break;
            }
            let (c0, c1) =
                decode_group8_lane_interleaved::<LANE>(rate_pair, g, idx_lo, idx_hi, v_mask);
            filled = fold_group8_one_umax(c0, c1, planes, &mut acc, sums, filled);
        }
        for c in 0..DEGREE {
            sums[c] += vaddvq_u64(acc[c]);
        }
    }
    filled
}

/// Streamed NEON `SHAKE128` rejection parse + immediate dot fold for two keys
/// sharing the same matrix entry `planes`, decoded directly from aligned
/// lane-interleaved state words without entry/exit transposes or store-to-load
/// forwarding hazards.
#[inline]
pub(in crate::perkey) fn consume_and_dot_pair_interleaved_neon(
    rate_pair: &[u64; 42],
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums0: &mut [u64; DEGREE],
    sums1: &mut [u64; DEGREE],
    filled: &mut [usize; 2],
) {
    let mut f0 = filled[0];
    let mut f1 = filled[1];
    debug_assert!(f0 <= RING_DEGREE && f1 <= RING_DEGREE);

    // SAFETY: Little-endian `aarch64` with NEON enabled; `g < 7` stays inside `rate_pair`,
    // and every `mac_quad_*` call is guarded by `f + 8 <= RING_DEGREE` or `f + 4 <= RING_DEGREE`.
    unsafe {
        let idx_lo = vld1q_u8(IDX_LO.as_ptr());
        let idx_hi = vld1q_u8(IDX_HI.as_ptr());
        let v_mask = vdupq_n_u32(0x7f_ffff);
        let mut acc0: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];
        let mut acc1: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];

        for g in 0..7 {
            if f0 == RING_DEGREE && f1 == RING_DEGREE {
                break;
            }
            if f0 == f1 && f0 + 8 <= RING_DEGREE {
                let (a0, a1, b0, b1) =
                    decode_group8_pair_interleaved(rate_pair, g, idx_lo, idx_hi, v_mask);
                let max_all = vmaxq_u32(vmaxq_u32(a0, a1), vmaxq_u32(b0, b1));
                if vmaxvq_u32(max_all) < Q {
                    mac_quad_pair_same_planes(&mut acc0, &mut acc1, a0, b0, planes, f0);
                    mac_quad_pair_same_planes(&mut acc0, &mut acc1, a1, b1, planes, f0 + 4);
                    f0 += 8;
                    f1 += 8;
                    continue;
                }
                f0 = fold_group8_one_umax(a0, a1, planes, &mut acc0, sums0, f0);
                f1 = fold_group8_one_umax(b0, b1, planes, &mut acc1, sums1, f1);
            } else {
                if f0 < RING_DEGREE {
                    let (a0, a1) =
                        decode_group8_lane_interleaved::<0>(rate_pair, g, idx_lo, idx_hi, v_mask);
                    f0 = fold_group8_one_umax(a0, a1, planes, &mut acc0, sums0, f0);
                }
                if f1 < RING_DEGREE {
                    let (b0, b1) =
                        decode_group8_lane_interleaved::<1>(rate_pair, g, idx_lo, idx_hi, v_mask);
                    f1 = fold_group8_one_umax(b0, b1, planes, &mut acc1, sums1, f1);
                }
            }
        }
        for c in 0..DEGREE {
            sums0[c] += vaddvq_u64(acc0[c]);
            sums1[c] += vaddvq_u64(acc1[c]);
        }
    }
    *filled = [f0, f1];
}

/// Present streamed NEON `SHAKE128` rejection parse + immediate dot fold for
/// two sequential rate blocks sharing the same matrix entry `planes`.
#[inline]
pub(in crate::perkey) fn consume_and_dot_pair_same_entry_neon(
    words0: &[u64; 21],
    words1: &[u64; 21],
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums0: &mut [u64; DEGREE],
    sums1: &mut [u64; DEGREE],
    filled: &mut [usize; 2],
) {
    let mut f0 = filled[0];
    let mut f1 = filled[1];
    debug_assert!(f0 <= RING_DEGREE && f1 <= RING_DEGREE);

    // SAFETY: Little-endian `aarch64` with NEON enabled. Both `words0` and
    // `words1` hold 21 `u64` words (168 bytes); for `g in 0..7`,
    // `24 * g + 24 <= 168`. All plane accesses are guarded by `f + 8 <= 256`
    // or `f < 256`.
    unsafe {
        let idx_lo = vld1q_u8(IDX_LO.as_ptr());
        let idx_hi = vld1q_u8(IDX_HI.as_ptr());
        let v_mask = vdupq_n_u32(0x7f_ffff);
        let v_q = vdupq_n_u32(Q);
        let mut acc0: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];
        let mut acc1: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];
        let p0 = words0.as_ptr().cast::<u8>();
        let p1 = words1.as_ptr().cast::<u8>();

        for g in 0..7 {
            if f0 == RING_DEGREE && f1 == RING_DEGREE {
                break;
            }
            let off = 24 * g;
            if f0 == f1 && f0 + 8 <= RING_DEGREE {
                let (a0, a1, fail_a) = decode_group8(p0.add(off), idx_lo, idx_hi, v_mask, v_q);
                let (b0, b1, fail_b) = decode_group8(p1.add(off), idx_lo, idx_hi, v_mask, v_q);
                if vmaxvq_u8(vreinterpretq_u8_u32(vorrq_u32(fail_a, fail_b))) == 0 {
                    mac_quad_pair_same_planes(&mut acc0, &mut acc1, a0, b0, planes, f0);
                    mac_quad_pair_same_planes(&mut acc0, &mut acc1, a1, b1, planes, f0 + 4);
                    f0 += 8;
                    f1 += 8;
                    continue;
                }
                f0 = fold_group8_one(a0, a1, fail_a, planes, &mut acc0, sums0, f0);
                f1 = fold_group8_one(b0, b1, fail_b, planes, &mut acc1, sums1, f1);
            } else {
                if f0 < RING_DEGREE {
                    let (a0, a1, fail_a) = decode_group8(p0.add(off), idx_lo, idx_hi, v_mask, v_q);
                    f0 = fold_group8_one(a0, a1, fail_a, planes, &mut acc0, sums0, f0);
                }
                if f1 < RING_DEGREE {
                    let (b0, b1, fail_b) = decode_group8(p1.add(off), idx_lo, idx_hi, v_mask, v_q);
                    f1 = fold_group8_one(b0, b1, fail_b, planes, &mut acc1, sums1, f1);
                }
            }
        }
        for c in 0..DEGREE {
            sums0[c] += vaddvq_u64(acc0[c]);
            sums1[c] += vaddvq_u64(acc1[c]);
        }
    }
    *filled = [f0, f1];
}

/// NEON `vqtbl1q_u8` 8-candidate `SHAKE128` rejection parse from a sequential
/// 21-word rate block into `poly[filled..]`, matching FIPS 204
/// `CoeffFromThreeBytes` in stream order.
#[inline]
pub(in crate::perkey) fn consume_shake128_block_neon(
    words: &[u64; 21],
    poly: &mut Coefficients,
    mut filled: usize,
) -> usize {
    debug_assert!(filled <= RING_DEGREE);

    // SAFETY: Little-endian `aarch64` with NEON enabled. `words` holds 21 `u64`
    // words (168 bytes). Stores to `poly` are guarded by `filled + 8 <= 256`
    // or bounds-checked indexing with `filled < 256`.
    unsafe {
        let idx_lo = vld1q_u8(IDX_LO.as_ptr());
        let idx_hi = vld1q_u8(IDX_HI.as_ptr());
        let v_mask = vdupq_n_u32(0x7f_ffff);
        let v_q = vdupq_n_u32(Q);
        let bytes_ptr = words.as_ptr().cast::<u8>();

        for g in 0..7 {
            if filled == RING_DEGREE {
                break;
            }
            let (c0, c1, fail) = decode_group8(bytes_ptr.add(24 * g), idx_lo, idx_hi, v_mask, v_q);
            if filled + 8 <= RING_DEGREE && vmaxvq_u8(vreinterpretq_u8_u32(fail)) == 0 {
                vst1q_s32(poly.as_mut_ptr().add(filled), vreinterpretq_s32_u32(c0));
                vst1q_s32(poly.as_mut_ptr().add(filled + 4), vreinterpretq_s32_u32(c1));
                filled += 8;
            } else {
                let mut cands = [0_u32; 8];
                vst1q_u32(cands.as_mut_ptr(), c0);
                vst1q_u32(cands.as_mut_ptr().add(4), c1);
                for c in cands {
                    if c < Q {
                        poly[filled] = c as i32;
                        filled += 1;
                        if filled == RING_DEGREE {
                            break;
                        }
                    }
                }
            }
        }
    }
    filled
}

/// NEON `vtrn` + `vqtbl1q_u8` 8-candidate `SHAKE128` rejection parse from one
/// lane (`LANE` = 0 or 1) of an aligned lane-interleaved rate block (`42`
/// `u64` words) directly into `poly[filled..]`.
#[inline]
pub(in crate::perkey) fn consume_interleaved_lane_to_poly_neon<const LANE: usize>(
    rate_pair: &[u64; 42],
    poly: &mut Coefficients,
    mut filled: usize,
) -> usize {
    debug_assert!(filled <= RING_DEGREE && LANE < 2);

    // SAFETY: Little-endian `aarch64` with NEON enabled. `g < 7` stays inside
    // `rate_pair`, and stores to `poly` are guarded by `filled + 8 <= 256` or
    // `filled < 256`.
    unsafe {
        let idx_lo = vld1q_u8(IDX_LO.as_ptr());
        let idx_hi = vld1q_u8(IDX_HI.as_ptr());
        let v_mask = vdupq_n_u32(0x7f_ffff);

        for g in 0..7 {
            if filled == RING_DEGREE {
                break;
            }
            let (c0, c1) =
                decode_group8_lane_interleaved::<LANE>(rate_pair, g, idx_lo, idx_hi, v_mask);
            if filled + 8 <= RING_DEGREE && vmaxvq_u32(vmaxq_u32(c0, c1)) < Q {
                vst1q_s32(poly.as_mut_ptr().add(filled), vreinterpretq_s32_u32(c0));
                vst1q_s32(poly.as_mut_ptr().add(filled + 4), vreinterpretq_s32_u32(c1));
                filled += 8;
            } else {
                let mut cands = [0_u32; 8];
                vst1q_u32(cands.as_mut_ptr(), c0);
                vst1q_u32(cands.as_mut_ptr().add(4), c1);
                for c in cands {
                    if c < Q {
                        poly[filled] = c as i32;
                        filled += 1;
                        if filled == RING_DEGREE {
                            break;
                        }
                    }
                }
            }
        }
    }
    filled
}
