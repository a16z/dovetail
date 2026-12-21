//! macOS Apple Silicon SME2 `BMOPA`/`BMOPS` first-layer ternary projection.
//!
//! For ternary row `r` encoded as disjoint positive/negative masks `(pos, neg)`
//! and source bitstring `x` of `N = 64 * per` bits:
//!   `pop(x & pos) - pop(x & neg) = (bmopa(x, pos) - bmopa(x, neg) + pop(pos) - pop(neg)) / 2`.
//! `BMOPA` accumulates `bmopa(x, pos)` and `BMOPS` subtracts `bmopa(x, neg)` in
//! the same `ZA` tile, cancelling both `pop(x)` and `N`.

use core::arch::aarch64::{
    vld1q_u32, vreinterpretq_u32_u64, vreinterpretq_u64_u32, vst1q_u32, vtrn1q_u32, vtrn1q_u64,
    vtrn2q_u32, vtrn2q_u64,
};

use super::PackedCore;
use crate::prefix::Prefix;

const LANES: usize = 16;
const COLS: usize = 4 * LANES;
const SOURCE_BATCH_STRIPS: usize = 4; // 64 sources per task (good Rayon load balance & L1 fit)
type Vector = [u32; LANES];
type GroupTile = [[i32; COLS]; LANES];

core::arch::global_asm!(
    r#"
    .arch armv9-a+sme2
    .text
    .globl _dovetail_proj_bmopa_bmops
    .private_extern _dovetail_proj_bmopa_bmops
    .p2align 4
_dovetail_proj_bmopa_bmops:
    mrs x9, SVCR
    cbnz x9, 9f
    rdsvl x9, #1
    cmp x9, #64
    b.ne 9f
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart
    ptrue p0.b

1:
    ldp x5, x6, [x1]
    ldp x7, x9, [x1, #16]
    ldp x10, x11, [x1, #32]
    ldp x12, x13, [x1, #48]
    add x1, x1, #64
    zero {za}
    mov x14, #0
    mov x15, x3
    .p2align 4
2:
    ld1w {z0.s}, p0/z, [x0, x14, lsl #2]
    ld1w {z1.s}, p0/z, [x5, x14, lsl #2]
    ld1w {z2.s}, p0/z, [x6, x14, lsl #2]
    ld1w {z3.s}, p0/z, [x7, x14, lsl #2]
    ld1w {z4.s}, p0/z, [x9, x14, lsl #2]
    bmopa za0.s, p0/m, p0/m, z0.s, z1.s
    bmopa za1.s, p0/m, p0/m, z0.s, z2.s
    bmopa za2.s, p0/m, p0/m, z0.s, z3.s
    bmopa za3.s, p0/m, p0/m, z0.s, z4.s
    ld1w {z1.s}, p0/z, [x10, x14, lsl #2]
    ld1w {z2.s}, p0/z, [x11, x14, lsl #2]
    ld1w {z3.s}, p0/z, [x12, x14, lsl #2]
    ld1w {z4.s}, p0/z, [x13, x14, lsl #2]
    bmops za0.s, p0/m, p0/m, z0.s, z1.s
    bmops za1.s, p0/m, p0/m, z0.s, z2.s
    bmops za2.s, p0/m, p0/m, z0.s, z3.s
    bmops za3.s, p0/m, p0/m, z0.s, z4.s
    add x14, x14, #16
    subs x15, x15, #1
    b.ne 2b

    mov w12, #0
3:
    st1w {za0h.s[w12, 0]}, p0, [x4]
    add x4, x4, #64
    st1w {za1h.s[w12, 0]}, p0, [x4]
    add x4, x4, #64
    st1w {za2h.s[w12, 0]}, p0, [x4]
    add x4, x4, #64
    st1w {za3h.s[w12, 0]}, p0, [x4]
    add x4, x4, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 3b

    subs x2, x2, #1
    b.ne 1b

    smstop
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    mov w0, #1
    ret
9:
    mov w0, #0
    ret
"#,
    options(raw)
);

unsafe extern "C" {
    fn dovetail_proj_bmopa_bmops(
        src_strip: *const Vector,
        row_ptrs: *const *const Vector,
        row_groups: usize,
        vectors: usize,
        out: *mut GroupTile,
    ) -> u32;
}

/// Pack `valid` rows (each `per` u64 words) from `src` starting at `start_row`
/// into `2 * per` SME2 `[u32; 16]` vectors using NEON 4x4 u32 transposes.
#[inline]
fn pack_strip_u64(src: &[u64], per: usize, start_row: usize, valid: usize, dst: &mut [Vector]) {
    let vec_pairs = per / 2;
    let has_tail = per % 2 == 1;
    for g in 0..4 {
        let lane0 = 4 * g;
        if lane0 >= valid {
            for v in &mut dst[..2 * per] {
                v[lane0..lane0 + 4].fill(0);
            }
            continue;
        }
        if lane0 + 4 <= valid {
            let p0 = src[(start_row + lane0) * per..].as_ptr();
            let p1 = src[(start_row + lane0 + 1) * per..].as_ptr();
            let p2 = src[(start_row + lane0 + 2) * per..].as_ptr();
            let p3 = src[(start_row + lane0 + 3) * per..].as_ptr();
            // SAFETY: NEON is baseline on AArch64 little-endian; all pointers stay within
            // `src` (`start_row + lane0 + 3 < start_row + valid`) and `dst` (`2 * per` vectors).
            unsafe {
                for k in 0..vec_pairs {
                    let off = 2 * k;
                    let r0 = vld1q_u32(p0.add(off).cast::<u32>());
                    let r1 = vld1q_u32(p1.add(off).cast::<u32>());
                    let r2 = vld1q_u32(p2.add(off).cast::<u32>());
                    let r3 = vld1q_u32(p3.add(off).cast::<u32>());

                    let t0 = vtrn1q_u32(r0, r1);
                    let t1 = vtrn2q_u32(r0, r1);
                    let t2 = vtrn1q_u32(r2, r3);
                    let t3 = vtrn2q_u32(r2, r3);
                    let c0 = vreinterpretq_u32_u64(vtrn1q_u64(
                        vreinterpretq_u64_u32(t0),
                        vreinterpretq_u64_u32(t2),
                    ));
                    let c1 = vreinterpretq_u32_u64(vtrn1q_u64(
                        vreinterpretq_u64_u32(t1),
                        vreinterpretq_u64_u32(t3),
                    ));
                    let c2 = vreinterpretq_u32_u64(vtrn2q_u64(
                        vreinterpretq_u64_u32(t0),
                        vreinterpretq_u64_u32(t2),
                    ));
                    let c3 = vreinterpretq_u32_u64(vtrn2q_u64(
                        vreinterpretq_u64_u32(t1),
                        vreinterpretq_u64_u32(t3),
                    ));
                    let dv = 4 * k;
                    vst1q_u32(dst[dv].as_mut_ptr().add(lane0), c0);
                    vst1q_u32(dst[dv + 1].as_mut_ptr().add(lane0), c1);
                    vst1q_u32(dst[dv + 2].as_mut_ptr().add(lane0), c2);
                    vst1q_u32(dst[dv + 3].as_mut_ptr().add(lane0), c3);
                }
            }
            if has_tail {
                let tail = 2 * vec_pairs;
                let dv = 4 * vec_pairs;
                for l in 0..4 {
                    let w = src[(start_row + lane0 + l) * per + tail];
                    dst[dv][lane0 + l] = w as u32;
                    dst[dv + 1][lane0 + l] = (w >> 32) as u32;
                }
            }
        } else {
            for v in &mut dst[..2 * per] {
                v[lane0..lane0 + 4].fill(0);
            }
            for lane in lane0..valid {
                let row = &src[(start_row + lane) * per..][..per];
                for (wi, &w) in row.iter().enumerate() {
                    dst[2 * wi][lane] = w as u32;
                    dst[2 * wi + 1][lane] = (w >> 32) as u32;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SendPtrs(*const *const Vector);
// SAFETY: `row_ptrs` points into immutable `pos_strips`/`neg_strips` alive for the parallel region.
unsafe impl Sync for SendPtrs {}
impl SendPtrs {
    #[inline(always)]
    fn as_ptr(self) -> *const *const Vector {
        self.0
    }
}

type BatchOutput = (usize, usize, Vec<i64>, i64, i64);

/// Attempt SME2 `BMOPA`/`BMOPS` first-layer projection. Returns `None` if SME2
/// is unavailable or a worker thread declines streaming mode.
#[allow(clippy::too_many_lines)]
pub(super) fn try_first_layer_sme2(
    c: &PackedCore,
    words: &[u64],
    live: usize,
    next: usize,
) -> Option<Prefix> {
    if c.radix < 64 || !c.radix.is_multiple_of(64) || c.radix > (i32::MAX as usize) / 2 || next == 0
    {
        return None;
    }
    let rows = c.groups * c.output;
    if rows == 0 {
        return None;
    }
    let per = c.radix / 64;
    let live_blocks = live.div_ceil(per).min(next);
    if live_blocks == 0 {
        return Some(Prefix::from_row_parts(rows, next, 0, 0, &[]));
    }
    if words.len() < live_blocks * per {
        return None;
    }
    let total_strips = live_blocks.div_ceil(LANES);
    let workers = crate::sme2::bmopa_workers(total_strips)?;

    let row_groups = rows.div_ceil(COLS);
    let padded_rows = row_groups * COLS;
    let (active, negative, neg_counts) =
        crate::packed_plane::pack(&c.selectors, c.radix, c.groups, c.output, padded_rows);
    let mut positive = vec![0_u64; padded_rows * per];
    let mut bias = vec![0_i64; padded_rows];
    for r in 0..rows {
        let mut pos_cnt = 0_u64;
        let base = r * per;
        for w in 0..per {
            let p = active[base + w] & !negative[base + w];
            positive[base + w] = p;
            pos_cnt += u64::from(p.count_ones());
        }
        bias[r] = pos_cnt.cast_signed() - neg_counts[r].cast_signed();
    }

    let strip_vecs = 2 * per;
    let total_row_strips = row_groups * 4;
    let mut pos_strips = vec![[0_u32; LANES]; total_row_strips * strip_vecs];
    let mut neg_strips = vec![[0_u32; LANES]; total_row_strips * strip_vecs];
    for s in 0..total_row_strips {
        let r0 = s * LANES;
        let valid = rows.saturating_sub(r0).min(LANES);
        pack_strip_u64(
            &positive,
            per,
            r0,
            valid,
            &mut pos_strips[s * strip_vecs..(s + 1) * strip_vecs],
        );
        pack_strip_u64(
            &negative,
            per,
            r0,
            valid,
            &mut neg_strips[s * strip_vecs..(s + 1) * strip_vecs],
        );
    }

    // Build flat pointer table: [pos0..3, neg0..3] per row group (8 pointers each).
    let mut row_ptrs: Vec<*const Vector> = Vec::with_capacity(row_groups * 8);
    for g in 0..row_groups {
        for k in 0..4 {
            row_ptrs.push(pos_strips[(4 * g + k) * strip_vecs..].as_ptr());
        }
        for k in 0..4 {
            row_ptrs.push(neg_strips[(4 * g + k) * strip_vecs..].as_ptr());
        }
    }
    let ptrs = SendPtrs(row_ptrs.as_ptr());

    let batch_blocks = SOURCE_BATCH_STRIPS * LANES;
    let batches: Vec<usize> = (0..live_blocks).step_by(batch_blocks).collect();
    let compute_batch = |&start: &usize| -> Option<Option<BatchOutput>> {
        let end = (start + batch_blocks).min(live_blocks);
        let slice = &words[start * per..end * per];
        if slice.iter().all(|&w| w == 0) {
            return Some(None);
        }
        let len = end - start;
        let mut local = vec![0_i64; rows * len];
        let mut src_strip = vec![[0_u32; LANES]; strip_vecs];
        let mut tiles = vec![[[0_i32; COLS]; LANES]; row_groups];
        let mut rlo = i64::MAX;
        let mut rhi = i64::MIN;

        for s_off in (0..len).step_by(LANES) {
            let valid_s = (len - s_off).min(LANES);
            pack_strip_u64(words, per, start + s_off, valid_s, &mut src_strip);
            // SAFETY: SME2 + BI32I32 + SVL=64 checked by `bmopa_workers`; asm checks
            // thread SVCR == 0 and rdsvl == 64; all buffers match `row_groups` and `strip_vecs`.
            let ok = unsafe {
                dovetail_proj_bmopa_bmops(
                    src_strip.as_ptr(),
                    ptrs.as_ptr(),
                    row_groups,
                    strip_vecs,
                    tiles.as_mut_ptr(),
                )
            };
            if ok == 0 {
                return None;
            }
            for (g, tile) in tiles.iter().enumerate() {
                let r_base = g * COLS;
                let r_count = (rows - r_base).min(COLS);
                for (s, row_vals) in tile.iter().enumerate().take(valid_s) {
                    let col = s_off + s;
                    for (r, &rv) in row_vals.iter().enumerate().take(r_count) {
                        let rr = r_base + r;
                        let val = (i64::from(rv) + bias[rr]) >> 1;
                        rlo = rlo.min(val);
                        rhi = rhi.max(val);
                        local[rr * len + col] = val;
                    }
                }
            }
        }
        Some(Some((start, end, local, rlo, rhi)))
    };

    #[cfg(feature = "parallel")]
    let parts: Option<Vec<_>> = if workers <= 1 {
        batches.iter().map(compute_batch).collect()
    } else {
        use rayon::prelude::*;
        let group_size = batches.len().div_ceil(workers).max(1);
        let grouped: Option<Vec<Vec<_>>> = batches
            .par_chunks(group_size)
            .map(|group| group.iter().map(compute_batch).collect::<Option<Vec<_>>>())
            .collect();
        grouped.map(|g| g.into_iter().flatten().collect())
    };
    #[cfg(not(feature = "parallel"))]
    let parts: Option<Vec<_>> = {
        let _ = workers;
        batches.iter().map(compute_batch).collect()
    };

    let parts = parts?;
    let mut covered = 0_usize;
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    let mut kept = Vec::with_capacity(parts.len());
    for (start, end, local, rlo, rhi) in parts.into_iter().flatten() {
        covered += end - start;
        lo = lo.min(rlo);
        hi = hi.max(rhi);
        kept.push((start, end, local));
    }
    if covered < next {
        lo = lo.min(0);
        hi = hi.max(0);
    }
    Some(Prefix::from_row_parts(rows, next, lo, hi, &kept))
}
