// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, 4dc0f82a.
// SPDX-License-Identifier: MIT OR Apache-2.0
use core::arch::aarch64::{uint64x2_t, vdupq_n_u64, veor3q_u64, veorq_u64, vld1q_u64, vst1q_u64};

use super::{DigitBuckets, ProductChunk, CHUNK_WORDS, DIGIT_BITS, FIELD_BITS, PAYLOADS};

const CHUNK_VECS: usize = CHUNK_WORDS / 2;
const _: () = assert!(CHUNK_VECS == 4);
const _: () = assert!(
    size_of::<ProductChunk>() == CHUNK_VECS * size_of::<uint64x2_t>()
        && align_of::<ProductChunk>() >= align_of::<uint64x2_t>()
);

type ChunkVec = [uint64x2_t; CHUNK_VECS];

#[inline(always)]
unsafe fn load_chunk(base: *const u64, idx: u16) -> ChunkVec {
    // SAFETY: Caller guarantees `idx` lies within `base`'s chunk allocation,
    // and the target enables NEON.
    unsafe {
        let ptr = base.add(CHUNK_WORDS * usize::from(idx));
        [
            vld1q_u64(ptr),
            vld1q_u64(ptr.add(2)),
            vld1q_u64(ptr.add(4)),
            vld1q_u64(ptr.add(6)),
        ]
    }
}

#[inline(always)]
unsafe fn store_chunk(base: *mut u64, idx: u16, val: ChunkVec) {
    // SAFETY: Caller guarantees `idx` lies within `base`'s exclusive chunk allocation,
    // and the target enables NEON.
    unsafe {
        let ptr = base.add(CHUNK_WORDS * usize::from(idx));
        vst1q_u64(ptr, val[0]);
        vst1q_u64(ptr.add(2), val[1]);
        vst1q_u64(ptr.add(4), val[2]);
        vst1q_u64(ptr.add(6), val[3]);
    }
}

#[inline(always)]
fn xor2(a: ChunkVec, b: ChunkVec) -> ChunkVec {
    // SAFETY: the target enables NEON.
    unsafe {
        [
            veorq_u64(a[0], b[0]),
            veorq_u64(a[1], b[1]),
            veorq_u64(a[2], b[2]),
            veorq_u64(a[3], b[3]),
        ]
    }
}

#[target_feature(enable = "sha3")]
#[inline]
unsafe fn xor3(a: ChunkVec, b: ChunkVec, c: ChunkVec) -> ChunkVec {
    [
        veor3q_u64(a[0], b[0], c[0]),
        veor3q_u64(a[1], b[1], c[1]),
        veor3q_u64(a[2], b[2], c[2]),
        veor3q_u64(a[3], b[3], c[3]),
    ]
}

#[inline(always)]
unsafe fn fold_digit_neon(s_base: *mut u64, r_base: *mut u64) {
    // SAFETY: `s_base` holds 256 chunks and `r_base` holds `DIGIT_BITS` chunks; the target enables NEON.
    unsafe {
        for bit in (2..DIGIT_BITS).rev() {
            let half = 1_u16 << bit;
            // `sums[0]` is never read by any subsequent stage, so skip updating `low[0]`.
            let mut acc = load_chunk(s_base, half);
            let h1 = load_chunk(s_base, half + 1);
            acc = xor2(acc, h1);
            store_chunk(s_base, 1, xor2(load_chunk(s_base, 1), h1));
            let mut idx = 2_u16;
            while idx < half {
                let hi_a = load_chunk(s_base, half + idx);
                let hi_b = load_chunk(s_base, half + idx + 1);
                acc = xor2(acc, xor2(hi_a, hi_b));
                store_chunk(s_base, idx, xor2(load_chunk(s_base, idx), hi_a));
                store_chunk(s_base, idx + 1, xor2(load_chunk(s_base, idx + 1), hi_b));
                idx += 2;
            }
            store_chunk(r_base, bit as u16, acc);
        }
        // Fuse the final two bits (`bit = 1` and `bit = 0`) without writing back `sums[1]`.
        let s1 = load_chunk(s_base, 1);
        let s2 = load_chunk(s_base, 2);
        let s3 = load_chunk(s_base, 3);
        store_chunk(r_base, 1, xor2(s2, s3));
        store_chunk(r_base, 0, xor2(s1, s3));
    }
}

#[target_feature(enable = "sha3")]
#[inline]
unsafe fn fold_digit_sha3(s_base: *mut u64, r_base: *mut u64) {
    // SAFETY: Caller verified `sha3`; `s_base` holds 256 chunks and `r_base` holds 8 chunks.
    unsafe {
        for bit in (2..DIGIT_BITS).rev() {
            let half = 1_u16 << bit;
            let mut acc = load_chunk(s_base, half);
            let h1 = load_chunk(s_base, half + 1);
            acc = xor2(acc, h1);
            store_chunk(s_base, 1, xor2(load_chunk(s_base, 1), h1));
            let mut idx = 2_u16;
            while idx < half {
                let hi_a = load_chunk(s_base, half + idx);
                let hi_b = load_chunk(s_base, half + idx + 1);
                acc = xor3(acc, hi_a, hi_b);
                store_chunk(s_base, idx, xor2(load_chunk(s_base, idx), hi_a));
                store_chunk(s_base, idx + 1, xor2(load_chunk(s_base, idx + 1), hi_b));
                idx += 2;
            }
            store_chunk(r_base, bit as u16, acc);
        }
        let s1 = load_chunk(s_base, 1);
        let s2 = load_chunk(s_base, 2);
        let s3 = load_chunk(s_base, 3);
        store_chunk(r_base, 1, xor2(s2, s3));
        store_chunk(r_base, 0, xor2(s1, s3));
    }
}

/// Baseline NEON row sums: exact-length register trees with no `ZERO_PAYLOAD` loads and a
/// fused register-accumulated digit fold.
///
/// # Safety
/// Every offset in `digits` must satisfy `p_off + 3 <= PAYLOADS * 3` and
/// `v_off + 3 <= 256 * 3`, as constructed by [`DigitBuckets::build_all`].
pub(super) unsafe fn add_rows_neon(
    digits: &[DigitBuckets],
    payloads: &[ProductChunk; PAYLOADS],
    rows: &mut [ProductChunk; FIELD_BITS],
    sums: &mut [ProductChunk; 1 << DIGIT_BITS],
) {
    // SAFETY: All `p_off` and `v_off` come from `DigitBuckets::build_all` and stay within
    // `payloads` and `sums`; `rows` has `DIGITS * DIGIT_BITS` chunks and the target enables NEON.
    unsafe {
        let p_base = payloads.as_ptr().cast::<u64>();
        let s_base = sums.as_mut_ptr().cast::<u64>();
        let zero_vec = [vdupq_n_u64(0); CHUNK_VECS];
        for (row_group, buckets) in rows.as_chunks_mut::<DIGIT_BITS>().0.iter_mut().zip(digits) {
            for &v in &buckets.len0 {
                store_chunk(s_base, v, zero_vec);
            }
            for &(v, p0) in &buckets.len1 {
                store_chunk(s_base, v, load_chunk(p_base, p0));
            }
            for &(v, [p0, p1]) in &buckets.len2 {
                store_chunk(
                    s_base,
                    v,
                    xor2(load_chunk(p_base, p0), load_chunk(p_base, p1)),
                );
            }
            for &(v, [p0, p1, p2]) in &buckets.len3 {
                let sum = xor2(
                    xor2(load_chunk(p_base, p0), load_chunk(p_base, p1)),
                    load_chunk(p_base, p2),
                );
                store_chunk(s_base, v, sum);
            }
            for &(v, [p0, p1, p2, p3]) in &buckets.len4 {
                let sum = xor2(
                    xor2(load_chunk(p_base, p0), load_chunk(p_base, p1)),
                    xor2(load_chunk(p_base, p2), load_chunk(p_base, p3)),
                );
                store_chunk(s_base, v, sum);
            }
            for &(v, [p0, p1, p2, p3, p4]) in &buckets.len5 {
                let t0 = xor2(
                    xor2(load_chunk(p_base, p0), load_chunk(p_base, p1)),
                    xor2(load_chunk(p_base, p2), load_chunk(p_base, p3)),
                );
                store_chunk(s_base, v, xor2(t0, load_chunk(p_base, p4)));
            }
            for &(v, [p0, p1, p2, p3, p4, p5]) in &buckets.len6 {
                let t0 = xor2(
                    xor2(load_chunk(p_base, p0), load_chunk(p_base, p1)),
                    xor2(load_chunk(p_base, p2), load_chunk(p_base, p3)),
                );
                let t1 = xor2(load_chunk(p_base, p4), load_chunk(p_base, p5));
                store_chunk(s_base, v, xor2(t0, t1));
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6]) in &buckets.len7 {
                let t0 = xor2(
                    xor2(load_chunk(p_base, p0), load_chunk(p_base, p1)),
                    xor2(load_chunk(p_base, p2), load_chunk(p_base, p3)),
                );
                let t1 = xor2(
                    xor2(load_chunk(p_base, p4), load_chunk(p_base, p5)),
                    load_chunk(p_base, p6),
                );
                store_chunk(s_base, v, xor2(t0, t1));
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6, p7]) in &buckets.len8 {
                let t0 = xor2(
                    xor2(load_chunk(p_base, p0), load_chunk(p_base, p1)),
                    xor2(load_chunk(p_base, p2), load_chunk(p_base, p3)),
                );
                let t1 = xor2(
                    xor2(load_chunk(p_base, p4), load_chunk(p_base, p5)),
                    xor2(load_chunk(p_base, p6), load_chunk(p_base, p7)),
                );
                store_chunk(s_base, v, xor2(t0, t1));
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6, p7, p8]) in &buckets.len9 {
                let t0 = xor2(
                    xor2(load_chunk(p_base, p0), load_chunk(p_base, p1)),
                    xor2(load_chunk(p_base, p2), load_chunk(p_base, p3)),
                );
                let t1 = xor2(
                    xor2(load_chunk(p_base, p4), load_chunk(p_base, p5)),
                    xor2(load_chunk(p_base, p6), load_chunk(p_base, p7)),
                );
                store_chunk(s_base, v, xor2(xor2(t0, t1), load_chunk(p_base, p8)));
            }
            for &(v, p) in &buckets.extra {
                store_chunk(
                    s_base,
                    v,
                    xor2(load_chunk(s_base, v), load_chunk(p_base, p)),
                );
            }
            fold_digit_neon(s_base, row_group.as_mut_ptr().cast::<u64>());
        }
    }
}

#[target_feature(enable = "sha3")]
#[inline]
unsafe fn fill_small_sha3(buckets: &DigitBuckets, p_base: *const u64, s_base: *mut u64) {
    // SAFETY: Caller verified `sha3`; offsets in `buckets` stay within `payloads` and `sums`.
    unsafe {
        let zero_vec = [vdupq_n_u64(0); CHUNK_VECS];
        for &v in &buckets.len0 {
            store_chunk(s_base, v, zero_vec);
        }
        for &(v, p0) in &buckets.len1 {
            store_chunk(s_base, v, load_chunk(p_base, p0));
        }
        for &(v, [p0, p1]) in &buckets.len2 {
            store_chunk(
                s_base,
                v,
                xor2(load_chunk(p_base, p0), load_chunk(p_base, p1)),
            );
        }
        for &(v, [p0, p1, p2]) in &buckets.len3 {
            let sum = xor3(
                load_chunk(p_base, p0),
                load_chunk(p_base, p1),
                load_chunk(p_base, p2),
            );
            store_chunk(s_base, v, sum);
        }
        for &(v, [p0, p1, p2, p3]) in &buckets.len4 {
            let t0 = xor3(
                load_chunk(p_base, p0),
                load_chunk(p_base, p1),
                load_chunk(p_base, p2),
            );
            store_chunk(s_base, v, xor2(t0, load_chunk(p_base, p3)));
        }
        for &(v, [p0, p1, p2, p3, p4]) in &buckets.len5 {
            let t0 = xor3(
                load_chunk(p_base, p0),
                load_chunk(p_base, p1),
                load_chunk(p_base, p2),
            );
            let sum = xor3(t0, load_chunk(p_base, p3), load_chunk(p_base, p4));
            store_chunk(s_base, v, sum);
        }
    }
}

/// ARMv8.2-SHA3 (`EOR3`) row sums: exact-length 3-way XOR trees and paired `EOR3` digit fold.
///
/// # Safety
/// Caller must ensure `sha3` is supported at runtime and every offset in `digits` comes from
/// [`DigitBuckets::build_all`].
#[target_feature(enable = "sha3")]
pub(super) unsafe fn add_rows_sha3(
    digits: &[DigitBuckets],
    payloads: &[ProductChunk; PAYLOADS],
    rows: &mut [ProductChunk; FIELD_BITS],
    sums: &mut [ProductChunk; 1 << DIGIT_BITS],
) {
    // SAFETY: Caller verified `sha3`; all `p_off` and `v_off` come from
    // `DigitBuckets::build_all` and stay within `payloads` and `sums`.
    unsafe {
        let p_base = payloads.as_ptr().cast::<u64>();
        let s_base = sums.as_mut_ptr().cast::<u64>();
        for (row_group, buckets) in rows.as_chunks_mut::<DIGIT_BITS>().0.iter_mut().zip(digits) {
            fill_small_sha3(buckets, p_base, s_base);
            for &(v, [p0, p1, p2, p3, p4, p5]) in &buckets.len6 {
                let t0 = xor3(
                    load_chunk(p_base, p0),
                    load_chunk(p_base, p1),
                    load_chunk(p_base, p2),
                );
                let t1 = xor3(
                    load_chunk(p_base, p3),
                    load_chunk(p_base, p4),
                    load_chunk(p_base, p5),
                );
                store_chunk(s_base, v, xor2(t0, t1));
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6]) in &buckets.len7 {
                let t0 = xor3(
                    load_chunk(p_base, p0),
                    load_chunk(p_base, p1),
                    load_chunk(p_base, p2),
                );
                let t1 = xor3(
                    load_chunk(p_base, p3),
                    load_chunk(p_base, p4),
                    load_chunk(p_base, p5),
                );
                store_chunk(s_base, v, xor3(t0, t1, load_chunk(p_base, p6)));
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6, p7]) in &buckets.len8 {
                let t0 = xor3(
                    load_chunk(p_base, p0),
                    load_chunk(p_base, p1),
                    load_chunk(p_base, p2),
                );
                let t1 = xor3(
                    load_chunk(p_base, p3),
                    load_chunk(p_base, p4),
                    load_chunk(p_base, p5),
                );
                let t2 = xor3(t0, t1, load_chunk(p_base, p6));
                store_chunk(s_base, v, xor2(t2, load_chunk(p_base, p7)));
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6, p7, p8]) in &buckets.len9 {
                let t0 = xor3(
                    load_chunk(p_base, p0),
                    load_chunk(p_base, p1),
                    load_chunk(p_base, p2),
                );
                let t1 = xor3(
                    load_chunk(p_base, p3),
                    load_chunk(p_base, p4),
                    load_chunk(p_base, p5),
                );
                let t2 = xor3(
                    load_chunk(p_base, p6),
                    load_chunk(p_base, p7),
                    load_chunk(p_base, p8),
                );
                store_chunk(s_base, v, xor3(t0, t1, t2));
            }
            for &(v, p) in &buckets.extra {
                store_chunk(
                    s_base,
                    v,
                    xor2(load_chunk(s_base, v), load_chunk(p_base, p)),
                );
            }
            fold_digit_sha3(s_base, row_group.as_mut_ptr().cast::<u64>());
        }
    }
}
