const COPY_BYTE_GROUPS: usize = 31;
const COPY_WIDE_CHUNKS: usize = 32;
const PAIR_BYTE_VECS: usize = 31;
const PAIR_WIDE_CHUNKS: usize = 132;

const _: () = {
    assert!(COPY_BYTE_GROUPS >= 1);
    assert!(COPY_WIDE_CHUNKS >= 1);
    assert!(PAIR_BYTE_VECS >= 1);
    assert!(PAIR_WIDE_CHUNKS >= 1);
    assert!(COPY_BYTE_GROUPS * 8 <= u8::MAX as usize);
    assert!(COPY_WIDE_CHUNKS * 4 * 2 * COPY_BYTE_GROUPS * 8 <= u16::MAX as usize);
    assert!(PAIR_BYTE_VECS * 8 <= u8::MAX as usize);
    assert!(PAIR_WIDE_CHUNKS * 2 * PAIR_BYTE_VECS * 8 <= u16::MAX as usize);
};

/// Single-pass NEON copy and bit-popcount.
///
/// # Safety
/// `src.len() == dst.len()` and `(src.len() as u128) * 64 <= u64::MAX as u128`.
pub(super) unsafe fn copy_and_popcount_neon(src: &[u64], dst: &mut [u64]) -> u64 {
    use std::arch::aarch64::{
        vaddlvq_u16, vaddlvq_u8, vaddq_u8, vcntq_u8, vdupq_n_u16, vdupq_n_u8, vld1q_u8, vpadalq_u8,
        vst1q_u8,
    };
    let len = src.len();
    let mut total = 0u64;
    let mut i = 0usize;
    // Each 4-vector (8-word) group adds at most 8 per byte lane to each of acc0..acc3.
    // Up to 31 groups keep each byte lane <= 31 * 8 = 248 <= 255 (u8::MAX).
    // Widening all four byte accumulators into one u16x8 adds at most 4 * 2 * 248 = 1,984
    // per u16 lane; 32 chunks keep each u16 lane <= 63,488 <= 65,535 (u16::MAX).
    while i + 8 <= len {
        let mut sum16 = vdupq_n_u16(0);
        let mut chunks = 0usize;
        while chunks < COPY_WIDE_CHUNKS && i + 8 <= len {
            let groups = ((len - i) / 8).min(COPY_BYTE_GROUPS);
            let mut acc0 = vdupq_n_u8(0);
            let mut acc1 = vdupq_n_u8(0);
            let mut acc2 = vdupq_n_u8(0);
            let mut acc3 = vdupq_n_u8(0);
            for _ in 0..groups {
                let p_src = src.as_ptr().add(i).cast::<u8>();
                let p_dst = dst.as_mut_ptr().add(i).cast::<u8>();
                let v0 = vld1q_u8(p_src);
                let v1 = vld1q_u8(p_src.add(16));
                let v2 = vld1q_u8(p_src.add(32));
                let v3 = vld1q_u8(p_src.add(48));
                vst1q_u8(p_dst, v0);
                vst1q_u8(p_dst.add(16), v1);
                vst1q_u8(p_dst.add(32), v2);
                vst1q_u8(p_dst.add(48), v3);
                acc0 = vaddq_u8(acc0, vcntq_u8(v0));
                acc1 = vaddq_u8(acc1, vcntq_u8(v1));
                acc2 = vaddq_u8(acc2, vcntq_u8(v2));
                acc3 = vaddq_u8(acc3, vcntq_u8(v3));
                i += 8;
            }
            sum16 = vpadalq_u8(sum16, acc0);
            sum16 = vpadalq_u8(sum16, acc1);
            sum16 = vpadalq_u8(sum16, acc2);
            sum16 = vpadalq_u8(sum16, acc3);
            chunks += 1;
        }
        total += u64::from(vaddlvq_u16(sum16));
    }
    while i + 2 <= len {
        let v = vld1q_u8(src.as_ptr().add(i).cast::<u8>());
        vst1q_u8(dst.as_mut_ptr().add(i).cast::<u8>(), v);
        total += u64::from(vaddlvq_u8(vcntq_u8(v)));
        i += 2;
    }
    if i < len {
        let w = *src.get_unchecked(i);
        *dst.get_unchecked_mut(i) = w;
        total += u64::from(w.count_ones());
    }
    total
}

/// NEON bit-popcount over `src` with deferred `vpadalq_u8` widening.
///
/// # Safety
/// `(src.len() as u128) * 64 <= u64::MAX as u128`.
pub(super) unsafe fn popcount_words_neon(src: &[u64]) -> u64 {
    use std::arch::aarch64::{
        vaddlvq_u16, vaddlvq_u8, vaddq_u8, vcntq_u8, vdupq_n_u16, vdupq_n_u8, vld1q_u8, vpadalq_u8,
    };
    let len = src.len();
    let mut total = 0u64;
    let mut i = 0usize;
    while i + 8 <= len {
        let mut sum16 = vdupq_n_u16(0);
        let mut chunks = 0usize;
        while chunks < COPY_WIDE_CHUNKS && i + 8 <= len {
            let groups = ((len - i) / 8).min(COPY_BYTE_GROUPS);
            let mut acc0 = vdupq_n_u8(0);
            let mut acc1 = vdupq_n_u8(0);
            let mut acc2 = vdupq_n_u8(0);
            let mut acc3 = vdupq_n_u8(0);
            for _ in 0..groups {
                let p_src = src.as_ptr().add(i).cast::<u8>();
                let v0 = vld1q_u8(p_src);
                let v1 = vld1q_u8(p_src.add(16));
                let v2 = vld1q_u8(p_src.add(32));
                let v3 = vld1q_u8(p_src.add(48));
                acc0 = vaddq_u8(acc0, vcntq_u8(v0));
                acc1 = vaddq_u8(acc1, vcntq_u8(v1));
                acc2 = vaddq_u8(acc2, vcntq_u8(v2));
                acc3 = vaddq_u8(acc3, vcntq_u8(v3));
                i += 8;
            }
            sum16 = vpadalq_u8(sum16, acc0);
            sum16 = vpadalq_u8(sum16, acc1);
            sum16 = vpadalq_u8(sum16, acc2);
            sum16 = vpadalq_u8(sum16, acc3);
            chunks += 1;
        }
        total += u64::from(vaddlvq_u16(sum16));
    }
    while i + 2 <= len {
        let v = vld1q_u8(src.as_ptr().add(i).cast::<u8>());
        total += u64::from(vaddlvq_u8(vcntq_u8(v)));
        i += 2;
    }
    if i < len {
        total += u64::from(src.get_unchecked(i).count_ones());
    }
    total
}

/// Six internal pairwise Hamming distances within four rows.
///
/// # Safety
/// Every pointer in `a` must be valid for `len` contiguous `u64` words.
#[inline(always)]
unsafe fn diag_4_neon(a: [*const u64; 4], len: usize) -> [u64; 6] {
    use std::arch::aarch64::{
        vaddlvq_u16, vaddq_u8, vcntq_u8, vdupq_n_u16, vdupq_n_u8, veorq_u8, vld1q_u8, vpadalq_u8,
    };
    let vec_total = len / 2;
    let mut totals = [0u64; 6];
    let mut vec_idx = 0usize;
    while vec_idx < vec_total {
        let batch_vecs = (vec_total - vec_idx).min(PAIR_BYTE_VECS * PAIR_WIDE_CHUNKS);
        let batch_end = vec_idx + batch_vecs;
        let mut wide = [vdupq_n_u16(0); 6];
        while vec_idx < batch_end {
            let chunk_vecs = (batch_end - vec_idx).min(PAIR_BYTE_VECS);
            let mut acc01 = vdupq_n_u8(0);
            let mut acc02 = vdupq_n_u8(0);
            let mut acc03 = vdupq_n_u8(0);
            let mut acc12 = vdupq_n_u8(0);
            let mut acc13 = vdupq_n_u8(0);
            let mut acc23 = vdupq_n_u8(0);
            for _ in 0..chunk_vecs {
                let off = vec_idx * 2;
                let x0 = vld1q_u8(a[0].add(off).cast());
                let x1 = vld1q_u8(a[1].add(off).cast());
                let x2 = vld1q_u8(a[2].add(off).cast());
                let x3 = vld1q_u8(a[3].add(off).cast());
                acc01 = vaddq_u8(acc01, vcntq_u8(veorq_u8(x0, x1)));
                acc02 = vaddq_u8(acc02, vcntq_u8(veorq_u8(x0, x2)));
                acc03 = vaddq_u8(acc03, vcntq_u8(veorq_u8(x0, x3)));
                acc12 = vaddq_u8(acc12, vcntq_u8(veorq_u8(x1, x2)));
                acc13 = vaddq_u8(acc13, vcntq_u8(veorq_u8(x1, x3)));
                acc23 = vaddq_u8(acc23, vcntq_u8(veorq_u8(x2, x3)));
                vec_idx += 1;
            }
            wide[0] = vpadalq_u8(wide[0], acc01);
            wide[1] = vpadalq_u8(wide[1], acc02);
            wide[2] = vpadalq_u8(wide[2], acc03);
            wide[3] = vpadalq_u8(wide[3], acc12);
            wide[4] = vpadalq_u8(wide[4], acc13);
            wide[5] = vpadalq_u8(wide[5], acc23);
        }
        for (dst, &w) in totals.iter_mut().zip(&wide) {
            *dst += u64::from(vaddlvq_u16(w));
        }
    }
    if (len & 1) != 0 {
        let last = len - 1;
        let x0 = *a[0].add(last);
        let x1 = *a[1].add(last);
        let x2 = *a[2].add(last);
        let x3 = *a[3].add(last);
        totals[0] += u64::from((x0 ^ x1).count_ones());
        totals[1] += u64::from((x0 ^ x2).count_ones());
        totals[2] += u64::from((x0 ^ x3).count_ones());
        totals[3] += u64::from((x1 ^ x2).count_ones());
        totals[4] += u64::from((x1 ^ x3).count_ones());
        totals[5] += u64::from((x2 ^ x3).count_ones());
    }
    totals
}

/// 4x4 outer-product NEON Hamming tile: 8 loads for 16 XOR-popcounts.
///
/// Inner 31-vector loop uses 16 byte accumulators, 4 A loads, 1 streaming B load,
/// and scratch (22-24 of 32 NEON registers). Deferred `vpadalq_u8` widening into a
/// 256-byte stack `u16` buffer runs once per 31 vectors and flushes via `vaddlvq_u16`
/// every 132 chunks (`132 * 2 * 248 = 65,472 <= 65,535`).
///
/// # Safety
/// Every pointer in `a` and `b` must be valid for `len` contiguous `u64` words.
#[inline]
#[allow(clippy::too_many_lines)] // All sixteen pair counts share the same vector loads.
unsafe fn tile_4x4_neon(a: [*const u64; 4], b: [*const u64; 4], len: usize) -> [[u64; 4]; 4] {
    use std::arch::aarch64::{
        vaddlvq_u16, vaddlvq_u8, vaddq_u8, vcntq_u8, vdupq_n_u8, veorq_u8, vld1q_u16, vld1q_u8,
        vpadalq_u8, vpaddlq_u8, vst1q_u16,
    };
    let vec_total = len / 2;
    let mut totals = [[0u64; 4]; 4];
    let mut wide_buf = [[0u16; 8]; 16];
    let mut vec_idx = 0usize;
    while vec_idx < vec_total {
        let batch_vecs = (vec_total - vec_idx).min(PAIR_BYTE_VECS * PAIR_WIDE_CHUNKS);
        let batch_chunks = batch_vecs.div_ceil(PAIR_BYTE_VECS);
        for chunk_idx in 0..batch_chunks {
            let chunk_vecs = (vec_total - vec_idx).min(PAIR_BYTE_VECS);
            let mut acc00 = vdupq_n_u8(0);
            let mut acc01 = vdupq_n_u8(0);
            let mut acc02 = vdupq_n_u8(0);
            let mut acc03 = vdupq_n_u8(0);
            let mut acc10 = vdupq_n_u8(0);
            let mut acc11 = vdupq_n_u8(0);
            let mut acc12 = vdupq_n_u8(0);
            let mut acc13 = vdupq_n_u8(0);
            let mut acc20 = vdupq_n_u8(0);
            let mut acc21 = vdupq_n_u8(0);
            let mut acc22 = vdupq_n_u8(0);
            let mut acc23 = vdupq_n_u8(0);
            let mut acc30 = vdupq_n_u8(0);
            let mut acc31 = vdupq_n_u8(0);
            let mut acc32 = vdupq_n_u8(0);
            let mut acc33 = vdupq_n_u8(0);
            for _ in 0..chunk_vecs {
                let off = vec_idx * 2;
                let x0 = vld1q_u8(a[0].add(off).cast());
                let x1 = vld1q_u8(a[1].add(off).cast());
                let x2 = vld1q_u8(a[2].add(off).cast());
                let x3 = vld1q_u8(a[3].add(off).cast());

                let y0 = vld1q_u8(b[0].add(off).cast());
                acc00 = vaddq_u8(acc00, vcntq_u8(veorq_u8(x0, y0)));
                acc10 = vaddq_u8(acc10, vcntq_u8(veorq_u8(x1, y0)));
                acc20 = vaddq_u8(acc20, vcntq_u8(veorq_u8(x2, y0)));
                acc30 = vaddq_u8(acc30, vcntq_u8(veorq_u8(x3, y0)));

                let y1 = vld1q_u8(b[1].add(off).cast());
                acc01 = vaddq_u8(acc01, vcntq_u8(veorq_u8(x0, y1)));
                acc11 = vaddq_u8(acc11, vcntq_u8(veorq_u8(x1, y1)));
                acc21 = vaddq_u8(acc21, vcntq_u8(veorq_u8(x2, y1)));
                acc31 = vaddq_u8(acc31, vcntq_u8(veorq_u8(x3, y1)));

                let y2 = vld1q_u8(b[2].add(off).cast());
                acc02 = vaddq_u8(acc02, vcntq_u8(veorq_u8(x0, y2)));
                acc12 = vaddq_u8(acc12, vcntq_u8(veorq_u8(x1, y2)));
                acc22 = vaddq_u8(acc22, vcntq_u8(veorq_u8(x2, y2)));
                acc32 = vaddq_u8(acc32, vcntq_u8(veorq_u8(x3, y2)));

                let y3 = vld1q_u8(b[3].add(off).cast());
                acc03 = vaddq_u8(acc03, vcntq_u8(veorq_u8(x0, y3)));
                acc13 = vaddq_u8(acc13, vcntq_u8(veorq_u8(x1, y3)));
                acc23 = vaddq_u8(acc23, vcntq_u8(veorq_u8(x2, y3)));
                acc33 = vaddq_u8(acc33, vcntq_u8(veorq_u8(x3, y3)));

                vec_idx += 1;
            }
            let accs = [
                acc00, acc01, acc02, acc03, acc10, acc11, acc12, acc13, acc20, acc21, acc22, acc23,
                acc30, acc31, acc32, acc33,
            ];
            if batch_chunks == 1 {
                for (idx, &v) in accs.iter().enumerate() {
                    totals[idx / 4][idx % 4] += u64::from(vaddlvq_u8(v));
                }
            } else if chunk_idx == 0 {
                for (slot, &v) in wide_buf.iter_mut().zip(&accs) {
                    vst1q_u16(slot.as_mut_ptr(), vpaddlq_u8(v));
                }
            } else if chunk_idx + 1 == batch_chunks {
                for (idx, (slot, &v)) in wide_buf.iter().zip(&accs).enumerate() {
                    let widened = vpadalq_u8(vld1q_u16(slot.as_ptr()), v);
                    totals[idx / 4][idx % 4] += u64::from(vaddlvq_u16(widened));
                }
            } else {
                for (slot, &v) in wide_buf.iter_mut().zip(&accs) {
                    let widened = vpadalq_u8(vld1q_u16(slot.as_ptr()), v);
                    vst1q_u16(slot.as_mut_ptr(), widened);
                }
            }
        }
    }
    if (len & 1) != 0 {
        let last = len - 1;
        let xs = [
            *a[0].add(last),
            *a[1].add(last),
            *a[2].add(last),
            *a[3].add(last),
        ];
        let ys = [
            *b[0].add(last),
            *b[1].add(last),
            *b[2].add(last),
            *b[3].add(last),
        ];
        for (r, &x) in xs.iter().enumerate() {
            for (c, &y) in ys.iter().enumerate() {
                totals[r][c] += u64::from((x ^ y).count_ones());
            }
        }
    }
    totals
}

/// 4x2 outer-product NEON Hamming tile for trailing column pairs.
///
/// # Safety
/// Every pointer in `a` and `b` must be valid for `len` contiguous `u64` words.
#[inline(always)]
unsafe fn tile_4x2_neon(a: [*const u64; 4], b: [*const u64; 2], len: usize) -> [[u64; 2]; 4] {
    use std::arch::aarch64::{
        vaddlvq_u16, vaddq_u8, vcntq_u8, vdupq_n_u16, vdupq_n_u8, veorq_u8, vld1q_u8, vpadalq_u8,
    };
    let vec_total = len / 2;
    let mut totals = [[0u64; 2]; 4];
    let mut vec_idx = 0usize;
    while vec_idx < vec_total {
        let batch_vecs = (vec_total - vec_idx).min(PAIR_BYTE_VECS * PAIR_WIDE_CHUNKS);
        let batch_end = vec_idx + batch_vecs;
        let mut wide = [vdupq_n_u16(0); 8];
        while vec_idx < batch_end {
            let chunk_vecs = (batch_end - vec_idx).min(PAIR_BYTE_VECS);
            let mut acc00 = vdupq_n_u8(0);
            let mut acc01 = vdupq_n_u8(0);
            let mut acc10 = vdupq_n_u8(0);
            let mut acc11 = vdupq_n_u8(0);
            let mut acc20 = vdupq_n_u8(0);
            let mut acc21 = vdupq_n_u8(0);
            let mut acc30 = vdupq_n_u8(0);
            let mut acc31 = vdupq_n_u8(0);
            for _ in 0..chunk_vecs {
                let off = vec_idx * 2;
                let x0 = vld1q_u8(a[0].add(off).cast());
                let x1 = vld1q_u8(a[1].add(off).cast());
                let x2 = vld1q_u8(a[2].add(off).cast());
                let x3 = vld1q_u8(a[3].add(off).cast());
                let y0 = vld1q_u8(b[0].add(off).cast());
                let y1 = vld1q_u8(b[1].add(off).cast());
                acc00 = vaddq_u8(acc00, vcntq_u8(veorq_u8(x0, y0)));
                acc10 = vaddq_u8(acc10, vcntq_u8(veorq_u8(x1, y0)));
                acc20 = vaddq_u8(acc20, vcntq_u8(veorq_u8(x2, y0)));
                acc30 = vaddq_u8(acc30, vcntq_u8(veorq_u8(x3, y0)));
                acc01 = vaddq_u8(acc01, vcntq_u8(veorq_u8(x0, y1)));
                acc11 = vaddq_u8(acc11, vcntq_u8(veorq_u8(x1, y1)));
                acc21 = vaddq_u8(acc21, vcntq_u8(veorq_u8(x2, y1)));
                acc31 = vaddq_u8(acc31, vcntq_u8(veorq_u8(x3, y1)));
                vec_idx += 1;
            }
            wide[0] = vpadalq_u8(wide[0], acc00);
            wide[1] = vpadalq_u8(wide[1], acc01);
            wide[2] = vpadalq_u8(wide[2], acc10);
            wide[3] = vpadalq_u8(wide[3], acc11);
            wide[4] = vpadalq_u8(wide[4], acc20);
            wide[5] = vpadalq_u8(wide[5], acc21);
            wide[6] = vpadalq_u8(wide[6], acc30);
            wide[7] = vpadalq_u8(wide[7], acc31);
        }
        for (idx, &w) in wide.iter().enumerate() {
            totals[idx / 2][idx % 2] += u64::from(vaddlvq_u16(w));
        }
    }
    if (len & 1) != 0 {
        let last = len - 1;
        let xs = [
            *a[0].add(last),
            *a[1].add(last),
            *a[2].add(last),
            *a[3].add(last),
        ];
        let ys = [*b[0].add(last), *b[1].add(last)];
        for (r, &x) in xs.iter().enumerate() {
            for (c, &y) in ys.iter().enumerate() {
                totals[r][c] += u64::from((x ^ y).count_ones());
            }
        }
    }
    totals
}

/// 4x1 NEON Hamming strip for a single trailing column.
///
/// # Safety
/// Every pointer in `a` and `b0` must be valid for `len` contiguous `u64` words.
#[inline(always)]
unsafe fn tile_4x1_neon(a: [*const u64; 4], b0: *const u64, len: usize) -> [u64; 4] {
    use std::arch::aarch64::{
        vaddlvq_u16, vaddq_u8, vcntq_u8, vdupq_n_u16, vdupq_n_u8, veorq_u8, vld1q_u8, vpadalq_u8,
    };
    let vec_total = len / 2;
    let mut totals = [0u64; 4];
    let mut vec_idx = 0usize;
    while vec_idx < vec_total {
        let batch_vecs = (vec_total - vec_idx).min(PAIR_BYTE_VECS * PAIR_WIDE_CHUNKS);
        let batch_end = vec_idx + batch_vecs;
        let mut wide = [vdupq_n_u16(0); 4];
        while vec_idx < batch_end {
            let chunk_vecs = (batch_end - vec_idx).min(PAIR_BYTE_VECS);
            let mut acc0 = vdupq_n_u8(0);
            let mut acc1 = vdupq_n_u8(0);
            let mut acc2 = vdupq_n_u8(0);
            let mut acc3 = vdupq_n_u8(0);
            for _ in 0..chunk_vecs {
                let off = vec_idx * 2;
                let y = vld1q_u8(b0.add(off).cast());
                acc0 = vaddq_u8(acc0, vcntq_u8(veorq_u8(vld1q_u8(a[0].add(off).cast()), y)));
                acc1 = vaddq_u8(acc1, vcntq_u8(veorq_u8(vld1q_u8(a[1].add(off).cast()), y)));
                acc2 = vaddq_u8(acc2, vcntq_u8(veorq_u8(vld1q_u8(a[2].add(off).cast()), y)));
                acc3 = vaddq_u8(acc3, vcntq_u8(veorq_u8(vld1q_u8(a[3].add(off).cast()), y)));
                vec_idx += 1;
            }
            wide[0] = vpadalq_u8(wide[0], acc0);
            wide[1] = vpadalq_u8(wide[1], acc1);
            wide[2] = vpadalq_u8(wide[2], acc2);
            wide[3] = vpadalq_u8(wide[3], acc3);
        }
        for (dst, &w) in totals.iter_mut().zip(&wide) {
            *dst += u64::from(vaddlvq_u16(w));
        }
    }
    if (len & 1) != 0 {
        let last = len - 1;
        let y = *b0.add(last);
        for (r, &ap) in a.iter().enumerate() {
            totals[r] += u64::from((*ap.add(last) ^ y).count_ones());
        }
    }
    totals
}

/// Single-pair NEON Hamming distance with deferred `vpadalq_u8` widening.
///
/// # Safety
/// Both `a` and `b` must be valid for `len` contiguous `u64` words.
#[inline(always)]
unsafe fn pair_1x1_neon(a: *const u64, b: *const u64, len: usize) -> u64 {
    use std::arch::aarch64::{
        vaddlvq_u16, vaddq_u8, vcntq_u8, vdupq_n_u16, vdupq_n_u8, veorq_u8, vld1q_u8, vpadalq_u8,
    };
    let vec_total = len / 2;
    let mut total = 0u64;
    let mut vec_idx = 0usize;
    while vec_idx < vec_total {
        let batch_vecs = (vec_total - vec_idx).min(PAIR_BYTE_VECS * PAIR_WIDE_CHUNKS);
        let batch_end = vec_idx + batch_vecs;
        let mut wide = vdupq_n_u16(0);
        while vec_idx < batch_end {
            let chunk_vecs = (batch_end - vec_idx).min(PAIR_BYTE_VECS);
            let mut acc = vdupq_n_u8(0);
            for _ in 0..chunk_vecs {
                let off = vec_idx * 2;
                let x = vld1q_u8(a.add(off).cast());
                let y = vld1q_u8(b.add(off).cast());
                acc = vaddq_u8(acc, vcntq_u8(veorq_u8(x, y)));
                vec_idx += 1;
            }
            wide = vpadalq_u8(wide, acc);
        }
        total += u64::from(vaddlvq_u16(wide));
    }
    if (len & 1) != 0 {
        let last = len - 1;
        total += u64::from((*a.add(last) ^ *b.add(last)).count_ones());
    }
    total
}

/// Accumulate all upper-triangular pairwise Hamming distances using L1d J-panel
/// blocked 4x4 NEON outer-product tiles with deferred widening.
///
/// # Safety
/// `buffer.len() >= blocks * tile`, `len <= tile`, `counts.len() >= blocks * blocks`,
/// and `(len as u128) * 64 <= u64::MAX as u128`.
#[allow(clippy::too_many_lines)] // Keep the vector and tail counts for each pair together.
pub(super) unsafe fn accumulate_tile_pairs_neon(
    buffer: &[u64],
    blocks: usize,
    tile: usize,
    len: usize,
    counts: &mut [u64],
) {
    if blocks <= 1 || len == 0 {
        return;
    }
    let base_ptr = buffer.as_ptr();
    let full_quads = blocks & !3;
    // Pin at most 32 KiB (4,096 u64 words) of B-rows so the B-panel plus 4 streaming
    // A-rows stay resident inside a 64 KiB L1d cache.
    let panel_rows = ((4_096 / tile.max(1)) & !3).max(4);

    // Part 1: all upper-triangular pairs (r, c) with r < c < full_quads, blocked by B-panel.
    let mut j_start = 0usize;
    while j_start < full_quads {
        let j_end = (j_start + panel_rows).min(full_quads);

        // Strictly above the diagonal panel: i in 0..j_start, j in j_start..j_end.
        let mut i = 0usize;
        while i < j_start {
            let a = [
                base_ptr.add(i * tile),
                base_ptr.add((i + 1) * tile),
                base_ptr.add((i + 2) * tile),
                base_ptr.add((i + 3) * tile),
            ];
            let mut j = j_start;
            while j < j_end {
                let b = [
                    base_ptr.add(j * tile),
                    base_ptr.add((j + 1) * tile),
                    base_ptr.add((j + 2) * tile),
                    base_ptr.add((j + 3) * tile),
                ];
                let d = tile_4x4_neon(a, b, len);
                for (r, row) in d.iter().enumerate() {
                    for (c, &val) in row.iter().enumerate() {
                        counts[(i + r) * blocks + (j + c)] += val;
                    }
                }
                j += 4;
            }
            i += 4;
        }

        // Diagonal panel: i in j_start..j_end, j in (i+4)..j_end.
        while i < j_end {
            let a = [
                base_ptr.add(i * tile),
                base_ptr.add((i + 1) * tile),
                base_ptr.add((i + 2) * tile),
                base_ptr.add((i + 3) * tile),
            ];
            let diag = diag_4_neon(a, len);
            counts[i * blocks + (i + 1)] += diag[0];
            counts[i * blocks + (i + 2)] += diag[1];
            counts[i * blocks + (i + 3)] += diag[2];
            counts[(i + 1) * blocks + (i + 2)] += diag[3];
            counts[(i + 1) * blocks + (i + 3)] += diag[4];
            counts[(i + 2) * blocks + (i + 3)] += diag[5];

            let mut j = i + 4;
            while j < j_end {
                let b = [
                    base_ptr.add(j * tile),
                    base_ptr.add((j + 1) * tile),
                    base_ptr.add((j + 2) * tile),
                    base_ptr.add((j + 3) * tile),
                ];
                let d = tile_4x4_neon(a, b, len);
                for (r, row) in d.iter().enumerate() {
                    for (c, &val) in row.iter().enumerate() {
                        counts[(i + r) * blocks + (j + c)] += val;
                    }
                }
                j += 4;
            }
            i += 4;
        }

        j_start = j_end;
    }

    // Part 2: trailing columns full_quads..blocks against rows 0..full_quads.
    if full_quads < blocks {
        let mut i = 0usize;
        while i < full_quads {
            let a = [
                base_ptr.add(i * tile),
                base_ptr.add((i + 1) * tile),
                base_ptr.add((i + 2) * tile),
                base_ptr.add((i + 3) * tile),
            ];
            let mut j = full_quads;
            if j + 2 <= blocks {
                let b = [base_ptr.add(j * tile), base_ptr.add((j + 1) * tile)];
                let d = tile_4x2_neon(a, b, len);
                for (r, row) in d.iter().enumerate() {
                    counts[(i + r) * blocks + j] += row[0];
                    counts[(i + r) * blocks + (j + 1)] += row[1];
                }
                j += 2;
            }
            if j < blocks {
                let d = tile_4x1_neon(a, base_ptr.add(j * tile), len);
                for (r, &val) in d.iter().enumerate() {
                    counts[(i + r) * blocks + j] += val;
                }
            }
            i += 4;
        }
    }

    // Part 3: trailing rows full_quads..blocks against each other (< 4 rows).
    for r in full_quads..blocks {
        let ar = base_ptr.add(r * tile);
        for c in r + 1..blocks {
            counts[r * blocks + c] += pair_1x1_neon(ar, base_ptr.add(c * tile), len);
        }
    }
}

pub(super) unsafe fn xor_four_neon(a: &[u64], partners: [&[u64]; 4]) -> [u64; 4] {
    use std::arch::aarch64::{
        vaddlvq_u8, vaddq_u8, vcntq_u8, vdupq_n_u8, veorq_u64, vld1q_u64, vreinterpretq_u8_u64,
    };
    let mut result = [0u64; 4];
    let mut i = 0;
    while i + 2 <= a.len() {
        let count = ((a.len() - i) / 2).min(31);
        let mut acc = [vdupq_n_u8(0); 4];
        for _ in 0..count {
            let x = vld1q_u64(a.as_ptr().add(i));
            for j in 0..4 {
                let y = vld1q_u64(partners[j].as_ptr().add(i));
                acc[j] = vaddq_u8(acc[j], vcntq_u8(vreinterpretq_u8_u64(veorq_u64(x, y))));
            }
            i += 2;
        }
        // Each byte lane is at most 31*8=248. The widening horizontal sum
        // is at most 3968; cumulative totals fit the public length bound.
        for j in 0..4 {
            result[j] += u64::from(vaddlvq_u8(acc[j]));
        }
    }
    if i < a.len() {
        for j in 0..4 {
            result[j] += u64::from((a[i] ^ partners[j][i]).count_ones());
        }
    }
    result
}
