//! Four Hamming distances with one shared packed row load.

#[cfg(target_arch = "x86_64")]
use crate::x86_level::{Dispatch, X86Level};

#[cfg(target_arch = "x86_64")]
pub(crate) static X86_DISPATCH: Dispatch =
    Dispatch::new("DOVETAIL_BIT_TEST_HAMMING", |level| match level {
        X86Level::Portable => true,
        X86Level::Avx2 => crate::simd_projection::avx2_available(),
        X86Level::Avx512 => crate::simd_projection::avx512_available(),
    });

/// Copy `src` into `dst` and return the total bit popcount of `src` in one pass.
pub(crate) fn copy_and_popcount(src: &[u64], dst: &mut [u64]) -> u64 {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    match X86_DISPATCH.level() {
        X86Level::Avx512 => {
            // SAFETY: features verified by `X86_DISPATCH.level()`; equal slice lengths asserted above.
            return unsafe { copy_and_popcount_avx512(src, dst) };
        }
        X86Level::Avx2 => {
            // SAFETY: AVX2 verified by `X86_DISPATCH.level()`; equal slice lengths asserted above.
            return unsafe { copy_and_popcount_avx2(src, dst) };
        }
        X86Level::Portable => {}
    }
    #[cfg(target_arch = "aarch64")]
    {
        assert!((src.len() as u128) * 64 <= u128::from(u64::MAX));
        // SAFETY: NEON is mandatory on AArch64; equal slice lengths and total bit bound
        // are asserted above, and every 64-byte/16-byte access is guarded by remaining len.
        unsafe { arm::copy_and_popcount_neon(src, dst) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dst.copy_from_slice(src);
        src.iter().map(|w| u64::from(w.count_ones())).sum()
    }
}

/// Return the total bit popcount of `src`.
pub(crate) fn popcount_words(src: &[u64]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    match X86_DISPATCH.level() {
        X86Level::Avx512 => {
            // SAFETY: features verified by `X86_DISPATCH.level()`.
            return unsafe { popcount_words_avx512(src) };
        }
        X86Level::Avx2 => {
            // SAFETY: AVX2 verified by `X86_DISPATCH.level()`.
            return unsafe { popcount_words_avx2(src) };
        }
        X86Level::Portable => {}
    }
    #[cfg(target_arch = "aarch64")]
    {
        assert!((src.len() as u128) * 64 <= u128::from(u64::MAX));
        // SAFETY: NEON is mandatory on AArch64; total bit bound is asserted above, and
        // every 64-byte/16-byte load is guarded by remaining len.
        unsafe { arm::popcount_words_neon(src) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        src.iter().map(|w| u64::from(w.count_ones())).sum()
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn hsum_epi64(v: std::arch::x86_64::__m512i) -> u64 {
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm512_castsi512_si256,
        _mm512_extracti64x4_epi64, _mm_add_epi64, _mm_cvtsi128_si64, _mm_unpackhi_epi64,
    };
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64::<1>(v);
    let s256 = _mm256_add_epi64(lo, hi);
    let lo128 = _mm256_castsi256_si128(s256);
    let hi128 = _mm256_extracti128_si256::<1>(s256);
    let s128 = _mm_add_epi64(lo128, hi128);
    let top = _mm_unpackhi_epi64(s128, s128);
    _mm_cvtsi128_si64(_mm_add_epi64(s128, top)) as u64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2")]
unsafe fn copy_and_popcount_avx512(src: &[u64], dst: &mut [u64]) -> u64 {
    use std::arch::x86_64::{
        _mm512_add_epi64, _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_setzero_si512,
        _mm512_storeu_si512,
    };
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let len = src.len();
    let mut i = 0;
    while i + 16 <= len {
        let v0 = _mm512_loadu_si512(src.as_ptr().add(i).cast());
        let v1 = _mm512_loadu_si512(src.as_ptr().add(i + 8).cast());
        _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), v0);
        _mm512_storeu_si512(dst.as_mut_ptr().add(i + 8).cast(), v1);
        acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(v0));
        acc1 = _mm512_add_epi64(acc1, _mm512_popcnt_epi64(v1));
        i += 16;
    }
    while i + 8 <= len {
        let v0 = _mm512_loadu_si512(src.as_ptr().add(i).cast());
        _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), v0);
        acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(v0));
        i += 8;
    }
    let mut total = hsum_epi64(_mm512_add_epi64(acc0, acc1));
    while i < len {
        let w = *src.get_unchecked(i);
        *dst.get_unchecked_mut(i) = w;
        total += u64::from(w.count_ones());
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2")]
unsafe fn popcount_words_avx512(src: &[u64]) -> u64 {
    use std::arch::x86_64::{
        _mm512_add_epi64, _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_setzero_si512,
    };
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let len = src.len();
    let mut i = 0;
    while i + 16 <= len {
        let v0 = _mm512_loadu_si512(src.as_ptr().add(i).cast());
        let v1 = _mm512_loadu_si512(src.as_ptr().add(i + 8).cast());
        acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(v0));
        acc1 = _mm512_add_epi64(acc1, _mm512_popcnt_epi64(v1));
        i += 16;
    }
    while i + 8 <= len {
        let v0 = _mm512_loadu_si512(src.as_ptr().add(i).cast());
        acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(v0));
        i += 8;
    }
    let mut total = hsum_epi64(_mm512_add_epi64(acc0, acc1));
    while i < len {
        total += u64::from(src.get_unchecked(i).count_ones());
        i += 1;
    }
    total
}

/// Accumulate all upper-triangular pairwise Hamming distances `counts[i * blocks + j]`
/// (`i < j`) for a tile buffer of `blocks` rows laid out at stride `tile` with active
/// length `len`. Returns `true` if a specialized 4x4 SIMD kernel ran.
pub(crate) fn accumulate_tile_pairs(
    buffer: &[u64],
    blocks: usize,
    tile: usize,
    len: usize,
    counts: &mut [u64],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    match X86_DISPATCH.level() {
        X86Level::Avx512 => {
            assert!(buffer.len() >= blocks * tile && len <= tile);
            assert!(counts.len() >= blocks * blocks);
            // SAFETY: feature detection checked by `X86_DISPATCH.level()`; bounds checked above.
            unsafe {
                accumulate_tile_pairs_avx512(buffer, blocks, tile, len, counts);
            }
            return true;
        }
        X86Level::Avx2 => {
            assert!(buffer.len() >= blocks * tile && len <= tile);
            assert!(counts.len() >= blocks * blocks);
            // SAFETY: AVX2 checked by `X86_DISPATCH.level()`; bounds checked above.
            unsafe {
                accumulate_tile_pairs_avx2(buffer, blocks, tile, len, counts);
            }
            return true;
        }
        X86Level::Portable => {}
    }
    #[cfg(target_arch = "aarch64")]
    {
        assert!(blocks.checked_mul(tile).is_some_and(|n| buffer.len() >= n) && len <= tile);
        assert!(blocks
            .checked_mul(blocks)
            .is_some_and(|n| counts.len() >= n));
        assert!((len as u128) * 64 <= u128::from(u64::MAX));
        // SAFETY: NEON is mandatory on AArch64; buffer layout, counts capacity, and
        // total bit-count bounds are asserted above.
        unsafe {
            arm::accumulate_tile_pairs_neon(buffer, blocks, tile, len, counts);
        }
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (buffer, blocks, tile, len, counts);
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_lines)] // Keep the vector and tail counts for each pair together.
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2")]
unsafe fn accumulate_tile_pairs_avx512(
    buffer: &[u64],
    blocks: usize,
    tile: usize,
    len: usize,
    counts: &mut [u64],
) {
    use std::arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_setzero_si512,
        _mm512_xor_si512,
    };

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn hsum(v: __m512i) -> u64 {
        hsum_epi64(v)
    }

    let vec_end = len & !7;
    let base_ptr = buffer.as_ptr();

    let mut i = 0;
    while i + 4 <= blocks {
        let a0 = base_ptr.add(i * tile);
        let a1 = base_ptr.add((i + 1) * tile);
        let a2 = base_ptr.add((i + 2) * tile);
        let a3 = base_ptr.add((i + 3) * tile);

        // 6 internal pairs within rows i..i+4.
        {
            let mut d01 = _mm512_setzero_si512();
            let mut d02 = _mm512_setzero_si512();
            let mut d03 = _mm512_setzero_si512();
            let mut d12 = _mm512_setzero_si512();
            let mut d13 = _mm512_setzero_si512();
            let mut d23 = _mm512_setzero_si512();
            let mut k = 0;
            while k < vec_end {
                let x0 = _mm512_loadu_si512(a0.add(k).cast());
                let x1 = _mm512_loadu_si512(a1.add(k).cast());
                let x2 = _mm512_loadu_si512(a2.add(k).cast());
                let x3 = _mm512_loadu_si512(a3.add(k).cast());
                d01 = _mm512_add_epi64(d01, _mm512_popcnt_epi64(_mm512_xor_si512(x0, x1)));
                d02 = _mm512_add_epi64(d02, _mm512_popcnt_epi64(_mm512_xor_si512(x0, x2)));
                d03 = _mm512_add_epi64(d03, _mm512_popcnt_epi64(_mm512_xor_si512(x0, x3)));
                d12 = _mm512_add_epi64(d12, _mm512_popcnt_epi64(_mm512_xor_si512(x1, x2)));
                d13 = _mm512_add_epi64(d13, _mm512_popcnt_epi64(_mm512_xor_si512(x1, x3)));
                d23 = _mm512_add_epi64(d23, _mm512_popcnt_epi64(_mm512_xor_si512(x2, x3)));
                k += 8;
            }
            let mut t01 = hsum(d01);
            let mut t02 = hsum(d02);
            let mut t03 = hsum(d03);
            let mut t12 = hsum(d12);
            let mut t13 = hsum(d13);
            let mut t23 = hsum(d23);
            for w in vec_end..len {
                let x0 = *a0.add(w);
                let x1 = *a1.add(w);
                let x2 = *a2.add(w);
                let x3 = *a3.add(w);
                t01 += u64::from((x0 ^ x1).count_ones());
                t02 += u64::from((x0 ^ x2).count_ones());
                t03 += u64::from((x0 ^ x3).count_ones());
                t12 += u64::from((x1 ^ x2).count_ones());
                t13 += u64::from((x1 ^ x3).count_ones());
                t23 += u64::from((x2 ^ x3).count_ones());
            }
            counts[i * blocks + (i + 1)] += t01;
            counts[i * blocks + (i + 2)] += t02;
            counts[i * blocks + (i + 3)] += t03;
            counts[(i + 1) * blocks + (i + 2)] += t12;
            counts[(i + 1) * blocks + (i + 3)] += t13;
            counts[(i + 2) * blocks + (i + 3)] += t23;
        }

        // 4x4 outer tiles: 8 loads for 16 XOR-popcounts, 24 ZMM registers total.
        let mut j = i + 4;
        while j + 4 <= blocks {
            let b0 = base_ptr.add(j * tile);
            let b1 = base_ptr.add((j + 1) * tile);
            let b2 = base_ptr.add((j + 2) * tile);
            let b3 = base_ptr.add((j + 3) * tile);
            let mut acc = [[_mm512_setzero_si512(); 4]; 4];
            let mut k = 0;
            while k < vec_end {
                let x0 = _mm512_loadu_si512(a0.add(k).cast());
                let x1 = _mm512_loadu_si512(a1.add(k).cast());
                let x2 = _mm512_loadu_si512(a2.add(k).cast());
                let x3 = _mm512_loadu_si512(a3.add(k).cast());
                let y0 = _mm512_loadu_si512(b0.add(k).cast());
                let y1 = _mm512_loadu_si512(b1.add(k).cast());
                let y2 = _mm512_loadu_si512(b2.add(k).cast());
                let y3 = _mm512_loadu_si512(b3.add(k).cast());
                let xs = [x0, x1, x2, x3];
                let ys = [y0, y1, y2, y3];
                for r in 0..4 {
                    for c in 0..4 {
                        acc[r][c] = _mm512_add_epi64(
                            acc[r][c],
                            _mm512_popcnt_epi64(_mm512_xor_si512(xs[r], ys[c])),
                        );
                    }
                }
                k += 8;
            }
            for r in 0..4 {
                let ar = base_ptr.add((i + r) * tile);
                for c in 0..4 {
                    let bc = base_ptr.add((j + c) * tile);
                    let mut sum = hsum(acc[r][c]);
                    for w in vec_end..len {
                        sum += u64::from((*ar.add(w) ^ *bc.add(w)).count_ones());
                    }
                    counts[(i + r) * blocks + (j + c)] += sum;
                }
            }
            j += 4;
        }
        // Remaining columns j..blocks against rows i..i+4.
        while j < blocks {
            let bj = base_ptr.add(j * tile);
            let mut acc = [_mm512_setzero_si512(); 4];
            let mut k = 0;
            while k < vec_end {
                let y = _mm512_loadu_si512(bj.add(k).cast());
                acc[0] = _mm512_add_epi64(
                    acc[0],
                    _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512(a0.add(k).cast()), y)),
                );
                acc[1] = _mm512_add_epi64(
                    acc[1],
                    _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512(a1.add(k).cast()), y)),
                );
                acc[2] = _mm512_add_epi64(
                    acc[2],
                    _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512(a2.add(k).cast()), y)),
                );
                acc[3] = _mm512_add_epi64(
                    acc[3],
                    _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512(a3.add(k).cast()), y)),
                );
                k += 8;
            }
            for r in 0..4 {
                let ar = base_ptr.add((i + r) * tile);
                let mut sum = hsum(acc[r]);
                for w in vec_end..len {
                    sum += u64::from((*ar.add(w) ^ *bj.add(w)).count_ones());
                }
                counts[(i + r) * blocks + j] += sum;
            }
            j += 1;
        }
        i += 4;
    }

    // Remaining rows i..blocks (< 4).
    while i + 1 < blocks {
        let ai = base_ptr.add(i * tile);
        for j in i + 1..blocks {
            let bj = base_ptr.add(j * tile);
            let mut acc = _mm512_setzero_si512();
            let mut k = 0;
            while k < vec_end {
                let x = _mm512_loadu_si512(ai.add(k).cast());
                let y = _mm512_loadu_si512(bj.add(k).cast());
                acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(x, y)));
                k += 8;
            }
            let mut sum = hsum(acc);
            for w in vec_end..len {
                sum += u64::from((*ai.add(w) ^ *bj.add(w)).count_ones());
            }
            counts[i * blocks + j] += sum;
        }
        i += 1;
    }
}

/// AVX2 copy and popcount, eight vectors per carry-save step.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_and_popcount_avx2(src: &[u64], dst: &mut [u64]) -> u64 {
    use crate::avx2_popcount::{sum_lanes, CarrySaveCount, NibbleCount};
    use std::arch::x86_64::{_mm256_add_epi64, _mm256_loadu_si256, _mm256_storeu_si256};
    let count = NibbleCount::new();
    let mut blocks = CarrySaveCount::new();
    let (src_blocks, src_tail) = src.as_chunks::<32>();
    let (dst_blocks, dst_tail) = dst.as_chunks_mut::<32>();
    for (from, to) in src_blocks.iter().zip(dst_blocks) {
        let copy = |k: usize| {
            // SAFETY: both arrays hold eight unaligned vectors of four words,
            // and `k < 8`.
            unsafe {
                let v = _mm256_loadu_si256(from.as_ptr().add(4 * k).cast());
                _mm256_storeu_si256(to.as_mut_ptr().add(4 * k).cast(), v);
                v
            }
        };
        blocks.add_eight(copy, count);
    }
    let mut total = blocks.lanes(count);
    let (src_vectors, src_tail) = src_tail.as_chunks::<4>();
    let (dst_vectors, dst_tail) = dst_tail.as_chunks_mut::<4>();
    for (from, to) in src_vectors.iter().zip(dst_vectors) {
        // SAFETY: both arrays hold the four words of one unaligned vector.
        let v = unsafe {
            let v = _mm256_loadu_si256(from.as_ptr().cast());
            _mm256_storeu_si256(to.as_mut_ptr().cast(), v);
            v
        };
        total = _mm256_add_epi64(total, count.lanes(v));
    }
    dst_tail.copy_from_slice(src_tail);
    sum_lanes(total)
        + src_tail
            .iter()
            .map(|w| u64::from(w.count_ones()))
            .sum::<u64>()
}

/// AVX2 popcount, eight vectors per carry-save step.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn popcount_words_avx2(src: &[u64]) -> u64 {
    use crate::avx2_popcount::{sum_lanes, CarrySaveCount, NibbleCount};
    use std::arch::x86_64::{_mm256_add_epi64, _mm256_loadu_si256};
    let count = NibbleCount::new();
    let mut blocks = CarrySaveCount::new();
    let (src_blocks, src_tail) = src.as_chunks::<32>();
    for from in src_blocks {
        // SAFETY: the array holds eight unaligned vectors of four words, and `k < 8`.
        let load = |k: usize| unsafe { _mm256_loadu_si256(from.as_ptr().add(4 * k).cast()) };
        blocks.add_eight(load, count);
    }
    let mut total = blocks.lanes(count);
    let (src_vectors, src_tail) = src_tail.as_chunks::<4>();
    for from in src_vectors {
        // SAFETY: the array holds the four words of one unaligned vector.
        let v = unsafe { _mm256_loadu_si256(from.as_ptr().cast()) };
        total = _mm256_add_epi64(total, count.lanes(v));
    }
    sum_lanes(total)
        + src_tail
            .iter()
            .map(|w| u64::from(w.count_ones()))
            .sum::<u64>()
}

/// AVX2 tiled pairwise XOR-popcount: processes 2x2 outer tiles with shared loads
/// and 31-vector byte-accumulated `vpshufb` popcounts (fits in 16 YMM registers).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_lines)]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_tile_pairs_avx2(
    buffer: &[u64],
    blocks: usize,
    tile: usize,
    len: usize,
    counts: &mut [u64],
) {
    use crate::avx2_popcount::{sum_lanes, widen, NibbleCount, BYTE_BATCH};
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_add_epi8, _mm256_loadu_si256, _mm256_setzero_si256,
        _mm256_xor_si256,
    };

    let count = NibbleCount::new();
    let zero = _mm256_setzero_si256();
    let vec_end = len & !3;
    let base_ptr = buffer.as_ptr();

    let mut i = 0;
    while i + 2 <= blocks {
        // SAFETY: `i + 1 < blocks` and `buffer.len() >= blocks * tile`, `len <= tile`.
        unsafe {
            let a0 = base_ptr.add(i * tile);
            let a1 = base_ptr.add((i + 1) * tile);

            // Internal pair (i, i+1)
            let mut tot01 = zero;
            let mut k = 0;
            while k < vec_end {
                let end = (k + 4 * BYTE_BATCH).min(vec_end);
                let mut acc = zero;
                while k < end {
                    let x0 = _mm256_loadu_si256(a0.add(k).cast());
                    let x1 = _mm256_loadu_si256(a1.add(k).cast());
                    acc = _mm256_add_epi8(acc, count.bytes(_mm256_xor_si256(x0, x1)));
                    k += 4;
                }
                tot01 = _mm256_add_epi64(tot01, widen(acc));
            }
            let mut s01 = sum_lanes(tot01);
            for w in vec_end..len {
                s01 += u64::from((*a0.add(w) ^ *a1.add(w)).count_ones());
            }
            counts[i * blocks + (i + 1)] += s01;

            // 2x2 outer tiles: 4 loads for 4 XOR-popcounts.
            let mut j = i + 2;
            while j + 2 <= blocks {
                let b0 = base_ptr.add(j * tile);
                let b1 = base_ptr.add((j + 1) * tile);
                let mut t00 = zero;
                let mut t01 = zero;
                let mut t10 = zero;
                let mut t11 = zero;
                let mut k = 0;
                while k < vec_end {
                    let end = (k + 4 * BYTE_BATCH).min(vec_end);
                    let mut c00 = zero;
                    let mut c01 = zero;
                    let mut c10 = zero;
                    let mut c11 = zero;
                    while k < end {
                        let x0 = _mm256_loadu_si256(a0.add(k).cast());
                        let x1 = _mm256_loadu_si256(a1.add(k).cast());
                        let y0 = _mm256_loadu_si256(b0.add(k).cast());
                        let y1 = _mm256_loadu_si256(b1.add(k).cast());
                        c00 = _mm256_add_epi8(c00, count.bytes(_mm256_xor_si256(x0, y0)));
                        c01 = _mm256_add_epi8(c01, count.bytes(_mm256_xor_si256(x0, y1)));
                        c10 = _mm256_add_epi8(c10, count.bytes(_mm256_xor_si256(x1, y0)));
                        c11 = _mm256_add_epi8(c11, count.bytes(_mm256_xor_si256(x1, y1)));
                        k += 4;
                    }
                    t00 = _mm256_add_epi64(t00, widen(c00));
                    t01 = _mm256_add_epi64(t01, widen(c01));
                    t10 = _mm256_add_epi64(t10, widen(c10));
                    t11 = _mm256_add_epi64(t11, widen(c11));
                }
                let mut s00 = sum_lanes(t00);
                let mut s01 = sum_lanes(t01);
                let mut s10 = sum_lanes(t10);
                let mut s11 = sum_lanes(t11);
                for w in vec_end..len {
                    let x0 = *a0.add(w);
                    let x1 = *a1.add(w);
                    let y0 = *b0.add(w);
                    let y1 = *b1.add(w);
                    s00 += u64::from((x0 ^ y0).count_ones());
                    s01 += u64::from((x0 ^ y1).count_ones());
                    s10 += u64::from((x1 ^ y0).count_ones());
                    s11 += u64::from((x1 ^ y1).count_ones());
                }
                counts[i * blocks + j] += s00;
                counts[i * blocks + (j + 1)] += s01;
                counts[(i + 1) * blocks + j] += s10;
                counts[(i + 1) * blocks + (j + 1)] += s11;
                j += 2;
            }
            if j < blocks {
                let bj = base_ptr.add(j * tile);
                let mut t0 = zero;
                let mut t1 = zero;
                let mut k = 0;
                while k < vec_end {
                    let end = (k + 4 * BYTE_BATCH).min(vec_end);
                    let mut c0 = zero;
                    let mut c1 = zero;
                    while k < end {
                        let y = _mm256_loadu_si256(bj.add(k).cast());
                        let x0 = _mm256_loadu_si256(a0.add(k).cast());
                        let x1 = _mm256_loadu_si256(a1.add(k).cast());
                        c0 = _mm256_add_epi8(c0, count.bytes(_mm256_xor_si256(x0, y)));
                        c1 = _mm256_add_epi8(c1, count.bytes(_mm256_xor_si256(x1, y)));
                        k += 4;
                    }
                    t0 = _mm256_add_epi64(t0, widen(c0));
                    t1 = _mm256_add_epi64(t1, widen(c1));
                }
                let mut s0 = sum_lanes(t0);
                let mut s1 = sum_lanes(t1);
                for w in vec_end..len {
                    let y = *bj.add(w);
                    s0 += u64::from((*a0.add(w) ^ y).count_ones());
                    s1 += u64::from((*a1.add(w) ^ y).count_ones());
                }
                counts[i * blocks + j] += s0;
                counts[(i + 1) * blocks + j] += s1;
            }
        }
        i += 2;
    }
}

pub(crate) fn xor_popcount_four(a: &[u64], partners: [&[u64]; 4]) -> [u64; 4] {
    assert!(partners.iter().all(|b| b.len() == a.len()));
    assert!((a.len() as u128) * 64 <= u128::from(u64::MAX));
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64. Lengths and accumulator bounds
        // are checked above; the kernel loads two words only when both exist.
        unsafe { arm::xor_four_neon(a, partners) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if let Some(result) = xor_many_x86(a, partners) {
            return result;
        }
        std::array::from_fn(|j| {
            a.iter()
                .zip(partners[j])
                .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
                .sum()
        })
    }
}

#[cfg(target_arch = "aarch64")]
mod arm;

#[cfg(target_arch = "x86_64")]
pub(crate) fn xor_popcount_one_x86(a: &[u64], b: &[u64]) -> Option<u64> {
    // The public integer wrapper checks the same length and accumulator bounds.
    xor_many_x86(a, [b]).map(|result| result[0])
}

#[cfg(target_arch = "x86_64")]
fn xor_many_x86<const R: usize>(a: &[u64], partners: [&[u64]; R]) -> Option<[u64; R]> {
    assert!(partners.iter().all(|b| b.len() == a.len()));
    assert!((a.len() as u128) * 64 <= u128::from(u64::MAX));
    // SAFETY: feature detection gates each kernel; shape and bounds checked above.
    unsafe {
        match X86_DISPATCH.level() {
            X86Level::Avx512 => return Some(xor_many_avx512(a, partners)),
            X86Level::Avx2 => return Some(xor_many_avx2(a, partners)),
            X86Level::Portable => {}
        }
    }
    None
}

/// The four-way kernel shares each source load across all partners. AVX512
/// counts directly into u64 lanes; AVX2 uses two nibble lookups per byte.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn xor_many_avx512<const R: usize>(a: &[u64], partners: [&[u64]; R]) -> [u64; R] {
    use std::arch::x86_64::{
        _mm512_add_epi64, _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_setzero_si512,
        _mm512_storeu_si512, _mm512_xor_si512,
    };
    let mut acc = [_mm512_setzero_si512(); R];
    let mut i = 0;
    while i + 8 <= a.len() {
        let x = _mm512_loadu_si512(a.as_ptr().add(i).cast());
        for j in 0..R {
            let y = _mm512_loadu_si512(partners[j].as_ptr().add(i).cast());
            acc[j] = _mm512_add_epi64(acc[j], _mm512_popcnt_epi64(_mm512_xor_si512(x, y)));
        }
        i += 8;
    }
    let mut result = [0u64; R];
    for j in 0..R {
        // Each partial lane is nonnegative and at most the checked total bound.
        let mut lanes = [0u64; 8];
        _mm512_storeu_si512(lanes.as_mut_ptr().cast(), acc[j]);
        result[j] = lanes.into_iter().sum();
        for k in i..a.len() {
            result[j] += u64::from((a[k] ^ partners[j][k]).count_ones());
        }
    }
    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_many_avx2<const R: usize>(a: &[u64], partners: [&[u64]; R]) -> [u64; R] {
    use crate::avx2_popcount::{sum_lanes, widen, NibbleCount, BYTE_BATCH};
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_add_epi8, _mm256_loadu_si256, _mm256_setzero_si256,
        _mm256_xor_si256,
    };
    let count = NibbleCount::new();
    let zero = _mm256_setzero_si256();
    let mut totals = [zero; R];
    let mut i = 0;
    while i + 4 <= a.len() {
        let end = i + ((a.len() - i) / 4).min(BYTE_BATCH) * 4;
        let mut acc = [zero; R];
        while i < end {
            let x = _mm256_loadu_si256(a.as_ptr().add(i).cast());
            for j in 0..R {
                let y = _mm256_loadu_si256(partners[j].as_ptr().add(i).cast());
                acc[j] = _mm256_add_epi8(acc[j], count.bytes(_mm256_xor_si256(x, y)));
            }
            i += 4;
        }
        for j in 0..R {
            totals[j] = _mm256_add_epi64(totals[j], widen(acc[j]));
        }
    }
    let mut result = [0u64; R];
    for j in 0..R {
        result[j] = sum_lanes(totals[j]);
        for k in i..a.len() {
            result[j] += u64::from((a[k] ^ partners[j][k]).count_ones());
        }
    }
    result
}

#[cfg(test)]
mod tests;
