//! Four Hamming distances with one shared packed row load.

/// Copy `src` into `dst` and return the total bit popcount of `src` in one pass.
pub(crate) fn copy_and_popcount(src: &[u64], dst: &mut [u64]) -> u64 {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: features verified above; equal slice lengths asserted above.
        return unsafe { copy_and_popcount_avx512(src, dst) };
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
    if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: features verified above.
        return unsafe { popcount_words_avx512(src) };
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
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            assert!(buffer.len() >= blocks * tile && len <= tile);
            assert!(counts.len() >= blocks * blocks);
            // SAFETY: feature detection checked above; bounds checked above.
            unsafe {
                accumulate_tile_pairs_avx512(buffer, blocks, tile, len, counts);
            }
            return true;
        }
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
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
        {
            return Some(xor_many_avx512(a, partners));
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return Some(xor_many_avx2(a, partners));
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
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_add_epi8, _mm256_and_si256, _mm256_loadu_si256, _mm256_sad_epu8,
        _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8,
        _mm256_srli_epi16, _mm256_storeu_si256, _mm256_xor_si256,
    };
    let lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let mask = _mm256_set1_epi8(15);
    let zero = _mm256_setzero_si256();
    let mut totals = [zero; R];
    let mut i = 0;
    while i + 4 <= a.len() {
        // 31 vectors keep every byte accumulator at most 31 * 8 = 248.
        let end = i + ((a.len() - i) / 4).min(31) * 4;
        let mut acc = [zero; R];
        while i < end {
            let x = _mm256_loadu_si256(a.as_ptr().add(i).cast());
            for j in 0..R {
                let y = _mm256_loadu_si256(partners[j].as_ptr().add(i).cast());
                let v = _mm256_xor_si256(x, y);
                let lo = _mm256_shuffle_epi8(lookup, _mm256_and_si256(v, mask));
                let hi =
                    _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask));
                acc[j] = _mm256_add_epi8(acc[j], _mm256_add_epi8(lo, hi));
            }
            i += 4;
        }
        for j in 0..R {
            totals[j] = _mm256_add_epi64(totals[j], _mm256_sad_epu8(acc[j], zero));
        }
    }
    let mut result = [0u64; R];
    for j in 0..R {
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), totals[j]);
        result[j] = lanes.into_iter().sum();
        for k in i..a.len() {
            result[j] += u64::from((a[k] ^ partners[j][k]).count_ones());
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use jolt_field::Ring as _;
    #[test]
    fn tile_pair_accumulator_matches_scalar_across_shapes() {
        for blocks in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 13, 17] {
            for len in [0usize, 1, 7, 8, 9, 16, 23, 64, 112] {
                let tile = len.max(8);
                let mut buffer = vec![0u64; blocks * tile];
                for i in 0..blocks {
                    for w in 0..len {
                        buffer[i * tile + w] = ((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                            ^ ((w as u64 + 3).wrapping_mul(0xd134_2543_de82_ef95));
                    }
                }
                let mut expected = vec![0u64; blocks * blocks];
                for i in 0..blocks {
                    for j in i + 1..blocks {
                        let mut d = 0u64;
                        for w in 0..len {
                            d += u64::from(
                                (buffer[i * tile + w] ^ buffer[j * tile + w]).count_ones(),
                            );
                        }
                        expected[i * blocks + j] = d;
                    }
                }
                let mut actual = vec![0u64; blocks * blocks];
                if accumulate_tile_pairs(&buffer, blocks, tile, len, &mut actual) {
                    assert_eq!(actual, expected, "blocks={blocks} len={len}");
                }
            }
        }
    }

    #[test]
    fn four_distances_match_scalar_at_simd_and_reduction_boundaries() {
        for len in [
            0, 1, 2, 3, 4, 7, 8, 9, 61, 62, 63, 64, 65, 123, 124, 125, 247, 248, 249, 257, 1024,
            8193,
        ] {
            for pattern in 0..3 {
                let a: Vec<_> = (0..len)
                    .map(|i| match pattern {
                        0 => 0,
                        1 => u64::MAX,
                        _ => (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                    })
                    .collect();
                let b: [Vec<u64>; 4] = std::array::from_fn(|j| {
                    (0..len)
                        .map(|i| {
                            if pattern == 0 {
                                u64::MAX
                            } else {
                                (i as u64 + j as u64 * 17).wrapping_mul(0xd134_2543_de82_ef95)
                            }
                        })
                        .collect()
                });
                let expected: [u64; 4] = std::array::from_fn(|j| {
                    a.iter()
                        .zip(&b[j])
                        .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
                        .sum()
                });
                assert_eq!(
                    xor_popcount_four(&a, std::array::from_fn(|j| b[j].as_slice())),
                    expected
                );
                #[cfg(target_arch = "x86_64")]
                // SAFETY: each branch detects AVX2 or AVX-512F with VPOPCNTDQ.
                // xor_popcount_four just checked equal lengths and u64 capacity.
                // Unaligned transfers use full groups of four or eight
                // words and matching local arrays. AVX2 widens after at most
                // 31 vectors, keeping each byte lane at or below 248.
                unsafe {
                    if std::arch::is_x86_feature_detected!("avx2") {
                        assert_eq!(
                            xor_many_avx2::<4>(&a, std::array::from_fn(|j| b[j].as_slice())),
                            expected
                        );
                    }
                    if std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
                    {
                        assert_eq!(
                            xor_many_avx512::<4>(&a, std::array::from_fn(|j| b[j].as_slice())),
                            expected
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn copy_and_popcount_matches_scalar_across_lengths() {
        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 320] {
            let src: Vec<u64> = (0..len)
                .map(|i| (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .collect();
            let mut dst = vec![0u64; len];
            let expected: u64 = src.iter().map(|w| u64::from(w.count_ones())).sum();
            assert_eq!(copy_and_popcount(&src, &mut dst), expected, "len={len}");
            assert_eq!(dst, src, "copy mismatch len={len}");
            assert_eq!(popcount_words(&src), expected, "popcount len={len}");
        }
    }

    #[test]
    fn copy_and_popcount_adversarial_and_boundary_lengths() {
        let lengths = [
            0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 61, 62, 63, 64, 65, 119, 120, 121, 247, 248, 249,
            250, 256, 320, 503,
        ];
        for len in lengths {
            let mut patterns: Vec<Vec<u64>> = vec![
                vec![0u64; len],
                vec![u64::MAX; len],
                (0..len)
                    .map(|i| {
                        if i & 1 == 0 {
                            0x5555_5555_5555_5555
                        } else {
                            0xaaaa_aaaa_aaaa_aaaa
                        }
                    })
                    .collect(),
                (0..len)
                    .map(|i| {
                        (i as u64 + 7)
                            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                            .rotate_left(13)
                    })
                    .collect(),
            ];
            if len > 0 {
                let mut one_first = vec![0u64; len];
                one_first[0] = 1;
                patterns.push(one_first);
                let mut one_mid = vec![0u64; len];
                one_mid[len / 2] = 1u64 << 37;
                patterns.push(one_mid);
                let mut one_last = vec![0u64; len];
                one_last[len - 1] = 1u64 << 63;
                patterns.push(one_last);
            }
            for (pat_idx, src) in patterns.iter().enumerate() {
                let mut dst = vec![0xdead_beef_cafe_babe_u64; len];
                let expected: u64 = src.iter().map(|w| u64::from(w.count_ones())).sum();
                assert_eq!(
                    copy_and_popcount(src, &mut dst),
                    expected,
                    "len={len} pat={pat_idx}"
                );
                assert_eq!(dst, *src, "copy mismatch len={len} pat={pat_idx}");
                assert_eq!(
                    popcount_words(src),
                    expected,
                    "popcount len={len} pat={pat_idx}"
                );
            }
        }
    }

    #[test]
    fn copy_and_popcount_worst_case_accumulator_bound() {
        // Exercises exact u8 accumulator bound (31 * 8 = 248 words -> byte lane 248)
        // and exact u16 widening batch bound (32 * 248 = 7,936 words -> u16 lane 63,488)
        // plus immediate neighbors and multi-batch inputs on all-ones data.
        for len in [
            62usize, 63, 247, 248, 249, 250, 7_935, 7_936, 7_937, 7_938, 7_944, 15_872, 16_001,
        ] {
            let src = vec![u64::MAX; len];
            let mut dst = vec![0u64; len];
            let expected = len as u64 * 64;
            assert_eq!(copy_and_popcount(&src, &mut dst), expected, "len={len}");
            assert_eq!(dst, src, "copy mismatch len={len}");
            assert_eq!(popcount_words(&src), expected, "popcount len={len}");
        }
    }

    #[test]
    fn tile_pair_accumulator_adversarial_and_panel_boundaries() {
        let block_counts = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 33, 37];
        let lengths = [
            0usize, 1, 2, 3, 7, 8, 9, 61, 62, 63, 64, 65, 119, 120, 121, 187,
        ];
        for blocks in block_counts {
            for len in lengths {
                let tile = len + 3;
                for pat in 0..5 {
                    let mut buffer = vec![0x5a5a_5a5a_5a5a_5a5a_u64; blocks * tile];
                    for i in 0..blocks {
                        for w in 0..len {
                            buffer[i * tile + w] = match pat {
                                0 => 0,
                                1 => u64::MAX,
                                2 => match i % 4 {
                                    0 => 0x5555_5555_5555_5555,
                                    1 => 0xaaaa_aaaa_aaaa_aaaa,
                                    2 => 0,
                                    _ => u64::MAX,
                                },
                                3 => {
                                    if w == i % len.max(1) {
                                        1u64 << ((i * 11 + w * 7) % 64)
                                    } else {
                                        0
                                    }
                                }
                                _ => {
                                    ((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                                        ^ ((w as u64 + 5).wrapping_mul(0xd134_2543_de82_ef95))
                                            .rotate_left((i % 63) as u32)
                                }
                            };
                        }
                    }
                    // Pre-seed counts to verify accumulation (+=) and preservation of diagonal/lower.
                    let base: Vec<u64> = (0..blocks * blocks).map(|k| (k as u64) * 3 + 1).collect();
                    let mut expected = base.clone();
                    for i in 0..blocks {
                        for j in i + 1..blocks {
                            let mut d = 0u64;
                            for w in 0..len {
                                d += u64::from(
                                    (buffer[i * tile + w] ^ buffer[j * tile + w]).count_ones(),
                                );
                            }
                            expected[i * blocks + j] += d;
                        }
                    }
                    let mut actual = base;
                    let ran = accumulate_tile_pairs(&buffer, blocks, tile, len, &mut actual);
                    #[cfg(target_arch = "aarch64")]
                    assert!(ran, "NEON pair accumulator must run on aarch64");
                    if ran {
                        assert_eq!(
                            actual, expected,
                            "blocks={blocks} len={len} tile={tile} pat={pat}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tile_pair_accumulator_worst_case_accumulator_bound() {
        // 11 blocks = 8 + 3 exercises diag_4, tile_4x4, tile_4x2, tile_4x1, and pair_1x1.
        // Rows {0, 4, 8} are all-zero and all other rows are all-ones, so every helper
        // experiences XOR = u64::MAX on every bit and hits the exact u8 (62 words -> 248)
        // and u16 (132 * 62 = 8,184 words -> 65,472) accumulator bounds.
        let blocks = 11usize;
        for len in [
            62usize, 63, 64, 124, 125, 8_182, 8_183, 8_184, 8_185, 8_186, 8_247, 16_368, 16_369,
        ] {
            let tile = len + 1;
            let mut buffer = vec![0u64; blocks * tile];
            let is_zero = |r: usize| matches!(r, 0 | 4 | 8);
            for r in 0..blocks {
                if !is_zero(r) {
                    buffer[r * tile..r * tile + len].fill(u64::MAX);
                }
            }
            let mut expected = vec![0u64; blocks * blocks];
            for i in 0..blocks {
                for j in i + 1..blocks {
                    expected[i * blocks + j] = if is_zero(i) == is_zero(j) {
                        0
                    } else {
                        len as u64 * 64
                    };
                }
            }
            let mut actual = vec![0u64; blocks * blocks];
            let ran = accumulate_tile_pairs(&buffer, blocks, tile, len, &mut actual);
            #[cfg(target_arch = "aarch64")]
            assert!(ran, "NEON pair accumulator must run on aarch64");
            if ran {
                assert_eq!(actual, expected, "worst-case bound len={len}");
            }
        }
    }
}
