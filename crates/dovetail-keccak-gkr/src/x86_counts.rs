// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked row kernels for the prime bridge. The caller owns the process policy.
//!
//! Provides both single-row (`count`) and 4-row-tiled (`count_batch`) kernels:
//! - AVX-512 (`avx512f,avx512vpopcntdq`): 4x4 row-by-mask register tiling (16 ZMM accumulators,
//!   4x fewer row loads and 4x fewer mask loads, L1D-resident).
//! - AVX2 (`avx2,popcnt`): Harley-Seal CSA popcount (8 YMM vectors per `vpshufb`) tiled across
//!   2 masks per row pass.

use core::arch::x86_64::{
    __m256i, _mm256_add_epi64, _mm256_add_epi8, _mm256_and_si256, _mm256_loadu_si256,
    _mm256_or_si256, _mm256_sad_epu8, _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_slli_epi64, _mm256_srli_epi16, _mm256_storeu_si256,
    _mm256_xor_si256, _mm512_add_epi64, _mm512_and_si512, _mm512_loadu_si512, _mm512_popcnt_epi64,
    _mm512_reduce_add_epi64, _mm512_setzero_si512,
};

type SingleFn = unsafe fn(&[u64], &[u64], &mut [u32]);
type BatchFn = unsafe fn(&[u64], usize, &[u64], &mut [u32], usize);

/// A row function whose CPU requirements have already been checked.
#[derive(Clone, Copy)]
pub struct RowCounter {
    single: SingleFn,
    batch: Option<BatchFn>,
}

impl RowCounter {
    /// Use the caller's ordinary row loop.
    #[must_use]
    #[inline]
    pub fn portable(count: fn(&[u64], &[u64], &mut [u32])) -> Self {
        Self {
            single: count,
            batch: None,
        }
    }

    /// Scalar population counts.
    #[must_use]
    #[inline]
    pub fn popcnt() -> Option<Self> {
        std::arch::is_x86_feature_detected!("popcnt").then_some(Self {
            single: popcnt,
            batch: None,
        })
    }

    /// AVX2 Harley-Seal CSA popcount, tiled across masks.
    #[must_use]
    #[inline]
    pub fn avx2() -> Option<Self> {
        (std::arch::is_x86_feature_detected!("popcnt")
            && std::arch::is_x86_feature_detected!("avx2"))
        .then_some(Self {
            single: avx2,
            batch: Some(avx2_batch),
        })
    }

    /// AVX-512 `vpopcntdq`, 4x4 row-by-mask register tiled.
    #[must_use]
    #[inline]
    pub fn avx512() -> Option<Self> {
        (std::arch::is_x86_feature_detected!("popcnt")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vpopcntdq"))
        .then_some(Self {
            single: avx512,
            batch: Some(avx512_batch),
        })
    }

    /// Count the set bits shared with each successive row-sized mask.
    ///
    /// # Panics
    /// The row must be nonempty and at most `2^18` words, the bridge limit: a count fits `u32`.
    #[inline]
    pub fn count(self, row: &[u64], masks: &[u64], out: &mut [u32]) {
        assert!((1..=(1 << 18)).contains(&row.len()));
        // SAFETY: only the checked constructors or a safe function can supply this pointer.
        unsafe { (self.single)(row, masks, out) }
    }

    /// Count a batch of contiguous rows (`rows.len() == num_rows * row_words`) against
    /// `num_masks` row-sized masks into `out` (`num_rows * num_masks`).
    ///
    /// # Panics
    /// `row_words` must be in `1..=(1 << 18)` and slice lengths must match `num_rows` and `num_masks`.
    #[inline]
    pub fn count_batch(
        self,
        rows: &[u64],
        row_words: usize,
        masks: &[u64],
        out: &mut [u32],
        num_masks: usize,
    ) {
        assert!((1..=(1 << 18)).contains(&row_words));
        assert!(rows.len().is_multiple_of(row_words));
        let num_rows = rows.len() / row_words;
        assert_eq!(out.len(), num_rows * num_masks);
        assert!(masks.len() >= num_masks * row_words);
        if num_rows == 0 || num_masks == 0 {
            return;
        }
        if let Some(batch) = self.batch {
            // SAFETY: constructors verified CPU features; lengths verified above.
            unsafe { batch(rows, row_words, masks, out, num_masks) };
            return;
        }
        for (row, dst) in rows
            .chunks_exact(row_words)
            .zip(out.chunks_exact_mut(num_masks))
        {
            self.count(row, masks, dst);
        }
    }
}

#[inline]
#[target_feature(enable = "popcnt")]
unsafe fn popcnt(row: &[u64], masks: &[u64], out: &mut [u32]) {
    for (count, mask) in out.iter_mut().zip(masks.chunks_exact(row.len())) {
        let mut sum = 0;
        for (&bits, &selected) in row.iter().zip(mask) {
            sum += (bits & selected).count_ones();
        }
        *count = sum;
    }
}

#[inline]
#[allow(clippy::many_single_char_names)]
#[target_feature(enable = "avx2")]
unsafe fn csa(a: __m256i, b: __m256i, c: __m256i) -> (__m256i, __m256i) {
    let u = _mm256_xor_si256(a, b);
    let l = _mm256_xor_si256(u, c);
    let h = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    (h, l)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn popcnt_256(v: __m256i, lookup: __m256i, nibble: __m256i, zero: __m256i) -> __m256i {
    let lo = _mm256_and_si256(v, nibble);
    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), nibble);
    let cnt = _mm256_add_epi8(
        _mm256_shuffle_epi8(lookup, lo),
        _mm256_shuffle_epi8(lookup, hi),
    );
    _mm256_sad_epu8(cnt, zero)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_u64x4(v: __m256i) -> u32 {
    let mut lanes = [0u64; 4];
    // SAFETY: unaligned store covers the four local words.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v) };
    lanes.into_iter().sum::<u64>() as u32
}

#[inline]
#[allow(clippy::too_many_lines)]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn avx2_pair(row: &[u64], m0: &[u64], m1: &[u64]) -> (u32, u32) {
    let lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let nibble = _mm256_set1_epi8(15);
    let zero = _mm256_setzero_si256();
    let (blocks, tail) = row.as_chunks::<4>();
    let (s0, t0) = m0.as_chunks::<4>();
    let (s1, t1) = m1.as_chunks::<4>();

    let mut total0 = zero;
    let mut ones0 = zero;
    let mut twos0 = zero;
    let mut fours0 = zero;
    let mut total1 = zero;
    let mut ones1 = zero;
    let mut twos1 = zero;
    let mut fours1 = zero;

    let mut i = 0;
    while i + 8 <= blocks.len() {
        // SAFETY: `i + 8 <= blocks.len()`; slices `s0`, `s1` match `blocks.len()`.
        unsafe {
            let load_and = |k: usize| {
                let r = _mm256_loadu_si256(blocks.get_unchecked(i + k).as_ptr().cast());
                let v0 = _mm256_and_si256(
                    r,
                    _mm256_loadu_si256(s0.get_unchecked(i + k).as_ptr().cast()),
                );
                let v1 = _mm256_and_si256(
                    r,
                    _mm256_loadu_si256(s1.get_unchecked(i + k).as_ptr().cast()),
                );
                (v0, v1)
            };
            let (a0, b0) = load_and(0);
            let (a1, b1) = load_and(1);
            let (ta0, l0) = csa(ones0, a0, a1);
            ones0 = l0;
            let (tb0, l1) = csa(ones1, b0, b1);
            ones1 = l1;

            let (a2, b2) = load_and(2);
            let (a3, b3) = load_and(3);
            let (ta1, l0) = csa(ones0, a2, a3);
            ones0 = l0;
            let (tb1, l1) = csa(ones1, b2, b3);
            ones1 = l1;
            let (fa0, nt0) = csa(twos0, ta0, ta1);
            twos0 = nt0;
            let (fb0, nt1) = csa(twos1, tb0, tb1);
            twos1 = nt1;

            let (a4, b4) = load_and(4);
            let (a5, b5) = load_and(5);
            let (ta2, l0) = csa(ones0, a4, a5);
            ones0 = l0;
            let (tb2, l1) = csa(ones1, b4, b5);
            ones1 = l1;

            let (a6, b6) = load_and(6);
            let (a7, b7) = load_and(7);
            let (ta3, l0) = csa(ones0, a6, a7);
            ones0 = l0;
            let (tb3, l1) = csa(ones1, b6, b7);
            ones1 = l1;
            let (fa1, nt0) = csa(twos0, ta2, ta3);
            twos0 = nt0;
            let (fb1, nt1) = csa(twos1, tb2, tb3);
            twos1 = nt1;

            let (eights0, nf0) = csa(fours0, fa0, fa1);
            fours0 = nf0;
            let (eights1, nf1) = csa(fours1, fb0, fb1);
            fours1 = nf1;

            total0 = _mm256_add_epi64(total0, popcnt_256(eights0, lookup, nibble, zero));
            total1 = _mm256_add_epi64(total1, popcnt_256(eights1, lookup, nibble, zero));
        }
        i += 8;
    }

    total0 = _mm256_slli_epi64::<3>(total0);
    total0 = _mm256_add_epi64(
        total0,
        _mm256_slli_epi64::<2>(popcnt_256(fours0, lookup, nibble, zero)),
    );
    total0 = _mm256_add_epi64(
        total0,
        _mm256_slli_epi64::<1>(popcnt_256(twos0, lookup, nibble, zero)),
    );
    total0 = _mm256_add_epi64(total0, popcnt_256(ones0, lookup, nibble, zero));

    total1 = _mm256_slli_epi64::<3>(total1);
    total1 = _mm256_add_epi64(
        total1,
        _mm256_slli_epi64::<2>(popcnt_256(fours1, lookup, nibble, zero)),
    );
    total1 = _mm256_add_epi64(
        total1,
        _mm256_slli_epi64::<1>(popcnt_256(twos1, lookup, nibble, zero)),
    );
    total1 = _mm256_add_epi64(total1, popcnt_256(ones1, lookup, nibble, zero));

    while i < blocks.len() {
        // SAFETY: `i < blocks.len()`.
        unsafe {
            let r = _mm256_loadu_si256(blocks.get_unchecked(i).as_ptr().cast());
            let v0 = _mm256_and_si256(r, _mm256_loadu_si256(s0.get_unchecked(i).as_ptr().cast()));
            let v1 = _mm256_and_si256(r, _mm256_loadu_si256(s1.get_unchecked(i).as_ptr().cast()));
            total0 = _mm256_add_epi64(total0, popcnt_256(v0, lookup, nibble, zero));
            total1 = _mm256_add_epi64(total1, popcnt_256(v1, lookup, nibble, zero));
        }
        i += 1;
    }

    let mut c0 = hsum_u64x4(total0);
    let mut c1 = hsum_u64x4(total1);
    for ((&bits, &a), &b) in tail.iter().zip(t0).zip(t1) {
        c0 += (bits & a).count_ones();
        c1 += (bits & b).count_ones();
    }
    (c0, c1)
}

#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn avx2_single(row: &[u64], mask: &[u64]) -> u32 {
    let lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let nibble = _mm256_set1_epi8(15);
    let zero = _mm256_setzero_si256();
    let (blocks, tail) = row.as_chunks::<4>();
    let (selectors, rest) = mask.as_chunks::<4>();
    let mut total = zero;
    let mut ones = zero;
    let mut twos = zero;
    let mut fours = zero;
    let mut i = 0;
    while i + 8 <= blocks.len() {
        // SAFETY: `i + 8 <= blocks.len()`.
        unsafe {
            let load_and = |k: usize| {
                _mm256_and_si256(
                    _mm256_loadu_si256(blocks.get_unchecked(i + k).as_ptr().cast()),
                    _mm256_loadu_si256(selectors.get_unchecked(i + k).as_ptr().cast()),
                )
            };
            let (t0, l) = csa(ones, load_and(0), load_and(1));
            ones = l;
            let (t1, l) = csa(ones, load_and(2), load_and(3));
            ones = l;
            let (f0, nt) = csa(twos, t0, t1);
            twos = nt;
            let (t2, l) = csa(ones, load_and(4), load_and(5));
            ones = l;
            let (t3, l) = csa(ones, load_and(6), load_and(7));
            ones = l;
            let (f1, nt) = csa(twos, t2, t3);
            twos = nt;
            let (eights, nf) = csa(fours, f0, f1);
            fours = nf;
            total = _mm256_add_epi64(total, popcnt_256(eights, lookup, nibble, zero));
        }
        i += 8;
    }
    total = _mm256_slli_epi64::<3>(total);
    total = _mm256_add_epi64(
        total,
        _mm256_slli_epi64::<2>(popcnt_256(fours, lookup, nibble, zero)),
    );
    total = _mm256_add_epi64(
        total,
        _mm256_slli_epi64::<1>(popcnt_256(twos, lookup, nibble, zero)),
    );
    total = _mm256_add_epi64(total, popcnt_256(ones, lookup, nibble, zero));
    while i < blocks.len() {
        // SAFETY: `i < blocks.len()`.
        unsafe {
            let v = _mm256_and_si256(
                _mm256_loadu_si256(blocks.get_unchecked(i).as_ptr().cast()),
                _mm256_loadu_si256(selectors.get_unchecked(i).as_ptr().cast()),
            );
            total = _mm256_add_epi64(total, popcnt_256(v, lookup, nibble, zero));
        }
        i += 1;
    }
    let mut sum = hsum_u64x4(total);
    for (&bits, &selected) in tail.iter().zip(rest) {
        sum += (bits & selected).count_ones();
    }
    sum
}

#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn avx2(row: &[u64], masks: &[u64], out: &mut [u32]) {
    let rw = row.len();
    let num_masks = out.len().min(masks.len() / rw);
    let mut m = 0;
    while m + 2 <= num_masks {
        let (c0, c1) = avx2_pair(
            row,
            &masks[m * rw..(m + 1) * rw],
            &masks[(m + 1) * rw..(m + 2) * rw],
        );
        out[m] = c0;
        out[m + 1] = c1;
        m += 2;
    }
    if m < num_masks {
        out[m] = avx2_single(row, &masks[m * rw..(m + 1) * rw]);
    }
}

#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn avx2_batch(
    rows: &[u64],
    row_words: usize,
    masks: &[u64],
    out: &mut [u32],
    num_masks: usize,
) {
    for (row, dst) in rows
        .chunks_exact(row_words)
        .zip(out.chunks_exact_mut(num_masks))
    {
        avx2(row, masks, dst);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512vpopcntdq,popcnt")]
unsafe fn avx512(row: &[u64], masks: &[u64], out: &mut [u32]) {
    let rw = row.len();
    let num_masks = out.len().min(masks.len() / rw);
    let (blocks, tail) = row.as_chunks::<8>();
    let mut m = 0;
    while m + 4 <= num_masks {
        let (s0, t0) = masks[m * rw..(m + 1) * rw].as_chunks::<8>();
        let (s1, t1) = masks[(m + 1) * rw..(m + 2) * rw].as_chunks::<8>();
        let (s2, t2) = masks[(m + 2) * rw..(m + 3) * rw].as_chunks::<8>();
        let (s3, t3) = masks[(m + 3) * rw..(m + 4) * rw].as_chunks::<8>();
        let mut a0 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();
        for i in 0..blocks.len() {
            // SAFETY: `i < blocks.len()` and each slice has `blocks.len()` 8-word chunks.
            unsafe {
                let r = _mm512_loadu_si512(blocks.get_unchecked(i).as_ptr().cast());
                a0 = _mm512_add_epi64(
                    a0,
                    _mm512_popcnt_epi64(_mm512_and_si512(
                        r,
                        _mm512_loadu_si512(s0.get_unchecked(i).as_ptr().cast()),
                    )),
                );
                a1 = _mm512_add_epi64(
                    a1,
                    _mm512_popcnt_epi64(_mm512_and_si512(
                        r,
                        _mm512_loadu_si512(s1.get_unchecked(i).as_ptr().cast()),
                    )),
                );
                a2 = _mm512_add_epi64(
                    a2,
                    _mm512_popcnt_epi64(_mm512_and_si512(
                        r,
                        _mm512_loadu_si512(s2.get_unchecked(i).as_ptr().cast()),
                    )),
                );
                a3 = _mm512_add_epi64(
                    a3,
                    _mm512_popcnt_epi64(_mm512_and_si512(
                        r,
                        _mm512_loadu_si512(s3.get_unchecked(i).as_ptr().cast()),
                    )),
                );
            }
        }
        let mut c0 = _mm512_reduce_add_epi64(a0).cast_unsigned() as u32;
        let mut c1 = _mm512_reduce_add_epi64(a1).cast_unsigned() as u32;
        let mut c2 = _mm512_reduce_add_epi64(a2).cast_unsigned() as u32;
        let mut c3 = _mm512_reduce_add_epi64(a3).cast_unsigned() as u32;
        for j in 0..tail.len() {
            let b = tail[j];
            c0 += (b & t0[j]).count_ones();
            c1 += (b & t1[j]).count_ones();
            c2 += (b & t2[j]).count_ones();
            c3 += (b & t3[j]).count_ones();
        }
        out[m] = c0;
        out[m + 1] = c1;
        out[m + 2] = c2;
        out[m + 3] = c3;
        m += 4;
    }
    while m < num_masks {
        let (selectors, rest) = masks[m * rw..(m + 1) * rw].as_chunks::<8>();
        let mut sums = _mm512_setzero_si512();
        for (x, y) in blocks.iter().zip(selectors) {
            // SAFETY: each unaligned load reads one complete eight-word array.
            let v = unsafe {
                _mm512_and_si512(
                    _mm512_loadu_si512(x.as_ptr().cast()),
                    _mm512_loadu_si512(y.as_ptr().cast()),
                )
            };
            sums = _mm512_add_epi64(sums, _mm512_popcnt_epi64(v));
        }
        let mut total = _mm512_reduce_add_epi64(sums).cast_unsigned() as u32;
        for (&bits, &selected) in tail.iter().zip(rest) {
            total += (bits & selected).count_ones();
        }
        out[m] = total;
        m += 1;
    }
}

/// 4x4 row-by-mask register-tiled AVX-512 `vpopcntdq` batch kernel (16 ZMM accumulators).
#[inline]
#[target_feature(enable = "avx512f,avx512vpopcntdq,popcnt")]
unsafe fn avx512_batch(
    rows: &[u64],
    row_words: usize,
    masks: &[u64],
    out: &mut [u32],
    num_masks: usize,
) {
    let num_rows = rows.len() / row_words;
    let full_blocks = row_words / 8;
    let tail_start = full_blocks * 8;
    let mut r = 0;
    while r + 4 <= num_rows {
        let r_ptrs = [
            rows[r * row_words..].as_ptr(),
            rows[(r + 1) * row_words..].as_ptr(),
            rows[(r + 2) * row_words..].as_ptr(),
            rows[(r + 3) * row_words..].as_ptr(),
        ];
        let mut m = 0;
        while m + 4 <= num_masks {
            let m_ptrs = [
                masks[m * row_words..].as_ptr(),
                masks[(m + 1) * row_words..].as_ptr(),
                masks[(m + 2) * row_words..].as_ptr(),
                masks[(m + 3) * row_words..].as_ptr(),
            ];
            let mut acc = [[_mm512_setzero_si512(); 4]; 4];
            for blk in 0..full_blocks {
                let off = 8 * blk;
                // SAFETY: `off + 8 <= row_words`; pointers stay within `rows` and `masks`.
                unsafe {
                    let rv = [
                        _mm512_loadu_si512(r_ptrs[0].add(off).cast()),
                        _mm512_loadu_si512(r_ptrs[1].add(off).cast()),
                        _mm512_loadu_si512(r_ptrs[2].add(off).cast()),
                        _mm512_loadu_si512(r_ptrs[3].add(off).cast()),
                    ];
                    let mv = [
                        _mm512_loadu_si512(m_ptrs[0].add(off).cast()),
                        _mm512_loadu_si512(m_ptrs[1].add(off).cast()),
                        _mm512_loadu_si512(m_ptrs[2].add(off).cast()),
                        _mm512_loadu_si512(m_ptrs[3].add(off).cast()),
                    ];
                    for ri in 0..4 {
                        for mi in 0..4 {
                            acc[ri][mi] = _mm512_add_epi64(
                                acc[ri][mi],
                                _mm512_popcnt_epi64(_mm512_and_si512(rv[ri], mv[mi])),
                            );
                        }
                    }
                }
            }
            for ri in 0..4 {
                for mi in 0..4 {
                    let mut total = _mm512_reduce_add_epi64(acc[ri][mi]).cast_unsigned() as u32;
                    for j in tail_start..row_words {
                        // SAFETY: `j < row_words`.
                        unsafe {
                            total += (*r_ptrs[ri].add(j) & *m_ptrs[mi].add(j)).count_ones();
                        }
                    }
                    out[(r + ri) * num_masks + m + mi] = total;
                }
            }
            m += 4;
        }
        if m < num_masks {
            for ri in 0..4 {
                avx512(
                    &rows[(r + ri) * row_words..(r + ri + 1) * row_words],
                    &masks[m * row_words..num_masks * row_words],
                    &mut out[(r + ri) * num_masks + m..(r + ri + 1) * num_masks],
                );
            }
        }
        r += 4;
    }
    while r < num_rows {
        avx512(
            &rows[r * row_words..(r + 1) * row_words],
            &masks[..num_masks * row_words],
            &mut out[r * num_masks..(r + 1) * num_masks],
        );
        r += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_count(row: &[u64], masks: &[u64], out: &mut [u32]) {
        let row_words = row.len();
        for (dst, mask) in out.iter_mut().zip(masks.chunks_exact(row_words)) {
            let mut sum = 0_u32;
            for (&r, &m) in row.iter().zip(mask) {
                sum += (r & m).count_ones();
            }
            *dst = sum;
        }
    }

    #[test]
    fn count_batch_handles_empty_rows_and_zero_masks() {
        let counters: Vec<RowCounter> = [
            Some(RowCounter::portable(scalar_count)),
            RowCounter::popcnt(),
            RowCounter::avx2(),
            RowCounter::avx512(),
        ]
        .into_iter()
        .flatten()
        .collect();
        for counter in counters {
            // Zero rows, positive masks.
            let mut empty_out = Vec::new();
            counter.count_batch(&[], 4, &[1_u64; 12], &mut empty_out, 3);
            // Positive rows, zero masks.
            counter.count_batch(&[0xdead_beef_u64], 1, &[], &mut empty_out, 0);
            // Zero rows, zero masks.
            counter.count_batch(&[], 1, &[], &mut empty_out, 0);
        }
    }

    #[test]
    fn count_batch_matches_scalar_across_rows_and_partial_masks() {
        let counters: Vec<RowCounter> = [
            Some(RowCounter::portable(scalar_count)),
            RowCounter::popcnt(),
            RowCounter::avx2(),
            RowCounter::avx512(),
        ]
        .into_iter()
        .flatten()
        .collect();
        let mut state = 0x71e3_9b4d_10a5_c3f1_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state
        };
        for num_rows in [1_usize, 3, 4, 5, 15, 16, 17] {
            for num_masks in [1_usize, 2, 3, 4, 5, 7, 9] {
                for row_words in [1_usize, 7, 8, 9, 32, 35] {
                    let rows: Vec<u64> = (0..num_rows * row_words).map(|_| next()).collect();
                    let masks: Vec<u64> = (0..num_masks * row_words).map(|_| next()).collect();
                    let mut want = vec![0_u32; num_rows * num_masks];
                    for r in 0..num_rows {
                        for m in 0..num_masks {
                            let mut sum = 0_u32;
                            for w in 0..row_words {
                                sum += (rows[r * row_words + w] & masks[m * row_words + w])
                                    .count_ones();
                            }
                            want[r * num_masks + m] = sum;
                        }
                    }
                    for &counter in &counters {
                        let mut got = vec![0_u32; num_rows * num_masks];
                        counter.count_batch(&rows, row_words, &masks, &mut got, num_masks);
                        assert_eq!(
                            got, want,
                            "rows={num_rows} masks={num_masks} words={row_words}"
                        );
                    }
                }
            }
        }
    }
}
