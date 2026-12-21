// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked row kernels for the prime bridge. The caller owns the process policy.
//!
//! Every function here is `#[inline]`: an optimised build that calls none compiles none, so
//! this module adds nothing to the code of a verifier.

use core::arch::x86_64::{
    _mm256_add_epi64, _mm256_add_epi8, _mm256_and_si256, _mm256_loadu_si256, _mm256_sad_epu8,
    _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_srli_epi16, _mm256_storeu_si256, _mm512_add_epi64, _mm512_and_si512, _mm512_loadu_si512,
    _mm512_popcnt_epi64, _mm512_reduce_add_epi64, _mm512_setzero_si512,
};

/// A row function whose CPU requirements have already been checked.
#[derive(Clone, Copy)]
pub struct RowCounter(unsafe fn(&[u64], &[u64], &mut [u32]));

impl RowCounter {
    /// Use the caller's ordinary row loop.
    #[must_use]
    #[inline]
    pub fn portable(count: fn(&[u64], &[u64], &mut [u32])) -> Self {
        Self(count)
    }

    /// Scalar population counts.
    #[must_use]
    #[inline]
    pub fn popcnt() -> Option<Self> {
        std::arch::is_x86_feature_detected!("popcnt").then_some(Self(popcnt))
    }

    /// Four words at a time, with scalar cleanup.
    #[must_use]
    #[inline]
    pub fn avx2() -> Option<Self> {
        (std::arch::is_x86_feature_detected!("popcnt")
            && std::arch::is_x86_feature_detected!("avx2"))
        .then_some(Self(avx2))
    }

    /// Eight words at a time, with scalar cleanup.
    #[must_use]
    #[inline]
    pub fn avx512() -> Option<Self> {
        (std::arch::is_x86_feature_detected!("popcnt")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vpopcntdq"))
        .then_some(Self(avx512))
    }

    /// Count the set bits shared with each successive row-sized mask.
    ///
    /// # Panics
    /// The row must be nonempty and at most `2^18` words, the bridge limit: a count fits `u32`.
    #[inline]
    pub fn count(self, row: &[u64], masks: &[u64], out: &mut [u32]) {
        assert!((1..=(1 << 18)).contains(&row.len()));
        // SAFETY: only the checked constructors or a safe function can supply this pointer.
        unsafe { (self.0)(row, masks, out) }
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
#[target_feature(enable = "avx2,popcnt")]
unsafe fn avx2(row: &[u64], masks: &[u64], out: &mut [u32]) {
    let lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let nibble = _mm256_set1_epi8(15);
    let zero = _mm256_setzero_si256();
    let (blocks, tail) = row.as_chunks::<4>();
    for (count, mask) in out.iter_mut().zip(masks.chunks_exact(row.len())) {
        let (selectors, rest) = mask.as_chunks::<4>();
        let mut sums = zero;
        for (xs, ys) in blocks.chunks(31).zip(selectors.chunks(31)) {
            // Each byte accumulates at most 31 * 8 = 248.
            let mut bytes = zero;
            for (x, y) in xs.iter().zip(ys) {
                // SAFETY: each unaligned load reads one complete four-word array.
                let v = unsafe {
                    _mm256_and_si256(
                        _mm256_loadu_si256(x.as_ptr().cast()),
                        _mm256_loadu_si256(y.as_ptr().cast()),
                    )
                };
                let lo = _mm256_and_si256(v, nibble);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), nibble);
                let bits = _mm256_add_epi8(
                    _mm256_shuffle_epi8(lookup, lo),
                    _mm256_shuffle_epi8(lookup, hi),
                );
                bytes = _mm256_add_epi8(bytes, bits);
            }
            sums = _mm256_add_epi64(sums, _mm256_sad_epu8(bytes, zero));
        }
        let mut lanes = [0u64; 4];
        // SAFETY: the unaligned store covers exactly the four local words.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sums) };
        let mut total = lanes.into_iter().sum::<u64>() as u32;
        for (&bits, &selected) in tail.iter().zip(rest) {
            total += (bits & selected).count_ones();
        }
        *count = total;
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512vpopcntdq,popcnt")]
unsafe fn avx512(row: &[u64], masks: &[u64], out: &mut [u32]) {
    let (blocks, tail) = row.as_chunks::<8>();
    for (count, mask) in out.iter_mut().zip(masks.chunks_exact(row.len())) {
        let (selectors, rest) = mask.as_chunks::<8>();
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
        let mut total = u32::try_from(_mm512_reduce_add_epi64(sums)).expect("bounded row");
        for (&bits, &selected) in tail.iter().zip(rest) {
            total += (bits & selected).count_ones();
        }
        *count = total;
    }
}
