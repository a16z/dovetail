//! AVX2 population counts shared by the Hamming and projection kernels.

use std::arch::x86_64::{
    __m256i, _mm256_add_epi64, _mm256_add_epi8, _mm256_and_si256, _mm256_castsi256_si128,
    _mm256_extracti128_si256, _mm256_or_si256, _mm256_sad_epu8, _mm256_set1_epi8, _mm256_setr_epi8,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_epi64, _mm256_srli_epi16,
    _mm256_xor_si256, _mm_add_epi64, _mm_cvtsi128_si64, _mm_unpackhi_epi64,
};

/// Vectors whose byte counts fit in one `u8` lane: `31 * 8 = 248`.
pub(crate) const BYTE_BATCH: usize = 31;

/// Nibble table and mask for `vpshufb` population counts.
#[derive(Clone, Copy)]
pub(crate) struct NibbleCount {
    table: __m256i,
    mask: __m256i,
}

impl NibbleCount {
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn new() -> Self {
        Self {
            table: _mm256_setr_epi8(
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3,
                2, 3, 3, 4,
            ),
            mask: _mm256_set1_epi8(0x0f),
        }
    }

    /// Set bits of each byte, at most 8. Add at most [`BYTE_BATCH`] results
    /// before widening them with [`widen`].
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn bytes(self, v: __m256i) -> __m256i {
        let lo = _mm256_shuffle_epi8(self.table, _mm256_and_si256(v, self.mask));
        let high = _mm256_and_si256(_mm256_srli_epi16::<4>(v), self.mask);
        _mm256_add_epi8(lo, _mm256_shuffle_epi8(self.table, high))
    }

    /// Set bits of each `u64` lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn lanes(self, v: __m256i) -> __m256i {
        widen(self.bytes(v))
    }
}

/// Sum the eight bytes of each `u64` lane.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn widen(bytes: __m256i) -> __m256i {
    _mm256_sad_epu8(bytes, _mm256_setzero_si256())
}

/// Sum the four `u64` lanes modulo `2^64`.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn sum_lanes(v: __m256i) -> u64 {
    let s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s))).cast_unsigned()
}

/// Full adder on each bit: `a + b + c = 2 * high + low`, returned as `(high, low)`.
#[inline]
#[target_feature(enable = "avx2")]
fn carry_save(a: __m256i, b: __m256i, c: __m256i) -> (__m256i, __m256i) {
    let u = _mm256_xor_si256(a, b);
    let high = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    (high, _mm256_xor_si256(u, c))
}

/// Harley-Seal counter of set bits in groups of eight vectors.
///
/// In each `u64` lane the count so far is
/// `8 * eights + 4 * pop(fours) + 2 * pop(twos) + pop(ones)`. Only one vector
/// in eight reaches the nibble table.
#[derive(Clone, Copy)]
pub(crate) struct CarrySaveCount {
    ones: __m256i,
    twos: __m256i,
    fours: __m256i,
    eights: __m256i,
}

impl CarrySaveCount {
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn new() -> Self {
        let zero = _mm256_setzero_si256();
        Self {
            ones: zero,
            twos: zero,
            fours: zero,
            eights: zero,
        }
    }

    /// Count the vectors `v(0), ..., v(7)`. Each is evaluated once and in
    /// order, close to its use, so few vectors are live at a time.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn add_eight(&mut self, mut v: impl FnMut(usize) -> __m256i, count: NibbleCount) {
        let (twos_a, ones) = carry_save(self.ones, v(0), v(1));
        let (twos_b, ones) = carry_save(ones, v(2), v(3));
        let (fours_a, twos) = carry_save(self.twos, twos_a, twos_b);
        let (twos_c, ones) = carry_save(ones, v(4), v(5));
        let (twos_d, ones) = carry_save(ones, v(6), v(7));
        let (fours_b, twos) = carry_save(twos, twos_c, twos_d);
        let (eights, fours) = carry_save(self.fours, fours_a, fours_b);
        self.ones = ones;
        self.twos = twos;
        self.fours = fours;
        self.eights = _mm256_add_epi64(self.eights, count.lanes(eights));
    }

    /// The count in each `u64` lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn lanes(self, count: NibbleCount) -> __m256i {
        let high = _mm256_add_epi64(
            _mm256_slli_epi64::<3>(self.eights),
            _mm256_slli_epi64::<2>(count.lanes(self.fours)),
        );
        let low = _mm256_add_epi64(
            _mm256_slli_epi64::<1>(count.lanes(self.twos)),
            count.lanes(self.ones),
        );
        _mm256_add_epi64(high, low)
    }
}
