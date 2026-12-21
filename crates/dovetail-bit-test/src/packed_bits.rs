//! Canonical packed Boolean input, shared by projection and sumcheck startup.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PackingBackend {
    #[default]
    Auto,
    Scalar,
}

#[derive(Clone, Debug)]
pub struct PackedBits {
    words: Vec<u64>,
    len: usize,
    // Every word from this index on is zero by the constructor of the table.
    live_words: usize,
}

/// Two tables are equal when they hold the same bits, whatever each knows of
/// its zero words.
impl PartialEq for PackedBits {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.words == other.words
    }
}

impl Eq for PackedBits {}

impl PackedBits {
    /// The table of `words` with no word known to be zero.
    fn whole(words: Vec<u64>, len: usize) -> Self {
        Self {
            live_words: words.len(),
            words,
            len,
        }
    }

    pub fn from_bytes(bits: &[u8]) -> Result<Self, String> {
        Self::from_bytes_with_backend(bits, PackingBackend::Auto)
    }

    pub fn from_bytes_with_backend(bits: &[u8], backend: PackingBackend) -> Result<Self, String> {
        #[cfg(target_arch = "aarch64")]
        if backend == PackingBackend::Auto {
            return neon::pack(bits).map(|words| Self::whole(words, bits.len()));
        }
        #[cfg(target_arch = "x86_64")]
        if backend == PackingBackend::Auto && std::arch::is_x86_feature_detected!("avx2") {
            return x86::pack(bits).map(|words| Self::whole(words, bits.len()));
        }
        let _ = backend;
        let mut words = Vec::with_capacity(bits.len().div_ceil(64));
        for chunk in bits.chunks(64) {
            let mut word = 0u64;
            for (i, &bit) in chunk.iter().enumerate() {
                if bit > 1 {
                    return Err("source contains a non-Boolean byte".into());
                }
                word |= u64::from(bit) << i;
            }
            words.push(word);
        }
        Ok(Self::whole(words, bits.len()))
    }

    pub fn from_words(words: Vec<u64>, len: usize) -> Result<Self, String> {
        if words.len() != len.div_ceil(64) {
            return Err("packed source length does not match word count".into());
        }
        if !len.is_multiple_of(64) && words.last().is_some_and(|w| w >> (len % 64) != 0) {
            return Err("packed source has nonzero padding".into());
        }
        Ok(Self::whole(words, len))
    }

    /// The table of `words`, of which the caller wrote the first `live_words`
    /// alone: every word from that index on is zero. The forward projection
    /// and the start-up of the rounds take a run or a block of such words as
    /// zero and do not read it. The checks are those of [`Self::from_words`],
    /// and a count of live words above the number of words is refused.
    pub fn from_words_zero_above(
        words: Vec<u64>,
        len: usize,
        live_words: usize,
    ) -> Result<Self, String> {
        let mut bits = Self::from_words(words, len)?;
        if live_words > bits.words.len() {
            return Err("packed source has fewer words than its live words".into());
        }
        debug_assert!(bits.words[live_words..].iter().all(|&word| word == 0));
        bits.live_words = live_words;
        Ok(bits)
    }

    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.words
    }
    /// The number of leading words that may hold a set bit: every word from
    /// this index on is zero. The number of words when the constructor of
    /// the table declared none zero.
    #[must_use]
    pub fn live_words(&self) -> usize {
        self.live_words
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[must_use]
    pub fn bit(&self, index: usize) -> u8 {
        assert!(index < self.len, "packed bit index out of range");
        ((self.words[index / 64] >> (index % 64)) & 1) as u8
    }
}

#[must_use]
pub fn packing_backend() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "aarch64-neon"
    } else {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return "x86-avx2-movemask";
        }
        "scalar"
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon {
    use std::arch::aarch64::{
        vaddv_u8, vget_high_u8, vget_low_u8, vld1_u8, vld1q_u8, vmaxvq_u8, vmul_u8,
    };

    pub(super) fn pack(bits: &[u8]) -> Result<Vec<u64>, String> {
        // SAFETY: NEON is baseline on AArch64; each load below is inside a complete chunk.
        unsafe {
            let weights = vld1_u8([1u8, 2, 4, 8, 16, 32, 64, 128].as_ptr());
            let mut words = Vec::with_capacity(bits.len().div_ceil(64));
            for chunk in bits.chunks(64) {
                let mut word = 0u64;
                let full = chunk.len() / 16;
                for j in 0..full {
                    let x = vld1q_u8(chunk.as_ptr().add(j * 16));
                    if vmaxvq_u8(x) > 1 {
                        return Err("source contains a non-Boolean byte".into());
                    }
                    // Each half sums distinct powers of two, so u8 reduction cannot wrap.
                    let lo = vaddv_u8(vmul_u8(vget_low_u8(x), weights));
                    let hi = vaddv_u8(vmul_u8(vget_high_u8(x), weights));
                    word |= u64::from(lo) << (j * 16);
                    word |= u64::from(hi) << (j * 16 + 8);
                }
                for (i, &bit) in chunk.iter().enumerate().skip(full * 16) {
                    if bit > 1 {
                        return Err("source contains a non-Boolean byte".into());
                    }
                    word |= u64::from(bit) << i;
                }
                words.push(word);
            }
            Ok(words)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use std::arch::x86_64::{
        _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_set1_epi8, _mm256_setzero_si256,
    };

    pub(super) fn pack(bits: &[u8]) -> Result<Vec<u64>, String> {
        // SAFETY: the caller checks AVX2; all loads cover complete 32-byte slices.
        unsafe { pack_avx2(bits) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn pack_avx2(bits: &[u8]) -> Result<Vec<u64>, String> {
        let one = _mm256_set1_epi8(1);
        let zero = _mm256_setzero_si256();
        let mut words = Vec::with_capacity(bits.len().div_ceil(64));
        for chunk in bits.chunks(64) {
            let mut word = 0u64;
            let full = chunk.len() / 32;
            for j in 0..full {
                let input = _mm256_loadu_si256(chunk.as_ptr().add(j * 32).cast());
                let is_one = _mm256_cmpeq_epi8(input, one);
                let valid = _mm256_or_si256(is_one, _mm256_cmpeq_epi8(input, zero));
                if _mm256_movemask_epi8(valid) != -1 {
                    return Err("source contains a non-Boolean byte".into());
                }
                // Equality gives 0xff for each one; movemask preserves byte order.
                word |= u64::from(_mm256_movemask_epi8(is_one) as u32) << (j * 32);
            }
            for (i, &bit) in chunk.iter().enumerate().skip(full * 32) {
                if bit > 1 {
                    return Err("source contains a non-Boolean byte".into());
                }
                word |= u64::from(bit) << i;
            }
            words.push(word);
        }
        Ok(words)
    }
}

/// Transpose eight little-endian row bytes to eight column masks. Three
/// delta-swap stages exchange off-diagonal 1-, 2-, then 4-bit blocks.
#[inline(always)]
pub(crate) fn transpose8(mut x: u64) -> u64 {
    for (shift, mask) in [
        (7, 0x00aa_00aa_00aa_00aa),
        (14, 0x0000_cccc_0000_cccc),
        (28, 0x0000_0000_f0f0_f0f0),
    ] {
        let swap = (x ^ (x >> shift)) & mask;
        x ^= swap ^ (swap << shift);
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transpose_basis_and_random_matrices() {
        let reference = |x: u64| {
            let mut y = 0;
            for row in 0..8 {
                for col in 0..8 {
                    y |= ((x >> (8 * row + col)) & 1) << (8 * col + row);
                }
            }
            y
        };
        for bit in 0..64 {
            assert_eq!(transpose8(1 << bit), reference(1 << bit));
        }
        let mut x = 123_456_789_u64;
        for _ in 0..10000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            assert_eq!(transpose8(x), reference(x));
            assert_eq!(transpose8(transpose8(x)), x);
        }
    }

    #[allow(unused_imports)]
    use jolt_field::Ring as _;

    #[test]
    fn packing_positions_tails_and_validation() {
        for len in 0..260 {
            for pattern in 0..3 {
                let bits: Vec<_> = (0..len)
                    .map(|i| match pattern {
                        0 => 0,
                        1 => 1,
                        _ => ((i * 31 + i / 7) % 2) as u8,
                    })
                    .collect();
                let scalar =
                    PackedBits::from_bytes_with_backend(&bits, PackingBackend::Scalar).unwrap();
                let packed = PackedBits::from_bytes(&bits).unwrap();
                assert_eq!(packed, scalar);
                assert_eq!(packed.len(), len);
                for (i, &bit) in bits.iter().enumerate() {
                    assert_eq!(packed.bit(i), bit);
                }
                assert_eq!(
                    PackedBits::from_words(packed.words.clone(), len).unwrap(),
                    packed
                );
            }
        }
        for pos in 0..192 {
            let mut bits = vec![0; 192];
            bits[pos] = 1;
            let packed = PackedBits::from_bytes(&bits).unwrap();
            assert_eq!(packed.words()[pos / 64], 1u64 << (pos % 64));
            for bad in [2, 128, 255] {
                bits[pos] = bad;
                assert!(PackedBits::from_bytes(&bits).is_err());
                assert!(
                    PackedBits::from_bytes_with_backend(&bits, PackingBackend::Scalar).is_err()
                );
            }
        }
        // Invalid bytes in partial vectors and partial words must not be masked
        // into a bit. Exercise every non-Boolean byte, including signed negatives.
        for len in [1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129] {
            let mut bits = vec![1; len];
            for bad in 2..=255 {
                bits[len - 1] = bad;
                assert!(PackedBits::from_bytes(&bits).is_err());
            }
        }
        assert!(PackedBits::from_words(vec![2], 1).is_err());
        assert!(PackedBits::from_words(vec![0], 0).is_err());
        assert!(PackedBits::from_words(vec![], 1).is_err());
    }

    #[test]
    fn declared_zero_words_keep_the_bits_and_the_checks() {
        let words = vec![5, 9, 0, 0];
        let whole = PackedBits::from_words(words.clone(), 256).unwrap();
        assert_eq!(whole.live_words(), 4);
        for live in 2..=4 {
            let declared = PackedBits::from_words_zero_above(words.clone(), 256, live).unwrap();
            assert_eq!(declared.live_words(), live);
            assert_eq!(declared, whole);
            assert_eq!(declared.words(), whole.words());
        }
        assert!(PackedBits::from_words_zero_above(words.clone(), 256, 5).is_err());
        assert!(PackedBits::from_words_zero_above(words, 192, 2).is_err());
        assert!(PackedBits::from_words_zero_above(vec![2], 1, 1).is_err());
    }
}
