//! Single-threaded packed-bit and narrow-integer SIMD kernels.
//! Integer dot kernels adapted from Akita's dense `AArch64` kernels.
//! All dot functions support every i8 coefficient (not just ternaries).

#[must_use]
pub fn integer_backend() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            "aarch64-neon+sdot"
        } else {
            "aarch64-neon"
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return "x86-avx512bw-integer";
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return "x86-avx2-integer";
        }
        "scalar"
    }
}

/// Computes sum popcount(source & positive) - popcount(source & negative).
/// Bitplanes may overlap: overlapping contributions cancel.
#[must_use]
pub fn ternary_popcount(source: &[u64], positive: &[u64], negative: &[u64]) -> i64 {
    assert_eq!(source.len(), positive.len());
    assert_eq!(source.len(), negative.len());
    assert!((source.len() as u128) * 64 <= i64::MAX as u128);
    #[cfg(target_arch = "aarch64")]
    {
        neon::ternary(source, positive, negative)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        source
            .iter()
            .zip(positive)
            .zip(negative)
            .map(|((&s, &p), &n)| i64::from((s & p).count_ones()) - i64::from((s & n).count_ones()))
            .sum()
    }
}

#[must_use]
pub fn xor_popcount(a: &[u64], b: &[u64]) -> u64 {
    assert_eq!(a.len(), b.len());
    assert!((a.len() as u128) * 64 <= u128::from(u64::MAX));
    #[cfg(target_arch = "aarch64")]
    {
        neon::xor(a, b)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if let Some(result) = crate::simd_hamming::xor_popcount_one_x86(a, b) {
            return result;
        }
        a.iter()
            .zip(b)
            .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
            .sum()
    }
}

macro_rules! dot {
    ($name:ident, $ty:ty, $bound:expr) => {
        /// Exact dot product. The conservative length check bounds the sum of
        /// absolute products by `i64::MAX`, including intermediate SIMD lanes.
        pub fn $name(coeff: &[i8], input: &[$ty]) -> i64 {
            assert_eq!(coeff.len(), input.len());
            assert!(
                (coeff.len() as u128) * $bound <= i64::MAX as u128,
                "integer dot product exceeds worst-case accumulator bound"
            );
            #[cfg(target_arch = "aarch64")]
            {
                neon::$name(coeff, input)
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    return x86::$name(coeff, input);
                }
                coeff
                    .iter()
                    .zip(input)
                    .map(|(&c, &x)| i64::from(c) * i64::from(x))
                    .sum()
            }
        }
    };
}
dot!(dot_i8, i8, 128u128 * 128);
dot!(dot_i16, i16, 128u128 * 32768);
dot!(dot_i32, i32, 128u128 * 2_147_483_648);

/// Four exact i8-by-i16 dot products with a shared input slice. This batches
/// independent output rows, so the SIMD kernel loads each input vector once.
/// Coefficients need not be ternary; the bound covers every i8 and i16 value.
#[must_use]
pub fn dot_i16_rows4(coeff: [&[i8]; 4], input: &[i16]) -> [i64; 4] {
    for row in coeff {
        assert_eq!(row.len(), input.len());
    }
    assert!(
        (input.len() as u128) * 128 * 32768 <= i64::MAX as u128,
        "integer dot product exceeds worst-case accumulator bound"
    );
    #[cfg(target_arch = "aarch64")]
    {
        neon::dot_i16_rows4(coeff, input)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return x86::dot_i16_rows4(coeff, input);
        }
        std::array::from_fn(|r| {
            coeff[r]
                .iter()
                .zip(input)
                .map(|(&c, &x)| i64::from(c) * i64::from(x))
                .sum()
        })
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon {
    use std::arch::aarch64::{
        vaddlvq_s32, vaddlvq_u8, vaddq_s64, vaddq_u8, vaddvq_s64, vandq_u64, vcntq_u8, vdupq_n_s32,
        vdupq_n_s64, vdupq_n_u8, veorq_u64, vget_low_s16, vget_low_s32, vget_low_s8, vld1_s8,
        vld1q_s16, vld1q_s32, vld1q_s8, vld1q_u64, vmlal_high_s16, vmlal_s16, vmovl_high_s16,
        vmovl_s16, vmovl_s8, vmull_high_s32, vmull_high_s8, vmull_s32, vmull_s8, vpadalq_s32,
        vpaddlq_s16, vreinterpretq_u8_u64,
    };
    use std::arch::asm;

    pub(super) fn dot_i8(w: &[i8], x: &[i8]) -> i64 {
        // SAFETY: slices have equal checked lengths, and dispatch checks SDOT support.
        unsafe {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                dot_i8_dotprod(w, x)
            } else {
                dot_i8_neon(w, x)
            }
        }
    }
    pub(super) fn dot_i16(w: &[i8], x: &[i16]) -> i64 {
        // SAFETY: NEON is baseline AArch64, and slices have equal checked lengths.
        unsafe { dot_i16_neon(w, x) }
    }
    pub(super) fn dot_i16_rows4(w: [&[i8]; 4], x: &[i16]) -> [i64; 4] {
        // SAFETY: NEON is baseline AArch64; the public wrapper checks lengths
        // and the full absolute-sum bound. Each i32 partial sum below contains
        // at most 256 products of magnitude at most 128 * 32768 = 2^22.
        unsafe {
            let mut result = [0i64; 4];
            let mut index = 0;
            while index + 8 <= x.len() {
                let end = index + ((x.len() - index) / 8).min(256) * 8;
                let mut low = [vdupq_n_s32(0); 4];
                let mut high = [vdupq_n_s32(0); 4];
                while index < end {
                    let input = vld1q_s16(x.as_ptr().add(index));
                    for r in 0..4 {
                        let coeff = vmovl_s8(vld1_s8(w[r].as_ptr().add(index)));
                        low[r] = vmlal_s16(low[r], vget_low_s16(coeff), vget_low_s16(input));
                        high[r] = vmlal_high_s16(high[r], coeff, input);
                    }
                    index += 8;
                }
                for r in 0..4 {
                    // Widen each horizontal reduction before combining halves.
                    result[r] += vaddlvq_s32(low[r]) + vaddlvq_s32(high[r]);
                }
            }
            while index < x.len() {
                for r in 0..4 {
                    result[r] += i64::from(w[r][index]) * i64::from(x[index]);
                }
                index += 1;
            }
            result
        }
    }
    pub(super) fn dot_i32(w: &[i8], x: &[i32]) -> i64 {
        // SAFETY: NEON is baseline AArch64, and slices have equal checked lengths.
        unsafe { dot_i32_neon(w, x) }
    }

    pub(super) fn ternary(source: &[u64], positive: &[u64], negative: &[u64]) -> i64 {
        // SAFETY: every 128-bit load covers two in-bounds u64s; equal lengths checked.
        unsafe {
            let mut result = 0i64;
            let mut i = 0;
            while i + 2 <= source.len() {
                let vectors = ((source.len() - i) / 2).min(31);
                let mut pos = vdupq_n_u8(0);
                let mut neg = vdupq_n_u8(0);
                for _ in 0..vectors {
                    let s = vld1q_u64(source.as_ptr().add(i));
                    let p = vandq_u64(s, vld1q_u64(positive.as_ptr().add(i)));
                    let n = vandq_u64(s, vld1q_u64(negative.as_ptr().add(i)));
                    pos = vaddq_u8(pos, vcntq_u8(vreinterpretq_u8_u64(p)));
                    neg = vaddq_u8(neg, vcntq_u8(vreinterpretq_u8_u64(n)));
                    i += 2;
                }
                // Each byte is at most 31*8=248. Widening horizontal reduction
                // sums at most 16*248=3968, safely into u16 before scalar i64.
                result += i64::from(vaddlvq_u8(pos)) - i64::from(vaddlvq_u8(neg));
            }
            if i < source.len() {
                result += i64::from((source[i] & positive[i]).count_ones());
                result -= i64::from((source[i] & negative[i]).count_ones());
            }
            result
        }
    }
    pub(super) fn xor(a: &[u64], b: &[u64]) -> u64 {
        // SAFETY: every 128-bit load covers two in-bounds u64s; equal lengths checked.
        unsafe {
            let mut result = 0u64;
            let mut i = 0;
            while i + 2 <= a.len() {
                let vectors = ((a.len() - i) / 2).min(31);
                let mut acc = vdupq_n_u8(0);
                for _ in 0..vectors {
                    let v = veorq_u64(vld1q_u64(a.as_ptr().add(i)), vld1q_u64(b.as_ptr().add(i)));
                    acc = vaddq_u8(acc, vcntq_u8(vreinterpretq_u8_u64(v)));
                    i += 2;
                }
                // At most 248 per byte; the widening reduction is at most 3968.
                result += u64::from(vaddlvq_u8(acc));
            }
            if i < a.len() {
                result += u64::from((a[i] ^ b[i]).count_ones());
            }
            result
        }
    }
    #[target_feature(enable = "dotprod")]
    unsafe fn dot_i8_dotprod(weights: &[i8], input: &[i8]) -> i64 {
        let len = weights.len();
        let mut sum = vdupq_n_s64(0);
        let mut index = 0;
        while index + 16 <= len {
            let w = vld1q_s8(weights.as_ptr().add(index));
            let x = vld1q_s8(input.as_ptr().add(index));
            let mut products = vdupq_n_s32(0);
            asm!(
                "sdot {products:v}.4s, {weights:v}.16b, {input:v}.16b",
                products = inout(vreg) products,
                weights = in(vreg) w,
                input = in(vreg) x,
                options(pure, nomem, nostack),
            );
            sum = vpadalq_s32(sum, products);
            index += 16;
        }
        let mut result = vaddvq_s64(sum);
        while index < len {
            result +=
                i64::from(*weights.get_unchecked(index)) * i64::from(*input.get_unchecked(index));
            index += 1;
        }
        result
    }

    #[target_feature(enable = "neon")]
    unsafe fn dot_i8_neon(weights: &[i8], input: &[i8]) -> i64 {
        let len = weights.len();
        let mut sum = vdupq_n_s64(0);
        let mut index = 0;
        while index + 16 <= len {
            let w = vld1q_s8(weights.as_ptr().add(index));
            let x = vld1q_s8(input.as_ptr().add(index));
            let low = vmull_s8(vget_low_s8(w), vget_low_s8(x));
            let high = vmull_high_s8(w, x);
            sum = vpadalq_s32(sum, vpaddlq_s16(low));
            sum = vpadalq_s32(sum, vpaddlq_s16(high));
            index += 16;
        }
        let mut result = vaddvq_s64(sum);
        while index < len {
            result +=
                i64::from(*weights.get_unchecked(index)) * i64::from(*input.get_unchecked(index));
            index += 1;
        }
        result
    }

    #[target_feature(enable = "neon")]
    unsafe fn dot_i16_neon(weights: &[i8], input: &[i16]) -> i64 {
        let len = weights.len();
        let mut sum = vdupq_n_s64(0);
        let mut index = 0;
        while index + 8 <= len {
            let end = index + ((len - index) / 8).min(256) * 8;
            let mut low = vdupq_n_s32(0);
            let mut high = vdupq_n_s32(0);
            while index < end {
                let w = vmovl_s8(vld1_s8(weights.as_ptr().add(index)));
                let x = vld1q_s16(input.as_ptr().add(index));
                low = vmlal_s16(low, vget_low_s16(w), vget_low_s16(x));
                high = vmlal_high_s16(high, w, x);
                index += 8;
            }
            // At most 256 products per lane, each at most 2^22 in
            // magnitude. Widen before summing pairs or combining halves.
            sum = vpadalq_s32(sum, low);
            sum = vpadalq_s32(sum, high);
        }
        let mut result = vaddvq_s64(sum);
        while index < len {
            result +=
                i64::from(*weights.get_unchecked(index)) * i64::from(*input.get_unchecked(index));
            index += 1;
        }
        result
    }

    #[target_feature(enable = "neon")]
    unsafe fn dot_i32_neon(weights: &[i8], input: &[i32]) -> i64 {
        let len = weights.len();
        let mut sums = [vdupq_n_s64(0); 4];
        let mut index = 0;
        while index + 8 <= len {
            let w16 = vmovl_s8(vld1_s8(weights.as_ptr().add(index)));
            let w0 = vmovl_s16(vget_low_s16(w16));
            let w1 = vmovl_high_s16(w16);
            let x0 = vld1q_s32(input.as_ptr().add(index));
            let x1 = vld1q_s32(input.as_ptr().add(index + 4));
            sums[0] = vaddq_s64(sums[0], vmull_s32(vget_low_s32(w0), vget_low_s32(x0)));
            sums[1] = vaddq_s64(sums[1], vmull_high_s32(w0, x0));
            sums[2] = vaddq_s64(sums[2], vmull_s32(vget_low_s32(w1), vget_low_s32(x1)));
            sums[3] = vaddq_s64(sums[3], vmull_high_s32(w1, x1));
            index += 8;
        }
        let mut result = vaddvq_s64(vaddq_s64(
            vaddq_s64(sums[0], sums[1]),
            vaddq_s64(sums[2], sums[3]),
        ));
        while index < len {
            result +=
                i64::from(*weights.get_unchecked(index)) * i64::from(*input.get_unchecked(index));
            index += 1;
        }
        result
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use std::arch::x86_64::{
        __m256i, __m512i, _mm256_add_epi32, _mm256_add_epi64, _mm256_cvtepi8_epi16,
        _mm256_cvtepi8_epi32, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_mul_epi32,
        _mm256_setzero_si256, _mm256_srli_epi64, _mm256_storeu_si256, _mm512_add_epi32,
        _mm512_cvtepi8_epi16, _mm512_loadu_si512, _mm512_madd_epi16, _mm512_setzero_si512,
        _mm512_storeu_si512, _mm_loadl_epi64, _mm_loadu_si128,
    };

    pub(super) fn dot_i8(w: &[i8], x: &[i8]) -> i64 {
        // SAFETY: dot! checks equal lengths and the i64 bound, then AVX2
        // (89). Only full 16-byte pairs use unaligned loads. Each i32 lane
        // gets at most 8192 products of magnitude at most 2^14.
        unsafe { dot_i8_avx2(w, x) }
    }
    pub(super) fn dot_i16(w: &[i8], x: &[i16]) -> i64 {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: AVX-512F/BW checked here after AVX2.
            // Caller checks bound both slices and the i64 sum. Unaligned loads
            // cover full groups of 32, with at most 256 products per i32 lane.
            return unsafe { dot_i16_rows_avx512([w], x)[0] };
        }
        // SAFETY: dot! checks equal lengths and the i64 bound, then AVX2
        // (89). Unaligned loads cover 16 elements at a time before the scalar
        // tail. At most 256 products of magnitude 2^22 fit in each i32 lane.
        unsafe { dot_i16_rows_avx2([w], x)[0] }
    }
    pub(super) fn dot_i16_rows4(w: [&[i8]; 4], x: &[i16]) -> [i64; 4] {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: AVX-512F/BW checked here after AVX2.
            // Caller checks bound every row and sum. Only full 32-element
            // groups use unaligned loads, capped at 128 pairs per i32 lane.
            return unsafe { dot_i16_rows_avx512(w, x) };
        }
        // SAFETY: the caller checks all four lengths and i64 bounds
        // and detects AVX2 (123). Unaligned loads take only full groups of 16.
        // Each i32 lane sums at most 128 pairs, bounded in total by 2^30.
        unsafe { dot_i16_rows_avx2(w, x) }
    }
    pub(super) fn dot_i32(w: &[i8], x: &[i32]) -> i64 {
        // SAFETY: dot! detects AVX2 (89). Equal lengths and the absolute sum
        // bound cover every widened i64 lane. Each full group reads
        // eight coefficient bytes and eight i32s without vector alignment.
        unsafe { dot_i32_avx2(w, x) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn sum_i32(x: __m256i) -> i64 {
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), x);
        lanes.into_iter().map(i64::from).sum()
    }

    #[target_feature(enable = "avx2")]
    unsafe fn dot_i8_avx2(w: &[i8], x: &[i8]) -> i64 {
        let mut i = 0;
        let mut result = 0i64;
        while i + 16 <= x.len() {
            let end = i + ((x.len() - i) / 16).min(4096) * 16;
            let mut acc = _mm256_setzero_si256();
            while i < end {
                let coeff = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(i).cast()));
                let input = _mm256_cvtepi8_epi16(_mm_loadu_si128(x.as_ptr().add(i).cast()));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(coeff, input));
                i += 16;
            }
            // Each lane sums at most 8192 products, each <= 2^14 in magnitude.
            result += sum_i32(acc);
        }
        for k in i..x.len() {
            result += i64::from(w[k]) * i64::from(x[k]);
        }
        result
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn sum_i32_512(x: __m512i) -> i64 {
        let mut lanes = [0i32; 16];
        _mm512_storeu_si512(lanes.as_mut_ptr().cast(), x);
        lanes.into_iter().map(i64::from).sum()
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn dot_i16_rows_avx512<const R: usize>(w: [&[i8]; R], x: &[i16]) -> [i64; R] {
        let mut i = 0;
        let mut result = [0i64; R];
        while i + 32 <= x.len() {
            let end = i + ((x.len() - i) / 32).min(128) * 32;
            let mut acc = [_mm512_setzero_si512(); R];
            while i < end {
                let input = _mm512_loadu_si512(x.as_ptr().add(i).cast());
                for r in 0..R {
                    let coeff =
                        _mm512_cvtepi8_epi16(_mm256_loadu_si256(w[r].as_ptr().add(i).cast()));
                    acc[r] = _mm512_add_epi32(acc[r], _mm512_madd_epi16(coeff, input));
                }
                i += 32;
            }
            // Each madd lane sums two signed products; 128 iterations give
            // magnitude <= 256 * 2^22 = 2^30, safely inside i32.
            for r in 0..R {
                result[r] += sum_i32_512(acc[r]);
            }
        }
        for k in i..x.len() {
            for r in 0..R {
                result[r] += i64::from(w[r][k]) * i64::from(x[k]);
            }
        }
        result
    }

    #[target_feature(enable = "avx2")]
    unsafe fn dot_i16_rows_avx2<const R: usize>(w: [&[i8]; R], x: &[i16]) -> [i64; R] {
        let mut i = 0;
        let mut result = [0i64; R];
        while i + 16 <= x.len() {
            let end = i + ((x.len() - i) / 16).min(128) * 16;
            let mut acc = [_mm256_setzero_si256(); R];
            while i < end {
                let input = _mm256_loadu_si256(x.as_ptr().add(i).cast());
                for r in 0..R {
                    let coeff = _mm256_cvtepi8_epi16(_mm_loadu_si128(w[r].as_ptr().add(i).cast()));
                    acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(coeff, input));
                }
                i += 16;
            }
            // Each madd lane contains two signed products. At most 128 pairs
            // gives magnitude <= 256 * 2^22 = 2^30. Unlike i16-by-i16 madd,
            // its exceptional overflowing pair cannot occur with i8 coefficients.
            for r in 0..R {
                result[r] += sum_i32(acc[r]);
            }
        }
        for k in i..x.len() {
            for r in 0..R {
                result[r] += i64::from(w[r][k]) * i64::from(x[k]);
            }
        }
        result
    }

    #[target_feature(enable = "avx2")]
    unsafe fn dot_i32_avx2(w: &[i8], x: &[i32]) -> i64 {
        let mut i = 0;
        let mut even = _mm256_setzero_si256();
        let mut odd = _mm256_setzero_si256();
        while i + 8 <= x.len() {
            let coeff = _mm256_cvtepi8_epi32(_mm_loadl_epi64(w.as_ptr().add(i).cast()));
            let input = _mm256_loadu_si256(x.as_ptr().add(i).cast());
            even = _mm256_add_epi64(even, _mm256_mul_epi32(coeff, input));
            odd = _mm256_add_epi64(
                odd,
                _mm256_mul_epi32(_mm256_srli_epi64(coeff, 32), _mm256_srli_epi64(input, 32)),
            );
            i += 8;
        }
        // Signed multiplication widens BEFORE accumulation: i8-by-i32 products
        // may need 40 bits. The public absolute-sum bound also protects all lanes.
        let mut lanes = [0i64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), _mm256_add_epi64(even, odd));
        let mut result: i64 = lanes.into_iter().sum();
        for k in i..x.len() {
            result += i64::from(w[k]) * i64::from(x[k]);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use jolt_field::Ring as _;
    #[test]
    #[allow(clippy::cast_possible_wrap)] // The largest test length is 100,001.
    fn popcounts_match_reference_including_large_vectors() {
        for len in (0..130).chain([100_001]) {
            let a: Vec<_> = (0..len)
                .map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .collect();
            let b: Vec<_> = a.iter().map(|x| x.rotate_left(17)).collect();
            let c: Vec<_> = a.iter().map(|x| !x).collect();
            assert_eq!(
                xor_popcount(&a, &b),
                a.iter()
                    .zip(&b)
                    .map(|(x, y)| u64::from((x ^ y).count_ones()))
                    .sum::<u64>()
            );
            assert_eq!(
                ternary_popcount(&a, &b, &c),
                a.iter()
                    .zip(&b)
                    .zip(&c)
                    .map(|((x, y), z)| i64::from((x & y).count_ones())
                        - i64::from((x & z).count_ones()))
                    .sum::<i64>()
            );
            let ones = vec![u64::MAX; len];
            let zero = vec![0; len];
            assert_eq!(xor_popcount(&ones, &zero), len as u64 * 64);
            assert_eq!(ternary_popcount(&ones, &ones, &zero), len as i64 * 64);
            assert_eq!(ternary_popcount(&ones, &zero, &ones), -(len as i64 * 64));
            assert_eq!(ternary_popcount(&ones, &ones, &ones), 0);
        }
    }
    #[test]
    fn four_row_i16_dots_match_reference_at_chunk_boundaries() {
        for len in (0..40).chain([2047, 2048, 2049, 4095, 4096, 4097, 100_001]) {
            let rows: [Vec<i8>; 4] = std::array::from_fn(|r| {
                (0..len)
                    .map(|i| match r {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        2 => (i * 79) as i8,
                        _ => (i % 3) as i8 - 1,
                    })
                    .collect()
            });
            for mode in 0..3 {
                let input: Vec<i16> = (0..len)
                    .map(|i| match mode {
                        0 => i16::MIN,
                        1 => i16::MAX,
                        _ => (i * 9991) as i16,
                    })
                    .collect();
                let expected = std::array::from_fn(|r| {
                    rows[r]
                        .iter()
                        .zip(&input)
                        .map(|(&c, &x)| i64::from(c) * i64::from(x))
                        .sum::<i64>()
                });
                assert_eq!(
                    dot_i16_rows4(std::array::from_fn(|r| rows[r].as_slice()), &input),
                    expected
                );
                for r in 0..4 {
                    assert_eq!(dot_i16(&rows[r], &input), expected[r]);
                }
            }
        }
    }
    #[test]
    #[allow(clippy::cast_possible_wrap)] // Low 16 bits give both signs and len is at most 100,001.
    fn integer_dots_match_reference_and_extremes() {
        for len in (0..130).chain([2047, 2048, 2049, 65535, 65536, 65537, 100_001]) {
            let w: Vec<_> = (0..len).map(|i| (i * 79) as i8).collect();
            let x8: Vec<_> = (0..len).map(|i| (i * 31) as i8).collect();
            let x16: Vec<_> = (0..len).map(|i| (i * 9991) as i16).collect();
            let x32: Vec<_> = (0..len)
                .map(|i| (i as i32).wrapping_mul(19_999_993))
                .collect();
            assert_eq!(
                dot_i8(&w, &x8),
                w.iter()
                    .zip(x8)
                    .map(|(&w, x)| i64::from(w) * i64::from(x))
                    .sum::<i64>()
            );
            assert_eq!(
                dot_i16(&w, &x16),
                w.iter()
                    .zip(x16)
                    .map(|(&w, x)| i64::from(w) * i64::from(x))
                    .sum::<i64>()
            );
            assert_eq!(
                dot_i32(&w, &x32),
                w.iter()
                    .zip(x32)
                    .map(|(&w, x)| i64::from(w) * i64::from(x))
                    .sum::<i64>()
            );
            assert_eq!(
                dot_i8(&vec![i8::MIN; len], &vec![i8::MIN; len]),
                len as i64 * 128 * 128
            );
            assert_eq!(
                dot_i16(&vec![i8::MIN; len], &vec![i16::MIN; len]),
                len as i64 * 128 * 32768
            );
            assert_eq!(
                dot_i32(&vec![i8::MIN; len], &vec![i32::MIN; len]),
                len as i64 * 128 * 2_147_483_648
            );
        }
    }
}
