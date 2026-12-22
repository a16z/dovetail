//! The rejection step of `RejNTTPoly` on one SHAKE128 rate block.
//!
//! A block of 168 bytes, held as 21 state words, has 56 little-endian
//! candidates of three bytes, of which bit 23 is not read. Every form writes
//! the candidates below `Q = 8_380_417` in stream order and returns their
//! number: NEON on `aarch64` builds that enable it, AVX-512 or AVX2 on
//! `x86_64` CPUs that have them, and the walk over the words elsewhere.

use super::{BLOCK_CANDIDATES, RATE_WORDS};
use crate::params::Q;

/// Write accepted candidates in stream order, leaving the rest of the
/// destination untouched even if the last candidate is rejected.
#[inline]
pub(super) fn write_ntt_block(
    accepted: &mut [i32; BLOCK_CANDIDATES],
    words: &[u64; RATE_WORDS],
) -> usize {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        return x86::write_ntt_block(accepted, words);
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON and little-endian are guaranteed by the `cfg` gate.
        return unsafe { neon::write_ntt_block(accepted, words) };
    }
    #[allow(unreachable_code)]
    write_ntt_block_scalar(accepted, words)
}

#[cfg_attr(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    allow(dead_code)
)]
pub(super) fn write_ntt_block_scalar(
    accepted: &mut [i32; BLOCK_CANDIDATES],
    words: &[u64; RATE_WORDS],
) -> usize {
    const MASK: u64 = (1 << 23) - 1;
    let mut count = 0;
    // `RATE_WORDS` is a multiple of three, so the chunks are the whole block.
    for &[a, b, c] in words.as_chunks::<3>().0 {
        let candidates = [
            a,
            a >> 24,
            (a >> 48) | (b << 16),
            b >> 8,
            b >> 32,
            (b >> 56) | (c << 8),
            c >> 16,
            c >> 40,
        ]
        .map(|candidate| (candidate & MASK) as u32);
        // `count` is at most the number of candidates read before these
        // eight, so every write below stays inside the buffer.
        let passing: usize = candidates.iter().map(|&value| usize::from(value < Q)).sum();
        if passing == candidates.len() {
            accepted[count..count + passing].copy_from_slice(&candidates.map(|value| value as i32));
            count += passing;
        } else {
            for value in candidates {
                if value < Q {
                    accepted[count] = value as i32;
                    count += 1;
                }
            }
        }
    }
    count
}

/// One form of the rejection step, with the name that a failure prints.
#[cfg(test)]
pub(super) type Form = (
    String,
    Box<dyn Fn(&mut [i32; BLOCK_CANDIDATES], &[u64; RATE_WORDS]) -> usize>,
);

/// Every form that this build holds and this CPU can run, the walk over the
/// words included.
#[cfg(test)]
pub(super) fn forms() -> Vec<Form> {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    return x86::forms();
    #[cfg(not(all(target_arch = "x86_64", target_endian = "little")))]
    return vec![
        ("portable".into(), Box::new(write_ntt_block_scalar)),
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        (
            "NEON".into(),
            // SAFETY: the `cfg` gate enables NEON for the whole build.
            Box::new(|accepted, words| unsafe { neon::write_ntt_block(accepted, words) }),
        ),
    ];
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
mod x86 {
    use super::{write_ntt_block_scalar, BLOCK_CANDIDATES, RATE_WORDS};
    use crate::params::Q;
    use crate::x86_level::{Dispatcher, Level};
    use std::arch::x86_64::{
        __m128i, __m256i, __m512i, _mm256_and_si256, _mm256_castsi256_ps, _mm256_cmpgt_epi32,
        _mm256_cmplt_epu32_mask, _mm256_loadu_si256, _mm256_mask_compressstoreu_epi32,
        _mm256_movemask_ps, _mm256_permutexvar_epi8, _mm256_set1_epi32, _mm256_set_epi64x,
        _mm256_set_m128i, _mm256_shuffle_epi8, _mm256_storeu_si256, _mm512_and_si512,
        _mm512_cmplt_epu32_mask, _mm512_loadu_si512, _mm512_mask_compressstoreu_epi32,
        _mm512_permutexvar_epi8, _mm512_set1_epi32, _mm512_storeu_si512, _mm_loadu_si128,
        _mm_srli_si128,
    };

    const _: () = assert!(RATE_WORDS * 8 == 168);
    const _: () = assert!(BLOCK_CANDIDATES == 56);

    static KERNELS: Dispatcher = Dispatcher::new(
        "DOVETAIL_MLDSA_EXPAND_SIMD",
        || std::arch::is_x86_feature_detected!("avx2"),
        || {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vbmi")
        },
    );

    #[inline]
    pub(super) fn write_ntt_block(
        accepted: &mut [i32; BLOCK_CANDIDATES],
        words: &[u64; RATE_WORDS],
    ) -> usize {
        // SAFETY: the dispatcher returns only levels that this CPU supports.
        unsafe { write_ntt_block_at(KERNELS.level(), accepted, words) }
    }

    /// # Safety
    /// The CPU must support `level` as [`KERNELS`] defines it.
    #[inline]
    unsafe fn write_ntt_block_at(
        level: Level,
        accepted: &mut [i32; BLOCK_CANDIDATES],
        words: &[u64; RATE_WORDS],
    ) -> usize {
        match level {
            // SAFETY: the caller guarantees AVX-512F, BW, VL and VBMI.
            Level::Avx512 => unsafe { write_ntt_block_avx512vbmi(accepted, words) },
            // SAFETY: the caller guarantees AVX2.
            Level::Avx2 => unsafe { write_ntt_block_avx2(accepted, words) },
            Level::Portable => write_ntt_block_scalar(accepted, words),
        }
    }

    /// The rejection step at every level that this CPU supports.
    #[cfg(test)]
    pub(super) fn forms() -> Vec<super::Form> {
        KERNELS
            .supported_levels()
            .into_iter()
            .map(|level| -> super::Form {
                let write = move |accepted: &mut _, words: &_| {
                    // SAFETY: `supported_levels` returns only levels that this CPU supports.
                    unsafe { write_ntt_block_at(level, accepted, words) }
                };
                (format!("{level:?}"), Box::new(write))
            })
            .collect()
    }

    /// Unpack 16 × 3-byte candidates from bytes `0..48` of a 64-byte register
    /// into 16 × 32-bit lanes `[b0, b1, b2, 0]`; byte 3 is cleared by the 23-bit mask.
    const VBMI_IDX_512: [u8; 64] = {
        let mut idx = [0u8; 64];
        let mut k = 0;
        while k < 16 {
            idx[4 * k] = (3 * k) as u8;
            idx[4 * k + 1] = (3 * k + 1) as u8;
            idx[4 * k + 2] = (3 * k + 2) as u8;
            idx[4 * k + 3] = 0;
            k += 1;
        }
        idx
    };

    const VBMI_IDX_256: [u8; 32] = {
        let mut idx = [0u8; 32];
        let mut k = 0;
        while k < 8 {
            idx[4 * k] = (3 * k) as u8;
            idx[4 * k + 1] = (3 * k + 1) as u8;
            idx[4 * k + 2] = (3 * k + 2) as u8;
            idx[4 * k + 3] = 0;
            k += 1;
        }
        idx
    };

    /// Branchless AVX-512VBMI extraction: 3 × 16 + 1 × 8 = 56 candidates via
    /// `vpermb` + `vpandd` + `vpcmpud` + `vpcompressd`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    pub(super) unsafe fn write_ntt_block_avx512vbmi(
        accepted: &mut [i32; BLOCK_CANDIDATES],
        words: &[u64; RATE_WORDS],
    ) -> usize {
        // SAFETY: `words` is a 168-byte little-endian `[u64; 21]` buffer, and all
        // unaligned loads read inside `0..168`. `count` is at most the number of
        // candidates of the earlier steps, and a step writes at most one element
        // per candidate of its own, so every store ends by element 56.
        unsafe {
            let bytes = words.as_ptr().cast::<u8>();
            let dst = accepted.as_mut_ptr();
            let idx512: __m512i = _mm512_loadu_si512(VBMI_IDX_512.as_ptr().cast());
            let mask23_512 = _mm512_set1_epi32(0x007f_ffff);
            let q512 = _mm512_set1_epi32(Q as i32);

            let mut count = 0usize;
            for offset in [0usize, 48, 96] {
                // offset + 64 <= 160 <= 168
                let raw = _mm512_loadu_si512(bytes.add(offset).cast());
                let unpacked = _mm512_permutexvar_epi8(idx512, raw);
                let cands = _mm512_and_si512(unpacked, mask23_512);
                let pass = _mm512_cmplt_epu32_mask(cands, q512);
                if pass == 0xffff {
                    // 98.4% of 16-candidate chunks pass all lanes; avoid microcoded
                    // memory-destination `vpcompressd` on AMD Zen 4.
                    _mm512_storeu_si512(dst.add(count).cast(), cands);
                    count += 16;
                } else {
                    _mm512_mask_compressstoreu_epi32(dst.add(count).cast(), pass, cands);
                    count += pass.count_ones() as usize;
                }
            }

            // Final 8 candidates occupy bytes 144..168 (words[18..21]).
            let idx256: __m256i = _mm256_loadu_si256(VBMI_IDX_256.as_ptr().cast());
            let raw256 = _mm256_set_epi64x(
                0,
                words[20].cast_signed(),
                words[19].cast_signed(),
                words[18].cast_signed(),
            );
            let unpacked = _mm256_permutexvar_epi8(idx256, raw256);
            let cands = _mm256_and_si256(unpacked, _mm256_set1_epi32(0x007f_ffff));
            let pass = _mm256_cmplt_epu32_mask(cands, _mm256_set1_epi32(Q as i32));
            if pass == 0xff {
                _mm256_storeu_si256(dst.add(count).cast(), cands);
                count += 8;
            } else {
                _mm256_mask_compressstoreu_epi32(dst.add(count).cast(), pass, cands);
                count += pass.count_ones() as usize;
            }
            count
        }
    }

    /// Shuffle mask for 4 × 3-byte little-endian values per 128-bit lane.
    const AVX2_SHUF: [i8; 32] = [
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, // lane 0
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, // lane 1
    ];

    /// AVX2 extraction: 7 × 8 = 56 candidates via `vpshufb` + 99.2% all-pass fast store.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_ntt_block_avx2(
        accepted: &mut [i32; BLOCK_CANDIDATES],
        words: &[u64; RATE_WORDS],
    ) -> usize {
        // SAFETY: `words` is 168 bytes; loads read `0..168` (`24*c + 12 + 16 <= 148`
        // for `c < 6`, and `144..160` + `152..168` for `c == 6`). Stores write at most
        // 8 elements at `count <= 8*c`, so they end by element 56.
        unsafe {
            let bytes = words.as_ptr().cast::<u8>();
            let dst = accepted.as_mut_ptr();
            let shuf = _mm256_loadu_si256(AVX2_SHUF.as_ptr().cast());
            let mask23 = _mm256_set1_epi32(0x007f_ffff);
            let vq = _mm256_set1_epi32(Q as i32);

            let mut count = 0usize;
            for chunk in 0..7usize {
                let base = chunk * 24;
                let lo: __m128i = _mm_loadu_si128(bytes.add(base).cast());
                let hi: __m128i = if chunk < 6 {
                    _mm_loadu_si128(bytes.add(base + 12).cast())
                } else {
                    // Bytes 156..168 live in bytes 4..16 of the 16-byte load at 152.
                    _mm_srli_si128::<4>(_mm_loadu_si128(bytes.add(152).cast()))
                };
                let raw = _mm256_set_m128i(hi, lo);
                let cands = _mm256_and_si256(_mm256_shuffle_epi8(raw, shuf), mask23);
                // Both `Q` and `cands` are in `[0, 2^23)`, so signed `>` is exact.
                let cmp = _mm256_cmpgt_epi32(vq, cands);
                let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u32;
                if mask == 0xff {
                    _mm256_storeu_si256(dst.add(count).cast(), cands);
                    count += 8;
                } else {
                    let mut tmp = [0i32; 8];
                    _mm256_storeu_si256(tmp.as_mut_ptr().cast(), cands);
                    for value in tmp {
                        if (value as u32) < Q {
                            *dst.add(count) = value;
                            count += 1;
                        }
                    }
                }
            }
            count
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod neon {
    use super::{BLOCK_CANDIDATES, RATE_WORDS};
    use crate::params::Q;
    use core::arch::aarch64::{
        vandq_u32, vcltq_u32, vdupq_n_u32, vdupq_n_u8, vextq_u8, vld1q_u8, vminvq_u32, vqtbl1q_u8,
        vreinterpretq_s32_u32, vreinterpretq_u32_u8, vst1q_s32,
    };

    const _: () = assert!(RATE_WORDS * 8 == 168);
    const _: () = assert!(BLOCK_CANDIDATES == 56);

    const NEON_IDX: [u8; 16] = [0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255];

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn write_ntt_block(
        accepted: &mut [i32; BLOCK_CANDIDATES],
        words: &[u64; RATE_WORDS],
    ) -> usize {
        // SAFETY: `words` is a 168-byte little-endian `[u64; 21]` buffer; loads
        // read `12*c..12*c+16 <= 160` for `c < 13` and `152..168` for `c == 13`.
        // Stores write at most 4 elements at `count <= 4*c`, so `count + 4 <= 56`.
        unsafe {
            let bytes = words.as_ptr().cast::<u8>();
            let dst = accepted.as_mut_ptr();
            let idx = vld1q_u8(NEON_IDX.as_ptr());
            let mask23 = vdupq_n_u32(0x007f_ffff);
            let vq = vdupq_n_u32(Q);
            let zero = vdupq_n_u8(0);

            let mut count = 0usize;
            for chunk in 0..14usize {
                let raw = if chunk < 13 {
                    vld1q_u8(bytes.add(chunk * 12))
                } else {
                    vextq_u8::<4>(vld1q_u8(bytes.add(152)), zero)
                };
                let cands = vandq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(raw, idx)), mask23);
                let cmp = vcltq_u32(cands, vq);
                if vminvq_u32(cmp) != 0 {
                    vst1q_s32(dst.add(count), vreinterpretq_s32_u32(cands));
                    count += 4;
                } else {
                    let mut tmp = [0i32; 4];
                    vst1q_s32(tmp.as_mut_ptr(), vreinterpretq_s32_u32(cands));
                    for value in tmp {
                        if (value as u32) < Q {
                            *dst.add(count) = value;
                            count += 1;
                        }
                    }
                }
            }
            count
        }
    }
}
