//! Vectorized bit transposition and canonical/lazy field addition for the
//! honest-bit startup (GFNI + AVX-512 on `x86_64`, NEON on aarch64). Coordinates
//! are copied through the public field API; this module does not depend on the
//! representation of `F` or `E`.

#![allow(dead_code)]

use crate::{field::E, packed_bits::PackedBits};
#[cfg(all(
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    ),
    feature = "parallel"
))]
use rayon::prelude::*;

/// Materialize `sum_j weights[j] * bits[j * tail + i]` for every `i`.
/// Return `None` when the source shape or available ISA is unsupported, so
/// callers can retain the portable implementation for every other case.
#[must_use]
pub fn materialize(bits: &PackedBits, weights: &[E], tail: usize) -> Option<Vec<E>> {
    if weights.is_empty()
        || weights.len() > 512
        || !weights.len().is_power_of_two()
        || tail < 64
        || !tail.is_multiple_of(64)
        || weights.len().checked_mul(tail) != Some(bits.len())
    {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    match x86_materialize_level() {
        X86MaterializeLevel::Avx512 => {
            // SAFETY: all target features are checked by `x86_materialize_level`; shape checks above.
            return Some(unsafe { x86::materialize(bits, weights, tail) });
        }
        X86MaterializeLevel::Avx2 => {
            let zero = vec![false; weights.len()];
            // SAFETY: AVX2 checked by `x86_materialize_level`; shape checks above.
            return Some(unsafe { x86_avx2::materialize_parallel(bits, weights, &zero, tail) });
        }
        X86MaterializeLevel::Portable => {}
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if available() {
        // SAFETY: NEON availability is checked by `available`; the shape
        // checks above make every source row a complete sequence of words.
        return Some(unsafe { arm::materialize(bits, weights, tail) });
    }
    None
}

/// Parallel vectorized materialization skipping blocks marked in `zero`
/// and words at or above `bits.live_words()`.
#[must_use]
pub fn materialize_parallel(bits: &PackedBits, weights: &[E], zero: &[bool]) -> Option<Vec<E>> {
    if weights.is_empty()
        || weights.len() > 512
        || !weights.len().is_power_of_two()
        || zero.len() != weights.len()
    {
        return None;
    }
    let tail = bits.len() / weights.len();
    if tail < 64 || !tail.is_multiple_of(64) || weights.len().checked_mul(tail) != Some(bits.len())
    {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    match x86_materialize_level() {
        X86MaterializeLevel::Avx512 if std::arch::is_x86_feature_detected!("avx512vl") => {
            // SAFETY: all target features are checked above; shape checks above.
            return Some(unsafe { x86::materialize_parallel(bits, weights, zero, tail) });
        }
        X86MaterializeLevel::Avx512 | X86MaterializeLevel::Avx2
            if std::arch::is_x86_feature_detected!("avx2") =>
        {
            // SAFETY: AVX2 checked above; shape checks above.
            return Some(unsafe { x86_avx2::materialize_parallel(bits, weights, zero, tail) });
        }
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if available() {
        // SAFETY: NEON availability is checked by `available`; shape and
        // length invariants above guarantee every index stays in bounds.
        return Some(unsafe { arm::materialize_parallel(bits, weights, zero, tail) });
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum X86MaterializeLevel {
    Portable,
    Avx2,
    Avx512,
}

#[cfg(target_arch = "x86_64")]
fn x86_materialize_level() -> X86MaterializeLevel {
    static LEVEL: std::sync::OnceLock<X86MaterializeLevel> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let has_avx512 = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
            && std::arch::is_x86_feature_detected!("gfni");
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        match std::env::var("DOVETAIL_BIT_TEST_MATERIALIZE")
            .ok()
            .as_deref()
        {
            Some("portable") => X86MaterializeLevel::Portable,
            Some("avx2") if has_avx2 => X86MaterializeLevel::Avx2,
            Some("avx512") if has_avx512 => X86MaterializeLevel::Avx512,
            _ => {
                if has_avx512 {
                    X86MaterializeLevel::Avx512
                } else if has_avx2 {
                    X86MaterializeLevel::Avx2
                } else {
                    X86MaterializeLevel::Portable
                }
            }
        }
    })
}

#[cfg(target_arch = "x86_64")]
#[must_use]
pub fn available() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("gfni")
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[must_use]
pub fn available() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
)))]
pub fn available() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    #[allow(clippy::wildcard_imports)] // Only parallel builds import the Rayon traits.
    use super::*;
    #[cfg(target_arch = "x86_64")]
    use crate::field::{F, MODULUS};
    use jolt_field::Ring as _;
    use jolt_field::Zero;
    use std::arch::x86_64::{
        __m512i, _mm256_castsi128_si256, _mm256_inserti128_si256, _mm512_add_epi64,
        _mm512_castsi256_si512, _mm512_cmp_epu64_mask, _mm512_cvtepu8_epi64,
        _mm512_gf2p8affine_epi64_epi8, _mm512_i64gather_epi64, _mm512_inserti64x4,
        _mm512_loadu_si512, _mm512_mask_add_epi64, _mm512_permutexvar_epi8, _mm512_set1_epi64,
        _mm512_storeu_si512, _mm512_sub_epi64, _mm_loadl_epi64, _mm_loadu_si128, _MM_CMPINT_LT,
    };

    // GFNI interprets byte 7 of each 64-bit matrix as output row zero.
    // Reverse source rows while transposing the 8x8 matrix of source bytes.
    const fn transpose_indices() -> [u8; 64] {
        let mut out = [0; 64];
        let mut column = 0;
        while column < 8 {
            let mut row = 0;
            while row < 8 {
                out[8 * column + row] = (8 * (7 - row) + column) as u8;
                row += 1;
            }
            column += 1;
        }
        out
    }
    const TRANSPOSE: [u8; 64] = transpose_indices();

    /// `2^64 mod MODULUS` for `MODULUS = 2^64 - 59`.
    const EPSILON: u64 = 59;

    /// Canonical addition of eight residues in [0,p). Compute a-(p-b),
    /// adding p back exactly on unsigned borrow. No widened limbs required.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn add(a: __m512i, b: __m512i, modulus: __m512i) -> __m512i {
        let gap = _mm512_sub_epi64(modulus, b);
        let difference = _mm512_sub_epi64(a, gap);
        let borrow = _mm512_cmp_epu64_mask::<{ _MM_CMPINT_LT }>(a, gap);
        _mm512_mask_add_epi64(difference, borrow, difference, modulus)
    }

    /// Lazy modular addition for `a in [0, 2^64)` and canonical `b in [0, MODULUS)`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn add_lazy(a: __m512i, b: __m512i, eps: __m512i) -> __m512i {
        let sum = _mm512_add_epi64(a, b);
        let carry = _mm512_cmp_epu64_mask::<{ _MM_CMPINT_LT }>(sum, a);
        _mm512_mask_add_epi64(sum, carry, sum, eps)
    }

    #[inline]
    fn canonicalize(v: u64) -> F {
        F::from_u64(if v >= MODULUS { v - MODULUS } else { v })
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,gfni")]
    #[allow(clippy::cast_possible_wrap)] // GFNI needs all eight basis bits, including bit 63.
    unsafe fn transpose(rows: &[u64; 8]) -> [u8; 64] {
        // SAFETY: both arrays have exactly one complete 512-bit vector.
        unsafe {
            let source = _mm512_loadu_si512(rows.as_ptr().cast());
            let indices = _mm512_loadu_si512(TRANSPOSE.as_ptr().cast());
            let matrix = _mm512_permutexvar_epi8(indices, source);
            // Little-endian bytes are the eight basis vectors 1,2,...,128.
            let basis = _mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64);
            let masks = _mm512_gf2p8affine_epi64_epi8::<0>(basis, matrix);
            let mut out = [0u8; 64];
            _mm512_storeu_si512(out.as_mut_ptr().cast(), masks);
            out
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,gfni")]
    #[allow(clippy::cast_possible_wrap)] // The signed broadcast preserves all modulus bits.
    pub(super) unsafe fn materialize(bits: &PackedBits, weights: &[E], tail: usize) -> Vec<E> {
        const TILE: usize = 512;
        let tables: Vec<[Vec<u64>; 2]> = weights
            .chunks(8)
            .map(|ws| {
                let mut sums = vec![E::zero(); 1 << ws.len()];
                for mask in 1..sums.len() {
                    sums[mask] = sums[mask & (mask - 1)] + ws[mask.trailing_zeros() as usize];
                }
                [
                    sums.iter().map(|x| x.c0().to_canonical_u64()).collect(),
                    sums.iter().map(|x| x.c1().to_canonical_u64()).collect(),
                ]
            })
            .collect();
        let mut output = vec![E::zero(); tail];
        let words = tail / 64;
        let modulus = _mm512_set1_epi64(MODULUS as i64);
        for (tile_index, tile) in output.chunks_mut(TILE).enumerate() {
            let mut c0 = [0u64; TILE];
            let mut c1 = [0u64; TILE];
            let first_word = tile_index * (TILE / 64);
            for (chunk, table) in tables.iter().enumerate() {
                let row_count = (weights.len() - 8 * chunk).min(8);
                for local_word in 0..tile.len() / 64 {
                    let mut rows = [0u64; 8];
                    for (row, word) in rows.iter_mut().enumerate().take(row_count) {
                        *word = bits.words()[(8 * chunk + row) * words + first_word + local_word];
                    }
                    // SAFETY: features were checked at the public entry point.
                    let masks = unsafe { transpose(&rows) };
                    for group in 0..8 {
                        let offset = 64 * local_word + 8 * group;
                        // SAFETY: each mask load has eight bytes; widening
                        // produces indices below 2^row_count. Missing source
                        // rows were zero-filled, so both gathers stay inside
                        // their tables even for startup depths below three.
                        // Output vectors lie inside the current complete tile
                        // word; c0/c1 each contain TILE initialized residues.
                        unsafe {
                            let bytes = _mm_loadl_epi64(masks.as_ptr().add(8 * group).cast());
                            let indices = _mm512_cvtepu8_epi64(bytes);
                            let b0 = _mm512_i64gather_epi64::<8>(indices, table[0].as_ptr().cast());
                            let b1 = _mm512_i64gather_epi64::<8>(indices, table[1].as_ptr().cast());
                            let (sum0, sum1) = if chunk == 0 {
                                (b0, b1)
                            } else {
                                (
                                    add(
                                        _mm512_loadu_si512(c0.as_ptr().add(offset).cast()),
                                        b0,
                                        modulus,
                                    ),
                                    add(
                                        _mm512_loadu_si512(c1.as_ptr().add(offset).cast()),
                                        b1,
                                        modulus,
                                    ),
                                )
                            };
                            _mm512_storeu_si512(c0.as_mut_ptr().add(offset).cast(), sum0);
                            _mm512_storeu_si512(c1.as_mut_ptr().add(offset).cast(), sum1);
                        }
                    }
                }
            }
            for (i, value) in tile.iter_mut().enumerate() {
                *value = E::new(F::from_u64(c0[i]), F::from_u64(c1[i]));
            }
        }
        output
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512vbmi,gfni")]
    #[allow(clippy::cast_possible_wrap)] // GFNI needs basis bit 63 and EPSILON is 59.
    unsafe fn materialize_tile(
        words_slice: &[u64],
        live: usize,
        block_words: usize,
        zero: &[bool],
        active: &[(usize, usize, Vec<[u64; 2]>)],
        first_word: usize,
        tile: &mut [std::mem::MaybeUninit<E>],
    ) {
        const TILE: usize = 1024;
        let mut acc = [[0_u64; 2]; TILE];
        let eps = _mm512_set1_epi64(EPSILON as i64);
        let t_idx = _mm512_loadu_si512(TRANSPOSE.as_ptr().cast());
        let basis = _mm512_set1_epi64(0x8040_2010_0804_0201_u64 as i64);
        let tile_words = tile.len() / 64;
        // Keep one 4 KiB LUT hot in L1d alongside the 16 KiB tile accumulator
        // (20 KiB total < 32 KiB L1d) across all 16 words of the tile.
        for &(chunk, row_count, ref table) in active {
            let lut_ptr = table.as_ptr();
            for local_word in 0..tile_words {
                let mut rows = [0u64; 8];
                let mut any = 0u64;
                for (row, slot) in rows.iter_mut().enumerate().take(row_count) {
                    if !zero[8 * chunk + row] {
                        let idx = (8 * chunk + row) * block_words + first_word + local_word;
                        if idx < live {
                            let w = words_slice[idx];
                            *slot = w;
                            any |= w;
                        }
                    }
                }
                if any == 0 {
                    continue;
                }
                // SAFETY: features were checked at the public entry point.
                let masks = unsafe {
                    let source = _mm512_loadu_si512(rows.as_ptr().cast());
                    let matrix = _mm512_permutexvar_epi8(t_idx, source);
                    let m = _mm512_gf2p8affine_epi64_epi8::<0>(basis, matrix);
                    let mut out = [0_u8; 64];
                    _mm512_storeu_si512(out.as_mut_ptr().cast(), m);
                    out
                };
                let dst_base = acc.as_mut_ptr().add(64 * local_word);
                for group in 0..16_usize {
                    let off = 4 * group;
                    // SAFETY: each mask byte is < 2^row_count == table.len(), and dst_base + off..off+4
                    // lies within acc[0..TILE].
                    unsafe {
                        let m0 = usize::from(*masks.get_unchecked(off));
                        let m1 = usize::from(*masks.get_unchecked(off + 1));
                        let m2 = usize::from(*masks.get_unchecked(off + 2));
                        let m3 = usize::from(*masks.get_unchecked(off + 3));
                        let v0 = _mm_loadu_si128(lut_ptr.add(m0).cast());
                        let v1 = _mm_loadu_si128(lut_ptr.add(m1).cast());
                        let v2 = _mm_loadu_si128(lut_ptr.add(m2).cast());
                        let v3 = _mm_loadu_si128(lut_ptr.add(m3).cast());
                        let lo = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v0), v1);
                        let hi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v2), v3);
                        let b = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                        let a = _mm512_loadu_si512(dst_base.add(off).cast());
                        _mm512_storeu_si512(dst_base.add(off).cast(), add_lazy(a, b, eps));
                    }
                }
            }
        }
        for (i, slot) in tile.iter_mut().enumerate() {
            slot.write(E::new(canonicalize(acc[i][0]), canonicalize(acc[i][1])));
        }
    }

    pub(super) unsafe fn materialize_parallel(
        bits: &PackedBits,
        weights: &[E],
        zero: &[bool],
        tail: usize,
    ) -> Vec<E> {
        const TILE: usize = 1024;
        let active: Vec<(usize, usize, Vec<[u64; 2]>)> = weights
            .chunks(8)
            .enumerate()
            .filter(|(chunk, ws)| (0..ws.len()).any(|j| !zero[8 * chunk + j]))
            .map(|(chunk, ws)| {
                let mut sums = vec![E::zero(); 1 << ws.len()];
                for mask in 1..sums.len() {
                    sums[mask] = sums[mask & (mask - 1)] + ws[mask.trailing_zeros() as usize];
                }
                let packed: Vec<[u64; 2]> = sums
                    .iter()
                    .map(|x| [x.c0().to_canonical_u64(), x.c1().to_canonical_u64()])
                    .collect();
                (chunk, ws.len(), packed)
            })
            .collect();
        if active.is_empty() {
            return vec![E::zero(); tail];
        }
        // Allocate uninitialized capacity so worker threads fault and fill pages in parallel
        // without a single-threaded zero-fill pass over the dense table.
        let mut output: Vec<E> = Vec::with_capacity(tail);
        let spare = &mut output.spare_capacity_mut()[..tail];
        let block_words = tail / 64;
        let words_slice = bits.words();
        let live = bits.live_words();
        let run_tile = |(tile_index, tile): (usize, &mut [std::mem::MaybeUninit<E>])| {
            let first_word = tile_index * (TILE / 64);
            // SAFETY: caller verified AVX-512F/VL/BW/VBMI/GFNI availability.
            unsafe {
                materialize_tile(
                    words_slice,
                    live,
                    block_words,
                    zero,
                    &active,
                    first_word,
                    tile,
                );
            }
        };
        #[cfg(feature = "parallel")]
        spare.par_chunks_mut(TILE).enumerate().for_each(run_tile);
        #[cfg(not(feature = "parallel"))]
        spare.chunks_mut(TILE).enumerate().for_each(run_tile);
        // SAFETY: `materialize_tile` writes every element of every tile, covering `0..tail`.
        unsafe {
            output.set_len(tail);
        }
        output
    }

    #[cfg(test)]
    pub(super) unsafe fn transpose_for_test(rows: &[u64; 8]) -> [u8; 64] {
        // SAFETY: the test gates this call on available(),
        // checking AVX-512F/BW/VBMI and GFNI. The eight words, permutation
        // indices and private output each span one unaligned 64-byte vector.
        unsafe { transpose(rows) }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86_avx2 {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::field::{F, MODULUS};
    use crate::simd_contract::avx2::{add_mod_lazy_avx2, transpose_8x64_avx2, EPSILON, SIGN_BIT};
    use jolt_field::{Ring as _, Zero};
    use std::arch::x86_64::{
        _mm256_castsi128_si256, _mm256_inserti128_si256, _mm256_loadu_si256, _mm256_set1_epi64x,
        _mm256_storeu_si256, _mm_loadu_si128,
    };

    #[inline]
    fn canonicalize(v: u64) -> F {
        F::from_u64(if v >= MODULUS { v - MODULUS } else { v })
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_possible_wrap)]
    unsafe fn materialize_tile(
        words_slice: &[u64],
        live: usize,
        block_words: usize,
        zero: &[bool],
        active: &[(usize, usize, Vec<[u64; 2]>)],
        first_word: usize,
        tile: &mut [std::mem::MaybeUninit<E>],
    ) {
        const TILE: usize = 1024;
        let mut acc = [[0_u64; 2]; TILE];
        let eps = _mm256_set1_epi64x(EPSILON as i64);
        let sign = _mm256_set1_epi64x(SIGN_BIT);
        let tile_words = tile.len() / 64;
        for &(chunk, row_count, ref table) in active {
            let lut_ptr = table.as_ptr();
            for local_word in 0..tile_words {
                let mut rows = [0u64; 8];
                let mut any = 0u64;
                for (row, slot) in rows.iter_mut().enumerate().take(row_count) {
                    if !zero[8 * chunk + row] {
                        let idx = (8 * chunk + row) * block_words + first_word + local_word;
                        if idx < live {
                            let w = words_slice[idx];
                            *slot = w;
                            any |= w;
                        }
                    }
                }
                if any == 0 {
                    continue;
                }
                // SAFETY: caller verified AVX2.
                let masks = unsafe { transpose_8x64_avx2(&rows) };
                let dst_base = acc.as_mut_ptr().add(64 * local_word);
                for pair in 0..32_usize {
                    let off = 2 * pair;
                    // SAFETY: each mask byte is `< 2^row_count == table.len()`, and
                    // `dst_base + off..off+2` lies within `acc[0..TILE]`.
                    unsafe {
                        let m0 = usize::from(*masks.get_unchecked(off));
                        let m1 = usize::from(*masks.get_unchecked(off + 1));
                        if (m0 | m1) == 0 {
                            continue;
                        }
                        let v0 = _mm_loadu_si128(lut_ptr.add(m0).cast());
                        let v1 = _mm_loadu_si128(lut_ptr.add(m1).cast());
                        let b = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v0), v1);
                        let a = _mm256_loadu_si256(dst_base.add(off).cast());
                        _mm256_storeu_si256(
                            dst_base.add(off).cast(),
                            add_mod_lazy_avx2(a, b, eps, sign),
                        );
                    }
                }
            }
        }
        for (i, slot) in tile.iter_mut().enumerate() {
            slot.write(E::new(canonicalize(acc[i][0]), canonicalize(acc[i][1])));
        }
    }

    pub(super) unsafe fn materialize_parallel(
        bits: &PackedBits,
        weights: &[E],
        zero: &[bool],
        tail: usize,
    ) -> Vec<E> {
        const TILE: usize = 1024;
        let active: Vec<(usize, usize, Vec<[u64; 2]>)> = weights
            .chunks(8)
            .enumerate()
            .filter(|(chunk, ws)| (0..ws.len()).any(|j| !zero[8 * chunk + j]))
            .map(|(chunk, ws)| {
                let mut sums = vec![E::zero(); 1 << ws.len()];
                for mask in 1..sums.len() {
                    sums[mask] = sums[mask & (mask - 1)] + ws[mask.trailing_zeros() as usize];
                }
                let packed: Vec<[u64; 2]> = sums
                    .iter()
                    .map(|x| [x.c0().to_canonical_u64(), x.c1().to_canonical_u64()])
                    .collect();
                (chunk, ws.len(), packed)
            })
            .collect();
        if active.is_empty() {
            return vec![E::zero(); tail];
        }
        let mut output: Vec<E> = Vec::with_capacity(tail);
        let spare = &mut output.spare_capacity_mut()[..tail];
        let block_words = tail / 64;
        let words_slice = bits.words();
        let live = bits.live_words();
        let run_tile = |(tile_index, tile): (usize, &mut [std::mem::MaybeUninit<E>])| {
            let first_word = tile_index * (TILE / 64);
            // SAFETY: caller verified AVX2 availability.
            unsafe {
                materialize_tile(
                    words_slice,
                    live,
                    block_words,
                    zero,
                    &active,
                    first_word,
                    tile,
                );
            }
        };
        #[cfg(feature = "parallel")]
        spare.par_chunks_mut(TILE).enumerate().for_each(run_tile);
        #[cfg(not(feature = "parallel"))]
        spare.chunks_mut(TILE).enumerate().for_each(run_tile);
        // SAFETY: `materialize_tile` writes every element of every tile, covering `0..tail`.
        unsafe {
            output.set_len(tail);
        }
        output
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[allow(unsafe_code)]
pub(crate) mod arm {
    #[allow(clippy::wildcard_imports)] // Only parallel builds import the Rayon traits.
    use super::*;
    use crate::field::{F, MODULUS};
    use core::arch::aarch64::{
        uint64x2_t, vaddq_u64, vandq_u64, vcltq_u64, vdupq_n_u64, veorq_u64, vld1q_u64,
        vreinterpretq_u32_u8, vreinterpretq_u64_u32, vreinterpretq_u8_u64, vshlq_n_u64,
        vshrq_n_u64, vst1q_u64, vst1q_u8, vsubq_u64, vzip1q_u32, vzip1q_u8, vzip2q_u32, vzip2q_u8,
    };
    use jolt_field::{Ring as _, Zero};

    /// `2^64 mod MODULUS` for `MODULUS = 2^64 - 59`.
    pub(crate) const EPSILON: u64 = 59;

    /// Canonical addition of two residues in `[0, p)` held in a `uint64x2_t`.
    ///
    /// Computes `a - (p - b)` and adds `p` back on unsigned borrow.
    ///
    /// # Safety
    /// The caller must establish NEON support. For canonical output, pass
    /// canonical coordinates in both operands and `MODULUS` in both modulus lanes.
    #[inline(always)]
    pub(crate) unsafe fn add_mod(a: uint64x2_t, b: uint64x2_t, modulus: uint64x2_t) -> uint64x2_t {
        // SAFETY: caller verified NEON availability; register-only instructions.
        unsafe {
            let gap = vsubq_u64(modulus, b);
            let diff = vsubq_u64(a, gap);
            let borrow = vcltq_u64(a, gap);
            vaddq_u64(diff, vandq_u64(borrow, modulus))
        }
    }

    /// Lazy modular addition for `a in [0, 2^64)` and canonical `b in [0, MODULUS)`.
    ///
    /// When `a + b >= 2^64`, `sum = a + b - 2^64 <= 2^64 - 61`, so adding
    /// `EPSILON = 59` produces `sum + 59 <= 2^64 - 2 < 2^64` without double
    /// wrap while preserving congruence modulo `MODULUS = 2^64 - 59`.
    ///
    /// # Safety
    /// The caller must establish NEON support. For the carry bound above,
    /// use canonical coordinates in `b` and `EPSILON` in both lanes of `eps`.
    #[inline(always)]
    pub(crate) unsafe fn add_mod_lazy(a: uint64x2_t, b: uint64x2_t, eps: uint64x2_t) -> uint64x2_t {
        // SAFETY: caller verified NEON availability; register-only instructions.
        unsafe {
            let sum = vaddq_u64(a, b);
            let carry = vcltq_u64(sum, a);
            vaddq_u64(sum, vandq_u64(carry, eps))
        }
    }

    #[inline(always)]
    pub(crate) fn canonicalize(v: u64) -> F {
        F::from_u64(if v >= MODULUS { v - MODULUS } else { v })
    }

    /// Transpose two independent 8x8 bit matrices stored in the two `u64` lanes.
    #[inline(always)]
    unsafe fn bit_transpose_2x8x8(mut x: uint64x2_t) -> uint64x2_t {
        // SAFETY: caller verified NEON availability; register-only instructions.
        unsafe {
            let m1 = vdupq_n_u64(0x00aa_00aa_00aa_00aa);
            let t = vandq_u64(veorq_u64(x, vshrq_n_u64::<7>(x)), m1);
            x = veorq_u64(x, veorq_u64(t, vshlq_n_u64::<7>(t)));
            let m2 = vdupq_n_u64(0x0000_cccc_0000_cccc);
            let t = vandq_u64(veorq_u64(x, vshrq_n_u64::<14>(x)), m2);
            x = veorq_u64(x, veorq_u64(t, vshlq_n_u64::<14>(t)));
            let m3 = vdupq_n_u64(0x0000_0000_f0f0_f0f0);
            let t = vandq_u64(veorq_u64(x, vshrq_n_u64::<28>(x)), m3);
            veorq_u64(x, veorq_u64(t, vshlq_n_u64::<28>(t)))
        }
    }

    /// Transpose an 8x64 bit matrix (`rows[0..8]`) into 64 column bytes where bit
    /// `r` of `out[bit]` equals bit `bit` of `rows[r]`.
    ///
    /// # Safety
    /// The caller must establish NEON support. The array types cover all
    /// four two-word loads and four 16-byte stores at element alignment.
    #[inline(always)]
    pub(crate) unsafe fn transpose_8x64(rows: &[u64; 8]) -> [u8; 64] {
        // SAFETY: caller verified NEON availability; `rows` holds 8 contiguous
        // `u64` words (64 bytes) and `out` holds 64 writable bytes.
        unsafe {
            let p = rows.as_ptr();
            let v0 = vreinterpretq_u8_u64(vld1q_u64(p));
            let v1 = vreinterpretq_u8_u64(vld1q_u64(p.add(2)));
            let v2 = vreinterpretq_u8_u64(vld1q_u64(p.add(4)));
            let v3 = vreinterpretq_u8_u64(vld1q_u64(p.add(6)));

            let t0 = vzip1q_u8(v0, v1);
            let t1 = vzip2q_u8(v0, v1);
            let t2 = vzip1q_u8(v2, v3);
            let t3 = vzip2q_u8(v2, v3);

            let u0 = vreinterpretq_u32_u8(vzip1q_u8(t0, t1));
            let u1 = vreinterpretq_u32_u8(vzip2q_u8(t0, t1));
            let u2 = vreinterpretq_u32_u8(vzip1q_u8(t2, t3));
            let u3 = vreinterpretq_u32_u8(vzip2q_u8(t2, t3));

            let c01 = bit_transpose_2x8x8(vreinterpretq_u64_u32(vzip1q_u32(u0, u2)));
            let c23 = bit_transpose_2x8x8(vreinterpretq_u64_u32(vzip2q_u32(u0, u2)));
            let c45 = bit_transpose_2x8x8(vreinterpretq_u64_u32(vzip1q_u32(u1, u3)));
            let c67 = bit_transpose_2x8x8(vreinterpretq_u64_u32(vzip2q_u32(u1, u3)));

            let mut out = [0_u8; 64];
            let dst = out.as_mut_ptr();
            vst1q_u8(dst, vreinterpretq_u8_u64(c01));
            vst1q_u8(dst.add(16), vreinterpretq_u8_u64(c23));
            vst1q_u8(dst.add(32), vreinterpretq_u8_u64(c45));
            vst1q_u8(dst.add(48), vreinterpretq_u8_u64(c67));
            out
        }
    }

    /// Build a 256-entry packed `[[u64; 2]; 256]` subset-sum table of canonical
    /// `(c0, c1)` pairs from `<= 8` weights using NEON doubling.
    ///
    /// # Safety
    /// Require NEON and at most eight weights even in release builds.
    /// Each step doubles the initialized prefix, so a ninth weight would
    /// write past entry 255. Supply `MODULUS` in both lanes for canonical sums.
    pub(crate) unsafe fn build_packed_lut(weights: &[E], modulus: uint64x2_t) -> [[u64; 2]; 256] {
        let mut lut = [[0_u64; 2]; 256];
        let count = weights.len();
        debug_assert!(count <= 8);
        for (bit, weight) in weights.iter().enumerate() {
            let span = 1_usize << bit;
            let w = [
                weight.c0().to_canonical_u64(),
                weight.c1().to_canonical_u64(),
            ];
            // SAFETY: caller verified NEON availability; `span + off < 256`
            // because `bit < count <= 8` and `off < span`. Deriving both read
            // and write pointers from the same mutable base keeps disjoint
            // accesses valid under Stacked Borrows.
            unsafe {
                let wv = vld1q_u64(w.as_ptr());
                let base = lut.as_mut_ptr();
                let dst = base.add(span);
                for off in 0..span {
                    let a = vld1q_u64(base.add(off).cast());
                    vst1q_u64(dst.add(off).cast(), add_mod(a, wv, modulus));
                }
            }
        }
        lut
    }

    /// Lazily accumulate 64 packed `[c0, c1]` entries from `lut` indexed by `masks`
    /// into `dst[0..64]`, unrolled 4x to saturate NEON execution pipelines.
    ///
    /// # Safety
    /// Require NEON. For the whole call, `lut_ptr` must point into a live
    /// allocation with initialized, readable pairs through the largest mask
    /// index. `dst_ptr` must give exclusive read/write access to 64 initialized
    /// pairs in one allocation, disjoint from the table and masks. Both pointers
    /// require `u64` alignment. Use canonical table limbs and broadcast `EPSILON`
    /// for the carry correction in `add_mod_lazy`.
    #[inline(always)]
    pub(crate) unsafe fn accumulate_word_packed_raw(
        masks: &[u8; 64],
        lut_ptr: *const [u64; 2],
        dst_ptr: *mut [u64; 2],
        eps: uint64x2_t,
    ) {
        let masks_ptr = masks.as_ptr();
        for group in 0..16_usize {
            let off = 4 * group;
            // SAFETY: caller ensures every byte in `masks` is a valid index
            // into `lut_ptr`, and `dst_ptr` is valid for 64 writable `[u64; 2]`.
            unsafe {
                let q = u32::from_le(masks_ptr.add(off).cast::<u32>().read_unaligned());
                let m0 = (q & 0xff) as usize;
                let m1 = ((q >> 8) & 0xff) as usize;
                let m2 = ((q >> 16) & 0xff) as usize;
                let m3 = (q >> 24) as usize;

                let b0 = vld1q_u64(lut_ptr.add(m0).cast());
                let b1 = vld1q_u64(lut_ptr.add(m1).cast());
                let b2 = vld1q_u64(lut_ptr.add(m2).cast());
                let b3 = vld1q_u64(lut_ptr.add(m3).cast());

                let a0 = vld1q_u64(dst_ptr.add(off).cast());
                let a1 = vld1q_u64(dst_ptr.add(off + 1).cast());
                let a2 = vld1q_u64(dst_ptr.add(off + 2).cast());
                let a3 = vld1q_u64(dst_ptr.add(off + 3).cast());

                vst1q_u64(dst_ptr.add(off).cast(), add_mod_lazy(a0, b0, eps));
                vst1q_u64(dst_ptr.add(off + 1).cast(), add_mod_lazy(a1, b1, eps));
                vst1q_u64(dst_ptr.add(off + 2).cast(), add_mod_lazy(a2, b2, eps));
                vst1q_u64(dst_ptr.add(off + 3).cast(), add_mod_lazy(a3, b3, eps));
            }
        }
    }

    /// L1d sub-tile width in field elements (`16 KiB` accumulator, `128 B` per slice).
    const SUB_TILE: usize = 1024;
    /// L2 macro-tile width in field elements (`256 KiB` accumulator, `2 KiB` sequential per slice).
    const MACRO_TILE: usize = 16_384;
    /// Active 8-slice chunks per macro-tile pass (`<= 48` slices, `<= 24 KiB` LUTs + `16 KiB` sub-tile in L1d).
    const CHUNK_GROUP: usize = 6;

    /// Read-only source metadata shared across macro-tiles.
    struct MaterializeSource<'a> {
        words: &'a [u64],
        live: usize,
        block_words: usize,
        zero: &'a [bool],
        active: &'a [(usize, usize, Vec<[u64; 2]>)],
    }

    unsafe fn materialize_macro_tile(
        src: &MaterializeSource<'_>,
        macro_first_word: usize,
        tile: &mut [std::mem::MaybeUninit<E>],
        macro_acc: &mut [[u64; 2]],
    ) {
        debug_assert!(
            !src.active.is_empty()
                && tile.len() <= MACRO_TILE
                && tile.len() <= macro_acc.len()
                && tile.len().is_multiple_of(64)
        );
        // SAFETY: caller verified NEON availability.
        let eps = unsafe { vdupq_n_u64(EPSILON) };
        let num_groups = src.active.len().div_ceil(CHUNK_GROUP);

        for (cg_idx, group) in src.active.chunks(CHUNK_GROUP).enumerate() {
            let is_first = cg_idx == 0;
            let is_last = cg_idx + 1 == num_groups;

            let mut sub_off = 0_usize;
            while sub_off < tile.len() {
                let sub_len = SUB_TILE.min(tile.len() - sub_off);
                let sub_words = sub_len / 64;
                let sub_first_word = macro_first_word + (sub_off / 64);

                // When only one chunk group exists, reuse the leading 16 KiB of
                // `macro_acc` so the accumulator never leaves L1d.
                let acc_slice = if num_groups == 1 {
                    &mut macro_acc[..sub_len]
                } else {
                    &mut macro_acc[sub_off..sub_off + sub_len]
                };
                if is_first {
                    acc_slice.fill([0_u64; 2]);
                }

                for &(chunk, row_count, ref table) in group {
                    let mut active_rows = [(0_usize, 0_usize); 8];
                    let mut active_row_count = 0_usize;
                    let row_base = 8 * chunk;
                    for row in 0..row_count {
                        if !src.zero[row_base + row] {
                            let base_idx = (row_base + row) * src.block_words + sub_first_word;
                            if base_idx < src.live {
                                active_rows[active_row_count] = (row, base_idx);
                                active_row_count += 1;
                            }
                        }
                    }
                    if active_row_count == 0 {
                        continue;
                    }

                    let lut_ptr = table.as_ptr();
                    for local_word in 0..sub_words {
                        let mut rows = [0_u64; 8];
                        let mut any = 0_u64;
                        for &(row, base_idx) in &active_rows[..active_row_count] {
                            let idx = base_idx + local_word;
                            if idx < src.live {
                                let w = src.words[idx];
                                rows[row] = w;
                                any |= w;
                            }
                        }
                        if any == 0 {
                            continue;
                        }
                        // SAFETY: caller verified NEON availability; zero-filled missing
                        // rows keep every mask byte strictly below `2^row_count == table.len()`,
                        // and `64 * local_word + 64 <= sub_len == acc_slice.len()`.
                        unsafe {
                            let masks = transpose_8x64(&rows);
                            let dst_base = acc_slice.as_mut_ptr().add(64 * local_word);
                            accumulate_word_packed_raw(&masks, lut_ptr, dst_base, eps);
                        }
                    }
                }

                if is_last {
                    for (slot, val) in tile[sub_off..sub_off + sub_len]
                        .iter_mut()
                        .zip(acc_slice.iter())
                    {
                        slot.write(E::new(canonicalize(val[0]), canonicalize(val[1])));
                    }
                }
                sub_off += sub_len;
            }
        }
    }

    pub(super) unsafe fn materialize(bits: &PackedBits, weights: &[E], tail: usize) -> Vec<E> {
        let zero = vec![false; weights.len()];
        // SAFETY: forwarded from caller; `zero.len() == weights.len()`.
        unsafe { materialize_parallel(bits, weights, &zero, tail) }
    }

    pub(super) unsafe fn materialize_parallel(
        bits: &PackedBits,
        weights: &[E],
        zero: &[bool],
        tail: usize,
    ) -> Vec<E> {
        // SAFETY: caller verified NEON availability.
        let modulus = unsafe { vdupq_n_u64(MODULUS) };
        let active: Vec<(usize, usize, Vec<[u64; 2]>)> = weights
            .chunks(8)
            .enumerate()
            .filter(|(chunk, ws)| (0..ws.len()).any(|j| !zero[8 * chunk + j]))
            .map(|(chunk, ws)| {
                // SAFETY: caller verified NEON availability; `ws.len() <= 8`.
                let full = unsafe { build_packed_lut(ws, modulus) };
                let packed = full[..(1_usize << ws.len())].to_vec();
                (chunk, ws.len(), packed)
            })
            .collect();
        if active.is_empty() {
            return vec![E::zero(); tail];
        }
        // Allocate uninitialized capacity so worker threads fault and fill pages
        // in parallel without a single-threaded zero-fill pass over the table.
        let mut output: Vec<E> = Vec::with_capacity(tail);
        let spare = &mut output.spare_capacity_mut()[..tail];
        let src = MaterializeSource {
            words: bits.words(),
            live: bits.live_words(),
            block_words: tail / 64,
            zero,
            active: &active,
        };
        let acc_len = MACRO_TILE.min(tail);
        let run_macro_tile =
            |macro_acc: &mut Vec<[u64; 2]>,
             (tile_index, tile): (usize, &mut [std::mem::MaybeUninit<E>])| {
                let macro_first_word = tile_index * (MACRO_TILE / 64);
                // SAFETY: caller verified NEON availability and shape invariants;
                // `macro_acc.len() == acc_len >= tile.len()`.
                unsafe {
                    materialize_macro_tile(&src, macro_first_word, tile, macro_acc);
                }
            };
        #[cfg(feature = "parallel")]
        spare
            .par_chunks_mut(MACRO_TILE)
            .enumerate()
            .for_each_init(|| vec![[0_u64; 2]; acc_len], run_macro_tile);
        #[cfg(not(feature = "parallel"))]
        {
            let mut macro_acc = vec![[0_u64; 2]; acc_len];
            for item in spare.chunks_mut(MACRO_TILE).enumerate() {
                run_macro_tile(&mut macro_acc, item);
            }
        }
        // SAFETY: `materialize_macro_tile` writes every element of every macro-tile, covering `0..tail`.
        unsafe {
            output.set_len(tail);
        }
        output
    }

    #[cfg(test)]
    pub(super) unsafe fn transpose_for_test(rows: &[u64; 8]) -> [u8; 64] {
        // SAFETY: forwarded from test's NEON guard.
        unsafe { transpose_8x64(rows) }
    }
}

#[cfg(test)]
fn materialize_selected() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        x86_materialize_level() != X86MaterializeLevel::Portable
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        available()
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )))]
    {
        false
    }
}

#[cfg(test)]
mod tests;
