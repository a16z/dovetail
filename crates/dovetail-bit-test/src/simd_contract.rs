//! Vectorized bit-slice contraction kernels (GFNI + AVX-512 on `x86_64`,
//! NEON on aarch64, portable fallback otherwise).
//!
//! Contracts packed 256-bit-per-record bit slices against record equality tables
//! and binary-to-prime-lift chunk factors without exposing `unsafe` to callers.

use crate::field::{E, F};
use jolt_field::{Ring as _, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Bits per record in one slice.
pub const SLICE_RECORD_BITS: usize = 256;
/// Packed `u64` words per record in one slice.
pub const SLICE_RECORD_WORDS: usize = SLICE_RECORD_BITS / 64;
/// Low-record bits in the parity bridge's first chunk (`2^6 = 64` low records).
pub const BRIDGE_LOW_RECORDS: usize = 64;
/// Per-slice multi-group contractions paired with binary-to-prime-lift contractions.
pub type GroupsAndBridge = (Vec<Vec<[E; SLICE_RECORD_BITS]>>, Vec<E>);

/// Build a 256-entry subset-sum table of canonical `(c0, c1)` limbs from `<= 8` weights.
fn build_octet_lut_portable(weights: &[E]) -> ([u64; 256], [u64; 256]) {
    debug_assert!(!weights.is_empty() && weights.len() <= 8);
    let mut sums = [E::zero(); 256];
    let limit = 1_usize << weights.len();
    for mask in 1..limit {
        let bit = mask.trailing_zeros() as usize;
        sums[mask] = sums[mask & (mask - 1)] + weights[bit];
    }
    let mut c0 = [0_u64; 256];
    let mut c1 = [0_u64; 256];
    for mask in 0..limit {
        c0[mask] = sums[mask].c0().to_canonical_u64();
        c1[mask] = sums[mask].c1().to_canonical_u64();
    }
    (c0, c1)
}

/// Portable reference implementation of [`contract_slices_groups`].
///
/// Contracts each listed slice `s` in `slice_indices` against each record weight
/// vector `group_weights[g]` (`len == records`), returning `out[pos][g][i]` for
/// `pos in 0..slice_indices.len()`, `g in 0..group_weights.len()`, `i in 0..256`.
/// Slices not present in `slice_indices` are never read.
#[allow(clippy::items_after_statements)] // The chunk size belongs to the loop after validation.
pub fn contract_slices_groups_portable(
    words: &[u64],
    records: usize,
    slice_indices: &[usize],
    group_weights: &[&[E]],
) -> Result<Vec<Vec<[E; SLICE_RECORD_BITS]>>, String> {
    if records == 0 || !records.is_multiple_of(8) {
        return Err("records must be a positive multiple of 8".into());
    }
    let groups = group_weights.len();
    if groups == 0 {
        return Ok(vec![Vec::new(); slice_indices.len()]);
    }
    for w in group_weights {
        if w.len() != records {
            return Err("group weight length differs from record count".into());
        }
    }
    let slice_words = records * SLICE_RECORD_WORDS;
    for &s in slice_indices {
        let end = (s + 1)
            .checked_mul(slice_words)
            .ok_or_else(|| "slice index overflow".to_string())?;
        if end > words.len() {
            return Err(format!("slice {s} out of bounds"));
        }
    }

    const SLICE_CHUNK: usize = 10;
    let octets = records / 8;
    let process_chunk = |chunk: &[usize]| -> Vec<Vec<[E; SLICE_RECORD_BITS]>> {
        let count = chunk.len();
        let mut accs = vec![vec![[[0_u128; 2]; SLICE_RECORD_BITS]; groups]; count];
        for oct in 0..octets {
            let t0 = oct * 8;
            let luts: Vec<([u64; 256], [u64; 256])> = group_weights
                .iter()
                .map(|w| build_octet_lut_portable(&w[t0..t0 + 8]))
                .collect();
            for (local_s, &slice_idx) in chunk.iter().enumerate() {
                let rows = &words[slice_idx * slice_words..(slice_idx + 1) * slice_words];
                let acc = &mut accs[local_s];
                for word_idx in 0..SLICE_RECORD_WORDS {
                    let r: [u64; 8] =
                        std::array::from_fn(|k| rows[(t0 + k) * SLICE_RECORD_WORDS + word_idx]);
                    if (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0 {
                        continue;
                    }
                    let mut masks = [0_u8; 64];
                    for byte in 0..8_usize {
                        let shift = 8 * byte;
                        let packed = ((r[0] >> shift) & 0xff)
                            | (((r[1] >> shift) & 0xff) << 8)
                            | (((r[2] >> shift) & 0xff) << 16)
                            | (((r[3] >> shift) & 0xff) << 24)
                            | (((r[4] >> shift) & 0xff) << 32)
                            | (((r[5] >> shift) & 0xff) << 40)
                            | (((r[6] >> shift) & 0xff) << 48)
                            | (((r[7] >> shift) & 0xff) << 56);
                        masks[byte * 8..(byte + 1) * 8]
                            .copy_from_slice(&crate::packed_bits::transpose8(packed).to_le_bytes());
                    }
                    let coeff_base = word_idx * 64;
                    for (g, (lut0, lut1)) in luts.iter().enumerate() {
                        let dst = &mut acc[g][coeff_base..coeff_base + 64];
                        for j in 0..64 {
                            let m = usize::from(masks[j]);
                            dst[j][0] += u128::from(lut0[m]);
                            dst[j][1] += u128::from(lut1[m]);
                        }
                    }
                }
            }
        }
        accs.into_iter()
            .map(|slice_acc| {
                slice_acc
                    .into_iter()
                    .map(|g_acc| {
                        std::array::from_fn(|i| {
                            E::new(F::from_u128(g_acc[i][0]), F::from_u128(g_acc[i][1]))
                        })
                    })
                    .collect()
            })
            .collect()
    };

    #[cfg(feature = "parallel")]
    let chunks: Vec<Vec<Vec<[E; SLICE_RECORD_BITS]>>> = slice_indices
        .par_chunks(SLICE_CHUNK)
        .map(process_chunk)
        .collect();
    #[cfg(not(feature = "parallel"))]
    let chunks: Vec<Vec<Vec<[E; SLICE_RECORD_BITS]>>> = slice_indices
        .chunks(SLICE_CHUNK)
        .map(process_chunk)
        .collect();
    Ok(chunks.into_iter().flatten().collect())
}

/// Vectorized multi-group bit-slice contraction (GFNI + AVX-512 on `x86_64`,
/// NEON on little-endian aarch64, portable fallback otherwise). Slices not
/// listed in `slice_indices` are never read.
pub fn contract_slices_groups(
    words: &[u64],
    records: usize,
    slice_indices: &[usize],
    group_weights: &[&[E]],
) -> Result<Vec<Vec<[E; SLICE_RECORD_BITS]>>, String> {
    if records == 0 || !records.is_multiple_of(8) {
        return Err("records must be a positive multiple of 8".into());
    }
    if group_weights.is_empty() {
        return Ok(vec![Vec::new(); slice_indices.len()]);
    }
    for w in group_weights {
        if w.len() != records {
            return Err("group weight length differs from record count".into());
        }
    }
    let slice_words = records * SLICE_RECORD_WORDS;
    for &s in slice_indices {
        let end = (s + 1)
            .checked_mul(slice_words)
            .ok_or_else(|| "slice index overflow".to_string())?;
        if end > words.len() {
            return Err(format!("slice {s} out of bounds"));
        }
    }
    #[cfg(target_arch = "x86_64")]
    match x86_contract_level() {
        X86ContractLevel::Avx512 => {
            // SAFETY: target features checked by `x86_contract_level()`, slice/weight lengths validated.
            return Ok(unsafe {
                x86::contract_slices_groups(words, records, slice_indices, group_weights)
            });
        }
        X86ContractLevel::Avx2 => {
            // SAFETY: AVX2 checked by `x86_contract_level()`, slice/weight lengths validated.
            return Ok(unsafe {
                avx2::contract_slices_groups(words, records, slice_indices, group_weights)
            });
        }
        X86ContractLevel::Portable => {}
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if aarch64_available() {
        // SAFETY: NEON checked by `aarch64_available()`, all slice and weight lengths validated above.
        return Ok(unsafe {
            arm::contract_slices_groups(words, records, slice_indices, group_weights)
        });
    }
    contract_slices_groups_portable(words, records, slice_indices, group_weights)
}

/// Portable reference implementation of [`contract_slices_bridge`].
///
/// Contracts each listed slice `s` in `slice_indices` against the binary-to-prime-lift
/// chunk factors `e1` (length `64 * 256`) and `e2` (length `records / 64`).
/// Slices not present in `slice_indices` are never read.
pub fn contract_slices_bridge_portable(
    words: &[u64],
    records: usize,
    slice_indices: &[usize],
    e1: &[E],
    e2: &[E],
) -> Result<Vec<E>, String> {
    if records == 0 || !records.is_multiple_of(BRIDGE_LOW_RECORDS) {
        return Err("records must be a positive multiple of 64".into());
    }
    let t_hi_count = records / BRIDGE_LOW_RECORDS;
    if e1.len() != BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS {
        return Err("e1 length mismatch".into());
    }
    if e2.len() != t_hi_count {
        return Err("e2 length mismatch".into());
    }
    let slice_words = records * SLICE_RECORD_WORDS;
    for &s in slice_indices {
        let end = (s + 1)
            .checked_mul(slice_words)
            .ok_or_else(|| "slice index overflow".to_string())?;
        if end > words.len() {
            return Err(format!("slice {s} out of bounds"));
        }
    }

    let e2_luts: Vec<(usize, [u64; 256], [u64; 256])> = e2
        .chunks(8)
        .map(|chunk| {
            let (c0, c1) = build_octet_lut_portable(chunk);
            (chunk.len(), c0, c1)
        })
        .collect();

    let one_slice = |&slice_idx: &usize| -> E {
        let rows = &words[slice_idx * slice_words..(slice_idx + 1) * slice_words];
        let mut acc = vec![[[0_u128; 2]; SLICE_RECORD_BITS]; BRIDGE_LOW_RECORDS];
        for (oct, (row_count, lut0, lut1)) in e2_luts.iter().enumerate() {
            let t_hi_base = oct * 8;
            for (t_lo, dst_tlo) in acc.iter_mut().enumerate().take(BRIDGE_LOW_RECORDS) {
                for word_idx in 0..SLICE_RECORD_WORDS {
                    let mut r = [0_u64; 8];
                    let mut any = 0_u64;
                    for (k, slot) in r.iter_mut().enumerate().take(*row_count) {
                        let t = (t_hi_base + k) * BRIDGE_LOW_RECORDS + t_lo;
                        let w = rows[t * SLICE_RECORD_WORDS + word_idx];
                        *slot = w;
                        any |= w;
                    }
                    if any == 0 {
                        continue;
                    }
                    let mut masks = [0_u8; 64];
                    for byte in 0..8_usize {
                        let shift = 8 * byte;
                        let packed = ((r[0] >> shift) & 0xff)
                            | (((r[1] >> shift) & 0xff) << 8)
                            | (((r[2] >> shift) & 0xff) << 16)
                            | (((r[3] >> shift) & 0xff) << 24)
                            | (((r[4] >> shift) & 0xff) << 32)
                            | (((r[5] >> shift) & 0xff) << 40)
                            | (((r[6] >> shift) & 0xff) << 48)
                            | (((r[7] >> shift) & 0xff) << 56);
                        masks[byte * 8..(byte + 1) * 8]
                            .copy_from_slice(&crate::packed_bits::transpose8(packed).to_le_bytes());
                    }
                    let coeff_base = word_idx * 64;
                    for j in 0..64 {
                        let m = usize::from(masks[j]);
                        dst_tlo[coeff_base + j][0] += u128::from(lut0[m]);
                        dst_tlo[coeff_base + j][1] += u128::from(lut1[m]);
                    }
                }
            }
        }
        let mut total = E::zero();
        for t_lo in 0..BRIDGE_LOW_RECORDS {
            let e1_row = &e1[t_lo * SLICE_RECORD_BITS..(t_lo + 1) * SLICE_RECORD_BITS];
            let acc_row = &acc[t_lo];
            for i in 0..SLICE_RECORD_BITS {
                let [a0, a1] = acc_row[i];
                if a0 != 0 || a1 != 0 {
                    total += e1_row[i] * E::new(F::from_u128(a0), F::from_u128(a1));
                }
            }
        }
        total
    };

    #[cfg(feature = "parallel")]
    let out: Vec<E> = slice_indices.par_iter().map(one_slice).collect();
    #[cfg(not(feature = "parallel"))]
    let out: Vec<E> = slice_indices.iter().map(one_slice).collect();
    Ok(out)
}

/// Vectorized binary-to-prime-lift bit-slice contraction (GFNI + AVX-512 on `x86_64`,
/// NEON on aarch64, portable fallback otherwise). Slices not listed in
/// `slice_indices` are never read.
pub fn contract_slices_bridge(
    words: &[u64],
    records: usize,
    slice_indices: &[usize],
    e1: &[E],
    e2: &[E],
) -> Result<Vec<E>, String> {
    if records == 0 || !records.is_multiple_of(BRIDGE_LOW_RECORDS) {
        return Err("records must be a positive multiple of 64".into());
    }
    let t_hi_count = records / BRIDGE_LOW_RECORDS;
    if e1.len() != BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS {
        return Err("e1 length mismatch".into());
    }
    if e2.len() != t_hi_count {
        return Err("e2 length mismatch".into());
    }
    let slice_words = records * SLICE_RECORD_WORDS;
    for &s in slice_indices {
        let end = (s + 1)
            .checked_mul(slice_words)
            .ok_or_else(|| "slice index overflow".to_string())?;
        if end > words.len() {
            return Err(format!("slice {s} out of bounds"));
        }
    }
    #[cfg(target_arch = "x86_64")]
    match x86_contract_level() {
        X86ContractLevel::Avx512 => {
            // SAFETY: target features checked by `x86_contract_level()`, slice/factor lengths validated.
            return Ok(unsafe { x86::contract_slices_bridge(words, records, slice_indices, e1, e2) });
        }
        X86ContractLevel::Avx2 => {
            // SAFETY: AVX2 checked by `x86_contract_level()`, slice/factor lengths validated.
            return Ok(unsafe {
                avx2::contract_slices_bridge(words, records, slice_indices, e1, e2)
            });
        }
        X86ContractLevel::Portable => {}
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if aarch64_available() {
        // SAFETY: NEON checked by `aarch64_available()`, all slice and factor lengths validated above.
        return Ok(unsafe { arm::contract_slices_bridge(words, records, slice_indices, e1, e2) });
    }
    contract_slices_bridge_portable(words, records, slice_indices, e1, e2)
}

/// Portable reference implementation of [`contract_slices_groups_and_bridge`].
///
/// Contracts each listed slice `s` in `slice_indices` against both the record
/// weight vectors `group_weights` and the binary-to-prime-lift chunk factors `(e1, e2)`.
/// Slices not present in `slice_indices` are never read.
pub fn contract_slices_groups_and_bridge_portable(
    words: &[u64],
    records: usize,
    slice_indices: &[usize],
    group_weights: &[&[E]],
    e1: &[E],
    e2: &[E],
) -> Result<GroupsAndBridge, String> {
    let groups = contract_slices_groups_portable(words, records, slice_indices, group_weights)?;
    let bridge = contract_slices_bridge_portable(words, records, slice_indices, e1, e2)?;
    Ok((groups, bridge))
}

/// Fused vectorized multi-group and binary-to-prime-lift bit-slice contraction.
///
/// Computes the exact same outputs as calling [`contract_slices_groups`] and
/// [`contract_slices_bridge`] separately while keeping each slice's word
/// window hot in cache across both contractions on aarch64. Slices not listed
/// in `slice_indices` are never read.
pub fn contract_slices_groups_and_bridge(
    words: &[u64],
    records: usize,
    slice_indices: &[usize],
    group_weights: &[&[E]],
    e1: &[E],
    e2: &[E],
) -> Result<GroupsAndBridge, String> {
    if records == 0 || !records.is_multiple_of(BRIDGE_LOW_RECORDS) {
        return Err("records must be a positive multiple of 64".into());
    }
    for w in group_weights {
        if w.len() != records {
            return Err("group weight length differs from record count".into());
        }
    }
    let t_hi_count = records / BRIDGE_LOW_RECORDS;
    if e1.len() != BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS {
        return Err("e1 length mismatch".into());
    }
    if e2.len() != t_hi_count {
        return Err("e2 length mismatch".into());
    }
    let slice_words = records * SLICE_RECORD_WORDS;
    for &s in slice_indices {
        let end = (s + 1)
            .checked_mul(slice_words)
            .ok_or_else(|| "slice index overflow".to_string())?;
        if end > words.len() {
            return Err(format!("slice {s} out of bounds"));
        }
    }
    if slice_indices.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    if group_weights.is_empty() {
        let bridge = contract_slices_bridge(words, records, slice_indices, e1, e2)?;
        return Ok((vec![Vec::new(); slice_indices.len()], bridge));
    }
    #[cfg(target_arch = "x86_64")]
    match x86_contract_level() {
        X86ContractLevel::Avx512 => {
            // SAFETY: AVX-512F/VL/BW/VBMI/GFNI checked by `x86_contract_level()`, inputs validated.
            return Ok(unsafe {
                x86::contract_slices_groups_and_bridge(
                    words,
                    records,
                    slice_indices,
                    group_weights,
                    e1,
                    e2,
                )
            });
        }
        X86ContractLevel::Avx2 => {
            // SAFETY: AVX2 checked by `x86_contract_level()`, inputs validated.
            return Ok(unsafe {
                avx2::contract_slices_groups_and_bridge(
                    words,
                    records,
                    slice_indices,
                    group_weights,
                    e1,
                    e2,
                )
            });
        }
        X86ContractLevel::Portable => {}
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if aarch64_available() {
        // SAFETY: NEON checked by `aarch64_available()`, all slice, weight,
        // and binary-to-prime-lift factor lengths validated above.
        return Ok(unsafe {
            arm::contract_slices_groups_and_bridge(
                words,
                records,
                slice_indices,
                group_weights,
                e1,
                e2,
            )
        });
    }
    contract_slices_groups_and_bridge_portable(words, records, slice_indices, group_weights, e1, e2)
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum X86ContractLevel {
    Portable,
    Avx2,
    Avx512,
}

#[cfg(target_arch = "x86_64")]
fn x86_contract_level() -> X86ContractLevel {
    static LEVEL: std::sync::OnceLock<X86ContractLevel> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let has_avx512 =
            crate::simd_materialize::available() && std::arch::is_x86_feature_detected!("avx512vl");
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        match std::env::var("DOVETAIL_BIT_TEST_CONTRACT").ok().as_deref() {
            Some("portable") => X86ContractLevel::Portable,
            Some("avx2") if has_avx2 => X86ContractLevel::Avx2,
            Some("avx512") if has_avx512 => X86ContractLevel::Avx512,
            _ => {
                if has_avx512 {
                    X86ContractLevel::Avx512
                } else if has_avx2 {
                    X86ContractLevel::Avx2
                } else {
                    X86ContractLevel::Portable
                }
            }
        }
    })
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn aarch64_available() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use super::*;
    use crate::field::MODULUS;
    use std::arch::x86_64::{
        __m512i, _mm256_castsi128_si256, _mm256_inserti128_si256, _mm512_add_epi64,
        _mm512_castsi256_si512, _mm512_cmp_epu64_mask, _mm512_gf2p8affine_epi64_epi8,
        _mm512_inserti64x4, _mm512_loadu_si512, _mm512_mask_add_epi64, _mm512_permutexvar_epi8,
        _mm512_set1_epi64, _mm512_set_epi64, _mm512_storeu_si512, _mm512_sub_epi64,
        _mm_loadu_si128, _MM_CMPINT_LT,
    };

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

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn add_mod(a: __m512i, b: __m512i, modulus: __m512i) -> __m512i {
        let gap = _mm512_sub_epi64(modulus, b);
        let diff = _mm512_sub_epi64(a, gap);
        let borrow = _mm512_cmp_epu64_mask::<{ _MM_CMPINT_LT }>(a, gap);
        _mm512_mask_add_epi64(diff, borrow, diff, modulus)
    }

    /// Lazy modular addition for `a in [0, 2^64)` and canonical `b in [0, MODULUS)`.
    ///
    /// When `a + b >= 2^64`, `sum = a + b - 2^64 <= 2^64 - 61`, so adding
    /// `EPSILON = 59` produces `sum + 59 <= 2^64 - 2 < 2^64` with zero double
    /// wrap and preserves congruence modulo `MODULUS = 2^64 - 59`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn add_mod_lazy(a: __m512i, b: __m512i, eps: __m512i) -> __m512i {
        let sum = _mm512_add_epi64(a, b);
        let carry = _mm512_cmp_epu64_mask::<{ _MM_CMPINT_LT }>(sum, a);
        _mm512_mask_add_epi64(sum, carry, sum, eps)
    }

    #[inline]
    fn canonicalize(v: u64) -> F {
        F::from_u64(if v >= MODULUS { v - MODULUS } else { v })
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,gfni")]
    unsafe fn transpose(rows: &[u64; 8], indices: __m512i, basis: __m512i) -> [u8; 64] {
        let source = _mm512_loadu_si512(rows.as_ptr().cast());
        let matrix = _mm512_permutexvar_epi8(indices, source);
        let masks = _mm512_gf2p8affine_epi64_epi8::<0>(basis, matrix);
        let mut out = [0_u8; 64];
        _mm512_storeu_si512(out.as_mut_ptr().cast(), masks);
        out
    }

    /// Build a 256-entry packed `[[u64; 2]; 256]` subset-sum table of canonical `(c0, c1)`
    /// pairs using AVX-512 doubling (4 `Ext2` per 512-bit vector) for bits 2..8.
    #[target_feature(enable = "avx512f")]
    #[allow(
        clippy::needless_range_loop,
        reason = "the loop is written over the index"
    )]
    #[allow(clippy::cast_possible_wrap)] // Signed lanes preserve all 64 bits of each coordinate.
    unsafe fn build_packed_lut_avx512(weights: &[E], modulus: __m512i) -> [[u64; 2]; 256] {
        let mut lut = [[0_u64; 2]; 256];
        let count = weights.len();
        let small = count.min(2);
        let mut sums = [E::zero(); 4];
        for mask in 1..(1_usize << small) {
            let bit = mask.trailing_zeros() as usize;
            sums[mask] = sums[mask & (mask - 1)] + weights[bit];
            lut[mask] = [
                sums[mask].c0().to_canonical_u64(),
                sums[mask].c1().to_canonical_u64(),
            ];
        }
        for bit in 2..count {
            let span = 1_usize << bit;
            let w0 = weights[bit].c0().to_canonical_u64() as i64;
            let w1 = weights[bit].c1().to_canonical_u64() as i64;
            // Broadcast `[w0, w1]` across all 4 `Ext2` pairs in one 512-bit register.
            let wv = _mm512_set_epi64(w1, w0, w1, w0, w1, w0, w1, w0);
            let mut off = 0;
            while off < span {
                let a = _mm512_loadu_si512(lut.as_ptr().add(off).cast());
                _mm512_storeu_si512(
                    lut.as_mut_ptr().add(span + off).cast(),
                    add_mod(a, wv, modulus),
                );
                off += 4;
            }
        }
        lut
    }

    /// Load 4 packed `[c0, c1]` entries from a 4 KiB L1 LUT via 128-bit loads.
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn load_lut_quad(
        lut_ptr: *const [u64; 2],
        m0: usize,
        m1: usize,
        m2: usize,
        m3: usize,
    ) -> __m512i {
        let v0 = _mm_loadu_si128(lut_ptr.add(m0).cast());
        let v1 = _mm_loadu_si128(lut_ptr.add(m1).cast());
        let v2 = _mm_loadu_si128(lut_ptr.add(m2).cast());
        let v3 = _mm_loadu_si128(lut_ptr.add(m3).cast());
        let lo = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v0), v1);
        let hi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v2), v3);
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
    }

    /// Load 4 packed `[c0, c1]` entries from a 4 KiB L1 LUT via 128-bit loads (avoids
    /// microcoded `vpgather`) and lazily accumulate into 4 `Ext2` lanes.
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn accumulate_word_packed(
        masks: &[u8; 64],
        lut: &[[u64; 2]; 256],
        dst: &mut [[u64; 2]],
        eps: __m512i,
    ) {
        let lut_ptr = lut.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let masks_ptr = masks.as_ptr();
        for group in 0..16_usize {
            let off = 4 * group;
            let q = u32::from_le(masks_ptr.add(off).cast::<u32>().read_unaligned());
            let m0 = (q & 0xff) as usize;
            let m1 = ((q >> 8) & 0xff) as usize;
            let m2 = ((q >> 16) & 0xff) as usize;
            let m3 = (q >> 24) as usize;
            let b = load_lut_quad(lut_ptr, m0, m1, m2, m3);
            let a = _mm512_loadu_si512(dst_ptr.add(off).cast());
            _mm512_storeu_si512(dst_ptr.add(off).cast(), add_mod_lazy(a, b, eps));
        }
    }

    /// Fused 3-group variant keeping one octet's 12 KiB of LUTs L1d-resident while
    /// loading 4 mask bytes in one unaligned `u32` load and tripling ILP across groups.
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    #[allow(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the kernel"
    )]
    unsafe fn accumulate_word_packed_3(
        masks: &[u8; 64],
        lut0: &[[u64; 2]; 256],
        lut1: &[[u64; 2]; 256],
        lut2: &[[u64; 2]; 256],
        dst0: &mut [[u64; 2]],
        dst1: &mut [[u64; 2]],
        dst2: &mut [[u64; 2]],
        eps: __m512i,
    ) {
        let lp0 = lut0.as_ptr();
        let lp1 = lut1.as_ptr();
        let lp2 = lut2.as_ptr();
        let dp0 = dst0.as_mut_ptr();
        let dp1 = dst1.as_mut_ptr();
        let dp2 = dst2.as_mut_ptr();
        let masks_ptr = masks.as_ptr();
        for group in 0..16_usize {
            let off = 4 * group;
            let q = u32::from_le(masks_ptr.add(off).cast::<u32>().read_unaligned());
            let m0 = (q & 0xff) as usize;
            let m1 = ((q >> 8) & 0xff) as usize;
            let m2 = ((q >> 16) & 0xff) as usize;
            let m3 = (q >> 24) as usize;

            let b0 = load_lut_quad(lp0, m0, m1, m2, m3);
            let b1 = load_lut_quad(lp1, m0, m1, m2, m3);
            let b2 = load_lut_quad(lp2, m0, m1, m2, m3);

            let a0 = _mm512_loadu_si512(dp0.add(off).cast());
            let a1 = _mm512_loadu_si512(dp1.add(off).cast());
            let a2 = _mm512_loadu_si512(dp2.add(off).cast());
            _mm512_storeu_si512(dp0.add(off).cast(), add_mod_lazy(a0, b0, eps));
            _mm512_storeu_si512(dp1.add(off).cast(), add_mod_lazy(a1, b1, eps));
            _mm512_storeu_si512(dp2.add(off).cast(), add_mod_lazy(a2, b2, eps));
        }
    }

    #[allow(clippy::similar_names)] // Table and accumulator indices name the same group.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512vbmi,gfni")]
    #[allow(clippy::cast_possible_wrap)] // Signed broadcasts preserve all 64 bits of each constant.
    unsafe fn contract_groups_chunk(
        words: &[u64],
        records: usize,
        chunk: &[usize],
        group_weights: &[&[E]],
    ) -> Vec<Vec<[E; SLICE_RECORD_BITS]>> {
        // Read 2 KiB per slice to avoid 1 MiB stride conflicts. The 12 KiB
        // accumulators and 12 KiB tables together fit in 32 KiB of L1d.
        const OCT_BLOCK: usize = 8;
        let groups = group_weights.len();
        let count = chunk.len();
        let slice_words = records * SLICE_RECORD_WORDS;
        let octets = records / 8;

        let modulus = _mm512_set1_epi64(MODULUS as i64);
        let eps = _mm512_set1_epi64(EPSILON as i64);
        let t_idx = _mm512_loadu_si512(TRANSPOSE.as_ptr().cast());
        let basis = _mm512_set1_epi64(0x8040_2010_0804_0201_u64 as i64);

        let mut acc = vec![[[0_u64; 2]; SLICE_RECORD_BITS]; count * groups];
        let mut luts: Vec<[[u64; 2]; 256]> = vec![[[0_u64; 2]; 256]; OCT_BLOCK * groups];

        let mut oct_base = 0;
        while oct_base < octets {
            let block_len = OCT_BLOCK.min(octets - oct_base);
            for d_oct in 0..block_len {
                let t0 = (oct_base + d_oct) * 8;
                for g in 0..groups {
                    luts[d_oct * groups + g] =
                        build_packed_lut_avx512(&group_weights[g][t0..t0 + 8], modulus);
                }
            }
            for (local_s, &slice_idx) in chunk.iter().enumerate() {
                let rows = &words[slice_idx * slice_words..(slice_idx + 1) * slice_words];
                let slot_base = local_s * groups;
                if groups == 3 {
                    let (s0, rest) = acc[slot_base..slot_base + 3].split_at_mut(1);
                    let (s1, s2) = rest.split_at_mut(1);
                    let acc0 = &mut s0[0];
                    let acc1 = &mut s1[0];
                    let acc2 = &mut s2[0];
                    for d_oct in 0..block_len {
                        let t0 = (oct_base + d_oct) * 8;
                        let lut0 = &luts[d_oct * 3];
                        let lut1 = &luts[d_oct * 3 + 1];
                        let lut2 = &luts[d_oct * 3 + 2];
                        for word_idx in 0..SLICE_RECORD_WORDS {
                            let r: [u64; 8] = std::array::from_fn(|k| {
                                rows[(t0 + k) * SLICE_RECORD_WORDS + word_idx]
                            });
                            if (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0 {
                                continue;
                            }
                            let masks = transpose(&r, t_idx, basis);
                            let cb = word_idx * 64;
                            accumulate_word_packed_3(
                                &masks,
                                lut0,
                                lut1,
                                lut2,
                                &mut acc0[cb..cb + 64],
                                &mut acc1[cb..cb + 64],
                                &mut acc2[cb..cb + 64],
                                eps,
                            );
                        }
                    }
                } else {
                    for d_oct in 0..block_len {
                        let t0 = (oct_base + d_oct) * 8;
                        for word_idx in 0..SLICE_RECORD_WORDS {
                            let r: [u64; 8] = std::array::from_fn(|k| {
                                rows[(t0 + k) * SLICE_RECORD_WORDS + word_idx]
                            });
                            if (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0 {
                                continue;
                            }
                            let masks = transpose(&r, t_idx, basis);
                            let coeff_base = word_idx * 64;
                            for g in 0..groups {
                                let slot = slot_base + g;
                                accumulate_word_packed(
                                    &masks,
                                    &luts[d_oct * groups + g],
                                    &mut acc[slot][coeff_base..coeff_base + 64],
                                    eps,
                                );
                            }
                        }
                    }
                }
            }
            oct_base += block_len;
        }

        (0..count)
            .map(|local_s| {
                (0..groups)
                    .map(|g| {
                        let slot = local_s * groups + g;
                        std::array::from_fn(|i| {
                            E::new(canonicalize(acc[slot][i][0]), canonicalize(acc[slot][i][1]))
                        })
                    })
                    .collect()
            })
            .collect()
    }

    pub(super) unsafe fn contract_slices_groups(
        words: &[u64],
        records: usize,
        slice_indices: &[usize],
        group_weights: &[&[E]],
    ) -> Vec<Vec<[E; SLICE_RECORD_BITS]>> {
        let run = |chunk: &[usize]| -> Vec<Vec<[E; SLICE_RECORD_BITS]>> {
            // SAFETY: caller verified AVX-512F/VL/BW/VBMI/GFNI availability.
            unsafe { contract_groups_chunk(words, records, chunk, group_weights) }
        };
        #[cfg(feature = "parallel")]
        let chunks: Vec<Vec<Vec<[E; SLICE_RECORD_BITS]>>> = {
            let threads = rayon::current_num_threads().max(1);
            let slice_chunk = slice_indices.len().div_ceil(threads).clamp(8, 24);
            slice_indices.par_chunks(slice_chunk).map(run).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let chunks: Vec<Vec<Vec<[E; SLICE_RECORD_BITS]>>> =
            slice_indices.chunks(16).map(run).collect();
        chunks.into_iter().flatten().collect()
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512vbmi,gfni")]
    #[allow(
        clippy::needless_range_loop,
        reason = "the loop is written over the index"
    )]
    #[allow(clippy::cast_possible_wrap)] // GFNI needs basis bit 63 and EPSILON is 59.
    unsafe fn contract_bridge_one_slice(
        rows: &[u64],
        e1: &[E],
        e2_luts: &[(usize, [[u64; 2]; 256])],
    ) -> E {
        // Tile `t_lo` by 4 so `acc` (16 KiB) + one active LUT (4 KiB) = 20 KiB
        // stay L1d-resident across all `e2` octets, then dot each reduced row
        // against `e1` using SIMD packing.
        const T_LO_TILE: usize = 4;
        let eps = _mm512_set1_epi64(EPSILON as i64);
        let t_idx = _mm512_loadu_si512(TRANSPOSE.as_ptr().cast());
        let basis = _mm512_set1_epi64(0x8040_2010_0804_0201_u64 as i64);

        let mut total = E::zero();
        let mut acc = [[[0_u64; 2]; SLICE_RECORD_BITS]; T_LO_TILE];
        let mut row_vals = [E::zero(); SLICE_RECORD_BITS];

        for t_lo_base in (0..BRIDGE_LOW_RECORDS).step_by(T_LO_TILE) {
            for slot in &mut acc {
                slot.fill([0_u64; 2]);
            }
            let mut tile_nonzero = [false; T_LO_TILE];
            for (oct, (row_count, lut)) in e2_luts.iter().enumerate() {
                let t_hi_base = oct * 8;
                for dt in 0..T_LO_TILE {
                    let t_lo = t_lo_base + dt;
                    let dst = &mut acc[dt];
                    for word_idx in 0..SLICE_RECORD_WORDS {
                        let mut r = [0_u64; 8];
                        let mut any = 0_u64;
                        for k in 0..*row_count {
                            let t = (t_hi_base + k) * BRIDGE_LOW_RECORDS + t_lo;
                            let w = *rows.get_unchecked(t * SLICE_RECORD_WORDS + word_idx);
                            r[k] = w;
                            any |= w;
                        }
                        if any == 0 {
                            continue;
                        }
                        tile_nonzero[dt] = true;
                        let masks = transpose(&r, t_idx, basis);
                        let coeff_base = word_idx * 64;
                        accumulate_word_packed(
                            &masks,
                            lut,
                            &mut dst[coeff_base..coeff_base + 64],
                            eps,
                        );
                    }
                }
            }
            for dt in 0..T_LO_TILE {
                if !tile_nonzero[dt] {
                    continue;
                }
                let t_lo = t_lo_base + dt;
                let e1_row = &e1[t_lo * SLICE_RECORD_BITS..(t_lo + 1) * SLICE_RECORD_BITS];
                let acc_row = &acc[dt];
                for i in 0..SLICE_RECORD_BITS {
                    row_vals[i] = E::new(canonicalize(acc_row[i][0]), canonicalize(acc_row[i][1]));
                }
                total += crate::extension_kernels::dot_one(&row_vals, e1_row);
            }
        }
        total
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::cast_possible_wrap)] // The signed broadcast preserves all modulus bits.
    unsafe fn build_e2_luts_avx512(e2: &[E]) -> Vec<(usize, [[u64; 2]; 256])> {
        let modulus = _mm512_set1_epi64(MODULUS as i64);
        e2.chunks(8)
            .map(|chunk| (chunk.len(), build_packed_lut_avx512(chunk, modulus)))
            .collect()
    }

    pub(super) unsafe fn contract_slices_bridge(
        words: &[u64],
        records: usize,
        slice_indices: &[usize],
        e1: &[E],
        e2: &[E],
    ) -> Vec<E> {
        let slice_words = records * SLICE_RECORD_WORDS;
        // SAFETY: both callers check AVX-512F via x86_available. The loop caps
        // chunks at eight, so unaligned four-pair writes fit 256 pairs.
        let e2_luts = unsafe { build_e2_luts_avx512(e2) };
        let run = |&slice_idx: &usize| -> E {
            let rows = &words[slice_idx * slice_words..(slice_idx + 1) * slice_words];
            // SAFETY: caller verified AVX-512F/VL/BW/VBMI/GFNI availability.
            unsafe { contract_bridge_one_slice(rows, e1, &e2_luts) }
        };
        #[cfg(feature = "parallel")]
        let out: Vec<E> = slice_indices.par_iter().map(run).collect();
        #[cfg(not(feature = "parallel"))]
        let out: Vec<E> = slice_indices.iter().map(run).collect();
        out
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::cast_possible_wrap)]
    unsafe fn build_shared_group_luts_avx512(
        group_weights: &[&[E]],
        octets: usize,
    ) -> Vec<[[u64; 2]; 256]> {
        let groups = group_weights.len();
        let count = groups * octets;
        let build = |i: usize| {
            let g = i / octets;
            let oct = i % octets;
            let modulus = _mm512_set1_epi64(MODULUS as i64);
            // SAFETY: caller verified AVX-512F.
            unsafe { build_packed_lut_avx512(&group_weights[g][oct * 8..oct * 8 + 8], modulus) }
        };
        #[cfg(feature = "parallel")]
        {
            (0..count).into_par_iter().map(build).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..count).map(build).collect()
        }
    }

    /// Single-pass fused AVX-512 contraction: reads each 512-record bridge octet once for
    /// both group and bridge contractions using shared group LUTs and GFNI 8x64 transposes.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512vbmi,gfni")]
    #[allow(clippy::cast_possible_wrap)]
    unsafe fn contract_fused_one_slice(
        rows: &[u64],
        octets: usize,
        groups: usize,
        shared_luts: &[[[u64; 2]; 256]],
        e1: &[E],
        e2_luts: &[(usize, [[u64; 2]; 256])],
    ) -> (Vec<[E; SLICE_RECORD_BITS]>, E) {
        let eps = _mm512_set1_epi64(EPSILON as i64);
        let t_idx = _mm512_loadu_si512(TRANSPOSE.as_ptr().cast());
        let basis = _mm512_set1_epi64(0x8040_2010_0804_0201_u64 as i64);

        let mut group_acc = vec![[[0_u64; 2]; SLICE_RECORD_BITS]; groups];
        let mut bridge_acc = vec![[[0_u64; 2]; SLICE_RECORD_BITS]; BRIDGE_LOW_RECORDS];
        let mut bridge_nonzero = [false; BRIDGE_LOW_RECORDS];
        let mut cols = [[[0_u64; 8]; SLICE_RECORD_WORDS]; BRIDGE_LOW_RECORDS];

        for (b_oct, (row_count, e2_lut)) in e2_luts.iter().enumerate() {
            let t_hi_base = b_oct * 8;
            let rec_count = row_count * BRIDGE_LOW_RECORDS;
            let rec_start = t_hi_base * BRIDGE_LOW_RECORDS;
            let mut any_in_bridge_oct = false;

            for local_oct in 0..(rec_count / 8) {
                let oct = (rec_start / 8) + local_oct;
                let t0 = oct * 8;
                let hi = local_oct / (BRIDGE_LOW_RECORDS / 8);
                let lo_base = (local_oct % (BRIDGE_LOW_RECORDS / 8)) * 8;
                for word_idx in 0..SLICE_RECORD_WORDS {
                    let r: [u64; 8] =
                        core::array::from_fn(|k| rows[(t0 + k) * SLICE_RECORD_WORDS + word_idx]);
                    let any = r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7];
                    if any == 0 {
                        for k in 0..8 {
                            cols[lo_base + k][word_idx][hi] = 0;
                        }
                        continue;
                    }
                    any_in_bridge_oct = true;
                    for k in 0..8 {
                        cols[lo_base + k][word_idx][hi] = r[k];
                    }
                    let masks = transpose(&r, t_idx, basis);
                    let cb = word_idx * 64;
                    if groups == 3 {
                        let [a0, a1, a2] = group_acc.as_mut_slice() else {
                            unreachable!()
                        };
                        accumulate_word_packed_3(
                            &masks,
                            &shared_luts[oct],
                            &shared_luts[octets + oct],
                            &shared_luts[2 * octets + oct],
                            &mut a0[cb..cb + 64],
                            &mut a1[cb..cb + 64],
                            &mut a2[cb..cb + 64],
                            eps,
                        );
                    } else {
                        for (g, acc_g) in group_acc.iter_mut().enumerate() {
                            accumulate_word_packed(
                                &masks,
                                &shared_luts[g * octets + oct],
                                &mut acc_g[cb..cb + 64],
                                eps,
                            );
                        }
                    }
                }
            }
            if !any_in_bridge_oct {
                continue;
            }
            if *row_count < 8 {
                for col in &mut cols {
                    for word in col.iter_mut() {
                        word[*row_count..8].fill(0);
                    }
                }
            }
            for (t_lo, col) in cols.iter().enumerate() {
                let dst = &mut bridge_acc[t_lo];
                for (word_idx, r) in col.iter().enumerate() {
                    if (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0 {
                        continue;
                    }
                    bridge_nonzero[t_lo] = true;
                    let masks = transpose(r, t_idx, basis);
                    let cb = word_idx * 64;
                    accumulate_word_packed(&masks, e2_lut, &mut dst[cb..cb + 64], eps);
                }
            }
        }

        let group_out: Vec<[E; SLICE_RECORD_BITS]> = group_acc
            .into_iter()
            .map(|a| core::array::from_fn(|i| E::new(canonicalize(a[i][0]), canonicalize(a[i][1]))))
            .collect();

        let mut bridge_total = E::zero();
        let mut row_vals = [E::zero(); SLICE_RECORD_BITS];
        for t_lo in 0..BRIDGE_LOW_RECORDS {
            if !bridge_nonzero[t_lo] {
                continue;
            }
            let acc_row = &bridge_acc[t_lo];
            for i in 0..SLICE_RECORD_BITS {
                row_vals[i] = E::new(canonicalize(acc_row[i][0]), canonicalize(acc_row[i][1]));
            }
            let e1_row = &e1[t_lo * SLICE_RECORD_BITS..(t_lo + 1) * SLICE_RECORD_BITS];
            bridge_total += crate::extension_kernels::dot_one(&row_vals, e1_row);
        }
        (group_out, bridge_total)
    }

    pub(super) unsafe fn contract_slices_groups_and_bridge(
        words: &[u64],
        records: usize,
        slice_indices: &[usize],
        group_weights: &[&[E]],
        e1: &[E],
        e2: &[E],
    ) -> GroupsAndBridge {
        let octets = records / 8;
        let groups = group_weights.len();
        let slice_words = records * SLICE_RECORD_WORDS;
        // SAFETY: caller verified AVX-512F/VL/BW/VBMI/GFNI.
        let shared_luts = unsafe { build_shared_group_luts_avx512(group_weights, octets) };
        // SAFETY: caller verified AVX-512F.
        let e2_luts = unsafe { build_e2_luts_avx512(e2) };
        let run = |&slice_idx: &usize| {
            let rows = &words[slice_idx * slice_words..(slice_idx + 1) * slice_words];
            // SAFETY: caller verified AVX-512F/VL/BW/VBMI/GFNI and slice bounds.
            unsafe { contract_fused_one_slice(rows, octets, groups, &shared_luts, e1, &e2_luts) }
        };
        #[cfg(feature = "parallel")]
        let pairs: Vec<_> = slice_indices.par_iter().map(run).collect();
        #[cfg(not(feature = "parallel"))]
        let pairs: Vec<_> = slice_indices.iter().map(run).collect();
        pairs.into_iter().unzip()
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx2;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[allow(unsafe_code)]
mod arm;

#[cfg(test)]
mod tests;
