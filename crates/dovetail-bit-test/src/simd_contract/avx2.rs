//! `x86_64` AVX2 bit-slice contraction for groups, bridge, and fused groups+bridge.
//!
//! Used on `x86_64` CPUs with AVX2 that lack AVX-512F/VL/BW/VBMI/GFNI (or when
//! selected via `DOVETAIL_BIT_TEST_CONTRACT=avx2`). Uses an AVX2 8x64 bit transpose
//! (`unpack` + `pmovmskb`) and branchless 256-bit lazy mod-`(2^64 - 59)` additions.

use super::{BRIDGE_LOW_RECORDS, E, F, SLICE_RECORD_BITS, SLICE_RECORD_WORDS};
use crate::field::MODULUS;
use core::arch::x86_64::{
    __m256i, _mm256_add_epi64, _mm256_add_epi8, _mm256_and_si256, _mm256_castsi128_si256,
    _mm256_cmpgt_epi64, _mm256_inserti128_si256, _mm256_loadu_si256, _mm256_movemask_epi8,
    _mm256_permute2x128_si256, _mm256_set1_epi64x, _mm256_set_epi64x, _mm256_storeu_si256,
    _mm256_sub_epi64, _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64,
    _mm256_unpackhi_epi8, _mm256_unpacklo_epi16, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
    _mm256_unpacklo_epi8, _mm256_xor_si256, _mm_loadu_si128,
};
use jolt_field::{Ring, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(crate) const EPSILON: u64 = 59;
pub(crate) const SIGN_BIT: i64 = i64::MIN;
type Lut256 = [[u64; 2]; 256];

#[inline]
fn canonicalize(v: u64) -> F {
    F::from_u64(if v >= MODULUS { v - MODULUS } else { v })
}

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_possible_wrap)]
unsafe fn add_mod_avx2(a: __m256i, b: __m256i, modulus: __m256i, sign: __m256i) -> __m256i {
    let gap = _mm256_sub_epi64(modulus, b);
    let diff = _mm256_sub_epi64(a, gap);
    // Unsigned `a < gap` <=> signed `(gap ^ sign) > (a ^ sign)`.
    let borrow = _mm256_cmpgt_epi64(_mm256_xor_si256(gap, sign), _mm256_xor_si256(a, sign));
    _mm256_add_epi64(diff, _mm256_and_si256(borrow, modulus))
}

#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn add_mod_lazy_avx2(
    a: __m256i,
    b: __m256i,
    eps: __m256i,
    sign: __m256i,
) -> __m256i {
    let sum = _mm256_add_epi64(a, b);
    // Unsigned `sum < a` <=> signed `(a ^ sign) > (sum ^ sign)`.
    let carry = _mm256_cmpgt_epi64(_mm256_xor_si256(a, sign), _mm256_xor_si256(sum, sign));
    _mm256_add_epi64(sum, _mm256_and_si256(carry, eps))
}

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_possible_wrap)]
unsafe fn build_packed_lut_avx2(weights: &[E], modulus: __m256i, sign: __m256i) -> Lut256 {
    let mut lut = [[0_u64; 2]; 256];
    let count = weights.len();
    if count == 0 {
        return lut;
    }
    lut[1] = [
        weights[0].c0().to_canonical_u64(),
        weights[0].c1().to_canonical_u64(),
    ];
    for (bit, weight) in weights.iter().enumerate().skip(1) {
        let span = 1_usize << bit;
        let w0 = weight.c0().to_canonical_u64() as i64;
        let w1 = weight.c1().to_canonical_u64() as i64;
        let wv = _mm256_set_epi64x(w1, w0, w1, w0);
        let mut off = 0;
        while off < span {
            // SAFETY: `off + 2 <= span <= 128`, so `span + off + 2 <= 256`.
            unsafe {
                let a = _mm256_loadu_si256(lut.as_ptr().add(off).cast());
                _mm256_storeu_si256(
                    lut.as_mut_ptr().add(span + off).cast(),
                    add_mod_avx2(a, wv, modulus, sign),
                );
            }
            off += 2;
        }
    }
    lut
}

/// Transpose 8 64-bit rows into 64 bytes where bit `k` of `out[b]` is `(rows[k] >> b) & 1`.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn transpose_8x64_avx2(rows: &[u64; 8]) -> [u8; 64] {
    // SAFETY: `rows` has 8 `u64`s (64 bytes = 2 x 256-bit loads).
    unsafe {
        let a = _mm256_loadu_si256(rows.as_ptr().cast()); // [r0, r1, r2, r3]
        let b = _mm256_loadu_si256(rows.as_ptr().add(4).cast()); // [r4, r5, r6, r7]

        // 8x8 byte transpose: place row `k`'s byte `c` at byte `8*c_local + k` inside two YMMs.
        // Start by interleaving pairs (r0,r1), (r2,r3) in lane 0/1 of `a`, and (r4,r5), (r6,r7) in `b`.
        let r01_lo = _mm256_unpacklo_epi64(a, b); // [r0, r4 | r2, r6]
        let r01_hi = _mm256_unpackhi_epi64(a, b); // [r1, r5 | r3, r7]

        // Now unpack bytes within each 128-bit lane:
        // lane 0 has (r0, r4) & (r1, r5); lane 1 has (r2, r6) & (r3, r7).
        let t0 = _mm256_unpacklo_epi8(r01_lo, r01_hi); // [r0b0,r1b0..r0b7,r1b7 | r2b0,r3b0..]
        let t1 = _mm256_unpackhi_epi8(r01_lo, r01_hi); // [r4b0,r5b0..r4b7,r5b7 | r6b0,r7b0..]

        // Cross-lane bring r2,r3 next to r0,r1 and r6,r7 next to r4,r5:
        let u0 = _mm256_permute2x128_si256::<0x20>(t0, t1); // [r01_b0..7 | r45_b0..7]
        let u1 = _mm256_permute2x128_si256::<0x31>(t0, t1); // [r23_b0..7 | r67_b0..7]

        let v0 = _mm256_unpacklo_epi16(u0, u1); // [r0123_b0..3 | r4567_b0..3]
        let v1 = _mm256_unpackhi_epi16(u0, u1); // [r0123_b4..7 | r4567_b4..7]

        // Combine r0123 and r4567 for bytes 0..3 and bytes 4..7:
        let v0_hi = _mm256_permute2x128_si256::<0x01>(v0, v0);
        let v1_hi = _mm256_permute2x128_si256::<0x01>(v1, v1);
        // Each 64-bit lane `q` in `cols03` holds `[r0_b{q}, r1_b{q}, ..., r7_b{q}]` for q=0..4!
        let mut cols03 = _mm256_permute2x128_si256::<0x20>(
            _mm256_unpacklo_epi32(v0, v0_hi),
            _mm256_unpackhi_epi32(v0, v0_hi),
        );
        let mut cols47 = _mm256_permute2x128_si256::<0x20>(
            _mm256_unpacklo_epi32(v1, v1_hi),
            _mm256_unpackhi_epi32(v1, v1_hi),
        );

        let mut out = [0_u8; 64];
        for bit in (0..8).rev() {
            let m03 = _mm256_movemask_epi8(cols03) as u32;
            out[bit] = m03 as u8;
            out[8 + bit] = (m03 >> 8) as u8;
            out[16 + bit] = (m03 >> 16) as u8;
            out[24 + bit] = (m03 >> 24) as u8;
            cols03 = _mm256_add_epi8(cols03, cols03);

            let m47 = _mm256_movemask_epi8(cols47) as u32;
            out[32 + bit] = m47 as u8;
            out[40 + bit] = (m47 >> 8) as u8;
            out[48 + bit] = (m47 >> 16) as u8;
            out[56 + bit] = (m47 >> 24) as u8;
            cols47 = _mm256_add_epi8(cols47, cols47);
        }
        out
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_lut_pair(lut_ptr: *const [u64; 2], m0: usize, m1: usize) -> __m256i {
    // SAFETY: `m0, m1 < 256` and `lut_ptr` points to 256 `[u64; 2]` entries.
    unsafe {
        let v0 = _mm_loadu_si128(lut_ptr.add(m0).cast());
        let v1 = _mm_loadu_si128(lut_ptr.add(m1).cast());
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v0), v1)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_word_avx2(
    masks: &[u8; 64],
    lut: &Lut256,
    dst: &mut [[u64; 2]],
    eps: __m256i,
    sign: __m256i,
) {
    let lp = lut.as_ptr();
    let dp = dst.as_mut_ptr();
    let mp = masks.as_ptr();
    // SAFETY: `masks` has 64 bytes, `dst` has 64 `[u64; 2]` pairs.
    unsafe {
        for pair in 0..32_usize {
            let off = 2 * pair;
            let m0 = usize::from(*mp.add(off));
            let m1 = usize::from(*mp.add(off + 1));
            if (m0 | m1) == 0 {
                continue;
            }
            let b = load_lut_pair(lp, m0, m1);
            let a = _mm256_loadu_si256(dp.add(off).cast());
            _mm256_storeu_si256(dp.add(off).cast(), add_mod_lazy_avx2(a, b, eps, sign));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_word_avx2_3(
    masks: &[u8; 64],
    lut0: &Lut256,
    lut1: &Lut256,
    lut2: &Lut256,
    dst0: &mut [[u64; 2]],
    dst1: &mut [[u64; 2]],
    dst2: &mut [[u64; 2]],
    eps: __m256i,
    sign: __m256i,
) {
    let lp0 = lut0.as_ptr();
    let lp1 = lut1.as_ptr();
    let lp2 = lut2.as_ptr();
    let dp0 = dst0.as_mut_ptr();
    let dp1 = dst1.as_mut_ptr();
    let dp2 = dst2.as_mut_ptr();
    let mp = masks.as_ptr();
    // SAFETY: `masks` has 64 bytes, each `dst` has 64 `[u64; 2]` pairs.
    unsafe {
        for pair in 0..32_usize {
            let off = 2 * pair;
            let m0 = usize::from(*mp.add(off));
            let m1 = usize::from(*mp.add(off + 1));
            if (m0 | m1) == 0 {
                continue;
            }
            let b0 = load_lut_pair(lp0, m0, m1);
            let b1 = load_lut_pair(lp1, m0, m1);
            let b2 = load_lut_pair(lp2, m0, m1);
            let a0 = _mm256_loadu_si256(dp0.add(off).cast());
            let a1 = _mm256_loadu_si256(dp1.add(off).cast());
            let a2 = _mm256_loadu_si256(dp2.add(off).cast());
            _mm256_storeu_si256(dp0.add(off).cast(), add_mod_lazy_avx2(a0, b0, eps, sign));
            _mm256_storeu_si256(dp1.add(off).cast(), add_mod_lazy_avx2(a1, b1, eps, sign));
            _mm256_storeu_si256(dp2.add(off).cast(), add_mod_lazy_avx2(a2, b2, eps, sign));
        }
    }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::cast_possible_wrap)]
unsafe fn build_e2_luts_avx2(e2: &[E]) -> Vec<(usize, Lut256)> {
    let modulus = _mm256_set1_epi64x(MODULUS as i64);
    let sign = _mm256_set1_epi64x(SIGN_BIT);
    e2.chunks(8)
        .map(|chunk| (chunk.len(), build_packed_lut_avx2(chunk, modulus, sign)))
        .collect()
}

/// Tiled AVX2 group contraction: allocates `OCT_BLOCK * groups` 4 KiB LUTs (48 KiB
/// for 3 groups; 3 tables per octet) plus `count * groups * 4 KiB` accumulators and
/// reuses each LUT block across `count` slices.
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_possible_wrap, clippy::similar_names)]
unsafe fn contract_groups_chunk(
    words: &[u64],
    records: usize,
    chunk: &[usize],
    group_weights: &[&[E]],
) -> Vec<Vec<[E; SLICE_RECORD_BITS]>> {
    const OCT_BLOCK: usize = 4;
    let groups = group_weights.len();
    let count = chunk.len();
    let slice_words = records * SLICE_RECORD_WORDS;
    let octets = records / 8;

    let modulus = _mm256_set1_epi64x(MODULUS as i64);
    let eps = _mm256_set1_epi64x(EPSILON as i64);
    let sign = _mm256_set1_epi64x(SIGN_BIT);

    let mut acc = vec![[[0_u64; 2]; SLICE_RECORD_BITS]; count * groups];
    let mut luts: Vec<Lut256> = vec![[[0_u64; 2]; 256]; OCT_BLOCK * groups];

    let mut oct_base = 0;
    while oct_base < octets {
        let block_len = OCT_BLOCK.min(octets - oct_base);
        for d_oct in 0..block_len {
            let t0 = (oct_base + d_oct) * 8;
            for g in 0..groups {
                luts[d_oct * groups + g] =
                    build_packed_lut_avx2(&group_weights[g][t0..t0 + 8], modulus, sign);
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
                        let r: [u64; 8] = core::array::from_fn(|k| {
                            rows[(t0 + k) * SLICE_RECORD_WORDS + word_idx]
                        });
                        if (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0 {
                            continue;
                        }
                        let masks = transpose_8x64_avx2(&r);
                        let cb = word_idx * 64;
                        accumulate_word_avx2_3(
                            &masks,
                            lut0,
                            lut1,
                            lut2,
                            &mut acc0[cb..cb + 64],
                            &mut acc1[cb..cb + 64],
                            &mut acc2[cb..cb + 64],
                            eps,
                            sign,
                        );
                    }
                }
            } else {
                for d_oct in 0..block_len {
                    let t0 = (oct_base + d_oct) * 8;
                    for word_idx in 0..SLICE_RECORD_WORDS {
                        let r: [u64; 8] = core::array::from_fn(|k| {
                            rows[(t0 + k) * SLICE_RECORD_WORDS + word_idx]
                        });
                        if (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0 {
                            continue;
                        }
                        let masks = transpose_8x64_avx2(&r);
                        let cb = word_idx * 64;
                        for g in 0..groups {
                            let slot = slot_base + g;
                            accumulate_word_avx2(
                                &masks,
                                &luts[d_oct * groups + g],
                                &mut acc[slot][cb..cb + 64],
                                eps,
                                sign,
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
                    core::array::from_fn(|i| {
                        E::new(canonicalize(acc[slot][i][0]), canonicalize(acc[slot][i][1]))
                    })
                })
                .collect()
        })
        .collect()
}

#[target_feature(enable = "avx2")]
#[allow(clippy::cast_possible_wrap)]
unsafe fn contract_bridge_one_slice(rows: &[u64], e1: &[E], e2_luts: &[(usize, Lut256)]) -> E {
    const T_LO_TILE: usize = 4;
    let eps = _mm256_set1_epi64x(EPSILON as i64);
    let sign = _mm256_set1_epi64x(SIGN_BIT);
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
                    for (k, slot) in r.iter_mut().enumerate().take(*row_count) {
                        let t = (t_hi_base + k) * BRIDGE_LOW_RECORDS + t_lo;
                        // SAFETY: caller validated slice length == records * SLICE_RECORD_WORDS.
                        let w = unsafe { *rows.get_unchecked(t * SLICE_RECORD_WORDS + word_idx) };
                        *slot = w;
                        any |= w;
                    }
                    if any == 0 {
                        continue;
                    }
                    tile_nonzero[dt] = true;
                    let masks = transpose_8x64_avx2(&r);
                    let cb = word_idx * 64;
                    accumulate_word_avx2(&masks, lut, &mut dst[cb..cb + 64], eps, sign);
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

pub(super) unsafe fn contract_slices_groups(
    words: &[u64],
    records: usize,
    slice_indices: &[usize],
    group_weights: &[&[E]],
) -> Vec<Vec<[E; SLICE_RECORD_BITS]>> {
    let run = |chunk: &[usize]| -> Vec<Vec<[E; SLICE_RECORD_BITS]>> {
        // SAFETY: caller verified AVX2 availability.
        unsafe { contract_groups_chunk(words, records, chunk, group_weights) }
    };
    #[cfg(feature = "parallel")]
    let chunks: Vec<Vec<Vec<[E; SLICE_RECORD_BITS]>>> = {
        let threads = rayon::current_num_threads().max(1);
        let slice_chunk = slice_indices.len().div_ceil(threads).clamp(8, 24);
        slice_indices.par_chunks(slice_chunk).map(run).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let chunks: Vec<Vec<Vec<[E; SLICE_RECORD_BITS]>>> = slice_indices.chunks(16).map(run).collect();
    chunks.into_iter().flatten().collect()
}

pub(super) unsafe fn contract_slices_bridge(
    words: &[u64],
    records: usize,
    slice_indices: &[usize],
    e1: &[E],
    e2: &[E],
) -> Vec<E> {
    let slice_words = records * SLICE_RECORD_WORDS;
    // SAFETY: caller verified AVX2.
    let e2_luts = unsafe { build_e2_luts_avx2(e2) };
    let run = |&slice_idx: &usize| {
        let rows = &words[slice_idx * slice_words..(slice_idx + 1) * slice_words];
        // SAFETY: caller verified AVX2 and slice bounds.
        unsafe { contract_bridge_one_slice(rows, e1, &e2_luts) }
    };
    #[cfg(feature = "parallel")]
    {
        slice_indices.par_iter().map(run).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        slice_indices.iter().map(run).collect()
    }
}
