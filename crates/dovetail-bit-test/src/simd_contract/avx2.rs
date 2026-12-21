//! x86_64 AVX2 bit-slice contraction for groups, bridge, and fused groups+bridge.
//!
//! Used on x86_64 CPUs with AVX2 that lack AVX-512F/VL/BW/VBMI/GFNI (or when
//! selected via `DOVETAIL_BIT_TEST_CONTRACT=avx2`). Uses an AVX2 8x64 bit transpose
//! (`unpack` + `pmovmskb`) and branchless 256-bit lazy mod-`(2^64 - 59)` additions.

use super::{
    GroupsAndBridge, BRIDGE_LOW_RECORDS, E, F, SLICE_RECORD_BITS, SLICE_RECORD_WORDS,
};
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

const EPSILON: u64 = 59;
const SIGN_BIT: i64 = i64::MIN;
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
unsafe fn add_mod_lazy_avx2(a: __m256i, b: __m256i, eps: __m256i, sign: __m256i) -> __m256i {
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
    for bit in 1..count {
        let span = 1_usize << bit;
        let w0 = weights[bit].c0().to_canonical_u64() as i64;
        let w1 = weights[bit].c1().to_canonical_u64() as i64;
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
unsafe fn transpose_8x64_avx2(rows: &[u64; 8]) -> [u8; 64] {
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
unsafe fn build_shared_group_luts(group_weights: &[&[E]], octets: usize) -> Vec<Lut256> {
    let groups = group_weights.len();
    let count = groups * octets;
    let build = |i: usize| {
        let g = i / octets;
        let oct = i % octets;
        let modulus = _mm256_set1_epi64x(MODULUS as i64);
        let sign = _mm256_set1_epi64x(SIGN_BIT);
        // SAFETY: caller verified AVX2.
        unsafe { build_packed_lut_avx2(&group_weights[g][oct * 8..oct * 8 + 8], modulus, sign) }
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

#[target_feature(enable = "avx2")]
#[allow(clippy::cast_possible_wrap)]
unsafe fn build_e2_luts_avx2(e2: &[E]) -> Vec<(usize, Lut256)> {
    let modulus = _mm256_set1_epi64x(MODULUS as i64);
    let sign = _mm256_set1_epi64x(SIGN_BIT);
    e2.chunks(8)
        .map(|chunk| (chunk.len(), build_packed_lut_avx2(chunk, modulus, sign)))
        .collect()
}

#[target_feature(enable = "avx2")]
#[allow(clippy::cast_possible_wrap)]
unsafe fn contract_groups_one_slice(
    rows: &[u64],
    octets: usize,
    groups: usize,
    shared_luts: &[Lut256],
) -> Vec<[E; SLICE_RECORD_BITS]> {
    let eps = _mm256_set1_epi64x(EPSILON as i64);
    let sign = _mm256_set1_epi64x(SIGN_BIT);
    let mut acc = vec![[[0_u64; 2]; SLICE_RECORD_BITS]; groups];
    if groups == 3 {
        let [acc0, acc1, acc2] = acc.as_mut_slice() else {
            unreachable!()
        };
        let l0_base = &shared_luts[..octets];
        let l1_base = &shared_luts[octets..2 * octets];
        let l2_base = &shared_luts[2 * octets..3 * octets];
        for oct in 0..octets {
            let t0 = oct * 8;
            let lut0 = &l0_base[oct];
            let lut1 = &l1_base[oct];
            let lut2 = &l2_base[oct];
            for word_idx in 0..SLICE_RECORD_WORDS {
                let r: [u64; 8] =
                    core::array::from_fn(|k| rows[(t0 + k) * SLICE_RECORD_WORDS + word_idx]);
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
        for oct in 0..octets {
            let t0 = oct * 8;
            for word_idx in 0..SLICE_RECORD_WORDS {
                let r: [u64; 8] =
                    core::array::from_fn(|k| rows[(t0 + k) * SLICE_RECORD_WORDS + word_idx]);
                if (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0 {
                    continue;
                }
                let masks = transpose_8x64_avx2(&r);
                let cb = word_idx * 64;
                for (g, acc_g) in acc.iter_mut().enumerate() {
                    accumulate_word_avx2(
                        &masks,
                        &shared_luts[g * octets + oct],
                        &mut acc_g[cb..cb + 64],
                        eps,
                        sign,
                    );
                }
            }
        }
    }
    acc.into_iter()
        .map(|a| core::array::from_fn(|i| E::new(canonicalize(a[i][0]), canonicalize(a[i][1]))))
        .collect()
}

#[target_feature(enable = "avx2")]
#[allow(clippy::cast_possible_wrap)]
unsafe fn contract_bridge_one_slice(
    rows: &[u64],
    e1: &[E],
    e2_luts: &[(usize, Lut256)],
) -> E {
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
    let octets = records / 8;
    let groups = group_weights.len();
    let slice_words = records * SLICE_RECORD_WORDS;
    // SAFETY: caller verified AVX2.
    let shared_luts = unsafe { build_shared_group_luts(group_weights, octets) };
    let run = |&slice_idx: &usize| {
        let rows = &words[slice_idx * slice_words..(slice_idx + 1) * slice_words];
        // SAFETY: caller verified AVX2 and slice bounds.
        unsafe { contract_groups_one_slice(rows, octets, groups, &shared_luts) }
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

/// Single-pass fused AVX2 contraction: reads each 512-record bridge octet of a slice once
/// for both group and bridge contractions.
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_possible_wrap)]
unsafe fn contract_fused_one_slice(
    rows: &[u64],
    octets: usize,
    groups: usize,
    shared_luts: &[Lut256],
    e1: &[E],
    e2_luts: &[(usize, Lut256)],
) -> (Vec<[E; SLICE_RECORD_BITS]>, E) {
    let eps = _mm256_set1_epi64x(EPSILON as i64);
    let sign = _mm256_set1_epi64x(SIGN_BIT);
    let mut group_acc = vec![[[0_u64; 2]; SLICE_RECORD_BITS]; groups];
    let mut bridge_acc = vec![[[0_u64; 2]; SLICE_RECORD_BITS]; BRIDGE_LOW_RECORDS];
    let mut bridge_nonzero = [false; BRIDGE_LOW_RECORDS];
    let mut cols = [[[0_u64; 8]; SLICE_RECORD_WORDS]; BRIDGE_LOW_RECORDS];

    for (b_oct, (row_count, e2_lut)) in e2_luts.iter().enumerate() {
        let t_hi_base = b_oct * 8;
        let rec_count = row_count * BRIDGE_LOW_RECORDS;
        let rec_start = t_hi_base * BRIDGE_LOW_RECORDS;
        let mut any_in_bridge_oct = false;

        // 1. Read this 512-record window once: feed groups and stage bridge transpose columns.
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
                let masks = transpose_8x64_avx2(&r);
                let cb = word_idx * 64;
                if groups == 3 {
                    let [a0, a1, a2] = group_acc.as_mut_slice() else {
                        unreachable!()
                    };
                    accumulate_word_avx2_3(
                        &masks,
                        &shared_luts[oct],
                        &shared_luts[octets + oct],
                        &shared_luts[2 * octets + oct],
                        &mut a0[cb..cb + 64],
                        &mut a1[cb..cb + 64],
                        &mut a2[cb..cb + 64],
                        eps,
                        sign,
                    );
                } else {
                    for (g, acc_g) in group_acc.iter_mut().enumerate() {
                        accumulate_word_avx2(
                            &masks,
                            &shared_luts[g * octets + oct],
                            &mut acc_g[cb..cb + 64],
                            eps,
                            sign,
                        );
                    }
                }
            }
        }
        if !any_in_bridge_oct {
            continue;
        }
        // Zero any trailing rows beyond `row_count` for the final partial bridge octet.
        if *row_count < 8 {
            for col in &mut cols {
                for word in col.iter_mut() {
                    word[*row_count..8].fill(0);
                }
            }
        }
        // 2. Contract bridge columns from L1-resident `cols`.
        for (t_lo, col) in cols.iter().enumerate() {
            let dst = &mut bridge_acc[t_lo];
            for (word_idx, r) in col.iter().enumerate() {
                if (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0 {
                    continue;
                }
                bridge_nonzero[t_lo] = true;
                let masks = transpose_8x64_avx2(r);
                let cb = word_idx * 64;
                accumulate_word_avx2(&masks, e2_lut, &mut dst[cb..cb + 64], eps, sign);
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
    // SAFETY: caller verified AVX2.
    let shared_luts = unsafe { build_shared_group_luts(group_weights, octets) };
    // SAFETY: caller verified AVX2.
    let e2_luts = unsafe { build_e2_luts_avx2(e2) };
    let run = |&slice_idx: &usize| {
        let rows = &words[slice_idx * slice_words..(slice_idx + 1) * slice_words];
        // SAFETY: caller verified AVX2 and slice bounds.
        unsafe { contract_fused_one_slice(rows, octets, groups, &shared_luts, e1, &e2_luts) }
    };
    #[cfg(feature = "parallel")]
    let pairs: Vec<_> = slice_indices.par_iter().map(run).collect();
    #[cfg(not(feature = "parallel"))]
    let pairs: Vec<_> = slice_indices.iter().map(run).collect();
    pairs.into_iter().unzip()
}
