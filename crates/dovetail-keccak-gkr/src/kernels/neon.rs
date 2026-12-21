// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, dd51f0f5.
// SPDX-License-Identifier: MIT OR Apache-2.0
use core::arch::aarch64::{
    uint32x4_t, uint64x2_t, uint8x16_t, vandq_u8, vdupq_n_u64, vdupq_n_u8, veor3q_u64, veor3q_u8,
    veorq_u32, veorq_u64, veorq_u8, vextq_u32, vget_low_u32, vld1q_u32, vld1q_u64, vld1q_u8,
    vld2q_u8, vmovl_high_u32, vmovl_u32, vqtbl1q_u8, vreinterpretq_u16_u8, vreinterpretq_u32_u16,
    vreinterpretq_u32_u8, vreinterpretq_u8_u32, vshrq_n_u8, vst1q_u32, vst1q_u64, vzip1q_u16,
    vzip1q_u64, vzip1q_u8, vzip2q_u16, vzip2q_u8,
};
#[cfg(test)]
use core::mem::transmute;

#[cfg(test)]
use super::GROUP;
use super::{
    SkipAcc, BLOCK_WORDS, FIELD_WORDS, LAST_AT, LOW_AT, MIXED_PADDED, PACKS, RMFE, TOTAL_MIXED,
    VECTOR_LANES, VECTOR_OUTPUTS,
};

/// Byte `k` of the embedding of each nibble of a pack: table `4 * k + n` is nibble `n`, low
/// first.
static NIBBLES: [[u8; 16]; 12] = {
    let mut tables = [[0u8; 16]; 12];
    let mut i = 0;
    while i < 12 {
        let (k, n) = (i / 4, i % 4);
        let mut v = 0;
        while v < 16 {
            let mut e = 0;
            let mut t = 0;
            while t < 4 {
                if v >> t & 1 == 1 {
                    e ^= RMFE.emb[4 * n + t];
                }
                t += 1;
            }
            tables[i][v] = e.to_le_bytes()[k];
            v += 1;
        }
        i += 1;
    }
    tables
};

/// Interleave three embedded byte vectors into four `uint32x4_t` pack vectors.
#[inline(always)]
fn pack_embed_half(b0: uint8x16_t, b1: uint8x16_t, b2: uint8x16_t) -> [uint32x4_t; 4] {
    // SAFETY: the target enables NEON; all inputs are vector values.
    unsafe {
        let zero = vdupq_n_u8(0);
        let (lo, hi) = (vzip1q_u8(b0, b1), vzip2q_u8(b0, b1));
        let (top_lo, top_hi) = (vzip1q_u8(b2, zero), vzip2q_u8(b2, zero));
        let (lo16, top_lo16) = (vreinterpretq_u16_u8(lo), vreinterpretq_u16_u8(top_lo));
        let (hi16, top_hi16) = (vreinterpretq_u16_u8(hi), vreinterpretq_u16_u8(top_hi));
        [
            vreinterpretq_u32_u16(vzip1q_u16(lo16, top_lo16)),
            vreinterpretq_u32_u16(vzip2q_u16(lo16, top_lo16)),
            vreinterpretq_u32_u16(vzip1q_u16(hi16, top_hi16)),
            vreinterpretq_u32_u16(vzip2q_u16(hi16, top_hi16)),
        ]
    }
}

/// Embed 32 packs into two groups of four `uint32x4_t` vectors using baseline NEON.
#[inline(always)]
fn embed_vecs_neon(words: &[u64; BLOCK_WORDS]) -> [[uint32x4_t; 4]; 2] {
    // SAFETY: the target enables NEON; NIBBLES holds 12 16-byte tables and each
    // interleaved load reads 32 of the 64 input bytes.
    unsafe {
        let t: [uint8x16_t; 12] = std::array::from_fn(|i| vld1q_u8(NIBBLES[i].as_ptr()));
        let mask = vdupq_n_u8(0x0f);
        std::array::from_fn(|half| {
            let bytes = vld2q_u8(words.as_ptr().cast::<u8>().add(32 * half));
            let nibbles = [
                vandq_u8(bytes.0, mask),
                vshrq_n_u8(bytes.0, 4),
                vandq_u8(bytes.1, mask),
                vshrq_n_u8(bytes.1, 4),
            ];
            let byte = |k: usize| {
                let look = |n: usize| vqtbl1q_u8(t[4 * k + n], nibbles[n]);
                veorq_u8(veorq_u8(look(0), look(1)), veorq_u8(look(2), look(3)))
            };
            pack_embed_half(byte(0), byte(1), byte(2))
        })
    }
}

/// Embed 32 packs into two groups of four `uint32x4_t` vectors using ARMv8.2-SHA3 `EOR3`.
#[target_feature(enable = "sha3")]
#[inline]
unsafe fn embed_vecs_sha3(words: &[u64; BLOCK_WORDS]) -> [[uint32x4_t; 4]; 2] {
    // SAFETY: Caller verified `sha3`; NIBBLES holds 12 16-byte tables and each interleaved
    // load reads 32 of the 64 input bytes.
    unsafe {
        let t: [uint8x16_t; 12] = std::array::from_fn(|i| vld1q_u8(NIBBLES[i].as_ptr()));
        let mask = vdupq_n_u8(0x0f);
        std::array::from_fn(|half| {
            let bytes = vld2q_u8(words.as_ptr().cast::<u8>().add(32 * half));
            let nibbles = [
                vandq_u8(bytes.0, mask),
                vshrq_n_u8(bytes.0, 4),
                vandq_u8(bytes.1, mask),
                vshrq_n_u8(bytes.1, 4),
            ];
            let byte = |k: usize| {
                let look = |n: usize| vqtbl1q_u8(t[4 * k + n], nibbles[n]);
                veor3q_u8(look(0), look(1), veorq_u8(look(2), look(3)))
            };
            pack_embed_half(byte(0), byte(1), byte(2))
        })
    }
}

#[inline(always)]
fn store_embed_vecs(vecs: [[uint32x4_t; 4]; 2]) -> [u32; PACKS] {
    let mut out = [0u32; PACKS];
    // SAFETY: the target enables NEON; eight 16-byte stores cover exactly PACKS u32s.
    unsafe {
        for (half, group) in vecs.into_iter().enumerate() {
            let dst = out.as_mut_ptr().add(16 * half);
            for (i, v) in group.into_iter().enumerate() {
                vst1q_u32(dst.add(4 * i), v);
            }
        }
    }
    out
}

#[cfg(test)]
pub(super) fn embed_neon(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    store_embed_vecs(embed_vecs_neon(words))
}

#[cfg(test)]
#[target_feature(enable = "sha3")]
pub(super) unsafe fn embed_sha3(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    // SAFETY: Caller verified `sha3`; `embed_vecs_sha3` requires only `sha3`.
    store_embed_vecs(unsafe { embed_vecs_sha3(words) })
}

/// A linear map is the sum of its nibbles' images, so each byte of sixteen embeddings is four
/// table lookups.
#[inline(always)]
pub fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    if std::arch::is_aarch64_feature_detected!("sha3") {
        // SAFETY: `sha3` was verified at runtime above.
        store_embed_vecs(unsafe { embed_vecs_sha3(words) })
    } else {
        store_embed_vecs(embed_vecs_neon(words))
    }
}

/// Extend one 8-pack group (`v = [v0, v1]`) to its 16 whole-vector outputs and 3 lane sums.
#[inline(always)]
fn extend_group_vectors(v: [uint32x4_t; 2], out: &mut [u32; VECTOR_OUTPUTS]) -> [u32; 3] {
    const FIRST: [u8; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7];
    const SECOND: [u8; 16] = [4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15];
    // SAFETY: the target enables NEON; lookup tables hold 16 bytes and `out` holds 16 u32s.
    unsafe {
        let out = out.as_mut_ptr();
        let (first, second) = (vld1q_u8(FIRST.as_ptr()), vld1q_u8(SECOND.as_ptr()));
        let w2 = veorq_u32(v[0], v[1]);
        vst1q_u32(out, w2);
        let w = [v[0], v[1], w2];
        let low: [uint32x4_t; 3] = std::array::from_fn(|k| {
            let b = vreinterpretq_u8_u32(w[k]);
            vreinterpretq_u32_u8(veorq_u8(vqtbl1q_u8(b, first), vqtbl1q_u8(b, second)))
        });
        for (k, &l) in low.iter().enumerate() {
            vst1q_u32(out.add(LOW_AT + VECTOR_LANES * k), l);
        }
        // Lanes 0 and 1 of `low[k]` XOR to the 4-lane sum `(2, 2, k)`.
        let s0 = {
            let x = veorq_u32(low[0], vextq_u32::<1>(low[0], low[0]));
            core::arch::aarch64::vgetq_lane_u32::<0>(x)
        };
        let s1 = {
            let x = veorq_u32(low[1], vextq_u32::<1>(low[1], low[1]));
            core::arch::aarch64::vgetq_lane_u32::<0>(x)
        };
        [s0, s1, s0 ^ s1]
    }
}

#[inline(always)]
fn extend_embedded_vecs(vecs: [[uint32x4_t; 4]; 2], out: &mut [u32; MIXED_PADDED]) {
    let groups: [[uint32x4_t; 2]; 4] = [
        [vecs[0][0], vecs[0][1]],
        [vecs[0][2], vecs[0][3]],
        [vecs[1][0], vecs[1][1]],
        [vecs[1][2], vecs[1][3]],
    ];
    for (grp, g) in groups.into_iter().enumerate() {
        let sums = extend_group_vectors(
            g,
            (&mut out[grp * VECTOR_OUTPUTS..(grp + 1) * VECTOR_OUTPUTS])
                .try_into()
                .unwrap(),
        );
        out[LAST_AT + 3 * grp..LAST_AT + 3 * grp + 3].copy_from_slice(&sums);
    }
}

#[cfg(test)]
pub(super) fn embed_extend_neon(words: &[u64; BLOCK_WORDS], out: &mut [u32; MIXED_PADDED]) {
    extend_embedded_vecs(embed_vecs_neon(words), out);
}

#[cfg(test)]
#[target_feature(enable = "sha3")]
pub(super) unsafe fn embed_extend_sha3(words: &[u64; BLOCK_WORDS], out: &mut [u32; MIXED_PADDED]) {
    // SAFETY: Caller verified `sha3`; `embed_vecs_sha3` requires only `sha3`.
    extend_embedded_vecs(unsafe { embed_vecs_sha3(words) }, out);
}

#[inline(always)]
pub fn embed_extend(words: &[u64; BLOCK_WORDS], out: &mut [u32; MIXED_PADDED]) {
    let vecs = if std::arch::is_aarch64_feature_detected!("sha3") {
        // SAFETY: `sha3` was verified at runtime above.
        unsafe { embed_vecs_sha3(words) }
    } else {
        embed_vecs_neon(words)
    };
    extend_embedded_vecs(vecs, out);
}

/// The product of the low lanes, and of the high lanes, written out: the intrinsics take the
/// lanes as scalars, so the compiler splits loads in general registers and moves each
/// operand over on its own.
#[target_feature(enable = "aes")]
#[inline]
pub(crate) unsafe fn mul_lo(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let out;
    // SAFETY: Caller guarantees AES/PMULL is enabled; the assembly uses only its value
    // operands and declared vector output, with no memory or stack access.
    unsafe {
        core::arch::asm!(
            "pmull {o:v}.1q, {a:v}.1d, {b:v}.1d",
            o = lateout(vreg) out, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

#[target_feature(enable = "aes")]
#[inline]
pub(crate) unsafe fn mul_hi(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let out;
    // SAFETY: Caller guarantees AES/PMULL is enabled; the assembly uses only its value
    // operands and declared vector output, with no memory or stack access.
    unsafe {
        core::arch::asm!(
            "pmull2 {o:v}.1q, {a:v}.2d, {b:v}.2d",
            o = lateout(vreg) out, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// Four packs per iteration via 128-bit `vld1q_u32` loads and paired `pmull`/`pmull2`.
#[target_feature(enable = "aes")]
#[inline]
pub unsafe fn products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
    // SAFETY: Caller verified AES/PMULL; `q` advances by four through `PACKS` (32), so all
    // four-element loads and two-element stores stay strictly within the arrays.
    unsafe {
        let ones = vdupq_n_u64(u64::from(RMFE.ones));
        let mut out = [0u64; PACKS];
        for q in (0..PACKS).step_by(4) {
            let (va, vb, vc) = (
                vld1q_u32(a.as_ptr().add(q)),
                vld1q_u32(b.as_ptr().add(q)),
                vld1q_u32(c.as_ptr().add(q)),
            );
            let (za0, zb0, zc0) = (
                vmovl_u32(vget_low_u32(va)),
                vmovl_u32(vget_low_u32(vb)),
                vmovl_u32(vget_low_u32(vc)),
            );
            let (za1, zb1, zc1) = (vmovl_high_u32(va), vmovl_high_u32(vb), vmovl_high_u32(vc));
            let lin0 = veorq_u64(za0, zc0);
            let lin1 = veorq_u64(za1, zc1);
            let even0 = veorq_u64(mul_lo(zb0, zc0), mul_lo(lin0, ones));
            let odd0 = veorq_u64(mul_hi(zb0, zc0), mul_hi(lin0, ones));
            let even1 = veorq_u64(mul_lo(zb1, zc1), mul_lo(lin1, ones));
            let odd1 = veorq_u64(mul_hi(zb1, zc1), mul_hi(lin1, ones));
            vst1q_u64(out.as_mut_ptr().add(q), vzip1q_u64(even0, odd0));
            vst1q_u64(out.as_mut_ptr().add(q + 2), vzip1q_u64(even1, odd1));
        }
        out
    }
}

/// Accumulate one pair of adjacent mixed slots `(p, p + 1)` across all five row positions
/// using baseline NEON/PMULL, multiplying lane-0 products directly without `vzip1q_u64`.
#[target_feature(enable = "aes")]
#[inline]
unsafe fn skip_pair_neon(
    acc: &mut SkipAcc,
    p: usize,
    z: [uint64x2_t; 5],
    w: &[[uint64x2_t; FIELD_WORDS]; 5],
) {
    // SAFETY: Caller verified AES/PMULL and `p + 2 <= MIXED_PADDED`; each load and store
    // covers one `u128` element of `acc.0`.
    unsafe {
        let p0 = acc.0[0].as_mut_ptr().add(p).cast::<u64>();
        let p1 = acc.0[1].as_mut_ptr().add(p).cast::<u64>();
        let mut a00 = vld1q_u64(p0);
        let mut a01 = vld1q_u64(p0.add(2));
        let mut a10 = vld1q_u64(p1);
        let mut a11 = vld1q_u64(p1.add(2));
        for x in 0..5 {
            let (zb, zc) = (z[(x + 1) % 5], z[(x + 2) % 5]);
            let lo = mul_lo(zb, zc);
            let hi = mul_hi(zb, zc);
            a00 = veorq_u64(a00, mul_lo(lo, w[x][0]));
            a01 = veorq_u64(a01, mul_lo(hi, w[x][0]));
            a10 = veorq_u64(a10, mul_lo(lo, w[x][1]));
            a11 = veorq_u64(a11, mul_lo(hi, w[x][1]));
        }
        vst1q_u64(p0, a00);
        vst1q_u64(p0.add(2), a01);
        vst1q_u64(p1, a10);
        vst1q_u64(p1.add(2), a11);
    }
}

/// Accumulate one pair of adjacent mixed slots `(p, p + 1)` across all five row positions
/// using ARMv8.2-SHA3 `EOR3` (`veor3q_u64`) and direct lane-0 `pmull`.
#[target_feature(enable = "aes,sha3")]
#[inline]
unsafe fn skip_pair_sha3(
    acc: &mut SkipAcc,
    p: usize,
    z: [uint64x2_t; 5],
    w: &[[uint64x2_t; FIELD_WORDS]; 5],
) {
    // SAFETY: Caller verified AES/PMULL + SHA3 and `p + 2 <= MIXED_PADDED`; each load and
    // store covers one `u128` element of `acc.0`.
    unsafe {
        let p0 = acc.0[0].as_mut_ptr().add(p).cast::<u64>();
        let p1 = acc.0[1].as_mut_ptr().add(p).cast::<u64>();
        let a00 = vld1q_u64(p0);
        let a01 = vld1q_u64(p0.add(2));
        let a10 = vld1q_u64(p1);
        let a11 = vld1q_u64(p1.add(2));

        let (lo0, hi0) = (mul_lo(z[1], z[2]), mul_hi(z[1], z[2]));
        let (lo1, hi1) = (mul_lo(z[2], z[3]), mul_hi(z[2], z[3]));
        let a00 = veor3q_u64(a00, mul_lo(lo0, w[0][0]), mul_lo(lo1, w[1][0]));
        let a01 = veor3q_u64(a01, mul_lo(hi0, w[0][0]), mul_lo(hi1, w[1][0]));
        let a10 = veor3q_u64(a10, mul_lo(lo0, w[0][1]), mul_lo(lo1, w[1][1]));
        let a11 = veor3q_u64(a11, mul_lo(hi0, w[0][1]), mul_lo(hi1, w[1][1]));

        let (lo2, hi2) = (mul_lo(z[3], z[4]), mul_hi(z[3], z[4]));
        let (lo3, hi3) = (mul_lo(z[4], z[0]), mul_hi(z[4], z[0]));
        let a00 = veor3q_u64(a00, mul_lo(lo2, w[2][0]), mul_lo(lo3, w[3][0]));
        let a01 = veor3q_u64(a01, mul_lo(hi2, w[2][0]), mul_lo(hi3, w[3][0]));
        let a10 = veor3q_u64(a10, mul_lo(lo2, w[2][1]), mul_lo(lo3, w[3][1]));
        let a11 = veor3q_u64(a11, mul_lo(hi2, w[2][1]), mul_lo(hi3, w[3][1]));

        let (lo4, hi4) = (mul_lo(z[0], z[1]), mul_hi(z[0], z[1]));
        vst1q_u64(p0, veorq_u64(a00, mul_lo(lo4, w[4][0])));
        vst1q_u64(p0.add(2), veorq_u64(a01, mul_lo(hi4, w[4][0])));
        vst1q_u64(p1, veorq_u64(a10, mul_lo(lo4, w[4][1])));
        vst1q_u64(p1.add(2), veorq_u64(a11, mul_lo(hi4, w[4][1])));
    }
}

/// Four slots per iteration (two pairs) using baseline NEON/PMULL (`pmull + eor` fusion).
#[target_feature(enable = "aes")]
#[inline]
pub(super) unsafe fn skip_row_neon(
    acc: &mut SkipAcc,
    e: &[[u32; MIXED_PADDED]; 5],
    weights: [&[u64; FIELD_WORDS]; 5],
) {
    const _: () = assert!(TOTAL_MIXED.is_multiple_of(4) && TOTAL_MIXED <= MIXED_PADDED);
    // SAFETY: Caller verified AES/PMULL; `p` advances by four through `TOTAL_MIXED` (76),
    // strictly within `MIXED_PADDED` (80).
    unsafe {
        let w: [[uint64x2_t; FIELD_WORDS]; 5] =
            std::array::from_fn(|x| std::array::from_fn(|k| vdupq_n_u64(weights[x][k])));
        for p in (0..TOTAL_MIXED).step_by(4) {
            let v: [uint32x4_t; 5] = std::array::from_fn(|x| vld1q_u32(e[x].as_ptr().add(p)));
            let z_lo: [uint64x2_t; 5] = std::array::from_fn(|x| vmovl_u32(vget_low_u32(v[x])));
            skip_pair_neon(acc, p, z_lo, &w);
            let z_hi: [uint64x2_t; 5] = std::array::from_fn(|x| vmovl_high_u32(v[x]));
            skip_pair_neon(acc, p + 2, z_hi, &w);
        }
    }
}

/// Four slots per iteration (two pairs) using ARMv8.2-SHA3 `EOR3` + PMULL.
#[target_feature(enable = "aes,sha3")]
#[inline]
pub(super) unsafe fn skip_row_sha3(
    acc: &mut SkipAcc,
    e: &[[u32; MIXED_PADDED]; 5],
    weights: [&[u64; FIELD_WORDS]; 5],
) {
    const _: () = assert!(TOTAL_MIXED.is_multiple_of(4) && TOTAL_MIXED <= MIXED_PADDED);
    // SAFETY: Caller verified AES/PMULL + SHA3; `p` advances by four through `TOTAL_MIXED` (76).
    unsafe {
        let w: [[uint64x2_t; FIELD_WORDS]; 5] =
            std::array::from_fn(|x| std::array::from_fn(|k| vdupq_n_u64(weights[x][k])));
        for p in (0..TOTAL_MIXED).step_by(4) {
            let v: [uint32x4_t; 5] = std::array::from_fn(|x| vld1q_u32(e[x].as_ptr().add(p)));
            let z_lo: [uint64x2_t; 5] = std::array::from_fn(|x| vmovl_u32(vget_low_u32(v[x])));
            skip_pair_sha3(acc, p, z_lo, &w);
            let z_hi: [uint64x2_t; 5] = std::array::from_fn(|x| vmovl_high_u32(v[x]));
            skip_pair_sha3(acc, p + 2, z_hi, &w);
        }
    }
}

/// Dispatch `skip_row` to SHA3+PMULL (`EOR3`) when supported at runtime, else baseline NEON+PMULL.
///
/// # Safety
/// Caller must ensure AES/PMULL is supported on the target CPU.
#[inline(always)]
pub unsafe fn skip_row(
    acc: &mut SkipAcc,
    e: &[[u32; MIXED_PADDED]; 5],
    weights: [&[u64; FIELD_WORDS]; 5],
) {
    if std::arch::is_aarch64_feature_detected!("sha3") {
        // SAFETY: Caller guarantees AES/PMULL and `sha3` was verified at runtime above.
        unsafe { skip_row_sha3(acc, e, weights) };
    } else {
        // SAFETY: Caller guarantees AES/PMULL.
        unsafe { skip_row_neon(acc, e, weights) };
    }
}

/// Four packs per iteration, sharing widened `e` across both `FIELD_WORDS` weights.
#[cfg(test)]
#[target_feature(enable = "aes")]
#[inline]
pub(super) unsafe fn fold_group_neon(
    e: &[u32; GROUP],
    weights: &[[u64; GROUP]; FIELD_WORDS],
) -> [u128; FIELD_WORDS] {
    // SAFETY: Caller verified AES/PMULL; `GROUP` (16) is a multiple of four, so all loads
    // stay within `e` and `weights`, and `uint64x2_t` and `u128` have identical layout.
    unsafe {
        let mut acc0 = vdupq_n_u64(0);
        let mut acc1 = vdupq_n_u64(0);
        for q in (0..GROUP).step_by(4) {
            let ve = vld1q_u32(e.as_ptr().add(q));
            let ze0 = vmovl_u32(vget_low_u32(ve));
            let ze1 = vmovl_high_u32(ve);
            let zw00 = vld1q_u64(weights[0].as_ptr().add(q));
            let zw01 = vld1q_u64(weights[0].as_ptr().add(q + 2));
            let zw10 = vld1q_u64(weights[1].as_ptr().add(q));
            let zw11 = vld1q_u64(weights[1].as_ptr().add(q + 2));
            acc0 = veorq_u64(acc0, veorq_u64(mul_lo(ze0, zw00), mul_hi(ze0, zw00)));
            acc0 = veorq_u64(acc0, veorq_u64(mul_lo(ze1, zw01), mul_hi(ze1, zw01)));
            acc1 = veorq_u64(acc1, veorq_u64(mul_lo(ze0, zw10), mul_hi(ze0, zw10)));
            acc1 = veorq_u64(acc1, veorq_u64(mul_lo(ze1, zw11), mul_hi(ze1, zw11)));
        }
        [
            transmute::<uint64x2_t, u128>(acc0),
            transmute::<uint64x2_t, u128>(acc1),
        ]
    }
}

/// Four packs per iteration with ARMv8.2-SHA3 `EOR3`, sharing widened `e` across both words.
#[cfg(test)]
#[target_feature(enable = "aes,sha3")]
#[inline]
pub(super) unsafe fn fold_group_sha3(
    e: &[u32; GROUP],
    weights: &[[u64; GROUP]; FIELD_WORDS],
) -> [u128; FIELD_WORDS] {
    // SAFETY: Caller verified AES/PMULL + SHA3; `GROUP` (16) is a multiple of four, so all
    // loads stay within `e` and `weights`, and `uint64x2_t` and `u128` have identical layout.
    unsafe {
        let mut acc0 = vdupq_n_u64(0);
        let mut acc1 = vdupq_n_u64(0);
        for q in (0..GROUP).step_by(4) {
            let ve = vld1q_u32(e.as_ptr().add(q));
            let ze0 = vmovl_u32(vget_low_u32(ve));
            let ze1 = vmovl_high_u32(ve);
            let zw00 = vld1q_u64(weights[0].as_ptr().add(q));
            let zw01 = vld1q_u64(weights[0].as_ptr().add(q + 2));
            let zw10 = vld1q_u64(weights[1].as_ptr().add(q));
            let zw11 = vld1q_u64(weights[1].as_ptr().add(q + 2));
            acc0 = veor3q_u64(acc0, mul_lo(ze0, zw00), mul_hi(ze0, zw00));
            acc0 = veor3q_u64(acc0, mul_lo(ze1, zw01), mul_hi(ze1, zw01));
            acc1 = veor3q_u64(acc1, mul_lo(ze0, zw10), mul_hi(ze0, zw10));
            acc1 = veor3q_u64(acc1, mul_lo(ze1, zw11), mul_hi(ze1, zw11));
        }
        [
            transmute::<uint64x2_t, u128>(acc0),
            transmute::<uint64x2_t, u128>(acc1),
        ]
    }
}

/// Dispatch `fold_group` to SHA3+PMULL when supported at runtime, else baseline NEON+PMULL.
///
/// # Safety
/// Caller must ensure AES/PMULL is supported on the target CPU.
#[cfg(test)]
#[inline(always)]
pub unsafe fn fold_group(
    e: &[u32; GROUP],
    weights: &[[u64; GROUP]; FIELD_WORDS],
) -> [u128; FIELD_WORDS] {
    if std::arch::is_aarch64_feature_detected!("sha3") {
        // SAFETY: Caller guarantees AES/PMULL and `sha3` was verified at runtime above.
        unsafe { fold_group_sha3(e, weights) }
    } else {
        // SAFETY: Caller guarantees AES/PMULL.
        unsafe { fold_group_neon(e, weights) }
    }
}
