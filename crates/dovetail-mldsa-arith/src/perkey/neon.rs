//! `AArch64` NEON kernels for the streamed per-key verifier pass and standalone
//! `ExpandA` matrix expansion: four-word degree-six dot products, streamed
//! `SHAKE128` rejection parsing folded directly into 64-bit accumulators,
//! streamed `t1` dot products, and persistent in-register and lane-interleaved
//! two-state `SHA3` kernels.
//!
//! Compiled only on `aarch64` targets with NEON enabled. Every entry point
//! exposed to the parent module is safe and matches the portable scalar
//! implementation bit for bit.

use core::arch::aarch64::{
    uint32x4_t, uint64x2_t, vaddq_u64, vaddvq_u64, vdupq_n_u64, vget_low_u32, vld1q_u32,
    vmlal_high_u32, vmlal_u32,
};
#[cfg(target_endian = "little")]
use core::arch::aarch64::{
    uint8x16_t, vget_low_u16, vld1q_s16, vld1q_u8, vmovl_high_u16, vmovl_u16, vqtbl1q_u8,
    vreinterpretq_u16_u8, vshlq_u16, vshrq_n_u16,
};

#[cfg(target_endian = "little")]
use dovetail_keccak::{InterleavedStatePair, Sha3Token, StatePair, SHAKE_SUFFIX};

use crate::extension::{Ext6, DEGREE};
#[cfg(target_endian = "little")]
use dovetail_mldsa::bounded::{MatrixUsage, MATRIX_BLOCKS_PER_ENTRY, MAX_MATRIX_ENTRIES};
#[cfg(target_endian = "little")]
use dovetail_mldsa::params::{ParameterSet, Params};
use dovetail_mldsa::params::{Q, RING_DEGREE};
#[cfg(target_endian = "little")]
use dovetail_mldsa::primitives::pk_split;
#[cfg(target_endian = "little")]
use dovetail_mldsa::primitives::Coefficients;
#[cfg(target_endian = "little")]
use dovetail_mldsa::{Error, Result};

#[cfg(target_endian = "little")]
use super::{rho_to_words, SharedVectors, VerifierKernel, STREAM_TILE};

#[cfg(target_endian = "little")]
mod rejection;

#[cfg(target_endian = "little")]
pub(super) use rejection::{
    consume_and_dot_block_neon, consume_and_dot_lane_interleaved_neon,
    consume_and_dot_pair_interleaved_neon, consume_and_dot_pair_same_entry_neon,
    consume_interleaved_lane_to_poly_neon, consume_shake128_block_neon,
};

#[cfg(target_endian = "little")]
mod interleaved;

#[cfg(target_endian = "little")]
use interleaved::{eval_keys_batch_fused, eval_keys_batch_fused_pipelined};
#[cfg(target_endian = "little")]
pub(super) use interleaved::{eval_keys_batch_paired_sha3, expand_matrices_paired_sha3_inreg};

/// Scalar dot weights in coefficient order. Only the pipelined schedule
/// needs the packed half-row weights. Scripted tests run it without SHA3.
#[cfg(target_endian = "little")]
#[derive(Clone, Debug)]
pub(super) struct DotWeights {
    pub(super) phi: Vec<[[u32; DEGREE]; RING_DEGREE]>,
    psi: Vec<[[u32; DEGREE]; RING_DEGREE]>,
}

#[cfg(target_endian = "little")]
impl DotWeights {
    pub(super) fn new(
        phi: Vec<[[u32; DEGREE]; RING_DEGREE]>,
        psi: &[[[u32; RING_DEGREE]; DEGREE]],
    ) -> Self {
        let mut weights = Self {
            phi,
            psi: Vec::new(),
        };
        if Sha3Token::detect().is_some() {
            weights.set_psi(psi);
        }
        weights
    }

    pub(super) fn set_psi(&mut self, psi: &[[[u32; RING_DEGREE]; DEGREE]]) {
        self.psi.resize(psi.len(), [[0; DEGREE]; RING_DEGREE]);
        for (dst, planes) in self.psi.iter_mut().zip(psi) {
            for (slot, words) in dst.iter_mut().enumerate() {
                *words = core::array::from_fn(|c| planes[c][slot]);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn has_psi(&self) -> bool {
        !self.psi.is_empty()
    }

    #[inline]
    fn psi_half(&self, half: usize) -> &[[u32; DEGREE]; RING_DEGREE / 2] {
        &self.psi[half / 2].as_chunks::<{ RING_DEGREE / 2 }>().0[half % 2]
    }
}

/// Lane offset of the second state inside a sequential [`StatePair`].
#[cfg(target_endian = "little")]
const SECOND_STATE: usize = 25;

// The single-key tail pairs adjacent entries. The materialized test oracle
// also indexes a fixed block-count array by entry.
#[cfg(target_endian = "little")]
const _: () = {
    let mut i = 0;
    while i < ParameterSet::ALL.len() {
        let p = ParameterSet::ALL[i].params();
        let cells = p.k() * p.l();
        assert!(cells.is_multiple_of(2) && cells <= MAX_MATRIX_ENTRIES);
        assert!(2 * p.k() <= cells / 2);
        i += 1;
    }
};

/// Accumulate `sums[c] += sum_{s in START..256} (words[s] as u32) * planes[c][s]`
/// for `c in 0..6`, with every `words[s]` in `[0, q)` and every `planes[c][s]`
/// in `[0, q)`.
///
/// Deferred-reduction overflow bound (`q = 8_380_417`): each product is at most
/// `(q - 1)^2 = 70_231_372_321_536 < 2^46`. Each 64-bit NEON lane accumulates
/// at most 64 products (`< 2^52`), and across all 56 matrix entries of
/// `ML-DSA-87` (`14,336` terms), `sums[c]` is at most
/// `14_336 * (q - 1)^2 = 1_006_836_953_766_690_816 < 2^60 < 2^64` (for
/// `ML-DSA-44`, `4_096 * (q - 1)^2 = 287_667_701_076_197_376 < 2^58`).
#[inline]
fn dot_poly_planes_from<const START: usize>(
    words: &[i32; RING_DEGREE],
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums: &mut [u64; DEGREE],
) {
    const { assert!(START <= RING_DEGREE && START.is_multiple_of(4)) };
    debug_assert!(words[START..].iter().all(|&w| w >= 0 && (w as u32) < Q));
    // SAFETY: This module is compiled only when `target_arch = "aarch64"` and
    // `target_feature = "neon"`. `START <= 256` and is a multiple of 4,
    // `words` has 256 non-negative `i32` elements (same alignment and size as
    // `u32`), and each `planes[c]` has 256 `u32` elements, so every `offset`
    // in `(START..256).step_by(4)` reads four in-bounds `u32` elements via
    // unaligned NEON load `vld1q_u32`.
    unsafe {
        let mut acc_lo: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];
        let mut acc_hi: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];
        let w_ptr = words.as_ptr().cast::<u32>();
        let mut offset = START;
        while offset < RING_DEGREE {
            let w = vld1q_u32(w_ptr.add(offset));
            let w_lo = vget_low_u32(w);
            for c in 0..DEGREE {
                let p = vld1q_u32(planes[c].as_ptr().add(offset));
                acc_lo[c] = vmlal_u32(acc_lo[c], w_lo, vget_low_u32(p));
                acc_hi[c] = vmlal_high_u32(acc_hi[c], w, p);
            }
            offset += 4;
        }
        for c in 0..DEGREE {
            sums[c] += vaddvq_u64(vaddq_u64(acc_lo[c], acc_hi[c]));
        }
    }
}

/// Accumulate `sums[c] += sum_{s<256} (words[s] as u32) * planes[c][s]` for
/// `c in 0..6`, with every `words[s]` in `[0, q)` and every `planes[c][s]` in
/// `[0, q)`.
#[inline]
pub(super) fn dot_poly_planes(
    words: &[i32; RING_DEGREE],
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums: &mut [u64; DEGREE],
) {
    dot_poly_planes_from::<0>(words, planes, sums);
}

#[cfg(target_endian = "little")]
const _: () = assert!(RING_DEGREE.is_multiple_of(16));

// Byte gather tables for 16 packed 10-bit `t1` fields (20 bytes) into two
// 16-byte vectors of 8 little-endian halfwords each. Field `i` starts at bit
// `2 * (i % 4)` of its halfword, so shifting left by `[6, 4, 2, 0]` and then
// logical-right by `6` extracts the exact 10-bit field in `[0, 1023]`.
#[cfg(target_endian = "little")]
const T1_IDX_LO: [u8; 16] = [0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9];
#[cfg(target_endian = "little")]
const T1_IDX_HI: [u8; 16] = [6, 7, 7, 8, 8, 9, 9, 10, 11, 12, 12, 13, 13, 14, 14, 15];
#[cfg(target_endian = "little")]
const T1_SHIFT: [i16; 8] = [6, 4, 2, 0, 6, 4, 2, 0];

/// Decode 16 packed 10-bit `t1` coefficients from 20 bytes into four NEON
/// `uint32x4_t` vectors with zero GPR-to-SIMD transfers.
///
/// # Safety
/// Caller must guarantee little-endian `aarch64` with NEON enabled.
#[cfg(target_endian = "little")]
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn decode_t1_16(
    block: &[u8; 20],
    idx_lo: uint8x16_t,
    idx_hi: uint8x16_t,
    shift: core::arch::aarch64::int16x8_t,
) -> [uint32x4_t; 4] {
    // SAFETY: Caller guarantees NEON on little-endian `aarch64`. `block` has
    // 20 bytes, so unaligned 16-byte loads at offsets `0` (`0..16`) and `4`
    // (`4..20`) are strictly in bounds.
    unsafe {
        let a = vqtbl1q_u8(vld1q_u8(block.as_ptr()), idx_lo);
        let b = vqtbl1q_u8(vld1q_u8(block.as_ptr().add(4)), idx_hi);
        let lo = vshrq_n_u16::<6>(vshlq_u16(vreinterpretq_u16_u8(a), shift));
        let hi = vshrq_n_u16::<6>(vshlq_u16(vreinterpretq_u16_u8(b), shift));
        [
            vmovl_u16(vget_low_u16(lo)),
            vmovl_high_u16(lo),
            vmovl_u16(vget_low_u16(hi)),
            vmovl_high_u16(hi),
        ]
    }
}

/// Vectorized NEON `t1` dot product: decodes 16 packed 10-bit coefficients per
/// 20-byte block in NEON registers and accumulates into 12 independent 64-bit
/// vector accumulators (`lo[0..6]`, `hi[0..6]`) so each dependency chain takes
/// one `umlal` per quad.
///
/// Deferred-reduction overflow bound (`q = 8_380_417`): each term is at most
/// `1023 * (q - 1) = 8_573_165_568 < 2^33`. Each 64-bit lane sums 64 terms per
/// row (`<= 548_682_596_352 < 2^39`), and across all `k <= 8` rows of
/// `ML-DSA-87` (`2,048` terms), `sums_c[c]` is at most
/// `2048 * 1023 * (q - 1) = 17_557_843_083_264 < 2^44 < 2^64` (for `ML-DSA-44`,
/// `8_778_921_541_632 < 2^43`). `Ext6::reduced` runs once per key.
#[cfg(target_endian = "little")]
#[inline]
pub(super) fn dot_t1_packed(packed_t1: &[u8], psi: &[[[u32; RING_DEGREE]; DEGREE]]) -> Ext6 {
    let poly_bytes = RING_DEGREE * 10 / 8;
    let mut sums_c = [0_u64; DEGREE];
    // SAFETY: Little-endian `aarch64` with NEON enabled. Each `packed` row has
    // `320 = 16 * 20` bytes (`as_chunks::<20>().0` yields 16 blocks). For
    // `i < 16` and `j < 4`, `offset = 16 * i + 4 * j <= 252`, so `vld1q_u32`
    // stays strictly inside `planes[c]` (length 256).
    unsafe {
        let idx_lo = vld1q_u8(T1_IDX_LO.as_ptr());
        let idx_hi = vld1q_u8(T1_IDX_HI.as_ptr());
        let shift = vld1q_s16(T1_SHIFT.as_ptr());
        for (planes, packed) in psi.iter().zip(packed_t1.chunks_exact(poly_bytes)) {
            let mut acc_lo: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];
            let mut acc_hi: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];
            for (i, block) in packed.as_chunks::<20>().0.iter().enumerate() {
                let quads = decode_t1_16(block, idx_lo, idx_hi, shift);
                for (j, w) in quads.into_iter().enumerate() {
                    let offset = 16 * i + 4 * j;
                    let w_lo = vget_low_u32(w);
                    for c in 0..DEGREE {
                        let p = vld1q_u32(planes[c].as_ptr().add(offset));
                        acc_lo[c] = vmlal_u32(acc_lo[c], w_lo, vget_low_u32(p));
                        acc_hi[c] = vmlal_high_u32(acc_hi[c], w, p);
                    }
                }
            }
            for c in 0..DEGREE {
                sums_c[c] += vaddvq_u64(vaddq_u64(acc_lo[c], acc_hi[c]));
            }
        }
    }
    Ext6::reduced(sums_c)
}

/// Vectorized NEON dot for one 128-coefficient (160-byte) half-row of packed
/// `t1` (`8` blocks of `20` bytes) into `sums_c`, used only on Pair 0 of each
/// 16-key tile where no previous matrix pair is pending yet.
#[cfg(target_endian = "little")]
#[inline]
fn dot_t1_half_row_neon(
    packed_half: &[u8; 160],
    planes: &[[u32; RING_DEGREE]; DEGREE],
    half: usize,
    sums_c: &mut [u64; DEGREE],
) {
    debug_assert!(half < 2);
    let base_slot = half * (RING_DEGREE / 2);
    // SAFETY: Little-endian `aarch64` with NEON enabled. `packed_half` has
    // `160 = 8 * 20` bytes (`as_chunks::<20>().0` yields 8 blocks). For
    // `half < 2`, `i < 8`, `j < 4`, `offset = base_slot + 16 * i + 4 * j <= 252`,
    // staying strictly inside `planes[c]` (length 256).
    unsafe {
        let idx_lo = vld1q_u8(T1_IDX_LO.as_ptr());
        let idx_hi = vld1q_u8(T1_IDX_HI.as_ptr());
        let shift = vld1q_s16(T1_SHIFT.as_ptr());
        let mut acc_lo: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];
        let mut acc_hi: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];
        for (i, block) in packed_half.as_chunks::<20>().0.iter().enumerate() {
            let quads = decode_t1_16(block, idx_lo, idx_hi, shift);
            for (j, w) in quads.into_iter().enumerate() {
                let offset = base_slot + 16 * i + 4 * j;
                let w_lo = vget_low_u32(w);
                for c in 0..DEGREE {
                    let p = vld1q_u32(planes[c].as_ptr().add(offset));
                    acc_lo[c] = vmlal_u32(acc_lo[c], w_lo, vget_low_u32(p));
                    acc_hi[c] = vmlal_high_u32(acc_hi[c], w, p);
                }
            }
        }
        for c in 0..DEGREE {
            sums_c[c] += vaddvq_u64(vaddq_u64(acc_lo[c], acc_hi[c]));
        }
    }
}

#[cfg(target_endian = "big")]
#[inline]
pub(super) fn dot_t1_packed(packed_t1: &[u8], psi: &[[[u32; RING_DEGREE]; DEGREE]]) -> Ext6 {
    super::dot_t1_packed_portable(packed_t1, psi)
}

#[cfg(all(test, target_endian = "little"))]
pub(super) fn t1_lanes(block: &[u8; 20]) -> [u32; 16] {
    let mut out = [0_u32; 16];
    // SAFETY: Little-endian `aarch64` with NEON enabled; each store covers 4
    // `u32` words within `out` (16 words total).
    unsafe {
        let idx_lo = vld1q_u8(T1_IDX_LO.as_ptr());
        let idx_hi = vld1q_u8(T1_IDX_HI.as_ptr());
        let shift = vld1q_s16(T1_SHIFT.as_ptr());
        let quads = decode_t1_16(block, idx_lo, idx_hi, shift);
        for (j, w) in quads.into_iter().enumerate() {
            core::arch::aarch64::vst1q_u32(out.as_mut_ptr().add(4 * j), w);
        }
    }
    out
}

/// Previous scalar-unpack NEON `t1` dot product, retained for the baseline
/// `VerifierKernel::FusedFiveBlock` comparator arm in `expand_kernel_bench`.
#[cfg(target_endian = "little")]
#[inline]
fn dot_t1_packed_scalar_unpack(packed_t1: &[u8], psi: &[[[u32; RING_DEGREE]; DEGREE]]) -> Ext6 {
    let poly_bytes = RING_DEGREE * 10 / 8;
    let mut sums_c = [0_u64; DEGREE];
    // SAFETY: This module is compiled only when `target_arch = "aarch64"` and
    // `target_feature = "neon"`. Each `packed` slice has `320` bytes = `64`
    // 5-byte groups, so `4 * idx + 4 <= 256 == RING_DEGREE` keeps every
    // `vld1q_u32` inside `planes[c]`.
    unsafe {
        for (planes, packed) in psi.iter().zip(packed_t1.chunks_exact(poly_bytes)) {
            let mut acc: [uint64x2_t; DEGREE] = [vdupq_n_u64(0); DEGREE];
            for (idx, &[b0, b1, b2, b3, b4]) in packed.as_chunks::<5>().0.iter().enumerate() {
                let g = u64::from_le_bytes([b0, b1, b2, b3, b4, 0, 0, 0]);
                let vals = [
                    (g & 0x3ff) as u32,
                    ((g >> 10) & 0x3ff) as u32,
                    ((g >> 20) & 0x3ff) as u32,
                    ((g >> 30) & 0x3ff) as u32,
                ];
                let w = vld1q_u32(vals.as_ptr());
                mac_quad_planes(&mut acc, w, planes, 4 * idx);
            }
            for c in 0..DEGREE {
                sums_c[c] += vaddvq_u64(acc[c]);
            }
        }
    }
    Ext6::reduced(sums_c)
}

/// Multiply-accumulate four accepted coefficients `w` into `acc[0..6]` against
/// `planes[0..6][offset..offset + 4]`.
///
/// # Safety
/// Caller must guarantee `offset + 4 <= RING_DEGREE` and NEON availability.
#[cfg(target_endian = "little")]
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn mac_quad_planes(
    acc: &mut [uint64x2_t; DEGREE],
    w: uint32x4_t,
    planes: &[[u32; RING_DEGREE]; DEGREE],
    offset: usize,
) {
    debug_assert!(offset + 4 <= RING_DEGREE);
    let w_lo = vget_low_u32(w);
    // SAFETY: Caller guarantees `offset + 4 <= RING_DEGREE` and NEON target.
    unsafe {
        for c in 0..DEGREE {
            let p = vld1q_u32(planes[c].as_ptr().add(offset));
            acc[c] = vmlal_u32(acc[c], w_lo, vget_low_u32(p));
            acc[c] = vmlal_high_u32(acc[c], w, p);
        }
    }
}

/// Encode the FIPS 204 `ExpandA` suffix word `col | (row << 8) | (0x1f << 16)`.
#[cfg(target_endian = "little")]
#[inline]
const fn entry_suffix(row: usize, col: usize) -> u64 {
    (col as u8 as u64) | ((row as u8 as u64) << 8) | ((SHAKE_SUFFIX as u64) << 16)
}

/// Initialize the two sequential absorbed `SHAKE128` states for two keys
/// (`seed0`, `seed1`) at the same matrix entry `(row, col)`.
#[cfg(target_endian = "little")]
#[inline]
fn init_two_keys_same_entry(
    states: &mut StatePair,
    seed0: &[u64; 4],
    seed1: &[u64; 4],
    row: usize,
    col: usize,
) {
    states.0 = [0_u64; 50];
    let suffix = entry_suffix(row, col);
    states.0[..4].copy_from_slice(seed0);
    states.0[4] = suffix;
    states.0[20] = 1_u64 << 63;
    states.0[SECOND_STATE..SECOND_STATE + 4].copy_from_slice(seed1);
    states.0[SECOND_STATE + 4] = suffix;
    states.0[SECOND_STATE + 20] = 1_u64 << 63;
}

/// Initialize the two sequential absorbed `SHAKE128` states for row-major
/// matrix entries `2 * pair` and `2 * pair + 1` of one seed `rho`.
#[cfg(target_endian = "little")]
#[inline]
fn init_pair_states(states: &mut StatePair, seed: &[u64; 4], cols: usize, pair: usize) {
    states.0 = [0_u64; 50];
    for lane in 0..2 {
        let entry = 2 * pair + lane;
        let (row, col) = (entry / cols, entry % cols);
        let base = lane * SECOND_STATE;
        states.0[base..base + 4].copy_from_slice(seed);
        states.0[base + 4] = entry_suffix(row, col);
        states.0[base + 20] = 1_u64 << 63;
    }
}

/// Squeeze operations used by the verifier schedules. Release builds
/// specialize these calls to the detected `Sha3Token`. Tests can supply rates
/// with a known rejection history to the same loops and capacity checks.
#[cfg(target_endian = "little")]
pub(super) trait MatrixStreams: Copy {
    fn first_pair(
        self,
        state: &mut InterleavedStatePair,
        seeds: [&[u64; 4]; 2],
        suffixes: [u64; 2],
    );
    fn next_pair(self, state: &mut InterleavedStatePair);
    fn first_five(
        self,
        seeds: [&[u64; 4]; 2],
        suffixes: [u64; 2],
        polys: [&mut Coefficients; 2],
        overflow: &mut InterleavedStatePair,
    ) -> [usize; 2];
    #[allow(clippy::too_many_arguments)]
    fn first_five_and_dot_prev(
        self,
        seeds: [&[u64; 4]; 2],
        suffixes: [u64; 2],
        polys: [&mut Coefficients; 2],
        overflow: &mut InterleavedStatePair,
        prev_polys: &[Coefficients; 2],
        prev_weights: &[[[u32; DEGREE]; RING_DEGREE]; 2],
        prev_sums: &mut [u64; DEGREE],
    ) -> [usize; 2];
    #[allow(clippy::too_many_arguments)]
    fn first_five_and_dot_prev_and_t1(
        self,
        seeds: [&[u64; 4]; 2],
        suffixes: [u64; 2],
        polys: [&mut Coefficients; 2],
        overflow: &mut InterleavedStatePair,
        prev_polys: &[Coefficients; 2],
        prev_weights: &[[[u32; DEGREE]; RING_DEGREE]; 2],
        prev_sums: &mut [u64; DEGREE],
        t1_packed: &[u8; 160],
        t1_weights: &[[u32; DEGREE]; RING_DEGREE / 2],
        t1_sums: &mut [u64; DEGREE],
    ) -> [usize; 2];
}

// Count only dispatch to the real fused body on the current test thread.
// Scripted streams and the landed five-block routine do not contribute.
#[cfg(all(test, target_endian = "little"))]
std::thread_local! {
    pub(super) static FUSED_T1_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(target_endian = "little")]
impl MatrixStreams for Sha3Token {
    #[inline]
    fn first_pair(
        self,
        state: &mut InterleavedStatePair,
        seeds: [&[u64; 4]; 2],
        suffixes: [u64; 2],
    ) {
        self.absorb_and_permute_pair_interleaved(
            state,
            seeds[0],
            seeds[1],
            suffixes[0],
            suffixes[1],
        );
    }

    #[inline]
    fn next_pair(self, state: &mut InterleavedStatePair) {
        self.permute_pair_interleaved(state);
    }

    #[inline]
    fn first_five(
        self,
        seeds: [&[u64; 4]; 2],
        suffixes: [u64; 2],
        [poly0, poly1]: [&mut Coefficients; 2],
        overflow: &mut InterleavedStatePair,
    ) -> [usize; 2] {
        self.expand_pair_5blocks_inreg(seeds, suffixes, poly0, poly1, overflow)
    }

    #[inline]
    fn first_five_and_dot_prev(
        self,
        seeds: [&[u64; 4]; 2],
        suffixes: [u64; 2],
        [poly0, poly1]: [&mut Coefficients; 2],
        overflow: &mut InterleavedStatePair,
        prev_polys: &[Coefficients; 2],
        prev_weights: &[[[u32; DEGREE]; RING_DEGREE]; 2],
        prev_sums: &mut [u64; DEGREE],
    ) -> [usize; 2] {
        self.expand_pair_5blocks_and_dot_prev_inreg(
            seeds,
            suffixes,
            poly0,
            poly1,
            overflow,
            prev_polys,
            prev_weights,
            prev_sums,
        )
    }

    #[inline]
    fn first_five_and_dot_prev_and_t1(
        self,
        seeds: [&[u64; 4]; 2],
        suffixes: [u64; 2],
        [poly0, poly1]: [&mut Coefficients; 2],
        overflow: &mut InterleavedStatePair,
        prev_polys: &[Coefficients; 2],
        prev_weights: &[[[u32; DEGREE]; RING_DEGREE]; 2],
        prev_sums: &mut [u64; DEGREE],
        t1_packed: &[u8; 160],
        t1_weights: &[[u32; DEGREE]; RING_DEGREE / 2],
        t1_sums: &mut [u64; DEGREE],
    ) -> [usize; 2] {
        #[cfg(test)]
        FUSED_T1_CALLS.with(|count| count.set(count.get() + 1));
        self.expand_pair_5blocks_dot_prev_and_t1_inreg(
            seeds,
            suffixes,
            poly0,
            poly1,
            overflow,
            prev_polys,
            prev_weights,
            prev_sums,
            t1_packed,
            t1_weights,
            t1_sums,
        )
    }
}

#[cfg(target_endian = "little")]
#[inline]
pub(super) fn eval_verifier_batch(
    kernel: VerifierKernel,
    streams: impl MatrixStreams,
    shared: &SharedVectors,
    pks: &[&[u8]],
    out: &mut [[Ext6; 2]],
) -> Result<()> {
    match kernel {
        VerifierKernel::InterleavedPair => {
            eval_keys_batch_paired_sha3(streams, shared, shared.params, pks, out)
        }
        VerifierKernel::FusedFiveBlock => eval_keys_batch_fused::<false>(streams, shared, pks, out),
        VerifierKernel::FusedFiveBlockVecT1 => {
            eval_keys_batch_fused::<true>(streams, shared, pks, out)
        }
        VerifierKernel::FusedFiveBlockPipelined => {
            eval_keys_batch_fused_pipelined(streams, shared, pks, out)
        }
    }
}

/// Stream two keys' `SHAKE128` streams for one shared matrix entry `planes`
/// directly into `sums0` and `sums1` using a sequential [`StatePair`] squeeze
/// callback (present baseline and scripted-squeeze test path).
#[cfg(target_endian = "little")]
#[inline]
pub(super) fn stream_pair_same_entry_with_squeeze(
    states: &mut StatePair,
    mut squeeze: impl FnMut(&mut StatePair),
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums0: &mut [u64; DEGREE],
    sums1: &mut [u64; DEGREE],
) -> Result<[usize; 2]> {
    let mut filled = [0_usize; 2];
    for _ in 0..MATRIX_BLOCKS_PER_ENTRY {
        squeeze(states);
        let rate0: &[u64; 21] = states.0[..21].try_into().expect("21 rate words");
        let rate1: &[u64; 21] = states.0[SECOND_STATE..SECOND_STATE + 21]
            .try_into()
            .expect("21 rate words");
        consume_and_dot_pair_same_entry_neon(rate0, rate1, planes, sums0, sums1, &mut filled);
    }
    let mut blocks = [MATRIX_BLOCKS_PER_ENTRY; 2];
    if filled[0] < RING_DEGREE || filled[1] < RING_DEGREE {
        squeeze(states);
        if filled[0] < RING_DEGREE {
            blocks[0] = MATRIX_BLOCKS_PER_ENTRY + 1;
            let rate0: &[u64; 21] = states.0[..21].try_into().expect("21 rate words");
            filled[0] = consume_and_dot_block_neon(rate0, planes, sums0, filled[0]);
            if filled[0] < RING_DEGREE {
                return Err(Error::MatrixCapacity);
            }
        }
        if filled[1] < RING_DEGREE {
            blocks[1] = MATRIX_BLOCKS_PER_ENTRY + 1;
            let rate1: &[u64; 21] = states.0[SECOND_STATE..SECOND_STATE + 21]
                .try_into()
                .expect("21 rate words");
            filled[1] = consume_and_dot_block_neon(rate1, planes, sums1, filled[1]);
            if filled[1] < RING_DEGREE {
                return Err(Error::MatrixCapacity);
            }
        }
    }
    Ok(blocks)
}

/// Stream one key's `k * l` matrix two entries at a time directly into six
/// 64-bit accumulators with a sequential [`StatePair`] squeeze callback.
#[cfg(target_endian = "little")]
#[inline]
pub(super) fn stream_single_key_with_squeeze(
    shared: &SharedVectors,
    params: &Params,
    seed: &[u64; 4],
    mut squeeze: impl FnMut(&mut StatePair),
) -> Result<[u64; DEGREE]> {
    let cells = params.k() * params.l();
    assert!(
        cells.is_multiple_of(2) && cells <= MAX_MATRIX_ENTRIES,
        "matrix entry count must be even and within MAX_MATRIX_ENTRIES"
    );
    let mut sums = [0_u64; DEGREE];
    let mut had_sixth = false;
    let mut states = StatePair([0_u64; 50]);

    for pair in 0..(cells / 2) {
        let entry0 = 2 * pair;
        let entry1 = entry0 + 1;
        let planes0 = shared.phi_entry(entry0);
        let planes1 = shared.phi_entry(entry1);
        init_pair_states(&mut states, seed, params.l(), pair);

        let mut filled = [0_usize; 2];
        for _ in 0..MATRIX_BLOCKS_PER_ENTRY {
            squeeze(&mut states);
            let rate0: &[u64; 21] = states.0[..21].try_into().expect("21 rate words");
            filled[0] = consume_and_dot_block_neon(rate0, planes0, &mut sums, filled[0]);
            let rate1: &[u64; 21] = states.0[SECOND_STATE..SECOND_STATE + 21]
                .try_into()
                .expect("21 rate words");
            filled[1] = consume_and_dot_block_neon(rate1, planes1, &mut sums, filled[1]);
        }
        if filled[0] < RING_DEGREE || filled[1] < RING_DEGREE {
            squeeze(&mut states);
            if filled[0] < RING_DEGREE {
                if had_sixth {
                    return Err(Error::MatrixCapacity);
                }
                had_sixth = true;
                let rate0: &[u64; 21] = states.0[..21].try_into().expect("21 rate words");
                filled[0] = consume_and_dot_block_neon(rate0, planes0, &mut sums, filled[0]);
                if filled[0] < RING_DEGREE {
                    return Err(Error::MatrixCapacity);
                }
            }
            if filled[1] < RING_DEGREE {
                if had_sixth {
                    return Err(Error::MatrixCapacity);
                }
                had_sixth = true;
                let rate1: &[u64; 21] = states.0[SECOND_STATE..SECOND_STATE + 21]
                    .try_into()
                    .expect("21 rate words");
                filled[1] = consume_and_dot_block_neon(rate1, planes1, &mut sums, filled[1]);
                if filled[1] < RING_DEGREE {
                    return Err(Error::MatrixCapacity);
                }
            }
        }
    }

    Ok(sums)
}

/// Present sequential-layout paired-`SHA3` per-key batch pass kept as the
/// exact comparator baseline for regression tests and ABBA benchmarks.
#[cfg(target_endian = "little")]
pub(super) fn eval_keys_batch_paired_sha3_present(
    token: Sha3Token,
    shared: &SharedVectors,
    params: &Params,
    pks: &[&[u8]],
    out: &mut [[Ext6; 2]],
) -> Result<()> {
    eval_keys_batch_paired_with_squeeze(shared, params, pks, out, |s| token.permute_pair(s))
}

/// Generic inner tile loop of [`eval_keys_batch_paired_sha3_present`], parameterized
/// over the paired-state permutation closure so production calls monomorphize
/// directly to `token.permute_pair` while crafted tests drive the exact same
/// tile loop and `had_sixth` budget checks.
#[cfg(target_endian = "little")]
#[inline]
pub(super) fn eval_keys_batch_paired_with_squeeze(
    shared: &SharedVectors,
    params: &Params,
    pks: &[&[u8]],
    out: &mut [[Ext6; 2]],
    mut squeeze: impl FnMut(&mut StatePair),
) -> Result<()> {
    assert_eq!(pks.len(), out.len(), "output length matches key count");
    let cells = params.k() * params.l();
    assert!(cells.is_multiple_of(2) && cells <= MAX_MATRIX_ENTRIES);
    let cols = params.l();
    let mut seeds = [[0_u64; 4]; STREAM_TILE];
    let mut states = StatePair([0_u64; 50]);

    for (pk_chunk, out_chunk) in pks.chunks(STREAM_TILE).zip(out.chunks_mut(STREAM_TILE)) {
        let count = pk_chunk.len();
        for (idx, &pk) in pk_chunk.iter().enumerate() {
            let (rho, _) = pk_split(params, pk)?;
            seeds[idx] = rho_to_words(&rho);
        }

        let mut sums = [[0_u64; DEGREE]; STREAM_TILE];
        let mut had_sixth = [false; STREAM_TILE];
        let pairs = count / 2;

        if pairs > 0 {
            for entry in 0..cells {
                let (row, col) = (entry / cols, entry % cols);
                let planes = shared.phi_entry(entry);
                for pair in 0..pairs {
                    let k0 = 2 * pair;
                    let k1 = k0 + 1;
                    init_two_keys_same_entry(&mut states, &seeds[k0], &seeds[k1], row, col);
                    let (left, right) = sums.split_at_mut(k1);
                    let [b0, b1] = stream_pair_same_entry_with_squeeze(
                        &mut states,
                        &mut squeeze,
                        planes,
                        &mut left[k0],
                        &mut right[0],
                    )?;
                    if b0 == MATRIX_BLOCKS_PER_ENTRY + 1 {
                        if had_sixth[k0] {
                            return Err(Error::MatrixCapacity);
                        }
                        had_sixth[k0] = true;
                    }
                    if b1 == MATRIX_BLOCKS_PER_ENTRY + 1 {
                        if had_sixth[k1] {
                            return Err(Error::MatrixCapacity);
                        }
                        had_sixth[k1] = true;
                    }
                }
            }
        }

        if !count.is_multiple_of(2) {
            let last = count - 1;
            sums[last] =
                stream_single_key_with_squeeze(shared, params, &seeds[last], &mut squeeze)?;
        }

        for (idx, (&pk, dst)) in pk_chunk.iter().zip(out_chunk.iter_mut()).enumerate() {
            let d_z = Ext6::reduced(sums[idx]);
            let d_c = shared.dot_t1_packed(&pk[32..]);
            *dst = [d_z, d_c];
        }
    }
    Ok(())
}

/// Fill `poly0` and `poly1` from two sequential `SHAKE128` streams held in
/// `states`.
#[cfg(target_endian = "little")]
#[inline]
pub(super) fn fill_pair_from_streams(
    states: &mut StatePair,
    mut squeeze: impl FnMut(&mut StatePair),
    poly0: &mut Coefficients,
    poly1: &mut Coefficients,
) -> Result<[usize; 2]> {
    let mut filled = [0_usize; 2];
    for _step in 0..5 {
        squeeze(states);
        let rate0: &[u64; 21] = states.0[..21].try_into().expect("21 rate words");
        filled[0] = consume_shake128_block_neon(rate0, poly0, filled[0]);
        let rate1: &[u64; 21] = states.0[SECOND_STATE..SECOND_STATE + 21]
            .try_into()
            .expect("21 rate words");
        filled[1] = consume_shake128_block_neon(rate1, poly1, filled[1]);
    }
    let mut blocks = [5_usize; 2];
    for _step in 5..7 {
        if filled[0] == RING_DEGREE && filled[1] == RING_DEGREE {
            break;
        }
        squeeze(states);
        if filled[0] < RING_DEGREE {
            blocks[0] += 1;
            let rate0: &[u64; 21] = states.0[..21].try_into().expect("21 rate words");
            filled[0] = consume_shake128_block_neon(rate0, poly0, filled[0]);
        }
        if filled[1] < RING_DEGREE {
            blocks[1] += 1;
            let rate1: &[u64; 21] = states.0[SECOND_STATE..SECOND_STATE + 21]
                .try_into()
                .expect("21 rate words");
            filled[1] = consume_shake128_block_neon(rate1, poly1, filled[1]);
        }
    }
    if filled[0] < RING_DEGREE || filled[1] < RING_DEGREE {
        return Err(Error::MatrixCapacity);
    }
    Ok(blocks)
}

/// Present paired-`SHA3` matrix expansion kernel: expands one key's `k * l`
/// matrix into `entries` using sequential `StatePair` and `permute_pair`.
#[cfg(target_endian = "little")]
pub(super) fn expand_matrix_paired_sha3(
    token: Sha3Token,
    params: &Params,
    rho: &[u8; 32],
    entries: &mut [Coefficients],
) -> Result<MatrixUsage> {
    let cells = params.k() * params.l();
    assert_eq!(entries.len(), cells);
    assert!(cells.is_multiple_of(2) && cells <= MAX_MATRIX_ENTRIES);
    let seed = rho_to_words(rho);
    let mut states = StatePair([0_u64; 50]);
    let mut block_counts = [0_usize; MAX_MATRIX_ENTRIES];

    for (pair, pair_polys) in entries.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let [poly0, poly1] = pair_polys;
        init_pair_states(&mut states, &seed, params.l(), pair);
        let [b0, b1] =
            fill_pair_from_streams(&mut states, |s| token.permute_pair(s), poly0, poly1)?;
        block_counts[2 * pair] = b0;
        block_counts[2 * pair + 1] = b1;
    }

    dovetail_mldsa::primitives::matrix_usage(&block_counts[..cells])
}

/// Expand a batch of matrices using the present sequential paired-`SHA3`
/// kernel, enforcing the `5 + 1` matrix budget on every key.
#[cfg(target_endian = "little")]
pub(super) fn expand_matrices_present_paired_sha3(
    token: Sha3Token,
    params: &Params,
    rhos: &[[u8; 32]],
    out: &mut [Coefficients],
) -> Result<()> {
    let cells = params.k() * params.l();
    assert_eq!(out.len(), rhos.len() * cells);
    for (rho, entries) in rhos.iter().zip(out.chunks_exact_mut(cells)) {
        let _ = expand_matrix_paired_sha3(token, params, rho, entries)?;
    }
    Ok(())
}

/// Continue the exported state exactly once if either polynomial is short.
#[cfg(target_endian = "little")]
#[inline]
pub(super) fn refill_fused_t1_pair(
    streams: impl MatrixStreams,
    [poly0, poly1]: [&mut Coefficients; 2],
    overflow: &mut InterleavedStatePair,
    mut filled: [usize; 2],
) -> Result<[usize; 2]> {
    let mut b0 = MATRIX_BLOCKS_PER_ENTRY;
    let mut b1 = MATRIX_BLOCKS_PER_ENTRY;
    if filled[0] < RING_DEGREE || filled[1] < RING_DEGREE {
        streams.next_pair(overflow);
        let rate_pair: &[u64; 42] = overflow.0[..42]
            .try_into()
            .expect("42 interleaved rate words");
        if filled[0] < RING_DEGREE {
            b0 += 1;
            filled[0] = consume_interleaved_lane_to_poly_neon::<0>(rate_pair, poly0, filled[0]);
            if filled[0] < RING_DEGREE {
                return Err(Error::MatrixCapacity);
            }
        }
        if filled[1] < RING_DEGREE {
            b1 += 1;
            filled[1] = consume_interleaved_lane_to_poly_neon::<1>(rate_pair, poly1, filled[1]);
            if filled[1] < RING_DEGREE {
                return Err(Error::MatrixCapacity);
            }
        }
    }
    Ok([b0, b1])
}
