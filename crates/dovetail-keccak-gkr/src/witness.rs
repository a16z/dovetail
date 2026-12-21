// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, 1d49da05.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sliced states: a block of instances run through the permutation, one bit position at a time.
//!
//! A word holds one position of 64 instances, and a block is 512 instances: eight such words
//! per position, laid out position after position.

use crate::keccak::{RC, ROUNDS};

use crate::keccak::{linear, BITS, LANES};

/// Instances a block holds, and the words one position of a block takes.
pub const BLOCK: usize = 512;
pub const BLOCK_WORDS: usize = 8;
/// Words one block of one state takes.
pub const BLOCK_LEN: usize = BITS * BLOCK_WORDS;

/// Transpose a 64 by 64 bit matrix: bit `c` of row `r` becomes bit `r` of row `c`.
#[inline]
pub fn transpose64(a: &mut [u64; 64]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))]
    // SAFETY: AVX-512/GFNI/VBMI are enabled by this cfg; a exclusively owns
    // all 64 rows read and written by the transpose.
    unsafe {
        x86::transpose64(a);
    }
    #[cfg(aarch64_neon_le)]
    neon::transpose64(a);
    #[cfg(not(any(
        aarch64_neon_le,
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512vbmi",
            target_feature = "gfni"
        )
    )))]
    transpose64_baseline(a);
}

#[cfg(any(
    test,
    not(any(
        aarch64_neon_le,
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512vbmi",
            target_feature = "gfni"
        )
    ))
))]
pub fn transpose64_portable(a: &mut [u64; 64]) {
    let mut j = 32;
    let mut mask = 0x0000_0000_ffff_ffffu64;
    while j != 0 {
        for k in (0..64).filter(|k| k & j == 0) {
            let t = ((a[k] >> j) ^ a[k + j]) & mask;
            a[k + j] ^= t;
            a[k] ^= t << j;
        }
        j >>= 1;
        mask ^= mask << j;
    }
}

pub(crate) type Word = [u64; BLOCK_WORDS];

pub(crate) struct BlockScratch {
    state: Vec<Word>,
    u: Vec<Word>,
}

impl BlockScratch {
    pub(crate) fn new() -> Self {
        Self {
            state: vec![[0; BLOCK_WORDS]; BITS],
            u: vec![[0; BLOCK_WORDS]; BITS],
        }
    }
}

fn xor(a: Word, b: Word) -> Word {
    std::array::from_fn(|i| a[i] ^ b[i])
}

/// The lanes of a sliced block state: `emit(lane, w, words)` receives lane `lane` of
/// instances `64 * w ..` of the block, one word per instance.
#[allow(
    clippy::needless_range_loop,
    reason = "The loops transpose bit positions and word columns with distinct index roles."
)]
pub(crate) fn lanes_of(state: &[Word], mut emit: impl FnMut(usize, usize, &[u64; 64])) {
    let mut rows = [0u64; 64];
    for lane in 0..LANES {
        for w in 0..BLOCK_WORDS {
            for z in 0..64 {
                rows[z] = state[64 * lane + z][w];
            }
            transpose64(&mut rows);
            emit(lane, w, &rows);
        }
    }
}

/// Run one block of instances, padded with all-zero inputs. `store(round, words)` receives
/// the sliced input state as round 0, then the state each round applies `chi` to;
/// `after(round, state)` receives the sliced state after `round` rounds, from 0 to 24.
#[allow(
    clippy::needless_range_loop,
    reason = "The loops transpose bit positions and word columns with distinct index roles."
)]
pub(crate) fn run_block(
    inputs: &[[u64; LANES]],
    scratch: &mut BlockScratch,
    mut store: impl FnMut(usize, &[Word]),
    mut after: impl FnMut(usize, &[Word]),
) {
    assert!(inputs.len() <= BLOCK);
    let BlockScratch { state, u } = scratch;
    // Input transposition overwrites every state word, including padded inputs.
    // linear() overwrites every u word before the nonlinear step reads it.
    let mut rows = [0u64; 64];
    for lane in 0..LANES {
        for w in 0..BLOCK_WORDS {
            for (i, row) in rows.iter_mut().enumerate() {
                *row = inputs.get(64 * w + i).map_or(0, |x| x[lane]);
            }
            transpose64(&mut rows);
            for z in 0..64 {
                state[64 * lane + z][w] = rows[z];
            }
        }
    }
    store(0, &state[..]);
    after(0, &state[..]);
    for round in 1..=ROUNDS {
        linear(&state[..], &mut u[..], xor);
        store(round, &u[..]);
        for row in 0..5 {
            for x in 0..5 {
                let (a, b, c) = (
                    64 * (x + 5 * row),
                    64 * ((x + 1) % 5 + 5 * row),
                    64 * ((x + 2) % 5 + 5 * row),
                );
                for z in 0..64 {
                    state[a + z] =
                        std::array::from_fn(|i| u[a + z][i] ^ (!u[b + z][i] & u[c + z][i]));
                }
            }
        }
        for z in (0..64).filter(|z| RC[round - 1] >> z & 1 == 1) {
            state[z] = state[z].map(|w| !w);
        }
        after(round, &state[..]);
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
mod x86 {
    use core::arch::x86_64::{
        __m512i, _mm512_gf2p8affine_epi64_epi8, _mm512_loadu_si512, _mm512_permutexvar_epi8,
        _mm512_set1_epi64, _mm512_shuffle_i64x2, _mm512_storeu_si512, _mm512_unpackhi_epi64,
        _mm512_unpacklo_epi64,
    };

    /// Byte `8 * b + j` of a group of eight rows gathered: byte `b` of row `7 - j`, so that a
    /// word holds an 8 by 8 block, rows reversed as the affine map reads its matrix.
    const GATHER: [u8; 64] = {
        let mut idx = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            idx[i] = ((7 - i % 8) * 8 + i / 8) as u8;
            i += 1;
        }
        idx
    };

    /// The register of group `g` after the word transpose: groups 0, 1, 4, 5, 2, 3, 6, 7.
    const ORDER: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

    /// Byte `8 * c + g` of eight output rows: byte `c` of group `g`'s word.
    const SCATTER: [u8; 64] = {
        let mut idx = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            idx[i] = (8 * ORDER[i % 8] + i / 8) as u8;
            i += 1;
        }
        idx
    };

    /// An 8 by 8 grid of 8 by 8 blocks: a block's bytes gathered into a word, its bits
    /// transposed there by an affine map, then the grid transposed, words across registers and
    /// bytes within them.
    #[inline(always)]
    pub unsafe fn transpose64(a: &mut [u64; 64]) {
        // SAFETY: the module is compiled only with AVX-512/GFNI enabled. Every
        // 64-byte access lies in a, GATHER or SCATTER; unaligned intrinsics are used.
        unsafe {
            let unit = _mm512_set1_epi64(0x8040_2010_0804_0201_u64.cast_signed());
            let gather = _mm512_loadu_si512(GATHER.as_ptr().cast());
            // Word `b` of register `g`: the transposed block of rows `8 * g ..` and byte `b`.
            let w: [__m512i; 8] = std::array::from_fn(|g| {
                let rows = _mm512_loadu_si512(a.as_ptr().add(8 * g).cast());
                _mm512_gf2p8affine_epi64_epi8::<0>(unit, _mm512_permutexvar_epi8(gather, rows))
            });
            // Word `b` of every register into register `b`: halves, quarters, then words.
            let mut r = w;
            for g in 0..4 {
                r[g] = _mm512_shuffle_i64x2::<0b01_00_01_00>(w[g], w[g + 4]);
                r[g + 4] = _mm512_shuffle_i64x2::<0b11_10_11_10>(w[g], w[g + 4]);
            }
            let mut q = r;
            for g in [0, 1, 4, 5] {
                q[g] = _mm512_shuffle_i64x2::<0b10_00_10_00>(r[g], r[g + 2]);
                q[g + 2] = _mm512_shuffle_i64x2::<0b11_01_11_01>(r[g], r[g + 2]);
            }
            let scatter = _mm512_loadu_si512(SCATTER.as_ptr().cast());
            for b in (0..8).step_by(2) {
                let (lo, hi) = (
                    _mm512_unpacklo_epi64(q[b], q[b + 1]),
                    _mm512_unpackhi_epi64(q[b], q[b + 1]),
                );
                _mm512_storeu_si512(
                    a.as_mut_ptr().add(8 * b).cast(),
                    _mm512_permutexvar_epi8(scatter, lo),
                );
                _mm512_storeu_si512(
                    a.as_mut_ptr().add(8 * b + 8).cast(),
                    _mm512_permutexvar_epi8(scatter, hi),
                );
            }
        }
    }
}

#[cfg(aarch64_neon_le)]
mod neon {
    use core::arch::aarch64::{
        uint64x2_t, vandq_u64, vcombine_u64, vdupq_n_u64, veorq_u64, vextq_u64, vget_low_u64,
        vld1q_u64, vreinterpretq_u16_u64, vreinterpretq_u32_u64, vreinterpretq_u64_u16,
        vreinterpretq_u64_u32, vreinterpretq_u64_u8, vreinterpretq_u8_u64, vshlq_n_u64,
        vshrq_n_u64, vst1q_u64, vtrn1q_u16, vtrn1q_u32, vtrn1q_u8, vtrn2q_u16, vtrn2q_u32,
        vtrn2q_u8,
    };

    /// The portable form's swaps, two rows to a register: rows `k` and `k + j` exchange the
    /// `j`-bit halves of each `2j`-bit field. For `j` of 8 and more that is a lane transpose of
    /// the two registers at width `j`; below, a masked swap by shifts.
    #[inline(always)]
    pub fn transpose64(a: &mut [u64; 64]) {
        // SAFETY: NEON is available; all loads and stores cover exactly the 64 rows.
        unsafe {
            let mut v: [uint64x2_t; 32] = std::array::from_fn(|i| vld1q_u64(a.as_ptr().add(2 * i)));
            // Registers `i` and `i + d` hold rows `2i, 2i + 1` and `2i + 2d, 2i + 2d + 1`.
            macro_rules! lanes {
                ($d:expr, $trn1:ident, $trn2:ident, $as:ident, $back:ident) => {
                    for i in (0..32).filter(|i| i & $d == 0) {
                        let (x, y) = ($as(v[i]), $as(v[i + $d]));
                        (v[i], v[i + $d]) = ($back($trn1(x, y)), $back($trn2(x, y)));
                    }
                };
            }
            lanes!(
                16,
                vtrn1q_u32,
                vtrn2q_u32,
                vreinterpretq_u32_u64,
                vreinterpretq_u64_u32
            );
            lanes!(
                8,
                vtrn1q_u16,
                vtrn2q_u16,
                vreinterpretq_u16_u64,
                vreinterpretq_u64_u16
            );
            lanes!(
                4,
                vtrn1q_u8,
                vtrn2q_u8,
                vreinterpretq_u8_u64,
                vreinterpretq_u64_u8
            );
            macro_rules! swap {
                ($d:expr, $j:expr, $mask:expr) => {
                    let mask = vdupq_n_u64($mask);
                    for i in (0..32).filter(|i| i & $d == 0) {
                        let t = vandq_u64(veorq_u64(vshrq_n_u64::<$j>(v[i]), v[i + $d]), mask);
                        v[i + $d] = veorq_u64(v[i + $d], t);
                        v[i] = veorq_u64(v[i], vshlq_n_u64::<$j>(t));
                    }
                };
            }
            swap!(2, 4, 0x0f0f_0f0f_0f0f_0f0f);
            swap!(1, 2, 0x3333_3333_3333_3333);
            // Rows `2i` and `2i + 1` share a register: swap its halves to pair them across.
            let mask = vdupq_n_u64(0x5555_5555_5555_5555);
            for x in &mut v {
                let partner = vextq_u64::<1>(*x, *x);
                let t = vandq_u64(veorq_u64(vshrq_n_u64::<1>(*x), partner), mask);
                // Lane 0 is row `k`, taking `t << 1`; lane 1 is row `k + 1`, taking `t`.
                let t = vcombine_u64(vget_low_u64(vshlq_n_u64::<1>(t)), vget_low_u64(t));
                *x = veorq_u64(*x, t);
            }
            for (i, x) in v.iter().enumerate() {
                vst1q_u64(a.as_mut_ptr().add(2 * i), *x);
            }
        }
    }
}

// The transpose of a build without a compile-time form: on `x86_64` the form chosen when the
// program runs, elsewhere the portable one.
#[cfg(not(any(aarch64_neon_le, target_arch = "x86_64")))]
use transpose64_portable as transpose64_baseline;
#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))
))]
use x86_rt::transpose64 as transpose64_baseline;
#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))
))]
mod x86_rt;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::test_rng::Rng;

    /// A scratch that ran another block writes what a fresh one writes, also when the
    /// second block is shorter and padded.
    #[test]
    fn a_reused_block_scratch_writes_what_a_fresh_one_writes() {
        let mut rng = Rng::new(91);
        let inputs: Vec<[u64; LANES]> = (0..BLOCK + 13)
            .map(|_| std::array::from_fn(|_| rng.next_u64()))
            .collect();
        let run = |scratch: &mut BlockScratch, part: &[[u64; LANES]]| {
            let (mut stored, mut states) = (Vec::new(), Vec::new());
            run_block(
                part,
                scratch,
                |round, words| stored.push((round, words.to_vec())),
                |round, state| states.push((round, state.to_vec())),
            );
            (stored, states)
        };
        let (full, short) = inputs.split_at(BLOCK);
        let mut reused = BlockScratch::new();
        assert_eq!(run(&mut reused, full), run(&mut BlockScratch::new(), full));
        let fresh = run(&mut BlockScratch::new(), short);
        assert_eq!(fresh.0.len(), ROUNDS + 1);
        assert_eq!(fresh.1.len(), ROUNDS + 1);
        assert_eq!(run(&mut reused, short), fresh);
    }

    #[test]
    fn transpose_matches_the_portable_one() {
        let mut rng = Rng::new(8);
        let a: [u64; 64] = std::array::from_fn(|_| rng.next_u64());
        let (mut fast, mut slow) = (a, a);
        transpose64(&mut fast);
        transpose64_portable(&mut slow);
        assert_eq!(fast, slow);
        for (r, &row) in a.iter().enumerate() {
            for (c, &column) in slow.iter().enumerate() {
                assert_eq!(column >> r & 1, row >> c & 1);
            }
        }
    }
}
