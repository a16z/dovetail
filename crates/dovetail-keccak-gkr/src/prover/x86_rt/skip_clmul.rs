// Adapted from leanEthereum/leanVM skip_clmul.rs for GF(2^128) with SKIP = 3 (GROUP = 8).
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Three-cofactor slice-transposed CLMUL Skip kernel for x86-64 (`SKIP = 3`, `GROUP = 8`,
//! `GROUPS_PER_BLOCK = 4`, `MIXED = 19`).
//!
//! Each register holds `L` contiguous bit slices (`L = 2` on 128-bit PCLMULQDQ, `L = 4` on
//! 256-bit AVX2+VPCLMULQDQ, `L = 8` on 512-bit AVX-512+VPCLMULQDQ).
//!
//! A Keccak row's sum `sum_{x=0}^4 w[x] e[x+1] e[x+2]` is factored into three terms:
//! `e[2] (w[0] e[1] + w[1] e[3]) + e[4] (w[2] e[3] + w[3] e[0]) + w[4] (e[0] e[1])`.
//! The two linear cofactors are formed on the 8 packs of each group and extended to the 19 mixed
//! points, reducing slot products from 15 to 9 per slice and keeping all accumulators in L1D.

use crate::basis::{carry, Element};
use crate::keccak::BITS;
use crate::kernels::x86_rt as rt;
use crate::kernels::{
    mixed_slot, GROUP, GROUPS_PER_BLOCK, MIXED, PACKS, TOTAL_MIXED,
};
use crate::primitives::field::FIELD_WORDS;
use crate::prover::{row_positions, words};
use crate::rmfe::EMBED_BITS;
use crate::witness::BLOCK_WORDS;
use crate::x86_level::Level;

/// Words of a cofactor: a 128-bit weight times a 24-bit embedding has degree <= 150 < 192.
pub(super) const WORDS: usize = FIELD_WORDS + 1;
const _: () = assert!(
    2 * (EMBED_BITS - 1) < 64,
    "a product of two embeddings fits in one word"
);
const _: () = assert!(
    64 * FIELD_WORDS - 1 + 2 * (EMBED_BITS - 1) < 64 * WORDS,
    "a slot sum fits in WORDS words"
);

/// Position weights laid out by word for contiguous `L`-slice vector loads.
pub(super) struct SkipWeights {
    by_word: [Vec<u64>; FIELD_WORDS],
}

impl SkipWeights {
    pub(super) fn new(weights: &[Element]) -> Self {
        Self {
            by_word: std::array::from_fn(|k| weights[..BITS].iter().map(|w| w[k]).collect()),
        }
    }
}

/// Level-dispatched block Skip state for x86-64.
pub(super) enum SkipBlock<'a> {
    Avx512(Box<avx512::State<'a>>),
    Avx2Vpclmul(Box<avx2_vpclmul::State<'a>>),
    Avx2Pclmul(Box<avx2_pclmul::State<'a>>),
    Pclmul(Box<pclmul::State<'a>>),
}

impl<'a> SkipBlock<'a> {
    pub(super) fn new(weights: &'a SkipWeights, level: Level, avx2_vpclmul: bool) -> Self {
        match level {
            Level::Avx512 => Self::Avx512(avx512::State::new(&weights.by_word)),
            Level::Avx2 if avx2_vpclmul => {
                Self::Avx2Vpclmul(avx2_vpclmul::State::new(&weights.by_word))
            }
            Level::Avx2 => Self::Avx2Pclmul(avx2_pclmul::State::new(&weights.by_word)),
            Level::Pclmul => Self::Pclmul(pclmul::State::new(&weights.by_word)),
            Level::Portable => unreachable!("portable level does not use x86_rt::skip_clmul"),
        }
    }

    /// # Safety
    /// The CPU must support the features of the `level` passed to [`Self::new`].
    pub(super) unsafe fn run(&mut self, block: &[u64]) {
        match self {
            Self::Avx512(state) => {
                // SAFETY: caller verified AVX-512F, AVX-512BW, VPCLMULQDQ, GFNI, PCLMULQDQ.
                unsafe { avx512::run(state, block) };
            }
            Self::Avx2Vpclmul(state) => {
                // SAFETY: caller verified AVX2, VPCLMULQDQ, PCLMULQDQ.
                unsafe { avx2_vpclmul::run(state, block) };
            }
            Self::Avx2Pclmul(state) => {
                // SAFETY: caller verified AVX2 and PCLMULQDQ.
                unsafe { avx2_pclmul::run(state, block) };
            }
            Self::Pclmul(state) => {
                // SAFETY: caller verified PCLMULQDQ.
                unsafe { pclmul::run(state, block) };
            }
        }
    }

    #[inline(always)]
    #[allow(
        clippy::match_same_arms,
        reason = "each enum variant wraps a distinct concrete SIMD State type"
    )]
    pub(super) fn get(&self, i: usize) -> [u64; WORDS] {
        match self {
            Self::Avx512(state) => state.get(i),
            Self::Avx2Vpclmul(state) => state.get(i),
            Self::Avx2Pclmul(state) => state.get(i),
            Self::Pclmul(state) => state.get(i),
        }
    }
}

pub(super) trait Lane: Copy {
    unsafe fn load(p: *const u64) -> Self;
    fn zero() -> Self;
    fn xor(self, other: Self) -> Self;
    fn clmul<const IMM: i32>(self, other: Self) -> Self;
    fn unpacklo(self, other: Self) -> Self;
    fn unpackhi(self, other: Self) -> Self;
    fn sum(self) -> u128;
}

/// Extend `F` groups of 8 registers to the 19 mixed points of `{0, 1, infinity}^3`, in the exact
/// slot order of [`crate::kernels::extend_group`]:
/// - `0..4`: `q0 ^ q1` (the high-variable infinity points at low binary assignments)
/// - `4 + 4*k .. 4 + 4*k + 4` for `k in 0..3`: `[w0^w1, w2^w3, w0^w2, w1^w3]` for `w in [q0, q1, q0^q1]`
/// - `16 + k` for `k in 0..3`: `w0^w1^w2^w3`
#[inline(always)]
fn extend_group<V: Lane, const F: usize>(
    v: [&[V; GROUP]; F],
    mut output: impl FnMut(usize, [V; F]),
) {
    for k in 0..3 {
        let w: [[V; 4]; F] = std::array::from_fn(|f| {
            std::array::from_fn(|l| match k {
                0 => v[f][l],
                1 => v[f][4 + l],
                _ => v[f][l].xor(v[f][4 + l]),
            })
        });
        if k == 2 {
            for l in 0..4 {
                output(l, w.map(|w| w[l]));
            }
        }
        let low = w.map(|w| {
            [
                w[0].xor(w[1]),
                w[2].xor(w[3]),
                w[0].xor(w[2]),
                w[1].xor(w[3]),
            ]
        });
        for l in 0..4 {
            output(4 + 4 * k + l, low.map(|low| low[l]));
        }
        output(16 + k, low.map(|low| low[0].xor(low[1])));
    }
}

/// A cofactor `wa * a + wb * b` on `L` slices' values, a register per word.
#[inline(always)]
fn cofactor<V: Lane>(a: V, wa: &[V; FIELD_WORDS], b: V, wb: &[V; FIELD_WORDS]) -> [V; WORDS] {
    let parts: [[V; 2]; FIELD_WORDS] = std::array::from_fn(|k| {
        [
            a.clmul::<0x00>(wa[k]).xor(b.clmul::<0x00>(wb[k])),
            a.clmul::<0x11>(wa[k]).xor(b.clmul::<0x11>(wb[k])),
        ]
    });
    let low = |k: usize| parts[k][0].unpacklo(parts[k][1]);
    let high = |k: usize| parts[k][0].unpackhi(parts[k][1]);
    [low(0), high(0).xor(low(1)), high(1)]
}

#[repr(C, align(64))]
pub(super) struct StateInner<'a, V: Lane, const L: usize> {
    acc: [[V; WORDS]; TOTAL_MIXED],
    packs: [[[u64; L]; PACKS]; 5],
    cofactors: [[[V; GROUP]; WORDS]; 2],
    factors: [[V; 2]; MIXED],
    weights: &'a [Vec<u64>; FIELD_WORDS],
}

impl<'a, V: Lane, const L: usize> StateInner<'a, V, L> {
    fn new(weights: &'a [Vec<u64>; FIELD_WORDS]) -> Box<Self> {
        Box::new(Self {
            acc: [[V::zero(); WORDS]; TOTAL_MIXED],
            packs: [[[0; L]; PACKS]; 5],
            cofactors: [[[V::zero(); GROUP]; WORDS]; 2],
            factors: [[V::zero(); 2]; MIXED],
            weights,
        })
    }

    #[inline(always)]
    unsafe fn run_with_embed(
        &mut self,
        block: &[u64],
        embed_fn: impl Fn(&[u64; BLOCK_WORDS]) -> [u32; PACKS],
    ) {
        self.acc.fill([V::zero(); WORDS]);
        for r in 0..5 {
            for z in (0..64).step_by(L) {
                let js = row_positions(r, z);
                for (packs, &j) in self.packs.iter_mut().zip(&js) {
                    for s in 0..L {
                        let e = embed_fn(words(block, j + s));
                        for (pack, val) in packs.iter_mut().zip(e) {
                            pack[s] = u64::from(val);
                        }
                    }
                }
                let w: [[V; FIELD_WORDS]; 5] = js.map(|j| {
                    std::array::from_fn(|k| {
                        // SAFETY: `z + L <= 64`, so `j + L <= BITS` and `weights[k]` has `BITS` words.
                        unsafe { V::load(self.weights[k].as_ptr().add(j)) }
                    })
                });
                for grp in 0..GROUPS_PER_BLOCK {
                    // SAFETY: `packs` holds `L` words per pack and `size_of::<V>() / 8 == L`.
                    unsafe { self.run_group(grp, &w) };
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn run_group(&mut self, grp: usize, w: &[[V; FIELD_WORDS]; 5]) {
        let Self {
            acc,
            packs,
            cofactors,
            factors,
            ..
        } = self;
        let e: [[V; GROUP]; 5] = std::array::from_fn(|x| {
            std::array::from_fn(|q| {
                // SAFETY: `packs[x][GROUP * grp + q]` has `L` readable words.
                unsafe { V::load(packs[x][GROUP * grp + q].as_ptr()) }
            })
        });
        for q in 0..GROUP {
            let values = [
                cofactor(e[1][q], &w[0], e[3][q], &w[1]),
                cofactor(e[3][q], &w[2], e[0][q], &w[3]),
            ];
            for (cof, vals) in cofactors.iter_mut().zip(values) {
                for (word, val) in cof.iter_mut().zip(vals) {
                    word[q] = val;
                }
            }
        }
        // Keep every `extend_group` call at F = 2 so 16-register x86-64 builds stay spill-free.
        extend_group([&e[0], &e[1]], |i, [e0, e1]| {
            let products = e0.clmul::<0x00>(e1).unpacklo(e0.clmul::<0x11>(e1));
            let slot_acc = &mut acc[mixed_slot(grp, i)];
            for (a, &wk) in slot_acc.iter_mut().zip(&w[4]) {
                *a = a
                    .xor(products.clmul::<0x00>(wk))
                    .xor(products.clmul::<0x11>(wk));
            }
        });
        extend_group([&e[2], &e[4]], |i, [e2, e4]| {
            factors[i] = [e2, e4];
        });
        for k in 0..WORDS {
            extend_group([&cofactors[0][k], &cofactors[1][k]], |i, [a, b]| {
                let [e2, e4] = factors[i];
                let slot_acc = &mut acc[mixed_slot(grp, i)][k];
                *slot_acc = slot_acc
                    .xor(e2.clmul::<0x00>(a).xor(e2.clmul::<0x11>(a)))
                    .xor(e4.clmul::<0x00>(b).xor(e4.clmul::<0x11>(b)));
            });
        }
    }

    #[inline(always)]
    fn get(&self, i: usize) -> [u64; WORDS] {
        let [sum @ .., _] = carry::<WORDS, { WORDS + 1 }>(&self.acc[i].map(V::sum));
        sum
    }
}

mod pclmul_lane {
    use core::arch::x86_64::{
        __m128i as Register, _mm_clmulepi64_si128 as clmul, _mm_loadu_si128 as load,
        _mm_setzero_si128 as zero, _mm_unpackhi_epi64 as unpackhi, _mm_unpacklo_epi64 as unpacklo,
        _mm_xor_si128 as xor,
    };

    use super::Lane;

    impl Lane for Register {
        #[inline(always)]
        unsafe fn load(p: *const u64) -> Self {
            // SAFETY: caller provides 2 readable u64s; unaligned load is valid.
            unsafe { load(p.cast()) }
        }
        #[inline(always)]
        fn zero() -> Self {
            // SAFETY: SSE2 is baseline on x86-64.
            unsafe { zero() }
        }
        #[inline(always)]
        fn xor(self, other: Self) -> Self {
            // SAFETY: SSE2 is baseline on x86-64.
            unsafe { xor(self, other) }
        }
        #[inline(always)]
        fn clmul<const IMM: i32>(self, other: Self) -> Self {
            // SAFETY: callers enable PCLMULQDQ.
            unsafe { clmul::<IMM>(self, other) }
        }
        #[inline(always)]
        fn unpacklo(self, other: Self) -> Self {
            // SAFETY: SSE2 is baseline on x86-64.
            unsafe { unpacklo(self, other) }
        }
        #[inline(always)]
        fn unpackhi(self, other: Self) -> Self {
            // SAFETY: SSE2 is baseline on x86-64.
            unsafe { unpackhi(self, other) }
        }
        #[inline(always)]
        fn sum(self) -> u128 {
            // SAFETY: `__m128i` and `u128` have identical 16-byte layout on LE x86-64.
            unsafe { core::mem::transmute(self) }
        }
    }
}

pub(super) mod pclmul {
    use core::arch::x86_64::__m128i;

    use super::{rt, StateInner};

    pub(super) type State<'a> = StateInner<'a, __m128i, 2>;

    #[target_feature(enable = "pclmulqdq")]
    pub(super) unsafe fn run(state: &mut State<'_>, block: &[u64]) {
        // SAFETY: PCLMULQDQ is enabled on this function.
        unsafe { state.run_with_embed(block, |w| rt::pclmul::embed(w)) };
    }
}

pub(super) mod avx2_pclmul {
    use core::arch::x86_64::__m128i;

    use super::{rt, StateInner};

    pub(super) type State<'a> = StateInner<'a, __m128i, 2>;

    #[target_feature(enable = "avx2,pclmulqdq")]
    pub(super) unsafe fn run(state: &mut State<'_>, block: &[u64]) {
        // SAFETY: AVX2 and PCLMULQDQ are enabled on this function.
        unsafe { state.run_with_embed(block, |w| rt::avx2::embed(w)) };
    }
}

pub(super) mod avx2_vpclmul {
    use core::arch::x86_64::{
        __m256i as Register, _mm256_clmulepi64_epi128 as clmul, _mm256_loadu_si256 as load,
        _mm256_setzero_si256 as zero, _mm256_unpackhi_epi64 as unpackhi,
        _mm256_unpacklo_epi64 as unpacklo, _mm256_xor_si256 as xor,
    };

    use super::{rt, Lane, StateInner};

    pub(super) type State<'a> = StateInner<'a, Register, 4>;

    impl Lane for Register {
        #[inline(always)]
        unsafe fn load(p: *const u64) -> Self {
            // SAFETY: caller provides 4 readable u64s; unaligned load is valid.
            unsafe { load(p.cast()) }
        }
        #[inline(always)]
        fn zero() -> Self {
            // SAFETY: `run` enables AVX2.
            unsafe { zero() }
        }
        #[inline(always)]
        fn xor(self, other: Self) -> Self {
            // SAFETY: `run` enables AVX2.
            unsafe { xor(self, other) }
        }
        #[inline(always)]
        fn clmul<const IMM: i32>(self, other: Self) -> Self {
            // SAFETY: `run` enables AVX2 and VPCLMULQDQ.
            unsafe { clmul::<IMM>(self, other) }
        }
        #[inline(always)]
        fn unpacklo(self, other: Self) -> Self {
            // SAFETY: `run` enables AVX2.
            unsafe { unpacklo(self, other) }
        }
        #[inline(always)]
        fn unpackhi(self, other: Self) -> Self {
            // SAFETY: `run` enables AVX2.
            unsafe { unpackhi(self, other) }
        }
        #[inline(always)]
        fn sum(self) -> u128 {
            // SAFETY: each 128-bit lane is a valid u128.
            let lanes: [u128; 2] = unsafe { core::mem::transmute(self) };
            lanes[0] ^ lanes[1]
        }
    }

    #[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq")]
    pub(super) unsafe fn run(state: &mut State<'_>, block: &[u64]) {
        // SAFETY: AVX2, VPCLMULQDQ, and PCLMULQDQ are enabled on this function.
        unsafe { state.run_with_embed(block, |w| rt::avx2::embed(w)) };
    }
}

pub(super) mod avx512 {
    use core::arch::x86_64::{
        __m512i as Register, _mm512_clmulepi64_epi128 as clmul, _mm512_loadu_si512 as load,
        _mm512_setzero_si512 as zero, _mm512_unpackhi_epi64 as unpackhi,
        _mm512_unpacklo_epi64 as unpacklo, _mm512_xor_si512 as xor,
    };

    use super::{rt, Lane, StateInner};

    pub(super) type State<'a> = StateInner<'a, Register, 8>;

    impl Lane for Register {
        #[inline(always)]
        unsafe fn load(p: *const u64) -> Self {
            // SAFETY: caller provides 8 readable u64s; unaligned load is valid.
            unsafe { load(p.cast()) }
        }
        #[inline(always)]
        fn zero() -> Self {
            // SAFETY: `run` enables AVX-512F.
            unsafe { zero() }
        }
        #[inline(always)]
        fn xor(self, other: Self) -> Self {
            // SAFETY: `run` enables AVX-512F.
            unsafe { xor(self, other) }
        }
        #[inline(always)]
        fn clmul<const IMM: i32>(self, other: Self) -> Self {
            // SAFETY: `run` enables AVX-512F and VPCLMULQDQ.
            unsafe { clmul::<IMM>(self, other) }
        }
        #[inline(always)]
        fn unpacklo(self, other: Self) -> Self {
            // SAFETY: `run` enables AVX-512F.
            unsafe { unpacklo(self, other) }
        }
        #[inline(always)]
        fn unpackhi(self, other: Self) -> Self {
            // SAFETY: `run` enables AVX-512F.
            unsafe { unpackhi(self, other) }
        }
        #[inline(always)]
        fn sum(self) -> u128 {
            // SAFETY: each 128-bit lane is a valid u128.
            let lanes: [u128; 4] = unsafe { core::mem::transmute(self) };
            lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3]
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,gfni,pclmulqdq")]
    pub(super) unsafe fn run(state: &mut State<'_>, block: &[u64]) {
        // SAFETY: AVX-512F, AVX-512BW, VPCLMULQDQ, GFNI, and PCLMULQDQ are enabled.
        unsafe { state.run_with_embed(block, |w| rt::avx512::embed(w)) };
    }
}
