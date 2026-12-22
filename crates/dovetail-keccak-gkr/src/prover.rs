// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, 4dc0f82a.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The layer prover.
//!
//! One layer makes three passes over the bits of the states it reduces to:
//!
//! 1. the product polynomial, before its evaluation point `s` is known;
//! 2. the first `SKIP = 3` sumcheck rounds, over groups of 8 packs (four groups per block),
//!    as sums of bit-level products;
//! 3. one standard-basis `GF(2^128)` element per group and position (`Tables` / `Tail`),
//!    for the rounds that remain.
//!
//! Note on scratch memory: reducing `SKIP` from 4 to 3 doubles the scratch table
//! (`1.5 * 2^(y_vars - 3) * 3200 * 8` bytes: 150 MiB at 32,768 records ML-DSA-44;
//! 300 MiB at 65,536 ML-DSA-44 and 600 MiB at 65,536 ML-DSA-65/87) in exchange for
//! cutting `Skip` and `Tables` work across both ARM and x86.

use crate::basis::{Element, PowerBasis};
use crate::primitives::field::gf2_64::mul_wide;
use crate::primitives::field::{F, FIELD_BITS, FIELD_WORDS, WORD_BITS};
use crate::primitives::multilinear::{eq_table, poly_eval};
use crate::transcript::ProverState;
use crate::transcript::{Draw, RoundForm};

use crate::keccak::{along, linear_transpose, BITS, LOCAL_VARS};
use crate::kernels::{GROUP, PACKS, SKIP};
use crate::protocol::{chi_weights, mu_at, Claim};
use crate::rmfe::PROD_BITS;
use crate::witness::BLOCK_WORDS;

/// The pattern index of a binary assignment.
fn ternary(b: usize) -> usize {
    (0..SKIP).fold(0, |acc, k| {
        acc + (b >> k & 1) * 3usize.pow(u32::try_from(k).expect("SKIP fits u32"))
    })
}

/// The five positions of a row and slice, which `chi` mixes.
#[inline(always)]
fn row_positions(row: usize, z: usize) -> [usize; 5] {
    std::array::from_fn(|x| 64 * (x + 5 * row) + z)
}

#[inline(always)]
fn words(block: &[u64], j: usize) -> &[u64; BLOCK_WORDS] {
    block[j * BLOCK_WORDS..][..BLOCK_WORDS]
        .try_into()
        .expect("eight words")
}

/// Bits per grouping digit; byte lookup tables require exactly eight.
const DIGIT_BITS: usize = u8::BITS as usize;
/// Digits in one field weight.
const DIGITS: usize = FIELD_BITS / DIGIT_BITS;
/// Digits extracted from each storage word.
const DIGITS_PER_WORD: usize = WORD_BITS / DIGIT_BITS;
/// Byte-aligned storage bits per RMFE product; its highest padding bit is zero.
const PRODUCT_STORAGE_BITS: usize = PROD_BITS.next_multiple_of(DIGIT_BITS);
/// Bits in all product packs of a block position.
const PAYLOAD_BITS: usize = PRODUCT_STORAGE_BITS * PACKS;
/// Bits in one group's product packs (`8` packs x 48 bits = 384 bits = 6 u64 words).
const GROUP_PAYLOAD_BITS: usize = PAYLOAD_BITS / crate::kernels::GROUPS_PER_BLOCK;
/// Words in one group's packed products (`6` u64 words).
const GROUP_PAYLOAD_WORDS: usize = GROUP_PAYLOAD_BITS / WORD_BITS;
/// Storage words per cache-line-aligned product chunk (64 bytes = 8 words).
const CHUNK_WORDS: usize = 8;
/// Cache-line-aligned chunks covering all packed products of a block position (`3 * 8 = 24` words).
const CHUNKS: usize = PAYLOAD_BITS / (CHUNK_WORDS * WORD_BITS);
// The packing equations below require 48-bit products, four packs per three words, and
// three 64-byte chunks per 32-pack block position.
const _: () =
    assert!(PRODUCT_STORAGE_BITS == 48 && DIGIT_BITS == 8 && WORD_BITS.is_multiple_of(DIGIT_BITS));
const _: () = assert!(PACKS.is_multiple_of(4));
const _: () = assert!(CHUNKS * CHUNK_WORDS * WORD_BITS == PAYLOAD_BITS);
const _: () = assert!(GROUP_PAYLOAD_WORDS * WORD_BITS == GROUP_PAYLOAD_BITS);
#[cfg(aarch64_neon_le)]
const _: () = assert!(CHUNK_WORDS.is_multiple_of(2));

/// Eight storage words (64 bytes, one cache line) of a block position's packed 48-bit products.
/// Three chunks cover all 32 packs (`24` words) without cache-line splits.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ProductChunk([u64; CHUNK_WORDS]);

impl ProductChunk {
    const ZERO: Self = Self([0; CHUNK_WORDS]);

    /// Pack all 32 48-bit products into three 64-byte chunks (four products per three words).
    #[inline(always)]
    fn pack_all(products: &[u64; PACKS]) -> [Self; CHUNKS] {
        let mut words = [0u64; CHUNKS * CHUNK_WORDS];
        for (out, p) in words
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(products.as_chunks::<4>().0)
        {
            *out = [
                p[0] | p[1] << 48,
                p[1] >> 16 | p[2] << 32,
                p[2] >> 32 | p[3] << 16,
            ];
        }
        std::array::from_fn(|c| {
            Self(
                words[c * CHUNK_WORDS..(c + 1) * CHUNK_WORDS]
                    .try_into()
                    .unwrap(),
            )
        })
    }

    #[cfg(any(test, not(aarch64_neon_le)))]
    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] ^ other.0[i]))
    }

    #[cfg(test)]
    #[inline(always)]
    fn add(&mut self, other: &Self) {
        for (x, y) in self.0.iter_mut().zip(&other.0) {
            *x ^= y;
        }
    }
}

/// Digit `d` of a weight.
#[inline(always)]
fn digit(weight: F, d: usize) -> u8 {
    let w = [weight.c0, weight.c1];
    w[d / DIGITS_PER_WORD].to_le_bytes()[d % DIGITS_PER_WORD]
}

/// Payloads of one block chunk (plus one trailing slot kept for test compatibility).
const PAYLOADS: usize = BITS + 1;
#[cfg(all(test, aarch64_neon_le))]
const ZERO_PAYLOAD: u16 = BITS as u16;
const _: () = assert!(BITS < 1 << u16::BITS);

/// Nonzero digit buckets partitioned by exact population size up to nine, with any excess
/// positions in `extra`. Indices are raw `u16` chunk indices (`p < BITS`, `v in 1..=255`).
struct DigitBuckets {
    len0: Vec<u16>,
    len1: Vec<(u16, u16)>,
    len2: Vec<(u16, [u16; 2])>,
    len3: Vec<(u16, [u16; 3])>,
    len4: Vec<(u16, [u16; 4])>,
    len5: Vec<(u16, [u16; 5])>,
    len6: Vec<(u16, [u16; 6])>,
    len7: Vec<(u16, [u16; 7])>,
    len8: Vec<(u16, [u16; 8])>,
    len9: Vec<(u16, [u16; 9])>,
    extra: Vec<(u16, u16)>,
}

impl DigitBuckets {
    fn build_digit(weights: &[F], digit_idx: usize) -> Self {
        // Count first so each value gets a contiguous range in one buffer. This setup
        // runs before the block workers start, once for each byte of the weights.
        const VALUES: usize = 1 << DIGIT_BITS;
        const MAX_INLINE: usize = 9;
        let mut digits = [0u8; BITS];
        let mut counts = [0usize; VALUES];
        for (slot, &weight) in digits.iter_mut().zip(&weights[..BITS]) {
            *slot = digit(weight, digit_idx);
            counts[usize::from(*slot)] += 1;
        }
        let mut sizes = [0usize; MAX_INLINE + 1];
        let mut extra = 0;
        let mut starts = [0usize; VALUES + 1];
        // A zero digit contributes to no row.
        for (val, &count) in counts.iter().enumerate().skip(1) {
            starts[val + 1] = starts[val] + count;
            sizes[count.min(MAX_INLINE)] += 1;
            extra += count.saturating_sub(MAX_INLINE);
        }
        let mut next = starts;
        let mut order = [0u16; BITS];
        for (p, &v) in digits.iter().enumerate() {
            if v != 0 {
                let cursor = &mut next[usize::from(v)];
                order[*cursor] = u16::try_from(p).expect("1600 positions");
                *cursor += 1;
            }
        }
        let mut out = Self {
            len0: Vec::with_capacity(sizes[0]),
            len1: Vec::with_capacity(sizes[1]),
            len2: Vec::with_capacity(sizes[2]),
            len3: Vec::with_capacity(sizes[3]),
            len4: Vec::with_capacity(sizes[4]),
            len5: Vec::with_capacity(sizes[5]),
            len6: Vec::with_capacity(sizes[6]),
            len7: Vec::with_capacity(sizes[7]),
            len8: Vec::with_capacity(sizes[8]),
            len9: Vec::with_capacity(sizes[9]),
            extra: Vec::with_capacity(extra),
        };
        for val in 1..VALUES {
            let positions = &order[starts[val]..starts[val + 1]];
            let v = val as u16;
            match positions.len() {
                0 => out.len0.push(v),
                1 => out.len1.push((v, positions[0])),
                2 => out.len2.push((v, [positions[0], positions[1]])),
                3 => out
                    .len3
                    .push((v, [positions[0], positions[1], positions[2]])),
                4 => out.len4.push((v, positions[..4].try_into().unwrap())),
                5 => out.len5.push((v, positions[..5].try_into().unwrap())),
                6 => out.len6.push((v, positions[..6].try_into().unwrap())),
                7 => out.len7.push((v, positions[..7].try_into().unwrap())),
                8 => out.len8.push((v, positions[..8].try_into().unwrap())),
                _ => {
                    out.len9
                        .push((v, positions[..MAX_INLINE].try_into().unwrap()));
                    for &p in &positions[MAX_INLINE..] {
                        out.extra.push((v, p));
                    }
                }
            }
        }
        out
    }

    fn build_all(weights: &[F]) -> Vec<Self> {
        (0..DIGITS).map(|d| Self::build_digit(weights, d)).collect()
    }
}

mod bit_passes;
mod groups;
mod std_gf128;
use groups::Groups;

#[cfg(aarch64_neon_le)]
mod aarch64_rows;

/// The states one layer reduces to, each before its round's `chi`.
pub struct Layer<'a> {
    /// The blocks that hold data, in row order: block `b` is rows `32 * b ..` of the
    /// (pack, piece) index. Rows past them are zero.
    blocks: Vec<&'a [u64]>,
}

impl<'a> Layer<'a> {
    pub fn new(blocks: Vec<&'a [u64]>) -> Self {
        Self { blocks }
    }
}

/// Words in an embedding multiplied by a field weight.
const TABLE_WORDS: usize = FIELD_WORDS + 1;
/// Words in a weighted Skip product, multiplied by its group weight.
const SKIP_SUM_WORDS: usize = TABLE_WORDS + FIELD_WORDS;

/// A table row in standard GF(2^128) coordinates, with words stored in separate position planes.
const ROW: usize = FIELD_WORDS * BITS;
const FACTOR_TILE: usize = 64;
const FACTOR_WORDS: usize = FIELD_WORDS * FACTOR_TILE;
/// Positions in one Keccak row (five 64-bit lanes), processed together for L1 locality.
const KECCAK_ROWS: usize = 5;
const KECCAK_ROW_BITS: usize = KECCAK_ROWS * FACTOR_TILE;
const _: () = assert!(KECCAK_ROWS * KECCAK_ROW_BITS == BITS);

/// Whether h(1) must be evaluated directly or can be derived from the claim.
#[derive(Clone, Copy)]
enum One {
    Derived,
    Direct,
}

impl Layer<'_> {
    /// The blocks that hold data, as `(index among all blocks, block)`.
    fn block(&self, task: usize) -> (usize, &[u64]) {
        (task, self.blocks[task])
    }

    fn n_tasks(&self) -> usize {
        self.blocks.len()
    }

    /// The table the remaining rounds fold, a row per group (4 groups per block for `SKIP = 3`):
    /// `T[j]`, the value at `s` of position `j`'s embeddings, folded over the group's packs at
    /// `rhos`. A block's four groups form two pairs for the first folding round, so its round
    /// values are summed while the rows are at hand.
    ///
    /// Rows of pieces that hold no data are zero, and so is their product. Only those that
    /// [`Round::fold`] reads are written; the rows after them keep what an earlier layer left.
    #[allow(
        clippy::similar_names,
        reason = "the names differ by the index they carry"
    )]
    fn table(&self, round: &Round, rhos: &[F], eq: &[F], table: &mut [u64], one: One) -> (F, F, F) {
        let byte_tables_vec = std_gf128::build_table_fold_bytes(round.s, rhos);
        let byte_tables: &[[std_gf128::Element; 256]; 2 * GROUP] = byte_tables_vec
            .as_slice()
            .try_into()
            .expect("2 * GROUP byte tables");
        let data = crate::kernels::GROUPS_PER_BLOCK * self.n_tasks();
        let read = read_rows(data, table.len() / ROW);
        table[data * ROW..read * ROW].fill(0);
        let ptr = crate::parallel::SendPtr(table.as_mut_ptr());
        let sums = crate::parallel::map_reduce_with_state(
            self.n_tasks(),
            || (),
            RoundSums::default,
            |(), sums, task| {
                let (row, block) = self.block(task);
                // SAFETY: each index owns its 4 rows; the helper folds an index once.
                let rows = unsafe { ptr.slice(4 * row * ROW, 4 * ROW) };
                let (pair0, pair1) = rows.split_at_mut(2 * ROW);
                let (row0, row1) = pair0.split_at_mut(ROW);
                let (row2, row3) = pair1.split_at_mut(ROW);
                let (mut z0, mut i0, mut e0) = (
                    crate::primitives::field::Unreduced::ZERO,
                    crate::primitives::field::Unreduced::ZERO,
                    crate::primitives::field::Unreduced::ZERO,
                );
                let (mut z1, mut i1, mut e1) = (
                    crate::primitives::field::Unreduced::ZERO,
                    crate::primitives::field::Unreduced::ZERO,
                    crate::primitives::field::Unreduced::ZERO,
                );
                for r in 0..KECCAK_ROWS {
                    let start = r * KECCAK_ROW_BITS;
                    let (r0_lo, r0_hi) = row0.split_at_mut(BITS);
                    let (r1_lo, r1_hi) = row1.split_at_mut(BITS);
                    let (r2_lo, r2_hi) = row2.split_at_mut(BITS);
                    let (r3_lo, r3_hi) = row3.split_at_mut(BITS);
                    let d0_lo = &mut r0_lo[start..start + KECCAK_ROW_BITS];
                    let d0_hi = &mut r0_hi[start..start + KECCAK_ROW_BITS];
                    let d1_lo = &mut r1_lo[start..start + KECCAK_ROW_BITS];
                    let d1_hi = &mut r1_hi[start..start + KECCAK_ROW_BITS];
                    let d2_lo = &mut r2_lo[start..start + KECCAK_ROW_BITS];
                    let d2_hi = &mut r2_hi[start..start + KECCAK_ROW_BITS];
                    let d3_lo = &mut r3_lo[start..start + KECCAK_ROW_BITS];
                    let d3_hi = &mut r3_hi[start..start + KECCAK_ROW_BITS];
                    std_gf128::fold_keccak_row_groups(
                        block,
                        start,
                        byte_tables,
                        [
                            (d0_lo, d0_hi),
                            (d1_lo, d1_hi),
                            (d2_lo, d2_hi),
                            (d3_lo, d3_hi),
                        ],
                    );
                    round.add_keccak_row_dots(
                        &mut z0,
                        &mut i0,
                        &mut e0,
                        r,
                        (d0_lo, d0_hi),
                        (d1_lo, d1_hi),
                        one,
                    );
                    round.add_keccak_row_dots(
                        &mut z1,
                        &mut i1,
                        &mut e1,
                        r,
                        (d2_lo, d2_hi),
                        (d3_lo, d3_hi),
                        one,
                    );
                }
                round.accumulate_pair(sums, z0, i0, e0, eq[2 * row], one);
                round.accumulate_pair(sums, z1, i1, e1, eq[2 * row + 1], one);
            },
            RoundSums::merge,
        );
        round.finish(&sums)
    }
}

/// The sums a round accumulates, unreduced in standard `GF(2^128)`: values at zero, infinity, and one.
#[derive(Clone, Copy, Default)]
struct RoundSums(
    crate::primitives::field::Unreduced,
    crate::primitives::field::Unreduced,
    crate::primitives::field::Unreduced,
);

impl RoundSums {
    fn merge(mut self, other: Self) -> Self {
        self.0 ^= other.0;
        self.1 ^= other.1;
        self.2 ^= other.2;
        self
    }
}

/// What a round needs of the claim, by word as a table row is: the position weights, and each
/// position's constant `kappa * weights[j + 2]`, stored directly in standard `GF(2^128)`.
struct Round {
    s: F,
    kappa: F,
    tiles: Vec<([u64; FACTOR_WORDS], [u64; FACTOR_WORDS])>,
}

/// Store entry `j` of a row laid out by word: word `k` at `k * width + j`.
#[inline(always)]
fn set(row: &mut [u64], width: usize, j: usize, value: &[u64; FIELD_WORDS]) {
    for k in 0..FIELD_WORDS {
        row[k * width + j] = value[k];
    }
}

impl Round {
    fn new(claim: &Claim, s: F, kappa: F) -> Self {
        let (mut weights, mut constant) = (vec![0u64; ROW], vec![0u64; ROW]);
        for j in 0..BITS {
            set(&mut weights, BITS, j, &claim.weights[j].limbs());
            set(
                &mut constant,
                BITS,
                j,
                &(kappa * claim.weights[along(j, 2)]).limbs(),
            );
        }
        Self {
            s,
            kappa,
            tiles: (0..BITS / FACTOR_TILE)
                .map(|lane| {
                    let tile = |row: &[u64]| {
                        std::array::from_fn(|i| {
                            row[(i / FACTOR_TILE) * BITS + lane * FACTOR_TILE + i % FACTOR_TILE]
                        })
                    };
                    (tile(&weights), tile(&constant))
                })
                .collect(),
        }
    }

    /// Accumulate the unreduced standard-basis three-way dots for the five lanes of Keccak row `r`.
    #[allow(clippy::too_many_arguments)]
    fn add_keccak_row_dots(
        &self,
        zero: &mut crate::primitives::field::Unreduced,
        infinity: &mut crate::primitives::field::Unreduced,
        endpoint: &mut crate::primitives::field::Unreduced,
        r: usize,
        t0: (&[u64], &[u64]),
        t1: (&[u64], &[u64]),
        one: One,
    ) {
        let direct = matches!(one, One::Direct);
        let base_lane = KECCAK_ROWS * r;
        for x in 0..KECCAK_ROWS {
            let (weights, constant) = &self.tiles[base_lane + x];
            let s1 = ((x + 1) % KECCAK_ROWS) * FACTOR_TILE;
            let s2 = ((x + 2) % KECCAK_ROWS) * FACTOR_TILE;
            std_gf128::chi_lane_dots(
                zero,
                infinity,
                endpoint,
                (&weights[..FACTOR_TILE], &weights[FACTOR_TILE..]),
                (&constant[..FACTOR_TILE], &constant[FACTOR_TILE..]),
                (&t0.0[s1..s1 + FACTOR_TILE], &t0.1[s1..s1 + FACTOR_TILE]),
                (&t1.0[s1..s1 + FACTOR_TILE], &t1.1[s1..s1 + FACTOR_TILE]),
                (&t0.0[s2..s2 + FACTOR_TILE], &t0.1[s2..s2 + FACTOR_TILE]),
                (&t1.0[s2..s2 + FACTOR_TILE], &t1.1[s2..s2 + FACTOR_TILE]),
                self.kappa,
                FACTOR_TILE,
                direct,
            );
        }
    }

    /// Reduce the accumulated pair dots to `F`, scale by `eq`, and add into `sums`.
    #[allow(clippy::unused_self)]
    fn accumulate_pair(
        &self,
        sums: &mut RoundSums,
        zero: crate::primitives::field::Unreduced,
        infinity: crate::primitives::field::Unreduced,
        endpoint: crate::primitives::field::Unreduced,
        eq: F,
        one: One,
    ) {
        sums.0.add_product(zero.reduce(), eq);
        sums.1.add_product(infinity.reduce(), eq);
        if matches!(one, One::Direct) {
            sums.2.add_product(endpoint.reduce(), eq);
        }
    }

    #[cfg(test)]
    fn add_pair(&self, sums: &mut RoundSums, pair: &[u64], eq: F, one: One) {
        let (row0, row1) = pair.split_at(ROW);
        let (mut zero, mut infinity, mut endpoint) = (
            crate::primitives::field::Unreduced::ZERO,
            crate::primitives::field::Unreduced::ZERO,
            crate::primitives::field::Unreduced::ZERO,
        );
        for r in 0..KECCAK_ROWS {
            let start = r * KECCAK_ROW_BITS;
            self.add_keccak_row_dots(
                &mut zero,
                &mut infinity,
                &mut endpoint,
                r,
                (
                    &row0[start..start + KECCAK_ROW_BITS],
                    &row0[BITS + start..BITS + start + KECCAK_ROW_BITS],
                ),
                (
                    &row1[start..start + KECCAK_ROW_BITS],
                    &row1[BITS + start..BITS + start + KECCAK_ROW_BITS],
                ),
                one,
            );
        }
        self.accumulate_pair(sums, zero, infinity, endpoint, eq, one);
    }

    #[allow(clippy::unused_self)]
    fn finish(&self, sums: &RoundSums) -> (F, F, F) {
        (sums.0.reduce(), sums.1.reduce(), sums.2.reduce())
    }

    /// Fold the rows of `src` in pairs into `dst`, and sum the next round's values over the
    /// pairs of what was just written.
    #[allow(
        clippy::similar_names,
        reason = "the names differ by the index they carry"
    )]
    #[allow(clippy::too_many_lines, reason = "the body is one sequence of steps")]
    fn fold(
        &self,
        src: &[u64],
        dst: &mut [u64],
        data: usize,
        rho: F,
        eq: &[F],
        one: One,
    ) -> ((F, F, F), usize) {
        let rows = src.len() / (2 * ROW);
        if rows == 1 {
            let (dst0, dst1) = dst[..ROW].split_at_mut(BITS);
            let (lo0, lo1) = src[..ROW].split_at(BITS);
            let (hi0, hi1) = src[ROW..2 * ROW].split_at(BITS);
            std_gf128::fold_row_planes((dst0, dst1), (lo0, lo1), (hi0, hi1), rho, BITS);
            return ((F::ZERO, F::ZERO, F::ZERO), 1);
        }
        let folded = read_rows(data, 2 * rows) / 2;
        dst[folded * ROW..read_rows(folded, rows) * ROW].fill(0);
        let pairs = folded / 2;
        let ptr = crate::parallel::SendPtr(dst.as_mut_ptr());
        let workers = rayon::current_num_threads();
        let sums = if workers > 1 && pairs < 2 * workers {
            // Split small tail rounds across `(pair, keccak_row)` so all threads stay busy.
            crate::parallel::map_reduce_with_state(
                pairs * KECCAK_ROWS,
                || (),
                RoundSums::default,
                |(), sums, task| {
                    let (t, r) = (task / KECCAK_ROWS, task % KECCAK_ROWS);
                    let start = r * KECCAK_ROW_BITS;
                    let base0 = 2 * t * ROW;
                    let base1 = (2 * t + 1) * ROW;
                    // SAFETY: each `(t, r)` task owns disjoint 320-element plane ranges in rows
                    // `2 * t` and `2 * t + 1` of `dst`, and `map_reduce_with_state` runs each
                    // task index once.
                    let (d00, d01, d10, d11) = unsafe {
                        (
                            ptr.slice(base0 + start, KECCAK_ROW_BITS),
                            ptr.slice(base0 + BITS + start, KECCAK_ROW_BITS),
                            ptr.slice(base1 + start, KECCAK_ROW_BITS),
                            ptr.slice(base1 + BITS + start, KECCAK_ROW_BITS),
                        )
                    };
                    let q0 = &src[4 * t * ROW..][..2 * ROW];
                    let q1 = &src[(4 * t + 2) * ROW..][..2 * ROW];
                    std_gf128::fold_row_planes(
                        (d00, d01),
                        (
                            &q0[start..start + KECCAK_ROW_BITS],
                            &q0[BITS + start..BITS + start + KECCAK_ROW_BITS],
                        ),
                        (
                            &q0[ROW + start..ROW + start + KECCAK_ROW_BITS],
                            &q0[ROW + BITS + start..ROW + BITS + start + KECCAK_ROW_BITS],
                        ),
                        rho,
                        KECCAK_ROW_BITS,
                    );
                    std_gf128::fold_row_planes(
                        (d10, d11),
                        (
                            &q1[start..start + KECCAK_ROW_BITS],
                            &q1[BITS + start..BITS + start + KECCAK_ROW_BITS],
                        ),
                        (
                            &q1[ROW + start..ROW + start + KECCAK_ROW_BITS],
                            &q1[ROW + BITS + start..ROW + BITS + start + KECCAK_ROW_BITS],
                        ),
                        rho,
                        KECCAK_ROW_BITS,
                    );
                    let (mut zero, mut infinity, mut endpoint) = (
                        crate::primitives::field::Unreduced::ZERO,
                        crate::primitives::field::Unreduced::ZERO,
                        crate::primitives::field::Unreduced::ZERO,
                    );
                    self.add_keccak_row_dots(
                        &mut zero,
                        &mut infinity,
                        &mut endpoint,
                        r,
                        (d00, d01),
                        (d10, d11),
                        one,
                    );
                    self.accumulate_pair(sums, zero, infinity, endpoint, eq[t], one);
                },
                RoundSums::merge,
            )
        } else {
            crate::parallel::map_reduce_with_state(
                pairs,
                || (),
                RoundSums::default,
                |(), sums, t| {
                    // SAFETY: each index owns its two rows of `dst`; the helper folds an index once.
                    let pair = unsafe { ptr.slice(2 * t * ROW, 2 * ROW) };
                    let (row0, row1) = pair.split_at_mut(ROW);
                    let q0 = &src[4 * t * ROW..][..2 * ROW];
                    let q1 = &src[(4 * t + 2) * ROW..][..2 * ROW];
                    let (mut zero, mut infinity, mut endpoint) = (
                        crate::primitives::field::Unreduced::ZERO,
                        crate::primitives::field::Unreduced::ZERO,
                        crate::primitives::field::Unreduced::ZERO,
                    );
                    for r in 0..KECCAK_ROWS {
                        let start = r * KECCAK_ROW_BITS;
                        let (r00, r01) = row0.split_at_mut(BITS);
                        let (r10, r11) = row1.split_at_mut(BITS);
                        let d00 = &mut r00[start..start + KECCAK_ROW_BITS];
                        let d01 = &mut r01[start..start + KECCAK_ROW_BITS];
                        let d10 = &mut r10[start..start + KECCAK_ROW_BITS];
                        let d11 = &mut r11[start..start + KECCAK_ROW_BITS];
                        std_gf128::fold_row_planes(
                            (d00, d01),
                            (
                                &q0[start..start + KECCAK_ROW_BITS],
                                &q0[BITS + start..BITS + start + KECCAK_ROW_BITS],
                            ),
                            (
                                &q0[ROW + start..ROW + start + KECCAK_ROW_BITS],
                                &q0[ROW + BITS + start..ROW + BITS + start + KECCAK_ROW_BITS],
                            ),
                            rho,
                            KECCAK_ROW_BITS,
                        );
                        std_gf128::fold_row_planes(
                            (d10, d11),
                            (
                                &q1[start..start + KECCAK_ROW_BITS],
                                &q1[BITS + start..BITS + start + KECCAK_ROW_BITS],
                            ),
                            (
                                &q1[ROW + start..ROW + start + KECCAK_ROW_BITS],
                                &q1[ROW + BITS + start..ROW + BITS + start + KECCAK_ROW_BITS],
                            ),
                            rho,
                            KECCAK_ROW_BITS,
                        );
                        self.add_keccak_row_dots(
                            &mut zero,
                            &mut infinity,
                            &mut endpoint,
                            r,
                            (d00, d01),
                            (d10, d11),
                            one,
                        );
                    }
                    self.accumulate_pair(sums, zero, infinity, endpoint, eq[t], one);
                },
                RoundSums::merge,
            )
        };
        (self.finish(&sums), folded)
    }
}

/// The rows that a fold reads of a table of `rows` rows whose rows from `data` on hold no data:
/// the rows of the tasks that reach a row with data, of one task at least, and no more than the
/// table has. A task folds four rows into two.
fn read_rows(data: usize, rows: usize) -> usize {
    (4 * data.div_ceil(4).max(1)).min(rows)
}

/// A round of the sumcheck over bit positions, on small tables in the standard basis: the
/// coefficients of `sum_j w (kappa t0 + (kappa + t1) t2)` in the variable being bound.
#[allow(
    clippy::many_single_char_names,
    reason = "The four linear factors use the polynomial notation of the sumcheck equation."
)]
fn local_round(w: &[F], t: &[Vec<F>; 3], kappa: F) -> [F; 4] {
    let mut h = [F::ZERO; 4];
    for i in 0..w.len() / 2 {
        let line = |v: &[F]| (v[2 * i], v[2 * i] + v[2 * i + 1]);
        let (w, t0, t1, t2) = (line(w), line(&t[0]), line(&t[1]), line(&t[2]));
        let u = (kappa + t1.0, t1.1);
        let a = [
            kappa * t0.0 + u.0 * t2.0,
            kappa * t0.1 + u.0 * t2.1 + u.1 * t2.0,
            u.1 * t2.1,
        ];
        h[0] += w.0 * a[0];
        h[1] += w.0 * a[1] + w.1 * a[0];
        h[2] += w.0 * a[2] + w.1 * a[1];
        h[3] += w.1 * a[2];
    }
    h
}

fn local_fold(table: &[F], rho: F) -> Vec<F> {
    table
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| p[0] + rho * (p[0] + p[1]))
        .collect()
}

/// The table the rounds after the bit-level ones fold, and the half they fold it into: reused
/// from layer to layer.
pub struct Scratch(Vec<u64>);

impl Scratch {
    /// Scratch for layers whose claims have `y_vars` pack and piece coordinates.
    pub fn new(y_vars: usize) -> Self {
        let rows = 1usize << (y_vars - SKIP);
        Self(vec![0; rows * ROW + rows * ROW / 2])
    }
}

/// Prove one layer: a claim on the states after a round becomes one on the states before it,
/// which `layer` holds as the round's states before `chi`.
#[allow(
    clippy::similar_names,
    reason = "Each sumcheck stage uses a distinct equality factor and coefficients."
)]
pub fn prove_layer(
    ps: &mut ProverState,
    layer: &Layer,
    scratch: &mut Scratch,
    claim: &Claim,
) -> Result<Claim, crate::ProveError> {
    let per_group = tracing::info_span!("Product").in_scope(|| Isa::pack_products(layer, claim));
    let group_weights = eq_table(&claim.point[..SKIP]);
    let product: [F; PROD_BITS] = std::array::from_fn(|c| {
        (0..GROUP).fold(F::ZERO, |acc, q| acc + group_weights[q] * per_group[q][c])
    });
    ps.add_scalars(&product);
    let s = ps.sample_at(Draw::ProductPoint);
    let kappa = mu_at(s).iter().copied().sum::<F>();
    let basis = PowerBasis::new(s).ok_or(crate::ProveError::SubfieldChallenge)?;

    // The packs of a group, from sums of bit-level products. Each pack's sum is already folded
    // over all four groups of a block.
    let binary: [F; GROUP] = std::array::from_fn(|q| poly_eval(&per_group[q], s));
    let mut sums =
        tracing::info_span!("Skip").in_scope(|| Isa::skip_sums(layer, claim, &basis, s, &binary));
    let mut scale = F::ONE;
    let mut value = poly_eval(&product, s);
    let mut point = Vec::with_capacity(claim.point.len());
    for i in 0..SKIP {
        let later = eq_table(&claim.point[i + 1..SKIP]);
        let mut h = [F::ZERO; 3];
        for (b, &eq) in later.iter().enumerate() {
            for (d, h) in h.iter_mut().enumerate() {
                *h += eq * sums[d + 3 * ternary(b)];
            }
        }
        let coeffs = [scale * h[0], scale * (h[0] + h[1] + h[2]), scale * h[2]];
        ps.add_round_poly(&coeffs, RoundForm::Equality(claim.point[i]));
        let rho = ps.sample_at(Draw::LayerRound);
        let eq = F::ONE + claim.point[i] + rho;
        value = eq * poly_eval(&coeffs, rho);
        scale *= eq;
        point.push(rho);
        sums = sums
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| v[0] + rho * (v[0] + v[1]) + (rho.square() + rho) * v[2])
            .collect();
    }

    // The groups, blocks and pieces, directly on a standard-basis GF(2^128) table.
    let round = Round::new(claim, s, kappa);
    let rows = 1usize << (claim.point.len() - SKIP);
    let (mut src, mut dst) = scratch.0.split_at_mut(rows * ROW);
    let mut values = tracing::info_span!("Tables").in_scope(|| {
        layer.table(
            &round,
            &point,
            &eq_table(&claim.point[SKIP + 1..]),
            src,
            if claim.point[SKIP] == F::ZERO {
                One::Direct
            } else {
                One::Derived
            },
        )
    });
    let tail = tracing::info_span!("Tail").entered();
    // The rows of the table that may hold data: four per block for SKIP = 3.
    let mut data = crate::kernels::GROUPS_PER_BLOCK * layer.n_tasks();
    for i in SKIP..claim.point.len() {
        // Only a zero incoming coordinate needs a direct h(1) evaluation.
        // No division by the accumulated equality factor is required.
        let coeffs = if claim.point[i] == F::ZERO {
            round_coefficients(scale, values.0, values.1, values.2)
        } else {
            let (c0, c2) = (scale * values.0, scale * values.1);
            [c0, (value + c0) * claim.point[i].inv() + c2, c2]
        };
        ps.add_round_poly(&coeffs, RoundForm::Equality(claim.point[i]));
        let rho = ps.sample_at(Draw::LayerRound);
        let eq = F::ONE + claim.point[i] + rho;
        value = eq * poly_eval(&coeffs, rho);
        scale *= eq;
        point.push(rho);
        let live = ROW << (claim.point.len() - i);
        let later = eq_table(claim.point.get(i + 2..).unwrap_or(&[]));
        (values, data) = round.fold(
            &src[..live],
            &mut dst[..live / 2],
            data,
            rho,
            &later,
            if claim.point.get(i + 1) == Some(&F::ZERO) {
                One::Direct
            } else {
                One::Derived
            },
        );
        (src, dst) = (dst, src);
    }
    let table = &src[..ROW];
    drop(tail);

    let standard = (0..BITS)
        .map(|j| F::new(table[j], table[BITS + j]))
        .collect();
    Ok(finish_layer(ps, claim, s, scale, point, standard))
}

/// Finish the position sumcheck and form the next layer's claim.
fn finish_layer(
    ps: &mut ProverState,
    claim: &Claim,
    s: F,
    scale: F,
    point: Vec<F>,
    mut t0: Vec<F>,
) -> Claim {
    let mu = mu_at(s);
    let kappa = mu.iter().copied().sum::<F>();
    let cube = 1usize << LOCAL_VARS;
    t0.resize(cube, F::ZERO);
    let shift = |k: usize| -> Vec<F> {
        (0..cube)
            .map(|j| if j < BITS { t0[along(j, k)] } else { F::ZERO })
            .collect()
    };
    let mut t = [shift(1), shift(2), Vec::new()];
    t.rotate_right(1);
    t[0] = t0;
    let mut w = claim.weights.clone();
    w.resize(cube, F::ZERO);
    let mut local = Vec::with_capacity(LOCAL_VARS);
    for _ in 0..LOCAL_VARS {
        let coeffs = local_round(&w, &t, kappa).map(|c| scale * c);
        ps.add_round_poly(&coeffs, RoundForm::Plain);
        let rho = ps.sample_at(Draw::LayerRound);
        local.push(rho);
        w = local_fold(&w, rho);
        t = t.map(|v| local_fold(&v, rho));
    }
    let t = [t[0][0], t[1][0], t[2][0]];
    ps.add_scalars(&t);
    let beta = ps.sample_at(Draw::LayerBatch);
    Claim {
        value: t[0] + beta * (t[1] + beta * t[2]),
        mu,
        point,
        weights: linear_transpose(&chi_weights(&eq_table(&local), beta)),
    }
}

/// Recover a quadratic from its values at zero, one and infinity, without division.
fn round_coefficients(scale: F, zero: F, infinity: F, one: F) -> [F; 3] {
    [
        scale * zero,
        scale * (zero + one + infinity),
        scale * infinity,
    ]
}

/// `total += a * b`, on binary polynomials.
#[inline(always)]
fn add_mul(total: &mut [u64; SKIP_SUM_WORDS], a: &[u64; TABLE_WORDS], b: &Element) {
    for (i, &a) in a.iter().enumerate() {
        for (k, &b) in b.iter().enumerate() {
            let p = mul_wide(a, b);
            total[i + k] ^= p as u64;
            total[i + k + 1] ^= (p >> 64) as u64;
        }
    }
}

/// The layer whose two bit-level passes [`prove_layer`] calls. Where the kernels are fixed when
/// the program is compiled it is [`Layer`] itself. An `x86_64` build that does not enable the
/// wide kernels' features chooses the kernels when the program runs, and its passes are
/// those of the `x86_rt` module.
#[cfg(not(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))
)))]
use Layer as Isa;

#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))
))]
mod x86_rt;
#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))
))]
use x86_rt::Isa;

#[cfg(test)]
mod fold_tests;
#[cfg(test)]
mod group_tests;
#[cfg(test)]
mod tile_tests;
