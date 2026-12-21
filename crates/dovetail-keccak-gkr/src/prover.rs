// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, 4dc0f82a.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The layer prover.
//!
//! One layer makes three passes over the bits of the states it reduces to:
//!
//! 1. the product polynomial, before its evaluation point `s` is known;
//! 2. the first sumcheck rounds, over the packs of half a block, as sums of bit-level products;
//! 3. one field element per half block and position, for the rounds that remain.
//!
//! From `s` on, everything stays in the power basis of `s` ([`crate::power`]) until the tables
//! are down to one row.

use crate::primitives::field::gf2_64::mul_wide;
use crate::primitives::field::{F, FIELD_BITS, FIELD_WORDS, WORD_BITS};
use crate::primitives::multilinear::{eq_table, poly_eval};
use crate::transcript::ProverState;
use crate::transcript::{Draw, RoundForm};

use crate::basis::PolyEval;
use crate::keccak::{along, linear_transpose, BITS, LOCAL_VARS};
use crate::kernels::{GROUP, PACKS, SKIP};
use crate::power::{get, mul_wide2, set, Element, PowerField};
use crate::protocol::{chi_weights, mu_at, Claim};
use crate::rmfe::{PROD_BITS, RMFE};
use crate::witness::BLOCK_WORDS;

/// The pattern index of a binary assignment.
fn ternary(b: usize) -> usize {
    (0..SKIP).fold(0, |acc, k| {
        acc + (b >> k & 1) * 3usize.pow(u32::try_from(k).expect("four variables"))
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
/// Bits in one half-block's product packs, after folding the high pack coordinate.
const HALF_PAYLOAD_BITS: usize = PAYLOAD_BITS / 2;
/// Words in one half-block's packed products.
const HALF_PAYLOAD_WORDS: usize = HALF_PAYLOAD_BITS / WORD_BITS;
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
const _: () = assert!(HALF_PAYLOAD_WORDS * WORD_BITS == HALF_PAYLOAD_BITS);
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
        [
            Self(words[0..CHUNK_WORDS].try_into().unwrap()),
            Self(words[CHUNK_WORDS..2 * CHUNK_WORDS].try_into().unwrap()),
            Self(words[2 * CHUNK_WORDS..3 * CHUNK_WORDS].try_into().unwrap()),
        ]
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
/// Words in a reduced pair dot product multiplied by its equality weight.
const ROUND_SUM_WORDS: usize = 2 * FIELD_WORDS;

/// A table row in the power basis, with words stored in separate position planes.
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

    /// The table the remaining rounds fold, a row per group: `T[j]`, the value at `s` of position
    /// `j`'s embeddings, folded over the group's packs at `rhos`. A block's two groups are the
    /// first of those rounds' pairs, so its round values are summed while the rows are at hand.
    ///
    /// Rows of pieces that hold no data are zero, and so is their product. Only those that
    /// [`Round::fold`] reads are written; the rows after them keep what an earlier layer left.
    #[allow(
        clippy::similar_names,
        reason = "the names differ by the index they carry"
    )]
    fn table(&self, round: &Round, rhos: &[F], eq: &[F], table: &mut [u64], one: One) -> (F, F, F) {
        let byte_tables_vec = build_table_fold_bytes(round.field, rhos);
        let byte_tables: &[[Element; 256]; 2 * GROUP] = byte_tables_vec
            .as_slice()
            .try_into()
            .expect("2 * GROUP byte tables");
        let data = 2 * self.n_tasks();
        let read = read_rows(data, table.len() / ROW);
        table[data * ROW..read * ROW].fill(0);
        let ptr = crate::parallel::SendPtr(table.as_mut_ptr());
        let sums = crate::parallel::map_reduce_with_state(
            self.n_tasks(),
            || (),
            RoundSums::default,
            |(), sums, task| {
                let (row, block) = self.block(task);
                // SAFETY: each index owns its two rows; the helper folds an index once.
                let rows = unsafe { ptr.slice(2 * row * ROW, 2 * ROW) };
                let (row0, row1) = rows.split_at_mut(ROW);
                let (mut zero, mut infinity, mut endpoint) = ([0u64; 6], [0u64; 6], [0u64; 6]);
                for r in 0..KECCAK_ROWS {
                    let start = r * KECCAK_ROW_BITS;
                    let (r0_lo, r0_hi) = row0.split_at_mut(BITS);
                    let (r1_lo, r1_hi) = row1.split_at_mut(BITS);
                    let d0_lo = &mut r0_lo[start..start + KECCAK_ROW_BITS];
                    let d0_hi = &mut r0_hi[start..start + KECCAK_ROW_BITS];
                    let d1_lo = &mut r1_lo[start..start + KECCAK_ROW_BITS];
                    let d1_hi = &mut r1_hi[start..start + KECCAK_ROW_BITS];
                    for j_off in 0..KECCAK_ROW_BITS {
                        let w = words(block, start + j_off);
                        let e0 =
                            fold_block_half(w[..4].try_into().expect("first half"), byte_tables);
                        let e1 =
                            fold_block_half(w[4..].try_into().expect("second half"), byte_tables);
                        d0_lo[j_off] = e0[0];
                        d0_hi[j_off] = e0[1];
                        d1_lo[j_off] = e1[0];
                        d1_hi[j_off] = e1[1];
                    }
                    round.add_keccak_row_dots(
                        &mut zero,
                        &mut infinity,
                        &mut endpoint,
                        r,
                        (d0_lo, d0_hi),
                        (d1_lo, d1_hi),
                        one,
                    );
                }
                round.accumulate_pair(sums, &zero, &infinity, &endpoint, eq[row], one);
            },
            RoundSums::merge,
        );
        round.finish(&sums)
    }
}

/// Precompute reduced byte lookup tables for `sum_{q=0}^{GROUP-1} embed(u16_q) * fold[q]`
/// modulo the power-basis minimal polynomial, replacing per-position `embed`, `fold_group`,
/// and `reduce_row` with 32 byte-indexed XOR lookups per half-block position.
fn build_table_fold_bytes(field: &PowerField, rhos: &[F]) -> Vec<[Element; 256]> {
    let fold: Vec<Element> = eq_table(rhos).iter().map(|&e| field.encode(e)).collect();
    let mut tables = vec![[[0u64; FIELD_WORDS]; 256]; 2 * GROUP];
    for (q, weight) in fold.iter().enumerate() {
        for half_byte in 0..2 {
            let table = &mut tables[2 * q + half_byte];
            for bit in 0..8 {
                let basis = field.mul_poly_u32(weight, RMFE.emb[8 * half_byte + bit]);
                let step = 1usize << bit;
                for idx in 0..step {
                    let prev = table[idx];
                    table[step + idx] = [prev[0] ^ basis[0], prev[1] ^ basis[1]];
                }
            }
        }
    }
    tables
}

/// Fold four 64-bit words (16 packed 16-bit RMFE inputs = 32 little-endian bytes) directly
/// into a reduced power-basis element via the precomputed byte tables.
#[inline(always)]
fn fold_block_half(words: &[u64; 4], tables: &[[Element; 256]; 2 * GROUP]) -> Element {
    let mut a0 = 0u64;
    let mut a1 = 0u64;
    for (wi, &word) in words.iter().enumerate() {
        let b = word.to_le_bytes();
        let t = &tables[8 * wi..8 * wi + 8];
        let e0 = t[0][usize::from(b[0])];
        let e1 = t[1][usize::from(b[1])];
        let e2 = t[2][usize::from(b[2])];
        let e3 = t[3][usize::from(b[3])];
        let e4 = t[4][usize::from(b[4])];
        let e5 = t[5][usize::from(b[5])];
        let e6 = t[6][usize::from(b[6])];
        let e7 = t[7][usize::from(b[7])];
        a0 ^= ((e0[0] ^ e1[0]) ^ (e2[0] ^ e3[0])) ^ ((e4[0] ^ e5[0]) ^ (e6[0] ^ e7[0]));
        a1 ^= ((e0[1] ^ e1[1]) ^ (e2[1] ^ e3[1])) ^ ((e4[1] ^ e5[1]) ^ (e6[1] ^ e7[1]));
    }
    [a0, a1]
}

/// The sums a round accumulates, unreduced: values at zero, infinity, and one.
#[derive(Clone, Copy, Default)]
struct RoundSums(
    [u64; ROUND_SUM_WORDS],
    [u64; ROUND_SUM_WORDS],
    [u64; ROUND_SUM_WORDS],
);

impl RoundSums {
    fn merge(mut self, other: Self) -> Self {
        for i in 0..ROUND_SUM_WORDS {
            self.0[i] ^= other.0[i];
            self.1[i] ^= other.1[i];
            self.2[i] ^= other.2[i];
        }
        self
    }
}

/// What a round needs of the claim, by word as a table row is: the position weights, and each
/// position's constant `kappa * weights[j + 2]`.
struct Round<'a> {
    field: &'a PowerField,
    eval: PolyEval,
    kappa: Element,
    tiles: Vec<([u64; FACTOR_WORDS], [u64; FACTOR_WORDS])>,
}

impl<'a> Round<'a> {
    fn new(field: &'a PowerField, claim: &Claim, s: F, kappa: F) -> Self {
        let (mut weights, mut constant) = (vec![0u64; ROW], vec![0u64; ROW]);
        for j in 0..BITS {
            set(&mut weights, BITS, j, &field.encode(claim.weights[j]));
            set(
                &mut constant,
                BITS,
                j,
                &field.encode(kappa * claim.weights[along(j, 2)]),
            );
        }
        Self {
            field,
            eval: PolyEval::new(s, ROUND_SUM_WORDS * size_of::<u64>()),
            kappa: field.encode(kappa),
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

    /// Accumulate the unreduced 6-word three-way dots for the five lanes of Keccak row `r`.
    #[allow(clippy::too_many_arguments)]
    fn add_keccak_row_dots(
        &self,
        zero: &mut [u64; 6],
        infinity: &mut [u64; 6],
        endpoint: &mut [u64; 6],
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
            PowerField::chi_lane_dots(
                zero,
                infinity,
                endpoint,
                (&weights[..FACTOR_TILE], &weights[FACTOR_TILE..]),
                (&constant[..FACTOR_TILE], &constant[FACTOR_TILE..]),
                (&t0.0[s1..s1 + FACTOR_TILE], &t0.1[s1..s1 + FACTOR_TILE]),
                (&t1.0[s1..s1 + FACTOR_TILE], &t1.1[s1..s1 + FACTOR_TILE]),
                (&t0.0[s2..s2 + FACTOR_TILE], &t0.1[s2..s2 + FACTOR_TILE]),
                (&t1.0[s2..s2 + FACTOR_TILE], &t1.1[s2..s2 + FACTOR_TILE]),
                &self.kappa,
                FACTOR_TILE,
                direct,
            );
        }
    }

    /// Reduce the accumulated 6-word pair dots to field elements, scale by `eq`, and add into `sums`.
    #[allow(
        clippy::needless_range_loop,
        reason = "the loop is written over the index"
    )]
    fn accumulate_pair(
        &self,
        sums: &mut RoundSums,
        zero: &[u64; 6],
        infinity: &[u64; 6],
        endpoint: &[u64; 6],
        eq: F,
        one: One,
    ) {
        let weight = self.field.encode(eq);
        let z = mul_wide2(&self.field.reduce6(zero), &weight);
        let i = mul_wide2(&self.field.reduce6(infinity), &weight);
        for k in 0..ROUND_SUM_WORDS {
            sums.0[k] ^= z[k];
            sums.1[k] ^= i[k];
        }
        if matches!(one, One::Direct) {
            let e = mul_wide2(&self.field.reduce6(endpoint), &weight);
            for k in 0..ROUND_SUM_WORDS {
                sums.2[k] ^= e[k];
            }
        }
    }

    #[cfg(test)]
    fn add_pair(&self, sums: &mut RoundSums, pair: &[u64], eq: F, one: One) {
        let (row0, row1) = pair.split_at(ROW);
        let (mut zero, mut infinity, mut endpoint) = ([0u64; 6], [0u64; 6], [0u64; 6]);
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
        self.accumulate_pair(sums, &zero, &infinity, &endpoint, eq, one);
    }

    fn finish(&self, sums: &RoundSums) -> (F, F, F) {
        (
            self.eval.eval(&sums.0),
            self.eval.eval(&sums.1),
            self.eval.eval(&sums.2),
        )
    }

    /// Fold the rows of `src` in pairs into `dst`, and sum the next round's values over the
    /// pairs of what was just written.
    ///
    /// Rows of `src` from `data` on hold no data: those that [`read_rows`] counts are zero and
    /// the others are not read. A pair of zero rows folds to zero rows, whose pair adds
    /// nothing to the sums, so only the rows read are folded. Returns the sums and the rows of
    /// `dst` that may hold data, and leaves `dst` as it requires `src`.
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
        rho: &Element,
        eq: &[F],
        one: One,
    ) -> ((F, F, F), usize) {
        let rows = src.len() / (2 * ROW);
        if rows == 1 {
            self.field
                .fold_row(&mut dst[..ROW], &src[..ROW], &src[ROW..], rho, BITS);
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
                    self.field.fold_row_planes(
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
                    self.field.fold_row_planes(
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
                    let (mut zero, mut infinity, mut endpoint) = ([0u64; 6], [0u64; 6], [0u64; 6]);
                    self.add_keccak_row_dots(
                        &mut zero,
                        &mut infinity,
                        &mut endpoint,
                        r,
                        (d00, d01),
                        (d10, d11),
                        one,
                    );
                    self.accumulate_pair(sums, &zero, &infinity, &endpoint, eq[t], one);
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
                    let (mut zero, mut infinity, mut endpoint) = ([0u64; 6], [0u64; 6], [0u64; 6]);
                    for r in 0..KECCAK_ROWS {
                        let start = r * KECCAK_ROW_BITS;
                        let (r00, r01) = row0.split_at_mut(BITS);
                        let (r10, r11) = row1.split_at_mut(BITS);
                        let d00 = &mut r00[start..start + KECCAK_ROW_BITS];
                        let d01 = &mut r01[start..start + KECCAK_ROW_BITS];
                        let d10 = &mut r10[start..start + KECCAK_ROW_BITS];
                        let d11 = &mut r11[start..start + KECCAK_ROW_BITS];
                        self.field.fold_row_planes(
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
                        self.field.fold_row_planes(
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
                    self.accumulate_pair(sums, &zero, &infinity, &endpoint, eq[t], one);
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
    let field = PowerField::new(s).ok_or(crate::ProveError::SubfieldChallenge)?;

    // The packs of a group, from sums of bit-level products. Each pack's sum is already folded
    // over both halves of a block.
    let binary: [F; GROUP] = std::array::from_fn(|q| poly_eval(&per_group[q], s));
    let mut sums =
        tracing::info_span!("Skip").in_scope(|| Isa::skip_sums(layer, claim, &field, s, &binary));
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

    // The groups, blocks and pieces, on a table in the power basis. Each pass over it writes
    // the rows of one round and sums that round's values over them.
    let round = Round::new(&field, claim, s, kappa);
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
    // The rows of the table that may hold data: two per block.
    let mut data = 2 * layer.n_tasks();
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
            &field.encode(rho),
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
        .map(|j| field.to_field(&get(table, BITS, j)))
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
