//! Prover-side construction of the dense binary source.
//!
//! The source is the only committed object of this relation. Its packing is
//! fixed by [`super::layout`]: nothing is written outside a named live range,
//! and the unused tail stays zero.

use super::{
    error::{Error, Result},
    layout::{MU_BYTES, SELECTED},
    profile::Profile,
};
use dovetail_keccak_gkr::chain::{ChainShape, ChainWitness};
use dovetail_keccak_gkr::F;
use rayon::prelude::*;
use std::borrow::Borrow;

/// Bytes of the selected record's encoded high bits.
pub const W1_BYTES: usize = SELECTED.w1_encoded_bytes();
const PERMUTATIONS: usize = SELECTED.permutations();
const BITS: usize = SELECTED.bits();
const WORDS: usize = SELECTED.words();
const W1_BITS: usize = SELECTED.w1_bits();
/// Lanes of a Keccak state.
const LANES: usize = 25;
/// Low coordinates of a record point: the place of a record in its pack. A record point
/// is these coordinates, then the pack's, so record `r` is place `r % LOWS` of pack
/// `r / LOWS`.
const LOW_VARS: usize = 4;
/// Places of a pack.
const LOWS: usize = 1 << LOW_VARS;
const _: () = assert!(LOW_VARS <= ChainShape::MIN_LOG_RECORDS);
/// Packs folded together through one byte-indexed table of subset sums.
const GROUP: usize = 8;
const _: () = assert!(GROUP == u8::BITS as usize);
/// Entries of a group's table: one per subset of its packs.
const SUBSETS: usize = 1 << GROUP;
/// Source bits per output tile: eight packed words, 16 KiB of cells per table.
const FOLD_TILE_BITS: usize = 1024;
const _: () = assert!(BITS.is_multiple_of(FOLD_TILE_BITS));
const _: () = assert!(FOLD_TILE_BITS.is_multiple_of(128));

/// One record's contribution to the source and to the permutation batch.
#[derive(Clone, Debug)]
pub struct RecordInput {
    mu: [u8; MU_BYTES],
    w1: [u8; W1_BYTES],
    inputs: [[u64; LANES]; PERMUTATIONS],
    outputs: [[u64; LANES]; PERMUTATIONS],
}

impl RecordInput {
    /// Admit one record from its public `mu`, its `w1` encoding and its
    /// permutation edges in execution order, challenge first and sampler last.
    ///
    /// # Errors
    /// [`Error::WitnessShape`] when the edge count is wrong.
    pub fn new(
        mu: [u8; MU_BYTES],
        w1: [u8; W1_BYTES],
        edges: &[([u64; LANES], [u64; LANES])],
    ) -> Result<Self> {
        if edges.len() != PERMUTATIONS {
            return Err(Error::WitnessShape);
        }
        let mut inputs = [[0u64; LANES]; PERMUTATIONS];
        let mut outputs = [[0u64; LANES]; PERMUTATIONS];
        for (slot, (input, output)) in edges.iter().enumerate() {
            inputs[slot] = *input;
            outputs[slot] = *output;
        }
        Ok(Self {
            mu,
            w1,
            inputs,
            outputs,
        })
    }

    /// The record's public message representative.
    #[must_use]
    pub fn mu(&self) -> &[u8; MU_BYTES] {
        &self.mu
    }

    /// The permutation input states, from which the chain witness runs every round.
    #[must_use]
    pub fn inputs(&self) -> &[[u64; LANES]; PERMUTATIONS] {
        &self.inputs
    }

    /// The `w1` encoding.
    #[must_use]
    pub fn w1(&self) -> &[u8; W1_BYTES] {
        &self.w1
    }

    /// The permutation output states.
    #[must_use]
    pub fn outputs(&self) -> &[[u64; LANES]; PERMUTATIONS] {
        &self.outputs
    }

    /// Write this record's `w1` coordinates into a zeroed row.
    fn write(&self, row: &mut [u64]) {
        for (dst, bytes) in row[..W1_BITS / 64]
            .iter_mut()
            .zip(self.w1.as_chunks::<8>().0)
        {
            *dst = u64::from_le_bytes(*bytes);
        }
    }
}

/// Admit one record from a natively prepared ML-DSA record.
///
/// # Errors
/// [`Error::WitnessShape`] when the record's private hash graph or `w1`
/// encoding does not match the selected profile.
pub fn record_from_prepared(
    record: &dovetail_mldsa::bounded::PreparedRecord,
) -> Result<RecordInput> {
    let w1: [u8; W1_BYTES] = record
        .w1_encoded()
        .try_into()
        .map_err(|_| Error::WitnessShape)?;
    let edges: Vec<_> = record
        .hash_trace()
        .permutations()
        .map(|p| (p.input, p.output))
        .collect();
    RecordInput::new(*record.mu(), w1, &edges)
}

/// The permutation input states of every record, in record order. Each
/// record's states are collected from the pool, which makes the only write of the table.
fn permutation_inputs<R: Borrow<RecordInput> + Sync>(records: &[R]) -> Vec<[u64; LANES]> {
    let states: Vec<[[u64; LANES]; PERMUTATIONS]> = records
        .par_iter()
        .map(|record| Borrow::<RecordInput>::borrow(record).inputs)
        .collect();
    states.into_flattened()
}

/// Records packed per parallel tile: 32 records read 256 contiguous bytes (two 128-byte cache
/// lines) from each lane instead of striding across all committed lanes per record.
const PACK_TILE: usize = 32;

/// The packed words of every record, `WORDS` to a record in record order: the record's
/// `w1` coordinates, then every committed state at its place in the row. A state of
/// `states` is the first limb of its place, the lanes of all records (lane `l` of record
/// `t` is word `l * n + t`) and how many lanes are held. Each tile of records is packed by
/// a task of the pool, reading contiguous lane runs per tile before writing its output words.
fn packed_words<R: Borrow<RecordInput> + Sync>(
    records: &[R],
    states: &[(usize, &[u64], usize)],
) -> Vec<F> {
    let n = records.len();
    if n == 0 {
        return Vec::new();
    }
    let mut words = vec![F::ZERO; n * WORDS];
    words
        .par_chunks_mut(PACK_TILE * WORDS)
        .enumerate()
        .for_each_init(
            || vec![[0_u64; BITS / 64]; PACK_TILE],
            |rows, (tile_idx, out_tile)| {
                let base = tile_idx * PACK_TILE;
                let tile_len = out_tile.len() / WORDS;
                for row in &mut rows[..tile_len] {
                    row.fill(0);
                }
                for (row, record) in rows[..tile_len]
                    .iter_mut()
                    .zip(&records[base..base + tile_len])
                {
                    Borrow::<RecordInput>::borrow(record).write(row);
                }
                for &(col_base, lanes, held) in states {
                    for lane in 0..held {
                        let src = &lanes[lane * n + base..lane * n + base + tile_len];
                        let dst_col = col_base + lane;
                        for (row, &val) in rows[..tile_len].iter_mut().zip(src) {
                            row[dst_col] = val;
                        }
                    }
                }
                for (row, dst_words) in rows[..tile_len]
                    .iter()
                    .zip(out_tile.as_chunks_mut::<WORDS>().0)
                {
                    for bit in SELECTED.useful_bits()..BITS {
                        debug_assert_eq!(row[bit / 64] >> (bit % 64) & 1, 0, "unused tail is zero");
                    }
                    for (word, pair) in dst_words.iter_mut().zip(row.as_chunks::<2>().0) {
                        *word = F::new(pair[0], pair[1]);
                    }
                }
            },
        );
    words
}

/// The packed source, the chain witness and the public inputs.
pub struct PreparedSource {
    profile: Profile,
    words: Vec<F>,
    witness: ChainWitness,
    mus: Vec<[u8; MU_BYTES]>,
}

impl PreparedSource {
    /// Pack `records` into the dense source and generate the chain witness. The cut states
    /// of the challenge hash and of the sampler, the seed and the squeeze block are the
    /// states the witness computes from the permutation inputs, so the source and the
    /// reduction read one execution.
    /// The records are read in place, each directly or behind its own owner.
    ///
    /// # Errors
    /// [`Error::PublicShape`] when the record count does not match the profile,
    /// [`Error::Shape`] when the chain reduction rejects the batch.
    pub fn new<R: Borrow<RecordInput> + Sync>(profile: Profile, records: &[R]) -> Result<Self> {
        let n = profile.records();
        if records.len() != n {
            return Err(Error::PublicShape);
        }
        let inputs = permutation_inputs(records);
        let witness = ChainWitness::generate(profile.shape(), &inputs).map_err(|_| Error::Shape)?;
        drop(inputs);
        // A single binding per active top. The first wide squeeze is a full cut,
        // including the capacity lanes feeding the second sampler permutation.
        let states: Vec<_> = (0..profile.shape().params().pieces())
            .map(|piece| {
                let (base, held) = SELECTED.top_piece_binding(piece).expect("active piece");
                (base / 64, witness.top(piece), held)
            })
            .collect();
        let words = packed_words(records, &states);
        let mus = records
            .iter()
            .map(|record| Borrow::<RecordInput>::borrow(record).mu)
            .collect();
        Ok(Self {
            profile,
            words,
            witness,
            mus,
        })
    }

    /// The packed source words, in record-major order, `WORDS` per record.
    #[must_use]
    pub fn words(&self) -> &[F] {
        &self.words
    }

    /// Take the record-major words after the hash proof and release the chain witness.
    #[must_use]
    pub fn into_words(self) -> Vec<F> {
        self.words
    }

    /// The profile.
    #[must_use]
    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    /// The public message representatives, in record order.
    #[must_use]
    pub fn mus(&self) -> &[[u8; MU_BYTES]] {
        &self.mus
    }

    pub(crate) fn witness(&self) -> &ChainWitness {
        &self.witness
    }

    /// `sum_r eq(outer, r) * z(r, bit)` for every within-record coordinate,
    /// one table per point of `outers`, in their order.
    pub(crate) fn fold(&self, outers: &[&[F]]) -> Result<Vec<Vec<F>>> {
        fold_words(self.profile, &self.words, outers)
    }

    #[cfg(all(test, feature = "test-hooks"))]
    pub(crate) fn flip_word(&mut self, index: usize) {
        self.words[index] += F::ONE;
    }

    /// The source bit at `(record, bit)`.
    #[must_use]
    pub fn bit(&self, record: usize, bit: usize) -> bool {
        assert!(record < self.profile.records() && bit < BITS);
        let word = self.words[record * WORDS + bit / 128];
        let limbs = word.limbs();
        limbs[(bit % 128) / 64] >> (bit % 64) & 1 != 0
    }
}

/// `table[b]` is the sum of `weights[r]` over the set bits `r` of `b`, by doubling.
fn subset_sums(weights: &[F; GROUP], table: &mut [F; SUBSETS]) {
    table[0] = F::ZERO;
    for (i, &weight) in weights.iter().enumerate() {
        let (low, high) = table.split_at_mut(1 << i);
        for (sum, &base) in high.iter_mut().zip(low.iter()) {
            *sum = base + weight;
        }
    }
}

/// Transpose the 8 by 8 bit matrix whose row `r` is byte `r` of `x`: bit `c`
/// of byte `r` moves to bit `r` of byte `c`.
const fn transpose8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^= t ^ (t << 28);
    x
}

/// For every bit of the tile that starts at packed word `first_word`, the byte
/// whose bit `k` is that bit of record `first + k * LOWS`: the records at one
/// place of the packs of a group. `words` holds whole records, record-major; a
/// record past its end reads as zero.
fn group_masks(words: &[F], first: usize, first_word: usize, masks: &mut [u8; FOLD_TILE_BITS]) {
    for (w, word_masks) in masks.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        for (half, half_masks) in word_masks.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let mut limbs = [0_u64; GROUP];
            for (k, limb) in limbs.iter_mut().enumerate() {
                let at = (first + k * LOWS) * WORDS + first_word + w;
                if let Some(word) = words.get(at) {
                    *limb = word.limbs()[half];
                }
            }
            for (byte, bit_masks) in half_masks.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut gathered = 0_u64;
                for (r, &limb) in limbs.iter().enumerate() {
                    gathered |= ((limb >> (8 * byte)) & 0xff) << (8 * r);
                }
                bit_masks.copy_from_slice(&transpose8(gathered).to_le_bytes());
            }
        }
    }
}

/// The subset sums of pack weights, a table per group of `GROUP` packs: entry `b`
/// of table `g` is the sum of `weights[GROUP * g + k]` over the set bits `k` of
/// `b`. A pack past the last weight weighs zero.
fn group_sums(weights: &[F]) -> Vec<[F; SUBSETS]> {
    weights
        .chunks(GROUP)
        .map(|live| {
            let mut group = [F::ZERO; GROUP];
            group[..live.len()].copy_from_slice(live);
            let mut table = [F::ZERO; SUBSETS];
            subset_sums(&group, &mut table);
            table
        })
        .collect()
}

/// Add the records at place `low` of every pack to one tile of every pack point.
/// `cells` holds `FOLD_TILE_BITS` cells per pack point, in the order of `sums`,
/// for the source bits that start at packed word `first_word`; `sums[c]` is the
/// tables of [`group_sums`] for the pack weights of point `c`, the same count
/// for every point. The packs are taken in groups of `GROUP`: a group's masks
/// are computed once and index the group's table of every pack point.
fn fold_place(
    words: &[F],
    low: usize,
    first_word: usize,
    sums: &[Vec<[F; SUBSETS]>],
    cells: &mut [F],
) {
    let mut masks = [0_u8; FOLD_TILE_BITS];
    let groups = sums.first().map_or(0, Vec::len);
    for group in 0..groups {
        group_masks(words, group * GROUP * LOWS + low, first_word, &mut masks);
        for (tables, cells) in sums.iter().zip(cells.as_chunks_mut::<FOLD_TILE_BITS>().0) {
            let table = &tables[group];
            for (cell, &mask) in cells.iter_mut().zip(&masks) {
                *cell += table[usize::from(mask)];
            }
        }
    }
}

/// Check geometry before allocating a table or addressing a row.
///
/// The equality weight of record `r` at a point is the weight of its place
/// `r % LOWS` at the point's low coordinates times the weight of its pack
/// `r / LOWS` at the point's pack coordinates. So the points are grouped by their
/// pack coordinates, the source is folded once per distinct pack point and per
/// place, over the packs alone, and the table of a point is the sum of the
/// `LOWS` tables of its pack point, each times the weight of its place. Points
/// that share their pack coordinates share that fold.
///
/// The output is cut into tiles of `FOLD_TILE_BITS` coordinates; a task folds
/// one place into one tile of every pack point. The split is fixed and the
/// field arithmetic exact, so the tables do not depend on the pool. Padding is
/// folded as stored, just like live bits; it is never silently zeroed here.
fn fold_words(profile: Profile, words: &[F], outers: &[&[F]]) -> Result<Vec<Vec<F>>> {
    if outers
        .iter()
        .any(|outer| outer.len() != profile.log_records())
    {
        return Err(Error::PointLength);
    }
    let expected = profile
        .records()
        .checked_mul(WORDS)
        .ok_or(Error::WitnessShape)?;
    if words.len() != expected {
        return Err(Error::WitnessShape);
    }
    if outers.is_empty() {
        return Ok(Vec::new());
    }
    // The distinct pack points in order of first appearance, and for every point the
    // index of its own.
    let mut packs: Vec<&[F]> = Vec::new();
    let mut pack_of = Vec::with_capacity(outers.len());
    for outer in outers {
        let pack = &outer[LOW_VARS..];
        let found = packs.iter().position(|&seen| seen == pack);
        let index = found.unwrap_or(packs.len());
        if index == packs.len() {
            packs.push(pack);
        }
        pack_of.push(index);
    }
    let sums: Vec<Vec<[F; SUBSETS]>> = packs
        .par_iter()
        .map(|pack| group_sums(&crate::equality::eq_table(pack)))
        .collect();
    let lows: Vec<Vec<F>> = outers
        .iter()
        .map(|outer| crate::equality::eq_table(&outer[..LOW_VARS]))
        .collect();
    let queries = outers.len();
    let place_cells = packs.len() * FOLD_TILE_BITS;
    // Tile-major, then query-major: tile `t` of query `q` starts at cell
    // `(t * queries + q) * FOLD_TILE_BITS`. Both the row width and the tile
    // width are whole packed words, so every tile starts on a word boundary
    // and the last tile ends at `BITS`.
    let mut tiles = vec![F::ZERO; queries * BITS];
    tiles
        .par_chunks_mut(queries * FOLD_TILE_BITS)
        .enumerate()
        .for_each(|(tile_index, tile)| {
            let first_word = tile_index * (FOLD_TILE_BITS / 128);
            // Place-major, then pack-point-major: the tile of place `low` and pack
            // point `c` starts at cell `(low * packs.len() + c) * FOLD_TILE_BITS`.
            let mut places = vec![F::ZERO; LOWS * place_cells];
            places
                .par_chunks_mut(place_cells)
                .enumerate()
                .for_each(|(low, cells)| fold_place(words, low, first_word, &sums, cells));
            let query_cells = tile.as_chunks_mut::<FOLD_TILE_BITS>().0.iter_mut();
            for ((cells, weights), &pack) in query_cells.zip(&lows).zip(&pack_of) {
                for (place, &weight) in places.chunks_exact(place_cells).zip(weights) {
                    let folded = &place[pack * FOLD_TILE_BITS..][..FOLD_TILE_BITS];
                    for (cell, &sum) in cells.iter_mut().zip(folded) {
                        *cell += weight * sum;
                    }
                }
            }
        });
    Ok((0..queries)
        .map(|q| {
            tiles
                .as_chunks::<FOLD_TILE_BITS>()
                .0
                .iter()
                .skip(q)
                .step_by(queries)
                .flatten()
                .copied()
                .collect()
        })
        .collect())
}

#[cfg(all(test, feature = "test-hooks"))]
super::super::tests_44! { mod tests; }
