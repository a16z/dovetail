//! The chain witness: per layer, the state every active piece's scheduled round applies `chi`
//! to, sliced as the layer kernels read it, and the tables the claims speak of, as lanes.
//!
//! A layer's rows are (pack, piece) with the pack index low, so row-instance `record + n * piece`
//! is where a record's state of a piece sits, 512 of them to a kernel block. From 512 records
//! up a block lies inside one piece. Below, a block holds several pieces side by side: the
//! kernels read data only, and each piece's states are written at its own word offset.

use rayon::prelude::*;

use super::{scheduled_layer, ChainParams, ChainShape, Table, LAYERS};
use crate::keccak::{LANES, ROUNDS};
use crate::open::subset_sums;
use crate::parallel::SendPtr;
use crate::primitives::field::{Unreduced, F};
use crate::primitives::multilinear::eq_table;
use crate::rmfe::PACK;
use crate::witness::{lanes_of, run_block, BlockScratch, Word, BLOCK, BLOCK_LEN, BLOCK_WORDS};
use crate::ProveError;

/// Fewest packs one task of a per-record sum handles.
const PACK_TILE: usize = 16;
/// Records one task of the absorbed blocks writes: their input states, 1600 bytes a record,
/// fit a core's cache while the task writes every lane.
const ABSORB_TILE: usize = 512;

fn slot(params: ChainParams, table: Table) -> usize {
    match table {
        Table::Block(k) => {
            assert!(k < params.hash_blocks());
            k
        }
        Table::Cut(c) => {
            assert!(c < params.cuts());
            params.hash_blocks() + c
        }
        Table::SamplerInput => params.hash_blocks() + params.cuts(),
        Table::SamplerCut => top_slot(params, params.sampler_input_piece()),
        Table::SamplerContinuation => {
            assert_eq!(params.sampler_blocks(), 2);
            top_slot(params, params.sampler_input_piece() + 1)
        }
        Table::SamplerSecondCut => {
            assert_eq!(params.sampler_blocks(), 2);
            top_slot(params, params.sampler_input_piece() + 2)
        }
    }
}

/// The slot of the top state of `piece`: a cut of the challenge hash, its output, the
/// sampler's cut, or the sampler permutation's output.
fn top_slot(params: ChainParams, piece: usize) -> usize {
    assert!(piece < params.pieces());
    // The sampler input occupies one slot immediately after the challenge cuts.
    params.hash_blocks() + piece + usize::from(piece >= params.cuts())
}

/// Write the absorbed blocks and the sampler's input of `n` records, `n` not zero. Block 0
/// and the sampler's input are taken directly from the native inputs. Block `k > 0` is
/// input `k` with the output of permutation `k - 1` (odd cut `2 * k - 1`) removed.
///
/// The records are cut into tiles. A task writes one tile of every lane, lane after lane,
/// while the tile's input states stay in cache, so tasks write disjoint words and each
/// write is a short run of one lane.
pub(super) fn absorbed_blocks(
    params: ChainParams,
    absorbed: &mut [u64],
    sampler: &mut [u64],
    inputs: &[[u64; LANES]],
    cuts: &[u64],
    n: usize,
) {
    debug_assert_eq!(absorbed.len(), params.hash_blocks() * LANES * n);
    debug_assert_eq!(sampler.len(), LANES * n);
    debug_assert_eq!(cuts.len(), params.cuts() * LANES * n);
    // Every tile's part of every lane: the lanes of the blocks in table order, then the
    // lanes of the sampler's input.
    let mut tiles: Vec<Vec<&mut [u64]>> = (0..n.div_ceil(ABSORB_TILE))
        .map(|_| Vec::with_capacity((params.hash_blocks() + 1) * LANES))
        .collect();
    let lanes = absorbed.chunks_exact_mut(n);
    for column in lanes.chain(sampler.chunks_exact_mut(n)) {
        for (held, part) in tiles.iter_mut().zip(column.chunks_mut(ABSORB_TILE)) {
            held.push(part);
        }
    }
    tiles.into_par_iter().enumerate().for_each(|(i, held)| {
        let first = i * ABSORB_TILE;
        for (column, words) in held.into_iter().enumerate() {
            let (k, lane) = (column / LANES, column % LANES);
            let stride = params.permutations();
            let records = inputs[stride * first..].chunks_exact(stride);
            if k == 0 || k == params.hash_blocks() {
                for (word, record) in words.iter_mut().zip(records) {
                    *word = record[k][lane];
                }
            } else {
                let odd_cut = 2 * k - 1;
                let previous = &cuts[(odd_cut * LANES + lane) * n + first..];
                for ((word, record), &output) in words.iter_mut().zip(records).zip(previous) {
                    *word = record[k][lane] ^ output;
                }
            }
        }
    });
}

/// Prepared chain witness. Construct it before committing and sampling the instance point.
pub struct ChainWitness {
    pub(crate) shape: ChainShape,
    /// Block `b` of layer `step` is at word `(starts[step] + b) * BLOCK_LEN`.
    layers: Vec<u64>,
    starts: [usize; LAYERS + 1],
    /// Lane `l` of table slot `q` in record `t` is word `(q * LANES + l) * n + t`.
    tables: Vec<u64>,
}

impl ChainWitness {
    /// Run the selected permutations in record-major order from their native input states.
    /// Challenge blocks are derived from the XOR of consecutive edges. A continuation
    /// squeeze must start from the full preceding output. The verifier checks that seam
    /// through its bottom closing against the same cut used in the committed tops.
    ///
    /// # Errors
    /// A wrong input count returns [`ProveError::InputLength`] at ML-DSA-44 or
    /// [`ProveError::PermutationInputs`] at either wide set. Returns [`ProveError::Memory`]
    /// if the storage size exceeds the address-space bound.
    pub fn generate(shape: ChainShape, inputs: &[[u64; LANES]]) -> Result<Self, ProveError> {
        let n = shape.records();
        let params = shape.params();
        let permutations = params.permutations();
        let expected = permutations * n;
        if inputs.len() != expected {
            return Err(if params == ChainParams::ML_DSA_44 {
                ProveError::InputLength
            } else {
                ProveError::PermutationInputs {
                    expected,
                    actual: inputs.len(),
                }
            });
        }
        // A run is the records one sliced block holds: all of them below 512 records.
        let run_len = n.min(BLOCK);
        let runs = n / run_len;
        let run_words = run_len / 64;
        let mut starts = [0usize; LAYERS + 1];
        for step in 0..LAYERS {
            starts[step + 1] = starts[step] + shape.layer_blocks(step);
        }
        let len = starts[LAYERS]
            .checked_mul(BLOCK_LEN)
            .filter(|&len| len <= isize::MAX as usize / size_of::<u64>())
            .ok_or(ProveError::Memory)?;
        let mut layers = vec![0u64; len];
        let table_count = params.hash_blocks() + params.pieces() + 1;
        let mut tables = vec![0u64; table_count * LANES * n];
        let layers_ptr = SendPtr(layers.as_mut_ptr());
        let tables_ptr = SendPtr(tables.as_mut_ptr());
        (0..permutations * runs).into_par_iter().for_each_init(
            || (BlockScratch::new(), Vec::with_capacity(run_len)),
            |(scratch, run), task| {
                let (k, g) = (task / runs, task % runs);
                let first = g * run_len;
                run.clear();
                run.extend((0..run_len).map(|i| inputs[permutations * (first + i) + k]));
                run_block(
                    &run[..],
                    scratch,
                    |round, words: &[Word]| {
                        if round == 0 {
                            return;
                        }
                        let (piece, step) = scheduled_layer(params, k, round - 1);
                        let row = piece * n + first;
                        let base = (starts[step] + row / BLOCK) * BLOCK_LEN + (row % BLOCK) / 64;
                        for (j, word) in words.iter().enumerate() {
                            // SAFETY: each layer covers all active rows from its start.
                            // `piece < params.pieces()` and `first + run_len <= n` place
                            // the run within those rows.
                            // `run_len` divides 512, `n` and `first`, so the run starts at word
                            // `(row % BLOCK) / 64` of a position and its `run_words` words end
                            // within the position's eight; `j < BITS` keeps the position inside
                            // the block. Each (permutation, round) is one (piece, layer), and
                            // the runs of one permutation hold disjoint records, so no other
                            // task writes these words.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    word.as_ptr(),
                                    layers_ptr.add(base + j * BLOCK_WORDS),
                                    run_words,
                                );
                            }
                        }
                    },
                    |round, state: &[Word]| {
                        // The state after `round` rounds of permutation `k` is the top of a
                        // piece when the rounds done are a positive multiple of the layers. The
                        // input of a permutation is no top: it holds the absorbed block.
                        if round == 0 || !round.is_multiple_of(LAYERS) {
                            return;
                        }
                        let piece = (ROUNDS * k + round) / LAYERS - 1;
                        let at = top_slot(params, piece);
                        lanes_of(state, |lane, w, words| {
                            if 64 * w < run_len {
                                // SAFETY: `at < table_count` and each slot holds `LANES * n` words.
                                // `64 * w < run_len` and `run_len` is a multiple of 64, so the 64
                                // records from `first + 64 * w` end by `first + run_len <= n`.
                                // Each (permutation, round) is the top of one piece, and the runs
                                // of one permutation hold disjoint records, so tasks write
                                // disjoint words.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        words.as_ptr(),
                                        tables_ptr.add((at * LANES + lane) * n + first + 64 * w),
                                        64,
                                    );
                                }
                            }
                        });
                    },
                );
            },
        );
        // The absorbed blocks: each input with the previous permutation's output (the matching
        // odd cut in `tables`) removed.
        let blocks = params.hash_blocks() * LANES * n;
        let (absorbed, rest) = tables.split_at_mut(blocks);
        let (cuts, after_cuts) = rest.split_at_mut(params.cuts() * LANES * n);
        let sampler = &mut after_cuts[..LANES * n];
        absorbed_blocks(params, absorbed, sampler, inputs, cuts, n);
        Ok(Self {
            shape,
            layers,
            starts,
            tables,
        })
    }

    /// The validated batch shape.
    #[must_use]
    pub fn shape(&self) -> ChainShape {
        self.shape
    }

    /// The lanes of `table`: lane `l` of record `t` is word `l * records + t`, bit `z` of it
    /// being position `z + 64 * l` of the record's state.
    #[must_use]
    pub fn table(&self, table: Table) -> &[u64] {
        self.lanes(slot(self.shape.params(), table))
    }

    /// The lanes of the top state of an active `piece`, laid out as [`Self::table`]: a cut state of
    /// the challenge hash, its output, the sampler's cut state, or the sampler permutation's
    /// output.
    #[must_use]
    pub fn top(&self, piece: usize) -> &[u64] {
        self.lanes(top_slot(self.shape.params(), piece))
    }

    fn lanes(&self, slot: usize) -> &[u64] {
        let len = LANES * self.shape.records();
        &self.tables[slot * len..][..len]
    }

    /// The blocks layer `step` reads, in row order.
    pub(crate) fn layer_blocks(&self, step: usize) -> Vec<&[u64]> {
        (self.starts[step]..self.starts[step + 1])
            .map(|b| &self.layers[b * BLOCK_LEN..][..BLOCK_LEN])
            .collect()
    }

    /// Flip one bit of a stored boundary without changing the pre-chi states.
    #[cfg(test)]
    pub(super) fn flip_top_bit(&mut self, piece: usize, record: usize, lane: usize, bit: usize) {
        let slot = top_slot(self.shape.params(), piece);
        self.tables[(slot * LANES + lane) * self.shape.records() + record] ^= 1 << bit;
    }

    /// The words of the blocks of layer `step`, for a test that replaces them.
    #[cfg(test)]
    pub(crate) fn layer_words_mut(&mut self, step: usize) -> &mut [u64] {
        &mut self.layers[self.starts[step] * BLOCK_LEN..self.starts[step + 1] * BLOCK_LEN]
    }

    /// Every lane of the top state of `piece` as a word, at the record point whose equality
    /// table is `eq`.
    pub(crate) fn top_lanes(&self, piece: usize, eq: &[F]) -> [F; LANES] {
        let n = self.shape.records();
        assert_eq!(eq.len(), n);
        let lanes = self.top(piece);
        let values: Vec<F> = (0..LANES)
            .into_par_iter()
            .map(|lane| {
                lanes[lane * n..][..n]
                    .iter()
                    .zip(eq)
                    .fold(Unreduced::ZERO, |mut acc, (&word, &weight)| {
                        acc ^= F::new(word, 0).mul_unreduced(weight);
                        acc
                    })
                    .reduce()
            })
            .collect();
        values.try_into().expect("one value per lane")
    }

    /// Per instance `i` of a pack, the claim's weighted sum over packs, parts and positions:
    /// `sum_p eq(pack, p) * sum_parts scale * sum_j weights[j] * table(j; i + 16 p)`.
    ///
    /// Processes tiles of `PACK_TILE` packs (256 records) with `table` and `lane` outside the
    /// record loop so each 32 KiB lane subset-sum slice stays L1d-resident and each 2 KiB lane
    /// read is contiguous.
    pub(crate) fn per_instance(&self, pack: &[F], weights: &[F], parts: &[(Table, F)]) -> Vec<F> {
        let n = self.shape.records();
        let packs = eq_table(pack);
        assert_eq!(PACK * packs.len(), n);
        // A record's state meets the position weights a byte at a time.
        let sums = subset_sums(weights);
        let zero = || [Unreduced::ZERO; PACK];
        let folded = packs
            .par_chunks(PACK_TILE)
            .enumerate()
            .fold(zero, |mut acc, (tile_idx, tile_packs)| {
                let base_rec = tile_idx * PACK_TILE * PACK;
                let tile_recs = tile_packs.len() * PACK;
                let mut vals = [F::ZERO; PACK_TILE * PACK];
                for &(table, scale) in parts {
                    if scale == F::ZERO {
                        continue;
                    }
                    vals[..tile_recs].fill(F::ZERO);
                    let lanes = self.table(table);
                    for lane in 0..LANES {
                        let lane_slice =
                            &lanes[lane * n + base_rec..lane * n + base_rec + tile_recs];
                        let lane_sums: &[[F; 256]; 8] = sums[8 * lane..8 * lane + 8]
                            .try_into()
                            .expect("eight byte tables per lane");
                        add_lane_sums(&mut vals[..tile_recs], lane_slice, lane_sums);
                    }
                    let mut table_acc = [Unreduced::ZERO; PACK];
                    for (p_off, &weight) in tile_packs.iter().enumerate() {
                        let pack_vals = &vals[PACK * p_off..PACK * (p_off + 1)];
                        for (sum, &value) in table_acc.iter_mut().zip(pack_vals) {
                            *sum ^= weight.mul_unreduced(value);
                        }
                    }
                    for (sum, part) in acc.iter_mut().zip(table_acc) {
                        *sum ^= scale.mul_unreduced(part.reduce());
                    }
                }
                acc
            })
            .reduce(zero, |mut left, right| {
                for (sum, part) in left.iter_mut().zip(right) {
                    *sum ^= part;
                }
                left
            });
        folded.map(Unreduced::reduce).to_vec()
    }
}

/// Add one 64-bit lane's byte-table lookups into `vals` for a contiguous tile of records.
#[inline]
fn add_lane_sums(vals: &mut [F], lane_slice: &[u64], lane_sums: &[[F; 256]; 8]) {
    #[cfg(aarch64_neon_le)]
    {
        if std::arch::is_aarch64_feature_detected!("sha3") {
            // SAFETY: `sha3` was verified at runtime above.
            unsafe { add_lane_sums_sha3(vals, lane_slice, lane_sums) };
            return;
        }
    }
    add_lane_sums_portable(vals, lane_slice, lane_sums);
}

#[inline]
pub(super) fn add_lane_sums_portable(
    vals: &mut [F],
    lane_slice: &[u64],
    lane_sums: &[[F; 256]; 8],
) {
    for (dst, &word) in vals.iter_mut().zip(lane_slice) {
        if word == 0 {
            continue;
        }
        let b = word.to_le_bytes();
        *dst += lane_sums[0][usize::from(b[0])]
            + lane_sums[1][usize::from(b[1])]
            + lane_sums[2][usize::from(b[2])]
            + lane_sums[3][usize::from(b[3])]
            + lane_sums[4][usize::from(b[4])]
            + lane_sums[5][usize::from(b[5])]
            + lane_sums[6][usize::from(b[6])]
            + lane_sums[7][usize::from(b[7])];
    }
}

#[cfg(aarch64_neon_le)]
#[target_feature(enable = "sha3")]
#[inline]
pub(super) unsafe fn add_lane_sums_sha3(
    vals: &mut [F],
    lane_slice: &[u64],
    lane_sums: &[[F; 256]; 8],
) {
    use core::arch::aarch64::{uint64x2_t, veor3q_u64, vgetq_lane_u64, vld1q_u64};

    #[inline]
    fn to_vec(x: F) -> uint64x2_t {
        let limbs = x.limbs();
        // SAFETY: the target enables NEON and `limbs` holds two initialized `u64`s.
        unsafe { vld1q_u64(limbs.as_ptr()) }
    }

    for (dst, &word) in vals.iter_mut().zip(lane_slice) {
        if word == 0 {
            continue;
        }
        let b = word.to_le_bytes();
        let acc = to_vec(*dst);
        let s0 = to_vec(lane_sums[0][usize::from(b[0])]);
        let s1 = to_vec(lane_sums[1][usize::from(b[1])]);
        let s2 = to_vec(lane_sums[2][usize::from(b[2])]);
        let s3 = to_vec(lane_sums[3][usize::from(b[3])]);
        let s4 = to_vec(lane_sums[4][usize::from(b[4])]);
        let s5 = to_vec(lane_sums[5][usize::from(b[5])]);
        let s6 = to_vec(lane_sums[6][usize::from(b[6])]);
        let s7 = to_vec(lane_sums[7][usize::from(b[7])]);
        let t0 = veor3q_u64(acc, s0, s1);
        let t1 = veor3q_u64(s2, s3, s4);
        let t2 = veor3q_u64(s5, s6, s7);
        let out = veor3q_u64(t0, t1, t2);
        *dst = F::new(vgetq_lane_u64(out, 0), vgetq_lane_u64(out, 1));
    }
}

#[cfg(all(test, aarch64_neon_le))]
mod lane_sums_sha3_tests {
    use super::*;
    use crate::primitives::test_rng::Rng;

    #[test]
    fn add_lane_sums_sha3_matches_portable_on_random_and_edge_words() {
        let mut rng = Rng::new(0x1a4e_5a30);
        let weights = rng.ext_vec(64);
        let sums = subset_sums(&weights);
        let lane_sums: &[[F; 256]; 8] = sums[..8].try_into().unwrap();
        let mut lane_slice = vec![0u64, u64::MAX, 1, 0x0102_0304_0506_0708];
        for _ in 0..252 {
            lane_slice.push(rng.next_u64());
        }
        let init = rng.ext_vec(lane_slice.len());
        let mut expected = init.clone();
        add_lane_sums_portable(&mut expected, &lane_slice, lane_sums);
        if std::arch::is_aarch64_feature_detected!("sha3") {
            let mut got = init;
            // SAFETY: `sha3` was verified at runtime above.
            unsafe {
                add_lane_sums_sha3(&mut got, &lane_slice, lane_sums);
            }
            assert_eq!(got, expected, "add_lane_sums_sha3 mismatch");
        }
    }
}
