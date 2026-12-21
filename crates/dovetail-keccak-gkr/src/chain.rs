//! A record's challenge hash and sampler sponge reduced together in twelve backwards layers.
//!
//! [`ChainShape::new`] selects ML-DSA-44. [`ChainShape::with_params`] also admits 65 and 87.
//! Each permutation occupies two consecutive pieces. Layer `step` of active piece `m` undoes
//! global round `12 * m + 11 - step`. The piece coordinate has 16 slots at 44 and 32 at the
//! wide sets. Unused slots have fixed zero tops, bottoms and round constants.
//!
//! A pack holds sixteen records. A layer point indexes a pack followed by a piece. The
//! verifier returns a [`TopClaim`] on committed lanes, one [`StateClaim`] per challenge absorb
//! after the first, and a final [`StateClaim`] on the bottoms. The caller must discharge every
//! claim against the corresponding source. The first wide squeeze output is a full cut state
//! and feeds the second sampler permutation directly.
//!
//! # Transcript order
//!
//! Two orderings carry the soundness argument of this reduction:
//!
//! 1. the lane values of the uncommitted top lanes are observed before the piece and lane
//!    coordinates are drawn;
//! 2. the top value is observed before the first layer starts, and every boundary value
//!    before the first closing starts.
//!
//! Both follow from reading every message through the observing transcript at the place the
//! verifier below reads it.
//!
//! # Classed draws
//!
//! The instance point is the caller's. The piece coordinates are plain draws. The first lane
//! coordinate has the class [`Draw::LaneStart`] and the other lane coordinates are plain, so
//! a caller's work step stands between the piece coordinates and the lane coordinates.
//! Every other challenge is drawn with its class: a layer's product point, its equality and
//! local rounds and its batching scalar through the shared layer step, and the four instance
//! rounds of each closing as [`Draw::SlotRound`].

use crate::{
    error::ShapeError,
    keccak::{BITS, LANES, LANE_VARS, LOCAL_VARS, RC, ROUNDS},
    primitives::{
        field::F,
        multilinear::{eq_table, multilinear_eval},
    },
    transcript::{require, sumcheck, Draw, RoundForm, Transcript},
    verify::{verify_layer, Claim},
    Challenger, VerifierError,
};

#[cfg(feature = "prover")]
mod prover;
#[cfg(any(test, feature = "test-hooks"))]
pub mod reference;
#[cfg(feature = "prover")]
#[allow(unsafe_code)] // Disjoint writes of the sliced layer storage.
mod witness;

#[cfg(all(test, feature = "prover"))]
mod native_tests;
#[cfg(all(test, feature = "prover"))]
mod slow;
#[cfg(all(test, feature = "prover"))]
mod tests;

#[cfg(feature = "prover")]
pub use prover::prove_chain;
#[cfg(feature = "prover")]
pub use witness::ChainWitness;

/// Backwards layers of the reduction: the rounds of a piece.
pub const LAYERS: usize = 12;
/// ML-DSA-44 permutations per record. The constants below describe the original 44 schedule.
pub const PERMUTATIONS: usize = 8;
/// Pieces of the challenge hash, 12 rounds each: two to a permutation.
pub const HASH_PIECES: usize = 14;
/// The piece of rounds 0 to 11 of the sampler permutation. Its bottom is the sampler's input
/// and its top the sampler's cut state.
pub const SAMPLER_INPUT_PIECE: usize = 14;
/// The piece of rounds 12 to 23 of the sampler permutation. Its bottom is the sampler's cut
/// state and its top the permutation's output.
pub const SAMPLER_OUTPUT_PIECE: usize = 15;
/// Pieces that hold data: every value of the piece index.
pub const PIECES: usize = 16;
/// Coordinates of the piece index.
pub const PIECE_VARS: usize = 4;
/// Cut states of the challenge hash: the tops of pieces 0 to 12 and the bottoms of pieces 1
/// to 13.
pub const CUTS: usize = 13;
/// Committed lanes of the challenge hash's output state: the seed.
pub const SEED_LANES: usize = 4;
/// Committed lanes of the sampler permutation's output state: the squeeze block.
pub const STREAM_LANES: usize = 17;
/// Top lanes that are not committed; the prover sends their evaluations first.
pub const FREE_LANES: usize = 2 * LANES - SEED_LANES - STREAM_LANES;
/// Sponge boundary messages, all after the last layer: one per block absorbed after the first.
pub const BOUNDARIES: usize = 6;
/// Coordinates of an instance within a pack.
const INSTANCE_VARS: usize = 4;
/// Field elements one closing writes: two per instance round, then the target.
const CLOSING_LEN: usize = 2 * INSTANCE_VARS + 1;

const _: () = assert!(HASH_PIECES * LAYERS == (PERMUTATIONS - 1) * ROUNDS);
const _: () = assert!(PIECES <= 1 << PIECE_VARS && PIECES * LAYERS == PERMUTATIONS * ROUNDS);
const _: () = assert!(SAMPLER_INPUT_PIECE == HASH_PIECES && SAMPLER_OUTPUT_PIECE + 1 == PIECES);
const _: () = assert!(FREE_LANES == 29 && CUTS + 1 == HASH_PIECES);
// A permutation is two pieces, so every sponge boundary is the bottom of a piece.
const _: () = assert!(ROUNDS == 2 * LAYERS && BOUNDARIES == PERMUTATIONS - 2);

/// This label separates the ML-DSA-44 chain from the wide chains.
/// Both sides absorb it before the batch dimension, layer count and number of piece slots.
const DOMAIN: &[u8] = b"dovetail/keccak-gkr/chain/v1";

/// Validated record count of the chain reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainShape {
    /// `log2` of the number of records.
    n_log: usize,
    params: ChainParams,
}

impl ChainShape {
    /// Smallest batch dimension: 64 records, a complete sliced word per position per piece.
    pub const MIN_LOG_RECORDS: usize = 6;
    /// Largest batch dimension: 65,536 records.
    pub const MAX_LOG_RECORDS: usize = 16;

    /// Validate a record count of `2^log_records` for ML-DSA-44.
    ///
    /// # Errors
    /// Returns [`ShapeError::ChainRecords`] outside
    /// [`Self::MIN_LOG_RECORDS`]..=[`Self::MAX_LOG_RECORDS`].
    pub fn new(log_records: usize) -> Result<Self, ShapeError> {
        Self::with_params(log_records, ChainParams::ML_DSA_44)
    }

    /// Validate the batch dimension and trusted ML-DSA chain parameters.
    ///
    /// # Errors
    /// Returns [`ShapeError::ChainRecords`] for an unsupported record count or
    /// [`ShapeError::ChainParams`] for a triple outside the three ML-DSA schedules.
    pub fn with_params(log_records: usize, params: ChainParams) -> Result<Self, ShapeError> {
        if !(Self::MIN_LOG_RECORDS..=Self::MAX_LOG_RECORDS).contains(&log_records) {
            return Err(ShapeError::ChainRecords);
        }
        if !matches!(
            params,
            ChainParams::ML_DSA_44 | ChainParams::ML_DSA_65 | ChainParams::ML_DSA_87
        ) {
            return Err(ShapeError::ChainParams);
        }
        Ok(Self {
            n_log: log_records,
            params,
        })
    }

    /// The admitted chain schedule.
    #[must_use]
    pub fn params(self) -> ChainParams {
        self.params
    }

    /// The base-two logarithm of the record count.
    #[must_use]
    pub fn n_log(&self) -> usize {
        self.n_log
    }

    /// Records in the batch.
    #[must_use]
    pub fn records(&self) -> usize {
        1 << self.n_log
    }

    /// Variables of a pack index: the record index without its low four bits.
    pub(crate) fn pack_vars(self) -> usize {
        self.n_log - INSTANCE_VARS
    }

    /// Variables the layer sumcheck binds: a pack, then a piece.
    pub(crate) fn y_vars(self) -> usize {
        self.pack_vars() + self.params.piece_vars()
    }

    fn layer_len(self) -> usize {
        47 + 2 * self.y_vars() + 3 * LOCAL_VARS + 3
    }

    /// Exact number of field elements in a complete reduction proof.
    #[must_use]
    pub fn proof_len(&self) -> usize {
        let boundaries = self.params.boundaries();
        self.params.free_lanes()
            + 1
            + LAYERS * self.layer_len()
            + boundaries
            + (boundaries + 1) * CLOSING_LEN
    }

    /// Kernel blocks covering the active row prefix, including a partial last block.
    #[cfg(feature = "prover")]
    pub(crate) fn layer_blocks(self, step: usize) -> usize {
        assert!(step < LAYERS);
        (self.params.pieces() * self.records()).div_ceil(crate::witness::BLOCK)
    }
}

/// The ML-DSA-44 round that layer `step` of `piece` undoes, as `(permutation, round)`,
/// or `None` past the sixteen pieces or the 12 layers. The round is global round
/// `12 piece + 11 - step` of the eight permutations, the sampler's being the last.
#[must_use]
pub fn scheduled_round(piece: usize, step: usize) -> Option<(usize, usize)> {
    if piece >= PIECES || step >= LAYERS {
        return None;
    }
    let global = LAYERS * piece + LAYERS - 1 - step;
    Some((global / ROUNDS, global % ROUNDS))
}

/// The piece and layer that undo round `round` of permutation `permutation`: the inverse of
/// [`ChainParams::scheduled_round`].
#[cfg(feature = "prover")]
fn scheduled_layer(params: ChainParams, permutation: usize, round: usize) -> (usize, usize) {
    assert!(permutation < params.permutations() && round < ROUNDS);
    let global = ROUNDS * permutation + round;
    let piece = global / LAYERS;
    (piece, LAYERS * piece + LAYERS - 1 - global)
}

/// The ML-DSA-44 pieces that reach a challenge sponge boundary once layer `step` is done,
/// in piece order, each as `(piece, permutation)`: the layer undid round 0 of `permutation`,
/// one after the first, so the state it leaves is the previous permutation's output with
/// block `permutation` absorbed. All six fall after the last layer, in which the sampler's
/// first piece reaches its input.
#[must_use = "every boundary is a side claim the reduction makes"]
pub fn boundaries_after(step: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..HASH_PIECES).filter_map(move |piece| match scheduled_round(piece, step) {
        Some((permutation, 0)) if permutation > 0 => Some((piece, permutation)),
        _ => None,
    })
}

/// The `(piece, lane)` pairs of the top lanes that are not committed, in message order.
fn free_top_lanes(params: ChainParams) -> impl Iterator<Item = (usize, usize)> {
    (0..params.pieces()).flat_map(move |piece| {
        (params.committed_top_lanes(piece)..LANES).map(move |lane| (piece, lane))
    })
}

/// A table of one 1,600-bit state per record that a returned claim speaks of. Position
/// `z + 64 * lane` of a state is bit `z` of its lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    /// The block absorbed before challenge permutation `k`: the input of
    /// permutation 0, or the input of permutation `k` with the output of the one before
    /// removed. An honest block is zero outside the rate.
    Block(usize),
    /// Challenge cut `c`: the state after global round `12 c + 11` of the challenge hash,
    /// which is round `12 c + 11 - 24 k` of permutation `k = c / 2`. An even cut is the state
    /// before round 12 of permutation `k`. An odd cut is the output of permutation `k`, before
    /// block `k + 1` is absorbed.
    Cut(usize),
    /// The input state of the sampler permutation: the seed, then public padding.
    SamplerInput,
    /// Sampler cut zero, the state before round 12 of the first sampler permutation.
    SamplerCut,
    /// The full output of sampler permutation zero, also the input of permutation one.
    SamplerContinuation,
    /// The full state after twelve rounds of sampler permutation one.
    SamplerSecondCut,
}

/// The claim on the committed top lanes, at one point of (record, piece, lane) with every
/// lane read as a word:
///
/// ```text
/// value = sum over pieces m, committed lanes l of the top of m, records t of
///     eq(piece, m) * eq(lane, l) * eq(instance, t) * word(lane l of the top of m in t)
/// ```
///
/// [`ChainParams::committed_top_lanes`] gives each piece's committed prefix. Every cut
/// contributes 25 lanes, the hash output contributes the seed and the final sampler output
/// contributes 17 lanes. A word is `sum_z x^z * bit_z` in the field's polynomial basis.
#[must_use = "authenticate every claim against the commitment before accepting"]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopClaim {
    /// LSB-first record point: the caller's instance point.
    pub instance: Vec<F>,
    /// LSB-first piece coordinates (four at ML-DSA-44, five at the wide sets).
    pub piece: Vec<F>,
    /// The five LSB-first lane coordinates.
    pub lane: Vec<F>,
    /// The claimed value.
    pub value: F,
}

/// A linear claim on whole states at one record point:
///
/// ```text
/// value = sum over records t, parts (table, scale), positions j < 1600 of
///     eq(record, t) * scale * weights[j] * table(j; t)
/// ```
#[must_use = "authenticate every claim against the commitment before accepting"]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateClaim {
    /// LSB-first record point.
    pub record: Vec<F>,
    /// The weight of each of the 1,600 positions, shared by the parts.
    pub weights: Vec<F>,
    /// The tables the claim sums over, each with its scale.
    pub parts: Vec<(Table, F)>,
    /// The claimed value.
    pub value: F,
}

/// The obligations a successful chain reduction leaves. Discharge all of them against the
/// commitment; public parts of a block or of the sampler's input move to the target side.
#[must_use = "authenticate every claim against the commitment before accepting"]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainClaims {
    /// The committed top lanes of the active pieces.
    pub tops: TopClaim,
    /// One claim per challenge boundary in block order. The last includes the sampler input.
    pub boundaries: Vec<StateClaim>,
    /// Remaining bottoms in piece order: block 0, then every hash cut and every sampler cut.
    pub bottoms: StateClaim,
}

/// A claim whose instance weights are still the sixteen of a pack.
pub(crate) struct Pending {
    pub(crate) value: F,
    pub(crate) mu: Vec<F>,
    pub(crate) pack: Vec<F>,
    pub(crate) weights: Vec<F>,
    pub(crate) parts: Vec<(Table, F)>,
}

/// The parts of the side claim made when `crossing` absorbs block `permutation`, and the
/// factor its value leaves the running claim with. The claim of the last block also takes the
/// sampler's input, the bottom of the sampler's first piece, and the two piece weights are
/// inside that one claim.
fn boundary_parts(
    params: ChainParams,
    crossing: usize,
    permutation: usize,
    pieces: &[F],
) -> (Vec<(Table, F)>, F) {
    if permutation + 1 == params.hash_blocks() {
        (
            vec![
                (Table::Block(permutation), pieces[crossing]),
                (Table::SamplerInput, pieces[params.sampler_input_piece()]),
            ],
            F::ONE,
        )
    } else {
        (vec![(Table::Block(permutation), F::ONE)], pieces[crossing])
    }
}

/// The parts of the claim the boundaries leave of the last layer's: each challenge-hash
/// piece's bottom without its absorbed block, followed by every sampler cut,
/// each at its piece weight. The bottom of the sampler's first piece has left with the last
/// boundary claim.
fn bottom_parts(params: ChainParams, pieces: &[F]) -> Vec<(Table, F)> {
    pieces
        .iter()
        .enumerate()
        .filter_map(|(piece, &weight)| {
            let table = match params.piece_bottom(piece)? {
                PieceBottom::InitialBlock => Table::Block(0),
                PieceBottom::HashCut { cut, .. } => Table::Cut(cut),
                PieceBottom::SamplerInput => return None,
                PieceBottom::SamplerCut { cut: 0, .. } => Table::SamplerCut,
                PieceBottom::SamplerCut { cut: 1, .. } => Table::SamplerContinuation,
                PieceBottom::SamplerCut { cut: 2, .. } => Table::SamplerSecondCut,
                PieceBottom::SamplerCut { .. } => unreachable!("shape admits at most two squeezes"),
            };
            Some((table, weight))
        })
        .collect()
}

/// Bind the shape before the reduction's first message.
pub(crate) fn bind(ch: &mut dyn Challenger, shape: ChainShape) {
    let params = shape.params;
    if params == ChainParams::ML_DSA_44 {
        ch.observe_label(DOMAIN);
    } else {
        ch.observe_label(b"dovetail/keccak-gkr/wide-chain/v1");
    }
    ch.observe(F::from(shape.n_log() as u128));
    ch.observe(F::from(LAYERS as u128));
    ch.observe(F::from(params.piece_slots() as u128));
    if params != ChainParams::ML_DSA_44 {
        ch.observe(F::from(params.hash_blocks() as u128));
        ch.observe(F::from(params.sampler_blocks() as u128));
        ch.observe(F::from(params.seed_lanes() as u128));
    }
}

/// Reduce the sixteen instance weights of a pending claim to a point, and read its target.
fn close(transcript: &mut Transcript, claim: Pending) -> Result<StateClaim, VerifierError> {
    let (low, value) = sumcheck(
        transcript,
        claim.value,
        3,
        &[RoundForm::Plain; INSTANCE_VARS],
        Draw::SlotRound,
    )?;
    let target = transcript.next_scalar()?;
    require(
        multilinear_eval(&claim.mu, &low)? * target == value,
        VerifierError::KeccakChainClosing,
    )?;
    Ok(StateClaim {
        record: [&low[..], &claim.pack[..]].concat(),
        weights: claim.weights,
        parts: claim.parts,
        value: target,
    })
}

/// Verify the complete chain reduction message stream and return its obligations.
///
/// Bind the commitment and the public statement first, then sample `instance` from this
/// challenger (or bind an externally sampled uniform point). This function binds the shape.
///
/// # Errors
/// Returns a typed error for a wrong point length, truncated or trailing messages, or a
/// failed algebraic check.
pub fn verify_chain(
    ch: &mut dyn Challenger,
    shape: ChainShape,
    instance: &[F],
    messages: &[F],
) -> Result<ChainClaims, VerifierError> {
    require(instance.len() == shape.n_log(), VerifierError::Shape)?;
    bind(ch, shape);
    let params = shape.params;
    let pack_vars = shape.pack_vars();
    let mut stream = Transcript::new(ch, messages);
    let transcript = &mut stream;

    // Order condition 1: every uncommitted lane value is observed before the piece and lane draws.
    let free = transcript.next_scalars(params.free_lanes())?;
    let piece = transcript.samples(params.piece_vars());
    let lane = transcript.lane_point(LANE_VARS);
    // Order condition 2: the top value is observed before the first layer.
    let top = transcript.next_scalar()?;
    let (pieces, lanes) = (eq_table(&piece), eq_table(&lane));
    let mut value = top;
    for (&sent, (m, l)) in free.iter().zip(free_top_lanes(params)) {
        value += pieces[m] * lanes[l] * sent;
    }
    // The first claim combines the top lanes as words: bit z of a word weighs x^z.
    let mut claim = Claim {
        value,
        mu: eq_table(&instance[..INSTANCE_VARS]),
        point: [&instance[INSTANCE_VARS..], &piece[..]].concat(),
        weights: (0..BITS)
            .map(|j| lanes[j / 64] * F::new(1 << (j % 64), 0))
            .collect(),
    };

    let mut pending = Vec::with_capacity(params.boundaries() + 1);
    for step in 0..LAYERS {
        // The padded suffix has zero input, zero iota and consequently zero output.
        let constants: Vec<u64> = (0..params.piece_slots())
            .map(|m| {
                params
                    .scheduled_round(m, step)
                    .map_or(0, |(_, round)| RC[round])
            })
            .collect();
        claim = verify_layer(transcript, pack_vars, &constants, &claim)?;
        // Order condition 2: the boundary values are read here, after the last layer and
        // before the closings.
        for (crossing, permutation) in params.boundaries_after(step) {
            let side = transcript.next_scalar()?;
            let pieces = eq_table(&claim.point[pack_vars..]);
            let (parts, factor) = boundary_parts(params, crossing, permutation, &pieces);
            claim.value += factor * side;
            pending.push(Pending {
                value: side,
                mu: claim.mu.clone(),
                pack: claim.point[..pack_vars].to_vec(),
                weights: claim.weights.clone(),
                parts,
            });
        }
    }
    let Claim {
        value,
        mu,
        point,
        weights,
    } = claim;
    pending.push(Pending {
        value,
        mu,
        pack: point[..pack_vars].to_vec(),
        weights,
        parts: bottom_parts(params, &eq_table(&point[pack_vars..])),
    });

    // Closings, after the layers: the boundaries in block order, then the bottoms.
    let mut closed = Vec::with_capacity(params.boundaries() + 1);
    for claim in pending {
        closed.push(close(transcript, claim)?);
    }
    stream.finish()?;
    let bottoms = closed.pop().expect("the bottoms claim is closed last");
    Ok(ChainClaims {
        tops: TopClaim {
            instance: instance.to_vec(),
            piece,
            lane,
            value: top,
        },
        boundaries: closed,
        bottoms,
    })
}

/// SHAKE-256 rate lanes per sponge block (1,088 bits = 17 lanes of 64 bits).
pub const RATE_LANES: usize = 17;

/// Pure chain counts for a challenge-hash sponge followed by a sampler sponge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainParams {
    hash_blocks: usize,
    sampler_blocks: usize,
    seed_lanes: usize,
}

impl ChainParams {
    /// Seven challenge absorbs, one sampler output block and a 32-byte seed.
    pub const ML_DSA_44: Self = Self::new(7, 1, 4);
    /// Seven challenge absorbs, two sampler output blocks and a 48-byte seed.
    pub const ML_DSA_65: Self = Self::new(7, 2, 6);
    /// Nine challenge absorbs, two sampler output blocks and a 64-byte seed.
    pub const ML_DSA_87: Self = Self::new(9, 2, 8);

    /// Construct chain counts from the absorbing blocks of the challenge hash,
    /// the squeeze blocks of the sampler (one absorbing permutation plus any
    /// continuation squeeze permutations), and the seed lanes carried from the
    /// challenge hash into the sampler (strictly below [`RATE_LANES`] so the
    /// single-absorb sampler permutation retains room for SHAKE-256 padding).
    #[inline]
    #[must_use]
    pub const fn new(hash_blocks: usize, sampler_blocks: usize, seed_lanes: usize) -> Self {
        assert!(hash_blocks > 0, "challenge hash needs at least one block");
        assert!(sampler_blocks > 0, "sampler needs at least one block");
        assert!(seed_lanes > 0, "seed needs at least one lane");
        assert!(
            seed_lanes < RATE_LANES,
            "seed lanes must be strictly below sponge rate"
        );
        Self {
            hash_blocks,
            sampler_blocks,
            seed_lanes,
        }
    }

    /// Total Keccak permutations per record: challenge hash plus sampler.
    #[inline]
    #[must_use]
    pub const fn permutations(self) -> usize {
        self.hash_blocks + self.sampler_blocks
    }

    /// Committed lanes of the challenge hash output state: the seed.
    #[inline]
    #[must_use]
    pub const fn seed_lanes(self) -> usize {
        self.seed_lanes
    }

    /// Sponge absorption boundaries of the challenge hash after block 0.
    #[inline]
    #[must_use]
    pub const fn boundaries(self) -> usize {
        self.hash_blocks - 1
    }
}

/// Total 64-bit lanes of one `Keccak-f[1600]` state.
pub const STATE_LANES: usize = LANES;
/// Number of 12-round pieces per 24-round `Keccak-f[1600]` permutation.
const PIECES_PER_PERMUTATION: usize = ROUNDS / LAYERS;

/// Bottom state of an active 12-round piece before its first undone round.
///
/// Inactive padding slots (`piece_slot >= pieces`) return `None` from
/// [`ChainParams::piece_bottom`] and receive weight zero in the verifier's bottoms
/// and boundary claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceBottom {
    /// Initial challenge-hash input block (piece `0`, permutation `0`, rounds `0..12`).
    InitialBlock,
    /// Challenge-hash cut before any absorption at the sponge boundary.
    HashCut {
        /// Challenge-hash cut index (`piece_slot - 1`).
        cut: usize,
    },
    /// Input state of sampler permutation `0` (piece `sampler_input_piece`): committed
    /// seed and SHAKE-256 padding.
    SamplerInput,
    /// Full 25-lane sampler cut `cut` (`0..sampler_cuts`), with no absorbed block.
    ///
    /// Covers both mid-permutation pieces (`cut = 2 * j`, second half of sampler
    /// permutation `j`) and continuation squeeze starts (`cut = 2 * j - 1`, first piece
    /// of sampler permutation `j >= 1`, whose bottom is the full 25-lane output of
    /// sampler permutation `j - 1`, capacity lanes included).
    SamplerCut {
        /// Sampler cut index (`piece_slot - sampler_input_piece - 1`).
        cut: usize,
    },
}

impl ChainParams {
    /// Absorbing blocks (and permutations) of the challenge hash.
    #[inline]
    #[must_use]
    pub const fn hash_blocks(self) -> usize {
        self.hash_blocks
    }

    /// Squeeze blocks (and permutations) of the `SampleInBall` sponge.
    #[inline]
    #[must_use]
    pub const fn sampler_blocks(self) -> usize {
        self.sampler_blocks
    }

    /// Pieces of the challenge hash, 12 rounds each: two per permutation.
    #[inline]
    #[must_use]
    pub const fn hash_pieces(self) -> usize {
        PIECES_PER_PERMUTATION * self.hash_blocks
    }

    /// Pieces of the sampler sponge, 12 rounds each: two per permutation.
    #[inline]
    #[must_use]
    pub const fn sampler_pieces(self) -> usize {
        PIECES_PER_PERMUTATION * self.sampler_blocks
    }

    /// First piece of the sampler: rounds 0 to 11 of its absorbing permutation.
    #[inline]
    #[must_use]
    pub const fn sampler_input_piece(self) -> usize {
        self.hash_pieces()
    }

    /// Last piece of the sampler: rounds 12 to 23 of its final squeeze permutation.
    #[inline]
    #[must_use]
    pub const fn sampler_output_piece(self) -> usize {
        self.pieces() - 1
    }

    /// Active 12-round pieces across the challenge hash and the sampler.
    #[inline]
    #[must_use]
    pub const fn pieces(self) -> usize {
        PIECES_PER_PERMUTATION * self.permutations()
    }

    /// Coordinates of the piece index: smallest `k` with `2^k >= pieces`.
    #[inline]
    #[must_use]
    pub const fn piece_vars(self) -> usize {
        (self.pieces() - 1).bit_width() as usize
    }

    /// Total piece slots in the padded `2^piece_vars` cube (`pieces + inactive_pieces`).
    #[inline]
    #[must_use]
    pub const fn piece_slots(self) -> usize {
        1usize << self.piece_vars()
    }

    /// Trailing zero-padded piece slots in the `2^piece_vars` cube.
    ///
    /// Inactive slots receive round constant zero, have their top lanes fixed to zero
    /// by the verifier (neither committed nor sent as free lanes), and receive weight
    /// zero in the verifier's bottoms and boundary parts.
    #[inline]
    #[must_use]
    pub const fn inactive_pieces(self) -> usize {
        self.piece_slots() - self.pieces()
    }

    /// Cut states of the challenge hash: tops of pieces `0..hash_pieces - 1`.
    #[inline]
    #[must_use]
    pub const fn cuts(self) -> usize {
        self.hash_pieces() - 1
    }

    /// Internal cut states of the sampler: tops of pieces `sampler_input_piece..sampler_output_piece`.
    ///
    /// When `sampler_blocks > 1`, odd sampler cut `2 * j + 1` is the full 25-lane
    /// output state of sampler permutation `j`, carrying squeeze block `j` in its
    /// first `RATE_LANES` lanes and feeding permutation `j + 1` with no absorbed block.
    #[inline]
    #[must_use]
    pub const fn sampler_cuts(self) -> usize {
        self.sampler_pieces() - 1
    }

    /// Total sampler output stream lanes across all squeeze blocks (`sampler_blocks * RATE_LANES`).
    #[inline]
    #[must_use]
    pub const fn stream_lanes(self) -> usize {
        self.sampler_blocks * RATE_LANES
    }

    /// Uncommitted top lanes across all active pieces: the non-seed lanes of the
    /// challenge-hash output plus the capacity lanes of the final sampler output.
    #[inline]
    #[must_use]
    pub const fn free_lanes(self) -> usize {
        (LANES - self.seed_lanes) + (LANES - RATE_LANES)
    }

    /// Committed top lanes of active piece `piece_idx`, or zero for inactive slots.
    #[inline]
    #[must_use]
    pub const fn committed_top_lanes(self, piece_idx: usize) -> usize {
        if piece_idx < self.cuts() {
            LANES
        } else if piece_idx + 1 == self.hash_pieces() {
            self.seed_lanes
        } else if piece_idx >= self.sampler_input_piece() && piece_idx < self.sampler_output_piece()
        {
            LANES
        } else if piece_idx == self.sampler_output_piece() {
            RATE_LANES
        } else {
            0
        }
    }

    /// The `(permutation, round)` undone by layer `step` of piece `piece_idx`, or
    /// `None` outside the active pieces or layers.
    #[inline]
    #[must_use]
    pub const fn scheduled_round(self, piece_idx: usize, step: usize) -> Option<(usize, usize)> {
        if piece_idx >= self.pieces() || step >= LAYERS {
            return None;
        }
        let global = LAYERS * piece_idx + LAYERS - 1 - step;
        Some((global / ROUNDS, global % ROUNDS))
    }

    /// Challenge-hash block index absorbed when piece `piece_idx` finishes layer `step`,
    /// or `None` when that layer does not cross a challenge-hash sponge boundary.
    ///
    /// Sampler continuation permutations absorb no input block and produce no boundary.
    #[inline]
    #[must_use]
    pub const fn boundary_after(self, piece_idx: usize, step: usize) -> Option<usize> {
        if piece_idx >= self.hash_pieces() {
            return None;
        }
        match self.scheduled_round(piece_idx, step) {
            Some((permutation, 0)) if permutation > 0 => Some(permutation),
            _ => None,
        }
    }

    fn boundaries_after(self, step: usize) -> impl Iterator<Item = (usize, usize)> {
        (0..self.hash_pieces()).filter_map(move |piece| {
            self.boundary_after(piece, step)
                .map(|permutation| (piece, permutation))
        })
    }

    /// Bottom state of piece slot `piece_slot < piece_slots`, or `None` for inactive slots.
    ///
    /// For `sampler_blocks > 1`, the first piece of sampler permutation `j >= 1`
    /// (`piece_slot = sampler_input_piece + 2 * j`) returns
    /// `Some(PieceBottom::SamplerCut { cut: 2 * j - 1 })`:
    /// its bottom is the full 25-lane output of sampler permutation `j - 1` (capacity
    /// lanes included) with no absorbed block.
    ///
    /// # Panics
    /// Panics when `piece_slot >= piece_slots`.
    #[inline]
    #[must_use]
    pub const fn piece_bottom(self, piece_slot: usize) -> Option<PieceBottom> {
        assert!(
            piece_slot < self.piece_slots(),
            "piece slot out of padded cube"
        );
        if piece_slot >= self.pieces() {
            return None;
        }
        if piece_slot == 0 {
            Some(PieceBottom::InitialBlock)
        } else if piece_slot < self.hash_pieces() {
            let cut = piece_slot - 1;
            Some(PieceBottom::HashCut { cut })
        } else if piece_slot == self.sampler_input_piece() {
            Some(PieceBottom::SamplerInput)
        } else {
            let cut = piece_slot - self.sampler_input_piece() - 1;
            Some(PieceBottom::SamplerCut { cut })
        }
    }
}

const _: () = {
    let active = ChainParams::new(7, 1, 4);
    assert!(active.hash_blocks() == 7);
    assert!(active.sampler_blocks() == 1);
    assert!(active.permutations() == PERMUTATIONS);
    assert!(active.hash_pieces() == HASH_PIECES);
    assert!(active.sampler_pieces() == 2);
    assert!(active.sampler_input_piece() == SAMPLER_INPUT_PIECE);
    assert!(active.sampler_output_piece() == SAMPLER_OUTPUT_PIECE);
    assert!(active.pieces() == PIECES);
    assert!(active.piece_vars() == PIECE_VARS);
    assert!(active.inactive_pieces() == 0);
    assert!(active.cuts() == CUTS);
    assert!(active.sampler_cuts() == 1);
    assert!(active.seed_lanes() == SEED_LANES);
    assert!(active.stream_lanes() == STREAM_LANES);
    assert!(active.free_lanes() == FREE_LANES);
    assert!(active.boundaries() == BOUNDARIES);
};

#[cfg(test)]
mod schedule_tests;
