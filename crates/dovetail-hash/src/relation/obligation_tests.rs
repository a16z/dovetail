//! The four obligations the hash relation discharges for the chain reduction, as refusals.
//!
//! The chain returns claims; this relation ties them to the one committed source. Each test
//! here runs an honest control first, then a prover that departs from the statement in one
//! place and is honest everywhere else, so that the refusal comes from the check of the
//! obligation and from no earlier one:
//!
//! 1. idle piece slots carry no weight in the query of the tops;
//! 2. the top of a piece and the bottom of the next piece read one set of committed cells;
//! 3. the padding of the challenge hash is public, a whole block of it at ML-DSA-87;
//! 4. the sampler's input reads the committed challenge output, and the chain shape is the
//!    parameter set’s own.
//!
//! Offsets and counts the tests compare against are computed here from the figures of the
//! standard in `FIGURES`, not read from the layout under test.

use super::super::layout::InputTerms;
use super::super::testing::signed::{
    edges_of, inputs_of, signed_records, signed_source, source_of,
};
use super::super::testing::SET;
use super::super::{PreparedSource, RecordInput, W1_BYTES};
use super::*;
use dovetail_keccak_gkr::chain::reference::{permute, State};
use dovetail_keccak_gkr::chain::{
    ChainParams, ChainShape, ChainWitness, StateClaim, Table, TopClaim,
};
use dovetail_keccak_gkr::{TestChallenger, VerifierError};
use dovetail_mldsa::{bounded::PreparedRecord, ParameterSet};

/// What the verifier's replay of the chain reduction returns.
type Replayed = core::result::Result<ChainClaims, VerifierError>;

/// The figures of the selected set, written out from FIPS 204: bytes of the encoded high
/// bits (`k * 256 * bitlen / 8`), bytes of the challenge seed, and squeeze blocks the
/// sampler reads.
const FIGURES: (usize, usize, usize) = match SET {
    ParameterSet::MlDsa44 => (768, 32, 1),
    ParameterSet::MlDsa65 => (768, 48, 2),
    ParameterSet::MlDsa87 => (1024, 64, 2),
};
/// Bits of the SHAKE-256 rate and of a Keccak state.
const RATE: usize = 1088;
const STATE: usize = 1600;
/// Blocks the challenge hash absorbs: `mu`, the encoded high bits and at least six bits of
/// padding.
const HASH_BLOCKS: usize = (8 * (64 + FIGURES.0)) / RATE + 1;
const PARAMS: ChainParams = SELECTED.chain();

/// The claims in their bound order: the tops, one boundary per block after the first, the
/// bottoms.
const TOPS: usize = 0;
const LAST_BOUNDARY: usize = MAX_CLAIMS - 2;
const BOTTOMS: usize = MAX_CLAIMS - 1;
/// The record the dishonest provers alter.
const ALTERED: usize = 37;

/// First coordinate of the committed seed: after the encoded high bits and the final squeeze
/// block.
fn seed_start() -> usize {
    8 * FIGURES.0 + RATE
}

/// First coordinate of cut `cut` of the challenge hash.
fn cut_start(cut: usize) -> usize {
    seed_start() + 8 * FIGURES.1 + STATE * cut
}

/// First coordinate of cut `cut` of the sampler.
fn sampler_cut_start(cut: usize) -> usize {
    cut_start(2 * HASH_BLOCKS - 1) + STATE * cut
}

/// The committed top of every active piece in piece order, as its first coordinate and the
/// lanes it holds: the cuts of the challenge hash, the seed, the cuts of the sampler, the
/// final squeeze block.
fn active_tops() -> Vec<(usize, usize)> {
    let mut tops: Vec<(usize, usize)> = (0..2 * HASH_BLOCKS - 1)
        .map(|cut| (cut_start(cut), 25))
        .collect();
    tops.push((seed_start(), FIGURES.1 / 8));
    tops.extend((0..2 * FIGURES.2 - 1).map(|cut| (sampler_cut_start(cut), 25)));
    tops.push((8 * FIGURES.0, 17));
    tops
}

fn challenger() -> TestChallenger {
    TestChallenger::new(b"hash relation obligations")
}

fn fixed_owner(profile: Profile) -> BinarySourceOwner {
    BinarySourceOwner::new(&profile, vec![0x51; 48]).unwrap()
}

/// The record with its own `mu` and encoded high bits and with other permutation edges.
fn record_with(record: &PreparedRecord, edges: &[(State, State)]) -> RecordInput {
    let w1: [u8; W1_BYTES] = record.w1_encoded().try_into().unwrap();
    RecordInput::new(*record.mu(), w1, edges).unwrap()
}

/// The sampler's first input by the SHAKE-256 rule: the seed lanes of the challenge output,
/// the byte `0x1f` after them and the bit that ends the rate; zero capacity.
fn sampler_input(hash_output: &State) -> State {
    let lanes = FIGURES.1 / 8;
    let mut state = [0_u64; 25];
    state[..lanes].copy_from_slice(&hash_output[..lanes]);
    state[lanes] ^= 0x1f;
    state[16] ^= 0x80 << 56;
    state
}

/// Run the sampler again from its first input as it stands: every output, and every later
/// input as the whole output before it.
fn rerun_sampler(edges: &mut [(State, State)]) {
    for k in HASH_BLOCKS..edges.len() {
        if k > HASH_BLOCKS {
            edges[k].0 = edges[k - 1].1;
        }
        edges[k].1 = permute(&edges[k].0);
    }
}

/// Run the chain again from the input of the last challenge permutation as it stands.
fn rerun_from_last_absorb(edges: &mut [(State, State)]) {
    let last = HASH_BLOCKS - 1;
    edges[last].1 = permute(&edges[last].0);
    edges[HASH_BLOCKS].0 = sampler_input(&edges[last].1);
    rerun_sampler(edges);
}

fn xor_byte(state: &mut State, byte: usize, value: u8) {
    state[byte / 8] ^= u64::from(value) << (8 * (byte % 8));
}

fn byte_of(state: &State, byte: usize) -> u8 {
    (state[byte / 8] >> (8 * (byte % 8))) as u8
}

/// The lane the source holds at a lane-aligned coordinate of a record.
fn lane_word(source: &PreparedSource, row: usize, offset: usize) -> u64 {
    assert_eq!(offset % 64, 0, "lane-aligned coordinate");
    source.words()[row * SELECTED.words() + offset / 128].limbs()[offset / 64 % 2]
}

fn dot(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).fold(F::ZERO, |sum, (&a, &b)| sum + a * b)
}

/// The Boolean point of `value`, least significant coordinate first.
fn corner(value: usize, len: usize) -> Vec<F> {
    (0..len)
        .map(|j| F::new((value >> j & 1) as u64, 0))
        .collect()
}

fn point(len: usize, seed: u64) -> Vec<F> {
    (0..len)
        .map(|i| F::new(seed * 31 + i as u64 + 1, seed + 7))
        .collect()
}

/// The weights of the query of the tops at a piece point and a lane point, from
/// [`active_tops`] alone: bit `z` of committed lane `l` of active piece `m` weighs
/// `eq(piece, m) * eq(lane, l) * x^z`, and nothing else weighs anything.
fn expected_top_weights(piece: &[F], lane: &[F]) -> Vec<F> {
    let (pieces, lanes) = (query::eq_table(piece), query::eq_table(lane));
    let mut weights = vec![F::ZERO; SELECTED.bits()];
    for (&(base, held), &piece_weight) in active_tops().iter().zip(&pieces) {
        for (lane, &lane_weight) in lanes.iter().enumerate().take(held) {
            for z in 0..64 {
                weights[base + 64 * lane + z] = piece_weight * lane_weight * F::new(1 << z, 0);
            }
        }
    }
    weights
}

/// The prover's side up to the chain's claims, on a fresh transcript: the binding, the
/// instance point and the chain reduction. Returns the transcript as the chain left it.
fn chain_side(
    source: &PreparedSource,
    owner: &BinarySourceOwner,
) -> (TestChallenger, Vec<F>, ChainClaims) {
    let profile = *source.profile();
    let mut ch = challenger();
    bind(&mut ch, profile, owner, source.mus(), Inputs::Unbound);
    let instance = instance_point(&mut ch, profile);
    let (permutation, claims) = chain::prove_chain(&mut ch, source.witness(), &instance).unwrap();
    (ch, permutation, claims)
}

/// The verifier's replay of the chain reduction alone under `shape`, on a fresh transcript
/// with the relation's binding. Returns the transcript as the replay left it.
fn chain_replay(
    profile: Profile,
    owner: &BinarySourceOwner,
    mus: &[[u8; MU_BYTES]],
    shape: ChainShape,
    messages: &[F],
) -> (TestChallenger, Replayed) {
    let mut ch = challenger();
    bind(&mut ch, profile, owner, mus, Inputs::Unbound);
    let instance = instance_point(&mut ch, profile);
    let claims = chain::verify_chain(&mut ch, shape, &instance, messages);
    (ch, claims)
}

/// The source folded at the record point of every query.
fn folds(source: &PreparedSource, queries: &[Query]) -> Vec<Vec<F>> {
    let outers: Vec<&[F]> = queries.iter().map(|q| q.outer.as_slice()).collect();
    source.fold(&outers).unwrap()
}

/// The queries whose target the folded views miss.
fn missed(queries: &[Query], folded: &[Vec<F>]) -> Vec<usize> {
    queries
        .iter()
        .zip(folded)
        .enumerate()
        .filter(|(_, (query, cells))| dot(cells, &query.weights) != query.target)
        .map(|(index, _)| index)
        .collect()
}

/// The dense reduction's honest messages for the folded views as they are, with the
/// producer's guards off, after the chain messages `permutation`.
fn dense_side(
    ch: &mut TestChallenger,
    permutation: Vec<F>,
    queries: &[Query],
    folded: &[Vec<F>],
) -> HashProof {
    let (reduction, _) = reduce::prove_unguarded(queries, folded, ch).unwrap();
    HashProof {
        permutation,
        reduction,
    }
}

/// The honest control: the relation proves and verifies on this source.
fn accepted(source: &PreparedSource) -> HashProof {
    let profile = *source.profile();
    let owner = fixed_owner(profile);
    let (proof, claims) = prove(source, &owner, &mut challenger()).unwrap();
    let checked = verify(&profile, &owner, source.mus(), &proof, &mut challenger()).unwrap();
    assert_eq!(checked, claims);
    proof
}

/// A source whose chain is a true chain of permutations, so that the chain reduction
/// accepts it, and whose claims the committed cells and the public terms do not meet in
/// exactly the queries `expected`. The honest messages for that source are refused by the
/// final check of the dense reduction (`reduce::verify`, the comparison of the claim with the
/// combination of the declared source values), the only check that holds the chain's targets
/// against the source. No earlier check refuses: the shape and the lengths are those of the
/// profile, and the replay of the chain alone returns the prover's own claims.
fn refused_at_the_dense_reduction(source: &PreparedSource, expected: &[usize]) {
    let profile = *source.profile();
    let owner = fixed_owner(profile);
    let (mut ch, permutation, claims) = chain_side(source, &owner);
    let (_, replayed) = chain_replay(profile, &owner, source.mus(), profile.shape(), &permutation);
    assert_eq!(replayed.unwrap(), claims);
    let queries = build_queries(&claims, source.mus()).unwrap();
    let folded = folds(source, &queries);
    assert_eq!(missed(&queries, &folded), expected);
    // The producer's own guard names the same cause before any message is made.
    assert_eq!(
        prove(source, &owner, &mut challenger()).err(),
        Some(Error::TargetMismatch)
    );
    let proof = dense_side(&mut ch, permutation, &queries, &folded);
    assert_eq!(
        verify(&profile, &owner, source.mus(), &proof, &mut challenger()).err(),
        Some(Error::SourceValueMismatch)
    );
}

/// One position of a padded sponge input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Padded {
    /// Bit `i` of the public message representative.
    Mu(usize),
    /// The committed cell at this record coordinate.
    Wire(usize),
    One,
    Zero,
}

/// A byte-aligned message under SHAKE-256 by FIPS 202: the suffix `1111`, then `pad10*1` to
/// a multiple of the rate.
fn padded(message: Vec<Padded>) -> Vec<Padded> {
    let mut bits = message;
    bits.extend([Padded::One; 4]);
    bits.push(Padded::One);
    while bits.len() % RATE != RATE - 1 {
        bits.push(Padded::Zero);
    }
    bits.push(Padded::One);
    bits
}

/// The padded input of the challenge hash: `mu`, then the encoded high bits, which the
/// source holds from coordinate zero.
fn padded_challenge_input() -> Vec<Padded> {
    padded(
        (0..512)
            .map(Padded::Mu)
            .chain((0..8 * FIGURES.0).map(Padded::Wire))
            .collect(),
    )
}

/// The padded input of the sampler: the seed, which the source holds at [`seed_start`].
fn padded_sampler_input() -> Vec<Padded> {
    padded(
        (0..8 * FIGURES.1)
            .map(|bit| Padded::Wire(seed_start() + bit))
            .collect(),
    )
}

/// Position `bit` of the state that absorbs block `block` of a padded input: zero in the
/// capacity.
fn absorbed(bits: &[Padded], block: usize, bit: usize) -> Padded {
    if bit < RATE {
        bits[RATE * block + bit]
    } else {
        Padded::Zero
    }
}

fn terms_of(symbol: Padded) -> InputTerms {
    match symbol {
        Padded::Mu(bit) => InputTerms {
            wire: None,
            mu: Some(bit),
            constant: false,
        },
        Padded::Wire(cell) => InputTerms {
            wire: Some(cell),
            mu: None,
            constant: false,
        },
        Padded::One => InputTerms {
            wire: None,
            mu: None,
            constant: true,
        },
        Padded::Zero => InputTerms::default(),
    }
}

/// What a query on one absorbed block of no `mu` bit must be for position weights
/// `weights`: the weight of each committed cell, and the sum of the weights of the constant
/// ones, which moves to the target.
fn expected_block_query(block: &[Padded], weights: &[F]) -> (Vec<F>, F) {
    assert_eq!(block.len(), RATE);
    let mut cells = vec![F::ZERO; SELECTED.bits()];
    let mut public = F::ZERO;
    for (&symbol, &weight) in block.iter().zip(weights) {
        match symbol {
            Padded::Wire(cell) => cells[cell] += weight,
            Padded::One => public += weight,
            Padded::Zero => {}
            Padded::Mu(bit) => panic!("the block reads bit {bit} of mu"),
        }
    }
    (cells, public)
}

/// The query of a claim on one uncommitted table with distinct position weights, and those
/// weights.
fn table_query(table: Table) -> (Query, Vec<F>, F) {
    let weights: Vec<F> = (0..STATE).map(|j| F::new(j as u64 + 1, 0x51)).collect();
    let claim = StateClaim {
        record: Vec::new(),
        weights: weights.clone(),
        parts: vec![(table, F::ONE)],
        value: F::new(3, 4),
    };
    // Every bit of this representative is one: a block that read one would show it.
    let query = query::state_query(&claim, &[[0xff; MU_BYTES]]).unwrap();
    (query, weights, claim.value)
}

/// Deterministic input states of `records` records for any admitted shape: every absorbed
/// state and the sampler's first input are arbitrary, a continuation is the output before it.
fn any_inputs(params: ChainParams, records: usize) -> Vec<State> {
    let mut inputs: Vec<State> = Vec::with_capacity(params.permutations() * records);
    for record in 0..records {
        for k in 0..params.permutations() {
            let state = if k > params.hash_blocks() {
                permute(inputs.last().expect("the sampler's first input"))
            } else {
                std::array::from_fn(|lane| {
                    (record as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ ((25 * k + lane) as u64 + 1)
                            .wrapping_mul(0xbf58_476d_1ce4_e5b9)
                            .rotate_left(29)
                })
            };
            inputs.push(state);
        }
    }
    inputs
}

/// Obligation 1, structure. At the corner of every piece slot and every lane index the query
/// of the tops is the 64 word weights of that lane of that piece's committed top, as
/// [`active_tops`] lists them, and is zero when the slot is idle or the top does not hold the
/// lane. At a general point the weights are supported on the committed tops of the active
/// pieces alone, although the idle slots have equality weight at that point.
#[test]
fn idle_piece_slots_carry_no_weight_in_the_tops_query() {
    let tops = active_tops();
    let (pieces, idle) = match SET {
        ParameterSet::MlDsa44 => (16, 0),
        ParameterSet::MlDsa65 => (18, 14),
        ParameterSet::MlDsa87 => (22, 10),
    };
    assert_eq!((tops.len(), PARAMS.pieces()), (pieces, pieces));
    let (slots, vars) = (PARAMS.piece_slots(), PARAMS.piece_vars());
    assert_eq!((slots, slots - tops.len()), (1 << vars, idle));
    let empty = vec![F::ZERO; SELECTED.bits()];
    for slot in 0..slots {
        for lane in 0..32 {
            let claim = TopClaim {
                instance: Vec::new(),
                piece: corner(slot, vars),
                lane: corner(lane, 5),
                value: F::ZERO,
            };
            let query = query::top_query(&claim).unwrap();
            let expected = expected_top_weights(&claim.piece, &claim.lane);
            assert!(query.weights == expected, "slot {slot}, lane {lane}");
            let held = tops.get(slot).is_some_and(|&(_, held)| lane < held);
            assert_eq!(query.weights != empty, held, "slot {slot}, lane {lane}");
        }
    }

    let claim = TopClaim {
        instance: point(6, 5),
        piece: point(vars, 3),
        lane: point(5, 4),
        value: F::new(9, 9),
    };
    let query = query::top_query(&claim).unwrap();
    assert_eq!(
        query.weights,
        expected_top_weights(&claim.piece, &claim.lane)
    );
    assert_eq!((&query.outer, query.target), (&claim.instance, claim.value));
    let mut live = vec![false; SELECTED.bits()];
    for &(base, held) in &tops {
        live[base..base + 64 * held].fill(true);
    }
    for (bit, (&weight, &live)) in query.weights.iter().zip(&live).enumerate() {
        assert_eq!(weight != F::ZERO, live, "bit {bit}");
    }
    let idle_weight = query::eq_table(&claim.piece)[tops.len()..]
        .iter()
        .fold(F::ZERO, |sum, &weight| sum + weight);
    assert_eq!(idle_weight != F::ZERO, idle > 0);
}

/// The 128-aligned cells [`PreparedSource::flip_word`] can alter that a top and the next
/// bottom both read: one inside cut 3 of the challenge hash and, where the sampler squeezes
/// twice, the first capacity bit of the first squeeze output.
fn shared_cells() -> Vec<usize> {
    let cut = cut_start(3);
    let in_cut = cut.next_multiple_of(128) + 256;
    assert!(in_cut < cut + STATE);
    let capacity = (FIGURES.2 > 1).then(|| {
        let output = sampler_cut_start(1);
        let cell = (output + RATE).next_multiple_of(128);
        assert!(cell < output + STATE);
        cell
    });
    core::iter::once(in_cut).chain(capacity).collect()
}

/// Obligation 2. The top of a piece and the bottom of the next piece are functionals of the
/// same committed cells: both queries weigh the cell and no other query does. A second
/// source that differs from the committed one in that cell alone misses exactly those two
/// targets, and a prover that answers one of the two claims from the second source and
/// everything else from the first is refused by the final check of the dense reduction
/// (`reduce::verify`). No earlier check refuses: the chain messages are the honest ones and
/// the honest views give the honest proof.
#[test]
fn cells_of_a_cut_answered_from_a_second_source_in_one_claim_are_refused() {
    let mut source = signed_source(64, 67);
    let profile = *source.profile();
    let owner = fixed_owner(profile);
    let proof = accepted(&source);
    let (ch, permutation, claims) = chain_side(&source, &owner);
    let queries = build_queries(&claims, source.mus()).unwrap();
    let held = folds(&source, &queries);
    assert_eq!(missed(&queries, &held).len(), 0);
    let honest = dense_side(&mut ch.clone(), permutation.clone(), &queries, &held);
    assert_eq!(honest, proof);
    for cell in shared_cells() {
        for (index, query) in queries.iter().enumerate() {
            let reads = index == TOPS || index == BOTTOMS;
            assert_eq!(
                query.weights[cell] != F::ZERO,
                reads,
                "cell {cell}, query {index}"
            );
        }
        let word = ALTERED * SELECTED.words() + cell / 128;
        assert_eq!(cell % 128, 0);
        source.flip_word(word);
        let other = folds(&source, &queries);
        source.flip_word(word);
        assert_eq!(missed(&queries, &other), [TOPS, BOTTOMS], "cell {cell}");
        for substituted in [vec![TOPS], vec![BOTTOMS], vec![TOPS, BOTTOMS]] {
            let mut mixed = held.clone();
            for &index in &substituted {
                mixed[index].clone_from(&other[index]);
            }
            assert_eq!(missed(&queries, &mixed), substituted, "cell {cell}");
            let bad = dense_side(&mut ch.clone(), permutation.clone(), &queries, &mixed);
            assert_eq!(
                verify(&profile, &owner, source.mus(), &bad, &mut challenger()).err(),
                Some(Error::SourceValueMismatch),
                "cell {cell}, queries {substituted:?}"
            );
        }
    }
}

/// Obligation 3, structure. Every position of every absorbed block against the padded input
/// built by the rule of the standard: a `mu` bit, a committed bit of the encoded high bits, a
/// constant one of the padding, or nothing; nothing in the capacity. At ML-DSA-87 the last
/// block holds padding alone. The query of a claim on the last block puts the constants on
/// the target and weighs no cell the padding covers.
#[test]
fn padding_positions_are_public_constants_in_every_absorbed_block() {
    let bits = padded_challenge_input();
    assert_eq!(bits.len(), RATE * HASH_BLOCKS);
    assert_eq!(HASH_BLOCKS, PARAMS.hash_blocks());
    for block in 0..HASH_BLOCKS {
        for bit in 0..STATE {
            let expected = terms_of(absorbed(&bits, block, bit));
            assert_eq!(
                SELECTED.block_map(block, bit),
                expected,
                "block {block}, bit {bit}"
            );
        }
    }
    // The last block: the end of the encoded high bits, then the padding at fixed places.
    let last = &bits[RATE * (HASH_BLOCKS - 1)..];
    let message = if SET == ParameterSet::MlDsa87 { 0 } else { 128 };
    for (bit, &symbol) in last.iter().enumerate() {
        let expected = if bit < message {
            Padded::Wire(8 * FIGURES.0 - message + bit)
        } else if bit < message + 5 || bit == RATE - 1 {
            Padded::One
        } else {
            Padded::Zero
        };
        assert_eq!(symbol, expected, "bit {bit}");
    }

    let (query, weights, value) = table_query(Table::Block(HASH_BLOCKS - 1));
    let (cells, public) = expected_block_query(last, &weights);
    assert_eq!(query.weights, cells);
    assert_eq!(query.target, value + public);
    let ones = (message..message + 5).chain([RATE - 1]);
    assert_eq!(public, ones.fold(F::ZERO, |sum, bit| sum + weights[bit]));
    let read = query.weights.iter().filter(|&&w| w != F::ZERO).count();
    assert_eq!(read, message);
}

/// Obligation 3, refusal. One record runs the sponge of another padded last block: the
/// message with the byte `0xa5` appended, so the block holds that byte where the domain
/// byte stood and the domain byte after it. The chain from there on is recomputed and the
/// source commits its states, so the chain reduction accepts. The verifier's query of the
/// last boundary holds the constants of the padding it knows, and the dense reduction's
/// final check refuses. The same for a last block with one bit set in the capacity.
#[test]
fn a_sponge_of_another_padded_last_block_is_refused() {
    let records = signed_records(SET, 64, 71);
    let honest = inputs_of(&records);
    accepted(&source_of(&honest));
    let edges = edges_of(&records[ALTERED]);
    // The helpers recompute the native record exactly.
    let mut again = edges.clone();
    rerun_from_last_absorb(&mut again);
    assert_eq!(again, edges);
    // The honest last block from the place of its domain byte on: that byte, zeros, the
    // last byte of the rate, zero capacity.
    let last = HASH_BLOCKS - 1;
    let at = (64 + FIGURES.0) % 136;
    let block: State = std::array::from_fn(|lane| edges[last].0[lane] ^ edges[last - 1].1[lane]);
    for byte in at..200 {
        let expected = if byte == at {
            0x1f
        } else if byte == 135 {
            0x80
        } else {
            0
        };
        assert_eq!(byte_of(&block, byte), expected, "byte {byte}");
    }
    for in_capacity in [false, true] {
        let mut edges = edges.clone();
        if in_capacity {
            edges[last].0[20] ^= 1 << 9;
        } else {
            xor_byte(&mut edges[last].0, at, 0x1f ^ 0xa5);
            xor_byte(&mut edges[last].0, at + 1, 0x1f);
        }
        rerun_from_last_absorb(&mut edges);
        let mut inputs = honest.clone();
        inputs[ALTERED] = record_with(&records[ALTERED], &edges);
        refused_at_the_dense_reduction(&source_of(&inputs), &[LAST_BOUNDARY]);
    }
}

/// Obligation 4, addresses. The sampler's input is the seed under public padding with zero
/// capacity, and the cells a claim on it weighs are exactly the cells the top of the last
/// piece of the challenge hash holds: the committed seed lanes of the challenge output.
#[test]
fn the_sampler_input_reads_the_cells_of_the_committed_challenge_output() {
    let bits = padded_sampler_input();
    assert_eq!(bits.len(), RATE);
    for bit in 0..STATE {
        let expected = terms_of(absorbed(&bits, 0, bit));
        assert_eq!(SELECTED.sampler_input_map(bit), expected, "bit {bit}");
    }
    let (query, weights, value) = table_query(Table::SamplerInput);
    let (cells, public) = expected_block_query(&bits, &weights);
    assert_eq!(query.weights, cells);
    assert_eq!(query.target, value + public);

    let seed = seed_start()..seed_start() + 8 * FIGURES.1;
    let mut held = vec![false; SELECTED.bits()];
    let piece = 2 * HASH_BLOCKS - 1;
    assert_eq!(active_tops()[piece], (seed.start, FIGURES.1 / 8));
    for lane in 0..32 {
        let claim = TopClaim {
            instance: Vec::new(),
            piece: corner(piece, PARAMS.piece_vars()),
            lane: corner(lane, 5),
            value: F::ZERO,
        };
        let top = query::top_query(&claim).unwrap();
        for (cell, &weight) in held.iter_mut().zip(&top.weights) {
            *cell |= weight != F::ZERO;
        }
    }
    for (bit, (&top, &input)) in held.iter().zip(&query.weights).enumerate() {
        assert_eq!(top, seed.contains(&bit), "bit {bit}");
        assert_eq!(input != F::ZERO, seed.contains(&bit), "bit {bit}");
    }
}

/// Obligation 4, refusal. One record runs its sampler from a seed that differs from the
/// committed challenge output in one bit; the sampler is recomputed from there and the source
/// commits its states, so the chain reduction accepts. The claim on the sampler's input is
/// part of the last boundary's claim; its query reads the committed challenge output, and the
/// dense reduction's final check refuses.
#[test]
fn a_sampler_run_from_another_seed_is_refused() {
    let records = signed_records(SET, 64, 73);
    let honest = inputs_of(&records);
    accepted(&source_of(&honest));
    let seed_lanes = FIGURES.1 / 8;
    for (lane, bit) in [(0, 5), (seed_lanes - 1, 63)] {
        let mut edges = edges_of(&records[ALTERED]);
        let output = edges[HASH_BLOCKS - 1].1;
        assert_eq!(edges[HASH_BLOCKS].0, sampler_input(&output));
        edges[HASH_BLOCKS].0[lane] ^= 1 << bit;
        rerun_sampler(&mut edges);
        let mut inputs = honest.clone();
        inputs[ALTERED] = record_with(&records[ALTERED], &edges);
        let source = source_of(&inputs);
        // The committed seed is still the challenge output.
        for (index, &word) in output.iter().enumerate().take(seed_lanes) {
            assert_eq!(lane_word(&source, ALTERED, seed_start() + 64 * index), word);
        }
        refused_at_the_dense_reduction(&source, &[LAST_BOUNDARY]);
    }
}

/// Obligation 4, parameters. The profile's chain shape is the selected set's at every record
/// count and nothing else builds a profile. A valid chain reduction of another admitted
/// shape, made on the relation's own binding, is refused: by its message count
/// (`HashProof::check_lengths`) as it is, and, cut or filled to the expected count, by the
/// first layer's product check of the chain (`VerifierError::KeccakProduct`).
#[test]
fn a_chain_of_another_admitted_shape_is_refused() {
    let selected = match SET {
        ParameterSet::MlDsa44 => ChainParams::ML_DSA_44,
        ParameterSet::MlDsa65 => ChainParams::ML_DSA_65,
        ParameterSet::MlDsa87 => ChainParams::ML_DSA_87,
    };
    assert_eq!(PARAMS, selected);
    assert_eq!(
        PARAMS,
        ChainParams::new(HASH_BLOCKS, FIGURES.2, FIGURES.1 / 8)
    );
    assert_eq!(W1_BYTES, FIGURES.0);
    for log in [6, 10, 15] {
        let shape = Profile::new(1 << log).unwrap().shape();
        assert_eq!(shape, ChainShape::with_params(log, selected).unwrap());
    }

    let profile = Profile::new(64).unwrap();
    let owner = fixed_owner(profile);
    let mus = vec![[0x5a; MU_BYTES]; 64];
    let lengths = HashProof::lengths(&profile);
    assert_eq!(lengths[0], profile.shape().proof_len());
    let sets = [
        ChainParams::ML_DSA_44,
        ChainParams::ML_DSA_65,
        ChainParams::ML_DSA_87,
    ];
    for other in sets.into_iter().filter(|&other| other != selected) {
        let shape = ChainShape::with_params(6, other).unwrap();
        let witness = ChainWitness::generate(shape, &any_inputs(other, 64)).unwrap();
        let mut ch = challenger();
        bind(&mut ch, profile, &owner, &mus, Inputs::Unbound);
        let instance = instance_point(&mut ch, profile);
        let (messages, claims) = chain::prove_chain(&mut ch, &witness, &instance).unwrap();
        // The control: under its own shape the reduction is accepted.
        let (_, own) = chain_replay(profile, &owner, &mus, shape, &messages);
        assert_eq!(own.unwrap(), claims);
        let (_, crossed) = chain_replay(profile, &owner, &mus, profile.shape(), &messages);
        assert_eq!(crossed.err(), Some(VerifierError::KeccakProduct));

        assert_ne!(messages.len(), lengths[0]);
        let mut proof = HashProof {
            permutation: messages,
            reduction: vec![F::ZERO; lengths[1]],
        };
        assert_eq!(
            verify(&profile, &owner, &mus, &proof, &mut challenger()).err(),
            Some(Error::ProofLength)
        );
        proof.permutation.resize(lengths[0], F::ZERO);
        assert_eq!(
            verify(&profile, &owner, &mus, &proof, &mut challenger()).err(),
            Some(Error::Permutation)
        );
    }
}

/// The relation at `records` signed records: the proof has the profile's lengths, the
/// verifier returns the prover's claims, every claim is true of the packed source, and a
/// changed top value and a changed declared source value are refused at this size.
fn complete_at(records: usize, seed: u8) {
    let source = signed_source(records, seed);
    let profile = *source.profile();
    let owner = fixed_owner(profile);
    let (proof, claims) = prove(&source, &owner, &mut challenger()).unwrap();
    let checked = verify(&profile, &owner, source.mus(), &proof, &mut challenger()).unwrap();
    assert_eq!(checked, claims, "{records} records");
    assert_eq!(
        [proof.permutation.len(), proof.reduction.len()],
        HashProof::lengths(&profile)
    );
    assert_eq!(claims.claims().len(), MAX_CLAIMS);
    let points: Vec<Vec<F>> = claims
        .claims()
        .iter()
        .map(|claim| claim.bit_point().unwrap())
        .collect();
    let inner = SELECTED.log_bits();
    let outers: Vec<&[F]> = points.iter().map(|point| &point[inner..]).collect();
    let folded = source.fold(&outers).unwrap();
    for ((claim, point), cells) in claims.claims().iter().zip(&points).zip(&folded) {
        assert_eq!(point.len(), profile.log_bits());
        let value = dot(cells, &query::eq_table(&point[..inner]));
        assert_eq!(value, claim.value(), "{:?}", claim.id());
    }

    let mut bad = proof.clone();
    bad.permutation[PARAMS.free_lanes()] += F::ONE;
    assert_eq!(
        verify(&profile, &owner, source.mus(), &bad, &mut challenger()).err(),
        Some(Error::Permutation)
    );
    let mut bad = proof;
    *bad.reduction.last_mut().unwrap() += F::ONE;
    assert_eq!(
        verify(&profile, &owner, source.mus(), &bad, &mut challenger()).err(),
        Some(Error::SourceValueMismatch)
    );
}

/// At 128 records the rows of a layer end inside a kernel block at both wide sets.
#[test]
fn the_relation_is_complete_at_128_records() {
    complete_at(128, 41);
}

/// At 512 records a kernel block is one piece and the idle slots are whole absent blocks.
#[test]
fn the_relation_is_complete_at_512_records() {
    complete_at(512, 42);
}

#[test]
fn the_relation_is_complete_at_1024_records() {
    complete_at(1024, 43);
}

super::super::super::wide_tests! { mod wide_tests; }
