//! Native sponge edges and direct evaluation of the obligations returned by the verifier.

use dovetail_keccak::trace::Shake256Trace;

use super::reference::{permute, round, State};
use super::slow::eq_all;
use super::{
    prove_chain, verify_chain, ChainClaims, ChainParams, ChainShape, ChainWitness, StateClaim,
    Table, TopClaim, LAYERS, RATE_LANES,
};
use crate::tests::{Record, RecordingChallenger, TranscriptEvent};
use crate::transcript::test_challenger::TestChallenger;
use crate::witness::{BLOCK, BLOCK_LEN};
use crate::{Challenger, ProveError, ShapeError, VerifierError, F};

const RATE: usize = 136;

struct NativeRecord {
    inputs: Vec<State>,
    blocks: Vec<State>,
    tops: Vec<State>,
    seed_lanes: usize,
}

impl NativeRecord {
    fn new(record: usize, message_len: usize, seed_bytes: usize, output_bytes: usize) -> Self {
        let message: Vec<u8> = (0..message_len)
            .map(|byte| (byte * 37 + record * 59 + (byte >> 3) * record) as u8)
            .collect();
        let challenge = Shake256Trace::new(&[&message], seed_bytes);
        let sampler = Shake256Trace::new(&[challenge.output()], output_bytes);
        // Construct challenge blocks from the message bytes independently of the state XORs.
        let mut padded = message;
        padded.push(0x1f);
        padded.resize(padded.len().next_multiple_of(RATE), 0);
        *padded.last_mut().unwrap() |= 0x80;
        let blocks: Vec<State> = padded
            .as_chunks::<RATE>()
            .0
            .iter()
            .map(|block| {
                let mut state = [0; 25];
                for (lane, bytes) in state.iter_mut().zip(block.as_chunks::<8>().0) {
                    *lane = u64::from_le_bytes(*bytes);
                }
                state
            })
            .collect();
        assert_eq!(blocks.len(), challenge.permutations().len());

        let mut tops = Vec::new();
        let mut inputs = Vec::new();
        for edge in challenge
            .permutations()
            .iter()
            .chain(sampler.permutations())
        {
            inputs.push(edge.input);
            tops.push((0..12).fold(edge.input, |state, r| round(&state, r)));
            tops.push(edge.output);
        }
        let mut stream = Vec::new();
        for edge in sampler.permutations() {
            for lane in &edge.output[..RATE_LANES] {
                stream.extend_from_slice(&lane.to_le_bytes());
            }
        }
        assert_eq!(stream, sampler.output());
        for pair in sampler.permutations().windows(2) {
            assert_eq!(pair[1].input, pair[0].output);
            assert!(pair[1].input[RATE_LANES..].iter().any(|&word| word != 0));
        }

        Self {
            inputs,
            blocks,
            tops,
            seed_lanes: seed_bytes / 8,
        }
    }

    fn state(&self, table: Table) -> &State {
        let first_sampler = 2 * self.blocks.len();
        match table {
            Table::Block(k) => &self.blocks[k],
            Table::Cut(k) => &self.tops[k],
            Table::SamplerInput => &self.inputs[self.blocks.len()],
            Table::SamplerCut => &self.tops[first_sampler],
            Table::SamplerContinuation => &self.tops[first_sampler + 1],
            Table::SamplerSecondCut => &self.tops[first_sampler + 2],
        }
    }

    fn committed(&self, piece: usize) -> usize {
        if piece + 1 == 2 * self.blocks.len() {
            self.seed_lanes
        } else if piece + 1 == self.tops.len() {
            RATE_LANES
        } else {
            25
        }
    }
}

fn top_value(records: &[NativeRecord], top: &TopClaim) -> F {
    let pieces = eq_all(&top.piece);
    let lanes = eq_all(&top.lane);
    let mut value = F::ZERO;
    for (row, record_weight) in records.iter().zip(eq_all(&top.instance)) {
        for (piece, words) in row.tops.iter().enumerate() {
            for (&word, &lane_weight) in words[..row.committed(piece)].iter().zip(&lanes) {
                value += record_weight * pieces[piece] * lane_weight * F::new(word, 0);
            }
        }
    }
    value
}

fn check_state(records: &[NativeRecord], claim: &StateClaim) {
    let mut value = F::ZERO;
    for (row, record_weight) in records.iter().zip(eq_all(&claim.record)) {
        for &(table, scale) in &claim.parts {
            let state = row.state(table);
            let inner: F = claim
                .weights
                .iter()
                .enumerate()
                .filter(|&(bit, _)| state[bit / 64] >> (bit % 64) & 1 != 0)
                .map(|(_, &weight)| weight)
                .sum();
            value += record_weight * scale * inner;
        }
    }
    assert_eq!(value, claim.value);
}

fn check_boundaries(records: &[NativeRecord], witness: &ChainWitness, claims: &ChainClaims) {
    let hash_blocks = records[0].blocks.len();
    let names = |claim: &StateClaim| {
        claim
            .parts
            .iter()
            .map(|&(table, _)| table)
            .collect::<Vec<_>>()
    };
    assert_eq!(claims.boundaries.len(), hash_blocks - 1);
    for (k, claim) in (1..hash_blocks).zip(&claims.boundaries) {
        let mut expected = vec![Table::Block(k)];
        if k + 1 == hash_blocks {
            expected.push(Table::SamplerInput);
        }
        assert_eq!(names(claim), expected);
    }
    let mut bottoms = vec![Table::Block(0)];
    bottoms.extend((0..2 * hash_blocks - 1).map(Table::Cut));
    bottoms.push(Table::SamplerCut);
    if records[0].inputs.len() == hash_blocks + 2 {
        bottoms.extend([Table::SamplerContinuation, Table::SamplerSecondCut]);
    }
    assert_eq!(names(&claims.bottoms), bottoms);

    assert_eq!(top_value(records, &claims.tops), claims.tops.value);
    for claim in claims.boundaries.iter().chain([&claims.bottoms]) {
        check_state(records, claim);
        for &(table, _) in &claim.parts {
            let stored = witness.table(table);
            for (idx, row) in records.iter().enumerate() {
                for (lane, &word) in row.state(table).iter().enumerate() {
                    assert_eq!(stored[lane * records.len() + idx], word);
                }
            }
        }
    }
    for (idx, row) in records.iter().enumerate() {
        for (piece, state) in row.tops.iter().enumerate() {
            for (lane, &word) in state.iter().enumerate() {
                assert_eq!(witness.top(piece)[lane * records.len() + idx], word);
            }
        }
    }
}

fn native_chain(params: ChainParams, message_len: usize, seed_bytes: usize, output_bytes: usize) {
    let shape = ChainShape::with_params(6, params).unwrap();
    let records: Vec<_> = (0..shape.records())
        .map(|record| NativeRecord::new(record, message_len, seed_bytes, output_bytes))
        .collect();
    let inputs: Vec<_> = records
        .iter()
        .flat_map(|row| &row.inputs)
        .copied()
        .collect();
    let mut witness = ChainWitness::generate(shape, &inputs).unwrap();
    let mut base = TestChallenger::new(b"native-chain-test");
    let instance: Vec<_> = (0..shape.n_log()).map(|_| base.sample()).collect();
    let mut prover = Record {
        inner: base.clone(),
        samples: Vec::new(),
    };
    let (proof, expected) = prove_chain(&mut prover, &witness, &instance).unwrap();
    let mut verifier = base.clone();
    let claims = verify_chain(&mut verifier, shape, &instance, &proof).unwrap();
    assert_eq!(claims, expected);
    assert_eq!(proof.len(), shape.proof_len());
    assert_eq!(prover.inner.sample(), verifier.sample());
    check_boundaries(&records, &witness, &claims);

    let (length_offset, draw_offset) = match seed_bytes {
        32 => (1095, 193),
        48 => (1117, 206),
        64 => (1135, 214),
        _ => unreachable!("one of the three seed lengths"),
    };
    assert_eq!(proof.len(), length_offset + 24 * shape.n_log());
    assert_eq!(prover.samples.len(), draw_offset + 12 * shape.n_log());
    assert_eq!(
        ChainShape::with_params(15, params).unwrap().proof_len(),
        length_offset + 24 * 15
    );

    // Each malformed witness goes through the ordinary observing transcript on both peers.
    let reject = |bad: &ChainWitness, error| {
        let (proof, _) = prove_chain(&mut base.clone(), bad, &instance).unwrap();
        assert_eq!(
            verify_chain(&mut base.clone(), shape, &instance, &proof).err(),
            Some(error)
        );
    };
    witness.flip_top_bit(1, 3, 4, 11);
    reject(&witness, VerifierError::KeccakProduct);
    witness.flip_top_bit(1, 3, 4, 11);

    let mut fresh = records[0].tops[2 * params.hash_blocks() + 1];
    fresh[RATE_LANES..].fill(0);
    wrong_absorb_count(shape, &records, inputs.len(), &base, &instance, &proof);
    if params.sampler_blocks() == 2 {
        // At 64 records the first idle piece shares a block with active pieces. Insert
        // a nonzero pre-chi state at position zero in the first backwards layer.
        let row = params.pieces() * shape.records();
        let at = row / BLOCK * BLOCK_LEN + (row % BLOCK) / 64;
        for step in 0..LAYERS {
            assert_eq!(witness.layer_words_mut(step)[at], 0);
        }
        witness.layer_words_mut(0)[at] ^= 1;
        reject(&witness, VerifierError::KeccakProduct);

        let mut broken = inputs;
        broken[params.hash_blocks() + 1] = fresh;
        let broken = ChainWitness::generate(shape, &broken).unwrap();
        reject(&broken, VerifierError::KeccakChainClosing);
    } else {
        // An attempted extra top lane in the 44 cube shifts the start of the first layer.
        let mut extra = proof;
        extra.insert(params.free_lanes(), F::ONE);
        assert_eq!(
            verify_chain(&mut base.clone(), shape, &instance, &extra).err(),
            Some(VerifierError::KeccakProduct)
        );
        let mut extra = inputs;
        extra.insert(params.permutations(), fresh);
        assert!(matches!(
            ChainWitness::generate(shape, &extra),
            Err(ProveError::InputLength)
        ));
        // Substitute the output of that extra permutation for the sole committed stream.
        let mut substituted = records;
        *substituted[0].tops.last_mut().unwrap() = permute(&fresh);
        assert_ne!(top_value(&substituted, &claims.tops), claims.tops.value);
    }
}

fn wrong_absorb_count(
    shape: ChainShape,
    records: &[NativeRecord],
    expected: usize,
    base: &TestChallenger,
    instance: &[F],
    proof: &[F],
) {
    let params = shape.params();
    // Drop the last challenge absorb per record and preserve every sampler edge.
    let short: Vec<_> = records
        .iter()
        .flat_map(|row| {
            let last = row.blocks.len() - 1;
            row.inputs[..last].iter().chain(&row.inputs[last + 1..])
        })
        .copied()
        .collect();
    let count_error = if params == ChainParams::ML_DSA_44 {
        ProveError::InputLength
    } else {
        ProveError::PermutationInputs {
            expected,
            actual: short.len(),
        }
    };
    assert_eq!(
        ChainWitness::generate(shape, &short).err(),
        Some(count_error)
    );
    let wrong = ChainParams::new(
        params.hash_blocks() - 1,
        params.sampler_blocks(),
        params.seed_lanes(),
    );
    assert_eq!(
        ChainShape::with_params(6, wrong),
        Err(ShapeError::ChainParams)
    );

    // Replay an actual proof at an admitted schedule with a different absorb count.
    let other = if params.hash_blocks() == 7 {
        ChainParams::ML_DSA_87
    } else {
        ChainParams::ML_DSA_65
    };
    let crossed = ChainShape::with_params(shape.n_log(), other).unwrap();
    assert_eq!(
        verify_chain(&mut base.clone(), crossed, instance, proof).err(),
        Some(VerifierError::KeccakProduct)
    );
}

#[test]
fn wide_shape_transcript_prefix() {
    use TranscriptEvent::{Label, Observe};

    for (params, absorbs, lanes) in [
        (ChainParams::ML_DSA_65, 7, 6),
        (ChainParams::ML_DSA_87, 9, 8),
    ] {
        let mut ch = RecordingChallenger {
            inner: TestChallenger::new(b"wide-prefix"),
            events: Vec::new(),
        };
        super::bind(&mut ch, ChainShape::with_params(6, params).unwrap());
        let mut expected = vec![Label(b"dovetail/keccak-gkr/wide-chain/v1".to_vec())];
        expected.extend(
            [6_u128, 12, 32, absorbs, 2, lanes]
                .into_iter()
                .map(|value| Observe(F::from(value))),
        );
        assert_eq!(ch.events, expected);
    }
}

#[test]
fn mldsa44_native_chain() {
    native_chain(ChainParams::ML_DSA_44, 832, 32, RATE);
}

#[test]
fn mldsa65_native_chain() {
    native_chain(ChainParams::ML_DSA_65, 832, 48, 2 * RATE);
}

#[test]
fn mldsa87_native_chain() {
    native_chain(ChainParams::ML_DSA_87, 1088, 64, 2 * RATE);
}
