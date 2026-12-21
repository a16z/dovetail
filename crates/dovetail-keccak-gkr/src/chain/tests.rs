//! Tests of the chain shape against the reference chain and the slow prover.

use super::reference::{self, Chain, State};
use super::slow::{self, Order, Tables};
use super::*;
use crate::primitives::test_rng::Rng;
use crate::tests::{Record, RecordingChallenger, Replay, TranscriptEvent, ZeroFirst};
use crate::transcript::test_challenger::TestChallenger;

mod offsets;
use offsets::Offsets;

/// The sampler's padding as the caller's layout fixes it: ones at bits 256 to 260 and 1087.
fn pad() -> State {
    let mut pad = [0u64; 25];
    pad[4] = 0x1f;
    pad[16] = 1 << 63;
    pad
}

/// Random records: seven blocks with a random rate and a zero capacity, chained.
fn chains(n: usize, seed: u64) -> Vec<Chain> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let blocks: [State; 7] = std::array::from_fn(|_| {
                std::array::from_fn(|lane| if lane < 17 { rng.next_u64() } else { 0 })
            });
            Chain::run(&blocks, SEED_LANES, &pad())
        })
        .collect()
}

struct Setup {
    chains: Vec<Chain>,
    shape: ChainShape,
    witness: ChainWitness,
    instance: Vec<F>,
    /// The transcript after the instance point, where prover and verifier start.
    base: TestChallenger,
}

fn setup(n: usize, seed: u64) -> Setup {
    let chains = chains(n, seed);
    let shape = ChainShape::new(n.ilog2() as usize).unwrap();
    let inputs: Vec<State> = chains.iter().flat_map(|chain| chain.inputs).collect();
    let witness = ChainWitness::generate(shape, &inputs).unwrap();
    // The seed stands for the caller's commitment and statement.
    let mut base = TestChallenger::new(b"chain-test");
    base.observe(F::from(u128::from(seed)));
    let instance = (0..shape.n_log()).map(|_| base.sample()).collect();
    Setup {
        chains,
        shape,
        witness,
        instance,
        base,
    }
}

#[test]
fn the_reduction_is_complete_against_the_reference_chain() {
    // 64 records put eight pieces in one kernel block, 256 two pieces, 512 one; 1,024 has
    // two blocks to a piece.
    for (n, seed) in [(64, 1), (128, 2), (256, 3), (512, 4), (1024, 5)] {
        let s = setup(n, seed);
        let mut pc = s.base.clone();
        let (messages, expected) = prove_chain(&mut pc, &s.witness, &s.instance).unwrap();
        assert_eq!(messages.len(), s.shape.proof_len(), "{n} records");
        let mut vc = s.base.clone();
        let claims = verify_chain(&mut vc, s.shape, &s.instance, &messages).unwrap();
        assert_eq!(claims, expected, "{n} records");
        assert_eq!(pc.sample(), vc.sample(), "{n} records");
        assert_eq!(claims.boundaries.len(), BOUNDARIES);
        // Every returned claim is true of the chain computed from the standard.
        assert_eq!(
            Tables::of(&s.chains).holding(&claims),
            vec![true; BOUNDARIES + 2],
            "{n} records"
        );
    }
}

#[test]
fn a_zero_instance_point_is_complete() {
    let mut s = setup(64, 6);
    s.instance.fill(F::ZERO);
    let (messages, _) = prove_chain(&mut s.base.clone(), &s.witness, &s.instance).unwrap();
    let claims = verify_chain(&mut s.base.clone(), s.shape, &s.instance, &messages).unwrap();
    assert_eq!(
        Tables::of(&s.chains).holding(&claims),
        vec![true; BOUNDARIES + 2]
    );
}

#[test]
fn the_witness_holds_the_reference_states() {
    for (n, seed) in [(64, 11), (256, 12), (1024, 13)] {
        let s = setup(n, seed);
        let tables = Tables::of(&s.chains);
        for record in (0..n).step_by(7) {
            for lane in 0..25 {
                let at = lane * n + record;
                for k in 0..PERMUTATIONS - 1 {
                    assert_eq!(
                        s.witness.table(Table::Block(k))[at],
                        tables.blocks[record][k][lane],
                        "block {k}"
                    );
                }
                for c in 0..CUTS {
                    assert_eq!(
                        s.witness.table(Table::Cut(c))[at],
                        tables.cuts[record][c][lane],
                        "cut {c}"
                    );
                }
                assert_eq!(
                    s.witness.table(Table::SamplerInput)[at],
                    tables.sampler_input[record][lane]
                );
                assert_eq!(
                    s.witness.table(Table::SamplerCut)[at],
                    tables.sampler_cut[record][lane]
                );
                for piece in 0..PIECES {
                    assert_eq!(
                        s.witness.top(piece)[at],
                        tables.top(piece, record)[lane],
                        "top {piece}"
                    );
                }
            }
        }
        // The sliced layers: row-instance `record + n * piece`, 512 to a block, 64 to a word.
        for step in [0, 1, 5, 6, 10, 11] {
            let blocks = s.witness.layer_blocks(step);
            assert_eq!(blocks.len(), s.shape.layer_blocks(step));
            assert_eq!(blocks.len(), PIECES * n / 512);
            for piece in 0..PIECES {
                for record in (0..n).step_by(5) {
                    let expected = match scheduled_round(piece, step) {
                        Some((k, r)) => {
                            let entering = (0..r).fold(s.chains[record].inputs[k], |state, i| {
                                reference::round(&state, i)
                            });
                            reference::before_chi(&entering)
                        }
                        None => [0; 25],
                    };
                    let at = piece * n + record;
                    let (block, word, bit) = (at / 512, (at % 512) / 64, at % 64);
                    for j in (0..1600).step_by(13) {
                        // Every piece is active, so every block of the piece index is stored.
                        let stored = blocks[block][j * 8 + word] >> bit & 1;
                        assert_eq!(
                            stored,
                            expected[j / 64] >> (j % 64) & 1,
                            "{n} records, step {step}, piece {piece}, record {record}, position {j}"
                        );
                    }
                }
            }
        }
    }
}

/// The absorbed blocks and the sampler's input as the loop over the records wrote them
/// before the tiled pass replaced it: every lane of every table for one record, then the
/// next record. `tables` holds the tables as the witness does, the blocks first, then `CUTS`
/// cuts whose odd entries hold the outputs of permutations 0 to 5, then the sampler's input.
fn absorbed_by_record(tables: &mut [u64], inputs: &[State], n: usize) {
    let blocks_slots = PERMUTATIONS - 1;
    let sampler = blocks_slots + CUTS;
    for record in 0..n {
        let inputs = &inputs[PERMUTATIONS * record..][..PERMUTATIONS];
        for lane in 0..25 {
            tables[lane * n + record] = inputs[0][lane];
            for k in 1..PERMUTATIONS - 1 {
                let odd_cut_slot = blocks_slots + 2 * k - 1;
                tables[(k * 25 + lane) * n + record] =
                    inputs[k][lane] ^ tables[(odd_cut_slot * 25 + lane) * n + record];
            }
            tables[(sampler * 25 + lane) * n + record] = inputs[PERMUTATIONS - 1][lane];
        }
    }
}

/// The tiled pass against the loop it replaced, on random inputs and cut states: fewer records
/// than a tile, whole tiles and a short last tile, at several thread counts. The cut tables
/// between the blocks and the sampler's input are left as they were by both.
#[test]
fn the_tiled_absorbed_blocks_are_the_loop_over_the_records() {
    let mut rng = Rng::new(0xab50_4bed);
    let slots = PERMUTATIONS + CUTS;
    for n in [1, 2, 63, 64, 511, 512, 513, 1024, 1600] {
        let inputs: Vec<State> = (0..PERMUTATIONS * n)
            .map(|_| std::array::from_fn(|_| rng.next_u64()))
            .collect();
        let filler: Vec<u64> = (0..slots * 25 * n).map(|_| rng.next_u64()).collect();
        let mut expected = filler.clone();
        absorbed_by_record(&mut expected, &inputs, n);
        assert!(expected != filler, "{n} records");
        let blocks = (PERMUTATIONS - 1) * 25 * n;
        let cuts_range = blocks..blocks + CUTS * 25 * n;
        assert_eq!(expected[cuts_range.clone()], filler[cuts_range]);
        for threads in [1, 3, 14] {
            let mut tables = filler.clone();
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let (absorbed, rest) = tables.split_at_mut(blocks);
                    let (cuts, after_cuts) = rest.split_at_mut(CUTS * 25 * n);
                    let sampler = &mut after_cuts[..25 * n];
                    super::witness::absorbed_blocks(
                        ChainParams::ML_DSA_44,
                        absorbed,
                        sampler,
                        &inputs,
                        cuts,
                        n,
                    );
                });
            assert!(tables == expected, "{n} records, {threads} threads");
        }
    }
}

#[test]
fn the_fast_prover_writes_the_slow_provers_messages() {
    for (n, seed) in [(64, 21), (256, 22), (512, 23)] {
        let s = setup(n, seed);
        let (fast, fast_claims) =
            prove_chain(&mut s.base.clone(), &s.witness, &s.instance).unwrap();
        let (slow, slow_claims) = slow::prove(
            &mut s.base.clone(),
            &s.chains,
            &s.instance,
            Order::Specified,
        );
        assert_eq!(fast.len(), slow.len(), "{n} records");
        assert_eq!(
            fast.iter().zip(&slow).position(|(a, b)| a != b),
            None,
            "{n} records: first differing message"
        );
        assert!(fast_claims == slow_claims, "{n} records: claims");
    }
}

/// The layer passes hand their blocks to whichever worker claims them, so the messages must
/// not depend on the thread count. A regression guard across thread counts only: at 512
/// records a layer has sixteen blocks, so every tile is one index and none is cut short;
/// longer tiles and a short last tile are covered by the helper's own test.
#[test]
fn the_messages_do_not_depend_on_the_thread_count() {
    let prove = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let s = setup(512, 23);
                prove_chain(&mut s.base.clone(), &s.witness, &s.instance)
                    .unwrap()
                    .0
            })
    };
    let serial = prove(1);
    for threads in [2, 3, 14] {
        assert!(prove(threads) == serial, "{threads} threads");
    }
}

/// Fixed challenges isolate each check: a missing check cannot hide behind transcript drift.
#[test]
fn each_added_message_is_pinned_by_its_check() {
    let s = setup(64, 31);
    let mut ch = Record {
        inner: s.base.clone(),
        samples: Vec::new(),
    };
    let (messages, _) = prove_chain(&mut ch, &s.witness, &s.instance).unwrap();
    let at = Offsets(s.shape);
    assert_eq!(at.closing(BOUNDARIES) + 9, messages.len());
    let mut cases = Vec::new();
    // A lane value and the top value enter the first claim: layer 0's product check.
    for k in 0..FREE_LANES {
        cases.push((k, VerifierError::KeccakProduct));
    }
    cases.push((Offsets::top(), VerifierError::KeccakProduct));
    // A boundary value is the start of its own closing, which comes before the closing of
    // the bottoms that it also enters: its closing's terminal check.
    for k in 0..BOUNDARIES {
        cases.push((at.boundary(k), VerifierError::KeccakChainClosing));
    }
    assert_eq!(at.boundary(BOUNDARIES), at.closing(0));
    // A closing's round coefficients and its target: that closing's terminal check.
    for q in 0..=BOUNDARIES {
        for i in 0..9 {
            cases.push((at.closing(q) + i, VerifierError::KeccakChainClosing));
        }
    }
    // The layers' own checks, at the positions the schedule moves them to.
    for step in 0..LAYERS {
        cases.push((at.layer(step), VerifierError::KeccakProduct));
        cases.push((at.position_terminal(step), VerifierError::KeccakLayer));
    }
    for (position, expected) in cases {
        let mut bad = messages.clone();
        bad[position] += F::ONE;
        let result = verify_chain(
            &mut Replay(ch.samples.clone().into_iter()),
            s.shape,
            &s.instance,
            &bad,
        );
        assert_eq!(result.err(), Some(expected), "message {position}");
    }
}

/// The entry of each boundary value into the running claim, under fixed challenges. A closing
/// recovers the linear coefficient of its first round from its start value, so a start moved
/// by `d` and a first coefficient moved by `d` times the first round's draw leave the round's
/// value at that draw unmoved, and every later message of the closing still fits.
///
/// A verifier that read a boundary value without adding it at its factor would start the
/// closing of the bottoms short of `factor * value`. It would accept the stream below whose
/// closing of the bottoms is moved by exactly that product, and with no value added the last
/// stream; it would refuse the stream that is accepted here.
#[test]
fn each_boundary_value_enters_the_bottoms_claim_at_its_factor() {
    let s = setup(64, 31);
    let mut ch = Record {
        inner: s.base.clone(),
        samples: Vec::new(),
    };
    let (messages, claims) = prove_chain(&mut ch, &s.witness, &s.instance).unwrap();
    let at = Offsets(s.shape);
    let verify = |stream: &[F]| {
        verify_chain(
            &mut Replay(ch.samples.clone().into_iter()),
            s.shape,
            &s.instance,
            stream,
        )
    };
    // The first round draw of closing `q`: the nine start draws and the layers' come before.
    let closings = PIECE_VARS + 5 + LAYERS * (s.shape.y_vars() + 13);
    let first_draw = |q: usize| ch.samples[closings + 4 * q];
    // Block `k` is absorbed under piece `2 k`, whose bottom also holds cut `2 k - 1`: the
    // bottoms claim carries that piece weight as the cut's scale. The last boundary claim
    // holds its piece weights itself and enters at one.
    let factors: Vec<F> = (1..BOUNDARIES)
        .map(|k| {
            let (table, scale) = claims.bottoms.parts[2 * k];
            assert_eq!(table, Table::Cut(2 * k - 1));
            scale
        })
        .chain([F::ONE])
        .collect();
    let refused = Some(VerifierError::KeccakChainClosing);
    let bottoms = at.closing(BOUNDARIES);
    let mut entered = F::ZERO;
    for (k, &factor) in factors.iter().enumerate() {
        let value = messages[at.boundary(k)];
        assert_ne!(factor * value, F::ZERO, "boundary {k}");
        // A changed value that its own closing accepts moves the start of the closing of
        // the bottoms, which refuses it.
        let delta = F::from(k as u128 + 2);
        let mut bad = messages.clone();
        bad[at.boundary(k)] += delta;
        bad[at.closing(k)] += delta * first_draw(k);
        assert_eq!(verify(&bad).err(), refused, "boundary {k}");
        // The closing of the bottoms fits again exactly when its start moved by the factor
        // times the change. No target changed, so the claims are the honest ones.
        bad[bottoms] += factor * delta * first_draw(BOUNDARIES);
        assert_eq!(verify(&bad).as_ref(), Ok(&claims), "boundary {k}");
        // A closing of the bottoms that starts without this value is refused.
        let mut bad = messages.clone();
        bad[bottoms] += factor * value * first_draw(BOUNDARIES);
        assert_eq!(verify(&bad).err(), refused, "boundary {k}");
        entered += factor * value;
    }
    // A closing of the bottoms that starts from the last layer's value alone is refused.
    assert_ne!(entered, F::ZERO);
    let mut bad = messages.clone();
    bad[bottoms] += entered * first_draw(BOUNDARIES);
    assert_eq!(verify(&bad).err(), refused);
}

#[test]
fn mutated_truncated_and_trailing_streams_are_rejected() {
    let s = setup(64, 32);
    let (messages, _) = prove_chain(&mut s.base.clone(), &s.witness, &s.instance).unwrap();
    let verify = |messages: &[F]| verify_chain(&mut s.base.clone(), s.shape, &s.instance, messages);
    assert!(verify(&messages).is_ok());
    for position in 0..messages.len() {
        let mut bad = messages.clone();
        bad[position] += F::ONE;
        assert!(verify(&bad).is_err(), "message {position}");
    }
    for len in 0..messages.len() {
        assert_eq!(
            verify(&messages[..len]).err(),
            Some(VerifierError::Truncated),
            "length {len}"
        );
    }
    let mut long = messages.clone();
    long.push(F::ZERO);
    assert_eq!(verify(&long).err(), Some(VerifierError::Trailing));
    for len in [0, 5, 7] {
        assert_eq!(
            verify_chain(&mut s.base.clone(), s.shape, &vec![F::ZERO; len], &messages).err(),
            Some(VerifierError::Shape)
        );
        assert_eq!(
            prove_chain(&mut s.base.clone(), &s.witness, &vec![F::ZERO; len]).err(),
            Some(crate::ProveError::InstanceLength)
        );
    }
}

/// A wrong point length is refused before anything is observed or drawn, on both sides.
#[test]
fn a_wrong_point_length_is_refused_before_the_transcript_is_touched() {
    struct NoCalls;
    impl Challenger for NoCalls {
        fn observe_label(&mut self, _: &[u8]) {
            panic!("unexpected observation");
        }
        fn observe(&mut self, _: F) {
            panic!("unexpected observation");
        }
        fn sample(&mut self) -> F {
            panic!("unexpected sample");
        }
        fn sample_at(&mut self, _: Draw) -> F {
            panic!("unexpected sample");
        }
    }
    let s = setup(64, 33);
    for len in [0, 5, 7] {
        assert_eq!(
            verify_chain(&mut NoCalls, s.shape, &vec![F::ZERO; len], &[]).err(),
            Some(VerifierError::Shape)
        );
        assert_eq!(
            prove_chain(&mut NoCalls, &s.witness, &vec![F::ZERO; len]).err(),
            Some(crate::ProveError::InstanceLength)
        );
    }
}

/// The first draw is piece coordinate 0. At 256 records it is the coordinate that selects a
/// half of a kernel block, at 512 records a coordinate of the folded tables.
#[test]
fn a_zero_first_draw_is_complete() {
    for (n, seed) in [(256, 7), (512, 8)] {
        let s = setup(n, seed);
        let make = || ZeroFirst {
            ch: s.base.clone(),
            first: true,
        };
        let (messages, expected) = prove_chain(&mut make(), &s.witness, &s.instance).unwrap();
        let claims = verify_chain(&mut make(), s.shape, &s.instance, &messages).unwrap();
        assert_eq!(claims, expected, "{n} records");
        assert_eq!(
            Tables::of(&s.chains).holding(&claims),
            vec![true; BOUNDARIES + 2],
            "{n} records"
        );
    }
}

/// A product point in a proper subfield is a completeness error of the first layer, not a
/// panic and not a proof.
#[test]
fn a_subfield_product_point_is_a_completeness_error() {
    let s = setup(64, 34);
    for point in [F::ZERO, F::ONE] {
        // The nine start draws, then the product point of layer 0.
        let mut samples = vec![F::ZERO; PIECE_VARS + 5];
        samples.push(point);
        assert_eq!(
            prove_chain(&mut Replay(samples.into_iter()), &s.witness, &s.instance).err(),
            Some(crate::ProveError::SubfieldChallenge)
        );
    }
}

/// Draws of one honest run after the instance point, and the index of each layer's product
/// point among them: nine start draws, then per layer the product point, the `y` equality
/// rounds, eleven local rounds and the batching scalar.
fn honest_draws(s: &Setup) -> (Vec<F>, Vec<usize>) {
    let mut ch = Record {
        inner: s.base.clone(),
        samples: Vec::new(),
    };
    let _proof = prove_chain(&mut ch, &s.witness, &s.instance).unwrap();
    let products = (0..LAYERS)
        .map(|step| PIECE_VARS + 5 + step * (s.shape.y_vars() + 13))
        .collect();
    (ch.samples, products)
}

/// Prove and verify on a fixed tape of draws; the claims must agree and hold.
#[allow(clippy::unnecessary_to_owned)]
fn complete_on(s: &Setup, samples: &[F], case: &str) {
    let (messages, expected) = prove_chain(
        &mut Replay(samples.to_vec().into_iter()),
        &s.witness,
        &s.instance,
    )
    .unwrap_or_else(|error| panic!("{case}: {error:?}"));
    let claims = verify_chain(
        &mut Replay(samples.to_vec().into_iter()),
        s.shape,
        &s.instance,
        &messages,
    )
    .unwrap_or_else(|error| panic!("{case}: {error:?}"));
    assert_eq!(claims, expected, "{case}");
    assert_eq!(
        Tables::of(&s.chains).holding(&claims),
        vec![true; BOUNDARIES + 2],
        "{case}"
    );
}

/// Only a product point needs full field degree. Every other draw may be zero or one,
/// including coordinates of later layers and equality factors that vanish.
#[test]
fn degenerate_coordinates_in_every_layer_preserve_completeness() {
    for (n, seed) in [(64, 35), (512, 36)] {
        let s = setup(n, seed);
        let (honest, products) = honest_draws(&s);
        for coordinate in [F::ZERO, F::ONE] {
            let mut samples = vec![coordinate; honest.len()];
            for &index in &products {
                samples[index] = honest[index];
            }
            complete_on(&s, &samples, &format!("{n} records, all {coordinate:?}"));
        }
    }
}

/// One zero among honest draws, at each coordinate that reaches a layer's division: the piece
/// coordinates, each layer's first equality round, and the rounds past the division-free ones,
/// which are the next layer's incoming coordinates.
#[test]
fn single_zero_coordinates_preserve_completeness() {
    // Bound the small fixture's Rayon overhead independently of the host's core count.
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            let s = setup(512, 37);
            let (honest, products) = honest_draws(&s);
            let mut indices: Vec<usize> = (0..PIECE_VARS).collect();
            for (step, &product) in products.iter().enumerate() {
                let first_round = product + 1;
                indices.push(first_round);
                if step + 1 < LAYERS {
                    indices
                        .extend(first_round + crate::kernels::SKIP..first_round + s.shape.y_vars());
                }
            }
            for index in indices {
                let mut samples = honest.clone();
                assert_ne!(samples[index], F::ZERO);
                samples[index] = F::ZERO;
                complete_on(&s, &samples, &format!("draw {index}"));
            }
        });
}

/// A witness whose layer states, from some layer down, are another run's under the genuine
/// tables writes the honest messages up to that layer and is refused at its product check.
#[test]
fn spliced_layer_states_are_refused_at_their_first_layer() {
    let mut s = setup(64, 38);
    let other = setup(64, 39);
    let (honest, _) = prove_chain(&mut s.base.clone(), &s.witness, &s.instance).unwrap();
    let at = Offsets(s.shape);
    for cut in (0..LAYERS).rev() {
        s.witness
            .layer_words_mut(cut)
            .copy_from_slice(&other.witness.layer_blocks(cut).concat());
        let (messages, _) = prove_chain(&mut s.base.clone(), &s.witness, &s.instance).unwrap();
        let first = at.layer(cut);
        assert!(messages[..first] == honest[..first], "cut {cut}");
        assert!(
            messages[first..first + 47] != honest[first..first + 47],
            "cut {cut}"
        );
        assert_eq!(
            verify_chain(&mut s.base.clone(), s.shape, &s.instance, &messages).err(),
            Some(VerifierError::KeccakProduct),
            "cut {cut}"
        );
    }
}

/// Record count, seed and digest of each pinned transcript. A zero digest is not installed:
/// `export_chain_golden_digests` prints the rows.
const CHAIN_GOLDEN: [(usize, u64, u64); 4] = [
    (64, 101, 0x15a7_0f63_61c8_4bc6),
    (256, 202, 0xe15a_f274_1b7b_5c69),
    (512, 303, 0x8ce5_bc59_570b_d0d1),
    (2048, 404, 0xcff7_39eb_c22c_982b),
];

/// FNV-1a 64 of everything a run fixes: the messages, every point, weight, scale and value of
/// the returned claims, every table of the witness, and one further draw.
fn golden_digest(n: usize, seed: u64) -> u64 {
    fn absorb(digest: &mut u64, bytes: &[u8]) {
        for &byte in bytes {
            *digest ^= u64::from(byte);
            *digest = digest.wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn elements(digest: &mut u64, values: &[F]) {
        for value in values {
            absorb(digest, &value.to_le_bytes());
        }
    }
    let s = setup(n, seed);
    let mut ch = s.base.clone();
    let (messages, claims) = prove_chain(&mut ch, &s.witness, &s.instance).unwrap();
    let mut digest = 0xcbf2_9ce4_8422_2325;
    elements(&mut digest, &messages);
    let tops = &claims.tops;
    for part in [&tops.instance, &tops.piece, &tops.lane] {
        elements(&mut digest, part);
    }
    elements(&mut digest, &[tops.value]);
    for claim in claims.boundaries.iter().chain([&claims.bottoms]) {
        elements(&mut digest, &claim.record);
        elements(&mut digest, &claim.weights);
        for &(table, scale) in &claim.parts {
            let tag = match table {
                Table::Block(block) => block,
                Table::Cut(cut) => PERMUTATIONS + cut,
                Table::SamplerInput => PERMUTATIONS + CUTS,
                Table::SamplerCut => PERMUTATIONS + CUTS + 1,
                Table::SamplerContinuation | Table::SamplerSecondCut => {
                    panic!("wide sampler table in 44 transcript")
                }
            };
            absorb(&mut digest, &[tag as u8]);
            elements(&mut digest, &[scale]);
        }
        elements(&mut digest, &[claim.value]);
    }
    let tables = (0..PERMUTATIONS - 1)
        .map(Table::Block)
        .chain((0..CUTS).map(Table::Cut))
        .chain([Table::SamplerInput, Table::SamplerCut])
        .map(|table| s.witness.table(table))
        .chain((0..PIECES).map(|piece| s.witness.top(piece)));
    for table in tables {
        for word in table {
            absorb(&mut digest, &word.to_le_bytes());
        }
    }
    elements(&mut digest, &[ch.sample()]);
    digest
}

/// Pins the exact transcript: a change to a kernel, a label, an order or an encoding made on
/// both sides at once does not pass.
#[test]
fn chain_golden_transcripts() {
    for (n, seed, pinned) in CHAIN_GOLDEN {
        assert_ne!(
            pinned, 0,
            "{n} records: no digest is installed; run export_chain_golden_digests"
        );
        assert_eq!(golden_digest(n, seed), pinned, "{n} records");
    }
}

#[test]
#[ignore = "prints the rows of CHAIN_GOLDEN"]
fn export_chain_golden_digests() {
    for (n, seed, _) in CHAIN_GOLDEN {
        let digest = golden_digest(n, seed);
        println!(
            "({n}, {seed}, 0x{:04x}_{:04x}_{:04x}_{:04x}),",
            digest >> 48,
            (digest >> 32) & 0xffff,
            (digest >> 16) & 0xffff,
            digest & 0xffff
        );
    }
}

/// Golden order of observations and draws: the two order conditions as the code keeps them.
#[test]
fn messages_are_observed_where_the_order_conditions_place_them() {
    use TranscriptEvent::{Label, Observe, Sample};
    let s = setup(64, 41);
    let make = || RecordingChallenger {
        inner: s.base.clone(),
        events: Vec::new(),
    };
    let mut pc = make();
    let (messages, _) = prove_chain(&mut pc, &s.witness, &s.instance).unwrap();
    let mut expected = vec![
        Label(b"dovetail/keccak-gkr/chain/v1".to_vec()),
        Observe(F::from(6u128)),
        Observe(F::from(12u128)),
        Observe(F::from(16u128)),
    ];
    let mut next = messages.iter().copied();
    let mut observe = |events: &mut Vec<TranscriptEvent>, count: usize| {
        for _ in 0..count {
            events.push(Observe(next.next().unwrap()));
        }
    };
    // Condition 1: all 29 lane values, then the four piece and five lane draws.
    observe(&mut expected, 29);
    expected.extend(vec![Sample; 9]);
    // Condition 2: the top value before layer 0's first message.
    observe(&mut expected, 1);
    for _ in 0..LAYERS {
        observe(&mut expected, 47);
        expected.push(Sample);
        for _ in 0..s.shape.y_vars() {
            observe(&mut expected, 2);
            expected.push(Sample);
        }
        for _ in 0..11 {
            observe(&mut expected, 3);
            expected.push(Sample);
        }
        observe(&mut expected, 3);
        expected.push(Sample);
    }
    // Condition 2: the six boundary values directly after the last layer, before the first
    // draw of a closing.
    observe(&mut expected, BOUNDARIES);
    for _ in 0..=BOUNDARIES {
        for _ in 0..4 {
            observe(&mut expected, 2);
            expected.push(Sample);
        }
        observe(&mut expected, 1);
    }
    assert_eq!(next.next(), None);
    assert!(pc.events == expected, "prover order");
    let mut vc = make();
    assert!(verify_chain(&mut vc, s.shape, &s.instance, &messages).is_ok());
    assert!(vc.events == expected, "verifier order");
}

/// The class of every draw, in order, for prover and verifier: the piece coordinates are
/// plain, the first lane coordinate has its class and the four other lane coordinates are
/// plain; a layer draws its product point, its `y` equality rounds and
/// eleven local rounds, and its batching scalar; each closing draws four instance rounds.
#[test]
fn every_draw_has_the_class_of_its_site() {
    struct Classes {
        inner: TestChallenger,
        draws: Vec<Option<Draw>>,
    }
    impl Challenger for Classes {
        fn observe_label(&mut self, label: &[u8]) {
            self.inner.observe_label(label);
        }
        fn observe(&mut self, x: F) {
            self.inner.observe(x);
        }
        fn sample(&mut self) -> F {
            self.draws.push(None);
            self.inner.sample()
        }
        fn sample_at(&mut self, draw: Draw) -> F {
            self.draws.push(Some(draw));
            self.inner.sample_at(draw)
        }
    }
    let s = setup(64, 43);
    let mut expected = vec![None; PIECE_VARS + 5];
    expected[PIECE_VARS] = Some(Draw::LaneStart);
    for _ in 0..LAYERS {
        expected.push(Some(Draw::ProductPoint));
        expected.extend(vec![Some(Draw::LayerRound); s.shape.y_vars() + 11]);
        expected.push(Some(Draw::LayerBatch));
    }
    expected.extend(vec![Some(Draw::SlotRound); 4 * (BOUNDARIES + 1)]);
    // The count of draws after the caller's instance point: `12 l + 193` on `2^l` records.
    assert_eq!(expected.len(), 12 * s.shape.n_log() + 193);
    let make = || Classes {
        inner: s.base.clone(),
        draws: Vec::new(),
    };
    let mut pc = make();
    let (messages, _) = prove_chain(&mut pc, &s.witness, &s.instance).unwrap();
    assert!(pc.draws == expected, "prover classes");
    let mut vc = make();
    assert!(verify_chain(&mut vc, s.shape, &s.instance, &messages).is_ok());
    assert!(vc.draws == expected, "verifier classes");
}

/// Order condition 1: a prover that draws the piece and lane coordinates before absorbing
/// the lane values runs on another transcript than the verifier, from the first draw on.
#[test]
fn lane_values_absorbed_after_the_draws_change_the_transcript() {
    let s = setup(64, 42);
    let record = || Record {
        inner: s.base.clone(),
        samples: Vec::new(),
    };
    let mut pc = record();
    let (messages, _) = slow::prove(&mut pc, &s.chains, &s.instance, Order::LanesAfterDraw);
    let mut vc = record();
    let result = verify_chain(&mut vc, s.shape, &s.instance, &messages);
    assert_eq!(result.err(), Some(VerifierError::KeccakProduct));
    assert_ne!(vc.samples[0], pc.samples[0]);
    // Control: in the specified order the same prover is accepted on the same draws.
    let mut pc = record();
    let (messages, _) = slow::prove(&mut pc, &s.chains, &s.instance, Order::Specified);
    let mut vc = record();
    assert!(verify_chain(&mut vc, s.shape, &s.instance, &messages).is_ok());
    assert_eq!(vc.samples, pc.samples);
}

/// Order condition 2, as a transcript test (it is not a soundness test: the condition is
/// sufficient and was not shown necessary): a prover that absorbs the first boundary value
/// after the first draw of the first closing is on another transcript from that draw on.
#[test]
fn a_boundary_value_absorbed_after_the_next_draw_changes_the_transcript() {
    let s = setup(64, 43);
    let mut pc = Record {
        inner: s.base.clone(),
        samples: Vec::new(),
    };
    let (messages, _) = slow::prove(&mut pc, &s.chains, &s.instance, Order::BoundaryAfterDraw);
    let mut vc = Record {
        inner: s.base.clone(),
        samples: Vec::new(),
    };
    assert!(verify_chain(&mut vc, s.shape, &s.instance, &messages).is_err());
    // Nine start draws, then twelve layers of `log_records + 13` draws: the first round of
    // the first closing is the first draw after the boundary values.
    let first = PIECE_VARS + 5 + LAYERS * (s.shape.n_log() + 13);
    assert_eq!(vc.samples[..first], pc.samples[..first]);
    assert_ne!(vc.samples[first], pc.samples[first]);
}

/// Each table is read by named claims only: altering it falsifies exactly those, so a caller
/// that dropped one of them would accept the altered table.
#[test]
fn a_tampered_table_falsifies_exactly_the_claims_that_read_it() {
    const TOPS: usize = 0;
    const BOTTOMS: usize = BOUNDARIES + 1;
    let s = setup(64, 51);
    let (messages, _) = prove_chain(&mut s.base.clone(), &s.witness, &s.instance).unwrap();
    let claims = verify_chain(&mut s.base.clone(), s.shape, &s.instance, &messages).unwrap();
    let honest = Tables::of(&s.chains);
    let failing = |indices: &[usize]| {
        let mut holding = vec![true; BOUNDARIES + 2];
        for &index in indices {
            holding[index] = false;
        }
        holding
    };
    assert_eq!(honest.holding(&claims), failing(&[]));

    // A cut state: the top of its piece and the bottom of the next.
    for c in 0..CUTS {
        let mut tables = honest.clone();
        tables.cuts[17][c][3] ^= 1 << 9;
        assert_eq!(
            tables.holding(&claims),
            failing(&[TOPS, BOTTOMS]),
            "cut {c}"
        );
    }
    // Two cuts of one record exchanged.
    let mut tables = honest.clone();
    tables.cuts[5].swap(1, 3);
    assert_eq!(tables.holding(&claims), failing(&[TOPS, BOTTOMS]));
    // The sampler's cut state: the top of the sampler's first piece and the bottom of its
    // second.
    let mut tables = honest.clone();
    tables.sampler_cut[9][7] ^= 1 << 20;
    assert_eq!(tables.holding(&claims), failing(&[TOPS, BOTTOMS]));
    // The seed where the sampler reads it: the last boundary claim.
    let mut tables = honest.clone();
    tables.sampler_input[9][2] ^= 1;
    assert_eq!(tables.holding(&claims), failing(&[BOUNDARIES]));
    // The seed and the squeeze block as tops.
    let mut tables = honest.clone();
    tables.digest[9][SEED_LANES - 1] ^= 1;
    assert_eq!(tables.holding(&claims), failing(&[TOPS]));
    let mut tables = honest.clone();
    tables.squeeze[9][STREAM_LANES - 1] ^= 1 << 63;
    assert_eq!(tables.holding(&claims), failing(&[TOPS]));
    // The uncommitted top lanes are read by no claim: their values were sent, not opened.
    let mut tables = honest.clone();
    tables.digest[9][SEED_LANES] ^= 1;
    tables.squeeze[9][STREAM_LANES] ^= 1;
    assert_eq!(tables.holding(&claims), failing(&[]));
    // An absorbed block: block 0 is a bottom, block k + 1 is boundary k's.
    for k in 0..PERMUTATIONS - 1 {
        let mut tables = honest.clone();
        tables.blocks[30][k][k] ^= 1 << 5;
        let expected = if k == 0 { BOTTOMS } else { k };
        assert_eq!(tables.holding(&claims), failing(&[expected]), "block {k}");
    }
}

#[test]
fn wrong_input_counts_are_rejected() {
    let shape = ChainShape::new(6).unwrap();
    assert!(matches!(
        ChainWitness::generate(shape, &vec![[0; 25]; 8 * 64 - 1]),
        Err(crate::ProveError::InputLength)
    ));
    assert!(matches!(
        ChainWitness::generate(shape, &vec![[0; 25]; 8 * 64 + 8]),
        Err(crate::ProveError::InputLength)
    ));
}

#[test]
fn tiled_per_instance_matches_record_by_record_reference() {
    use crate::open::subset_sums;
    use crate::primitives::field::Unreduced;
    use crate::rmfe::PACK;

    fn per_instance_reference(
        witness: &ChainWitness,
        pack: &[F],
        weights: &[F],
        parts: &[(Table, F)],
    ) -> Vec<F> {
        let n = witness.shape().records();
        let packs = eq_table(pack);
        let sums = subset_sums(weights);
        let mut acc = [Unreduced::ZERO; PACK];
        for (p, &weight) in packs.iter().enumerate() {
            for (i, sum) in acc.iter_mut().enumerate() {
                let record = PACK * p + i;
                let mut value = F::ZERO;
                for &(table, scale) in parts {
                    let lanes = witness.table(table);
                    let mut inner = F::ZERO;
                    for lane in 0..LANES {
                        let word = lanes[lane * n + record].to_le_bytes();
                        for (b, &byte) in word.iter().enumerate() {
                            inner += sums[8 * lane + b][usize::from(byte)];
                        }
                    }
                    value += scale * inner;
                }
                *sum ^= weight.mul_unreduced(value);
            }
        }
        acc.map(Unreduced::reduce).to_vec()
    }

    let mut rng = Rng::new(0x9e37_79b9);
    for (n, seed) in [(64, 51), (256, 52), (512, 53), (1024, 54)] {
        let s = setup(n, seed);
        let pack_vars = s.shape.pack_vars();
        let pack = rng.ext_vec(pack_vars);
        let weights = rng.ext_vec(BITS);
        let pieces = rng.ext_vec(PIECES);
        let cases = [
            vec![(Table::Block(1), F::ONE)],
            vec![
                (Table::Block(6), pieces[12]),
                (Table::SamplerInput, pieces[14]),
            ],
            bottom_parts(s.shape.params(), &pieces),
            vec![(Table::Block(0), F::ZERO), (Table::Cut(3), pieces[4])],
        ];
        for (idx, parts) in cases.iter().enumerate() {
            let expected = per_instance_reference(&s.witness, &pack, &weights, parts);
            let actual = s.witness.per_instance(&pack, &weights, parts);
            assert_eq!(actual, expected, "n={n} case={idx}");
        }
    }
}
