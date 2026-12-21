//! The whole hash relation: completeness, the message counts, and the rejections that need
//! no commitment.

use super::super::claims::PackedBitEvaluation;
use super::*;
super::super::super::wide_tests! { use super::super::testing::signed::signed_source as source; }
use super::super::testing::signed::{self, inputs_of, signed_records, source_of};
super::super::super::tests_44! { use super::super::testing::source; }
use super::super::testing::{reference_fold, SET};
use super::super::{record_from_prepared, PreparedSource, RecordInput};
use dovetail_keccak_gkr::{Draw, TestChallenger};
use dovetail_mldsa::{bounded::PreparedRecord, ParameterSet};

// Bind the full source directly in these component tests. No PCS is needed
// to check the returned claims against every bit of these same rows.
fn source_owner(source: &PreparedSource) -> BinarySourceOwner {
    let bytes = source
        .words()
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    BinarySourceOwner::new(source.profile(), bytes).unwrap()
}

struct Counted {
    inner: TestChallenger,
    dense: bool,
    draws: [u32; 2],
    classes: Vec<Draw>,
}

impl Counted {
    fn start(owner: &BinarySourceOwner, mus: &[[u8; MU_BYTES]], bound: bool) -> Self {
        let mut inner = challenger();
        if bound {
            inner.observe_label(owner.commitment());
            for mu in mus {
                inner.observe_label(mu);
            }
        }
        Self {
            inner,
            dense: false,
            draws: [0; 2],
            classes: Vec::new(),
        }
    }
}

impl Challenger for Counted {
    fn observe_label(&mut self, label: &[u8]) {
        if label == HashProof::DENSE_LABEL {
            assert!(!self.dense);
            self.dense = true;
        }
        self.inner.observe_label(label);
    }

    fn observe(&mut self, value: F) {
        self.inner.observe(value);
    }

    fn sample(&mut self) -> F {
        self.draws[usize::from(self.dense)] += 1;
        self.inner.sample()
    }

    fn sample_at(&mut self, draw: Draw) -> F {
        self.draws[usize::from(self.dense)] += 1;
        self.classes.push(draw);
        self.inner.sample_at(draw)
    }
}

fn check_native_row(source: &PreparedSource, row: usize, record: &PreparedRecord) {
    let trace = record.hash_trace();
    let check = |bytes: &[u8], offset: &dyn Fn(usize) -> usize| {
        for bit in 0..8 * bytes.len() {
            let expected = bytes[bit / 8] >> (bit % 8) & 1 != 0;
            assert_eq!(
                source.bit(row, offset(bit)),
                expected,
                "row {row} bit {bit}"
            );
        }
    };
    check(record.w1_encoded(), &|bit| bit);
    let seed = trace.challenge_hash().output();
    let stream = trace.sample_in_ball().output();
    check(seed, &|bit| SELECTED.seed_offset() + bit);
    check(stream, &|bit| SELECTED.stream_bit_offset(bit));
    for (k, edge) in trace.permutations().enumerate() {
        let mid = (0..12).fold(edge.input, |state, r| chain::reference::round(&state, r));
        for (half, state) in [mid, edge.output].into_iter().enumerate() {
            let (base, lanes) = SELECTED.top_piece_binding(2 * k + half).unwrap();
            let bytes: Vec<_> = state[..lanes]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            check(&bytes, &|bit| base + bit);
        }
    }
    for pair in trace.sample_in_ball().permutations().windows(2) {
        assert_eq!(pair[0].output, pair[1].input);
        assert!(pair[1].input[17..].iter().any(|&lane| lane != 0));
    }
    assert!((SELECTED.useful_bits()..SELECTED.bits()).all(|bit| !source.bit(row, bit)));
}

#[test]
fn signed_records_replay_both_sessions() {
    let records = signed_records(SET, 64, 53);
    let source = source_of(&inputs_of(&records));
    let profile = *source.profile();
    let owner = source_owner(&source);
    for (row, record) in records.iter().enumerate() {
        assert_eq!(&source.mus()[row], record.mu());
        check_native_row(&source, row, record);
    }
    let (count, quota) = match SET {
        ParameterSet::MlDsa44 => (8, [271, 23]),
        ParameterSet::MlDsa65 => (8, [284, 41]),
        ParameterSet::MlDsa87 => (10, [292, 43]),
    };
    assert_eq!(HashProof::draw_counts(profile), quota);
    for bound in [false, true] {
        let start = || Counted::start(&owner, source.mus(), bound);
        let mut prover = start();
        let (proof, claims) = if bound {
            prove_in_bound_session(&source, &owner, &mut prover)
        } else {
            prove(&source, &owner, &mut prover)
        }
        .unwrap();
        let replay = |proof: &HashProof, ch: &mut Counted| {
            if bound {
                verify_in_bound_session(&profile, &owner, source.mus(), proof, ch)
            } else {
                verify(&profile, &owner, source.mus(), proof, ch)
            }
        };
        let mut verifier = start();
        let checked = replay(&proof, &mut verifier).unwrap();
        assert_eq!(checked, claims);
        assert_eq!(prover.draws, quota);
        assert_eq!(verifier.draws, quota);
        assert_eq!(prover.classes, verifier.classes);
        assert_eq!(prover.inner.sample(), verifier.inner.sample());
        assert_eq!(checked.claims().len(), count);
        for (claim, id) in checked.claims().iter().zip(ClaimId::ordered()) {
            assert_eq!(claim.id(), id);
            assert_eq!(claim.bit_point().unwrap().len(), profile.log_bits());
            assert_eq!(source_evaluation(&source, claim), claim.value());
        }

        // Swap complete closing messages for two different challenge blocks.
        let first = proof.permutation.len() - 9 * SELECTED.chain().hash_blocks();
        let mut bad = proof.clone();
        for i in 0..9 {
            bad.permutation.swap(first + i, first + 9 + i);
        }
        assert_eq!(replay(&bad, &mut start()).err(), Some(Error::Permutation));
        for index in proof.reduction.len() - count..proof.reduction.len() {
            let mut bad = proof.clone();
            bad.reduction[index] += F::ONE;
            assert_eq!(
                replay(&bad, &mut start()).err(),
                Some(Error::SourceValueMismatch),
                "original {index}"
            );
        }
    }
}

#[test]
fn wrong_set_record_is_refused() {
    for set in ParameterSet::ALL {
        if set == SET {
            continue;
        }
        let records = signed_records(set, 1, 91);
        let record = &records[0];
        assert_eq!(
            record_from_prepared(record).err(),
            Some(Error::WitnessShape)
        );
        let edges = signed::edges_of(record);
        assert_eq!(
            RecordInput::new(*record.mu(), [0; super::super::W1_BYTES], &edges).err(),
            Some(Error::WitnessShape)
        );
    }
}

#[test]
fn altered_source_and_padding_are_refused() {
    let mut source = signed::signed_source(64, 59);
    let profile = *source.profile();
    let padding = SELECTED.words() - 1;
    for word in [0, padding] {
        source.flip_word(word);
        let owner = source_owner(&source);
        let error = prove(&source, &owner, &mut challenger()).unwrap_err();
        if word == padding {
            assert_eq!(error, Error::WitnessShape);
        } else {
            assert_eq!(error, Error::TargetMismatch);
        }

        // Construct the actual messages of the false source without relying
        // on either producer guard. Replay against the very same binding.
        let mut ch = challenger();
        bind(&mut ch, profile, &owner, source.mus(), Inputs::Unbound);
        let instance = instance_point(&mut ch, profile);
        let (permutation, mut claims) =
            chain::prove_chain(&mut ch, source.witness(), &instance).unwrap();
        // Exercise check_tables on claims reordered by this test. The verifier
        // derives its own claims from the proof and never receives this list.
        claims.boundaries.swap(0, 1);
        assert_eq!(
            build_queries(&claims, source.mus()).err(),
            Some(Error::OpeningShape)
        );
        claims.boundaries.swap(0, 1);
        let queries = build_queries(&claims, source.mus()).unwrap();
        let points: Vec<_> = queries.iter().map(|q| q.outer.as_slice()).collect();
        let folded = source.fold(&points).unwrap();
        let (reduction, _) = reduce::prove_unguarded(&queries, &folded, &mut ch).unwrap();
        let proof = HashProof {
            permutation,
            reduction,
        };
        let result = verify(&profile, &owner, source.mus(), &proof, &mut challenger());
        source.flip_word(word);
        if SET == ParameterSet::MlDsa44 && word == padding {
            // The original transcript leaves the absent slices zero by
            // definition. Its returned value must fail on that extension.
            let checked = result.unwrap();
            let top = &checked.claims()[0];
            assert_ne!(source_evaluation(&source, top), top.value());
        } else {
            assert_eq!(result.err(), Some(Error::SourceValueMismatch));
        }
    }
}

/// Messages of the chain reduction before the first layer: free lane values, then the top value.
const START: usize = SELECTED.chain().free_lanes() + 1;

fn challenger() -> TestChallenger {
    TestChallenger::new(b"hash relation")
}

fn owner(profile: Profile) -> BinarySourceOwner {
    BinarySourceOwner::new(&profile, vec![0x51; 48]).unwrap()
}

/// The claim's value read from the source bit by bit, without the query weights.
fn source_evaluation(source: &PreparedSource, claim: &PackedBitEvaluation) -> F {
    let point = claim.bit_point().unwrap();
    let (inner, outer) = point.split_at(SELECTED.log_bits());
    let eq = query::eq_table(inner);
    reference_fold(source.words(), outer)
        .into_iter()
        .zip(eq)
        .fold(F::ZERO, |sum, (value, weight)| sum + weight * value)
}

/// Field elements one layer of the chain reduction writes on `2^l` records.
fn layer_len(l: usize) -> usize {
    83 + 2 * (l - 4 + SELECTED.chain().piece_vars())
}

#[test]
fn the_relation_is_complete_at_64_and_256_records() {
    for (records, seed) in [(64, 31), (256, 32)] {
        let source = source(records, seed);
        let profile = *source.profile();
        let owner = owner(profile);
        let (proof, claims) = prove(&source, &owner, &mut challenger()).unwrap();
        let checked = verify(&profile, &owner, source.mus(), &proof, &mut challenger()).unwrap();
        assert_eq!(checked, claims, "{records} records");
        // Every one of the obligations is true of the source that was packed.
        assert_eq!(claims.claims().len(), MAX_CLAIMS);
        for (claim, id) in claims.claims().iter().zip(ClaimId::ordered()) {
            assert_eq!(claim.id(), id);
            assert_eq!(source_evaluation(&source, claim), claim.value(), "{id:?}");
        }
        let l = profile.log_records();
        let (base, dense) = match SET {
            ParameterSet::MlDsa44 => (1095, 38),
            ParameterSet::MlDsa65 => (1117, 40),
            ParameterSet::MlDsa87 => (1135, 42),
        };
        assert_eq!(proof.permutation.len(), base + 24 * l);
        assert_eq!(proof.reduction.len(), dense);
        // The obligations share their within-record point.
        let shared = claims.claims()[0].bit_point().unwrap();
        for claim in claims.claims() {
            let point = claim.bit_point().unwrap();
            assert_eq!(point[..SELECTED.log_bits()], shared[..SELECTED.log_bits()]);
        }
        assert_eq!(
            [proof.permutation.len(), proof.reduction.len()],
            HashProof::lengths(&profile)
        );
    }
}

/// Each message named by the specification's order conditions and closings is bound: the
/// lane values and the top value by the first layer's product check, a boundary value by
/// the final check of its own closing or of the bottoms' closing, a closing target by that
/// closing's final check.
#[test]
fn altered_chain_messages_are_rejected() {
    let source = source(64, 33);
    let profile = *source.profile();
    let owner = owner(profile);
    let (proof, _) = prove(&source, &owner, &mut challenger()).unwrap();
    let l = profile.log_records();
    let first_boundary = START + 12 * layer_len(l);
    let last = proof.permutation.len() - 1;
    // The first and last lane value, the top value, the first and the last boundary value
    // (sent after the last layer), the first closing's target, the bottoms'
    // target.
    let closings = last + 1 - 9 * (SELECTED.chain().boundaries() + 1);
    let sites = [
        0,
        SELECTED.chain().free_lanes() - 1,
        SELECTED.chain().free_lanes(),
        first_boundary,
        first_boundary + SELECTED.chain().boundaries() - 1,
        closings + 8,
        last,
    ];
    for index in sites {
        let mut changed = proof.clone();
        changed.permutation[index] += F::ONE;
        assert_eq!(
            verify(&profile, &owner, source.mus(), &changed, &mut challenger()).err(),
            Some(Error::Permutation),
            "chain message {index}"
        );
    }
    for index in [0, 1, proof.reduction.len() - 1] {
        let mut changed = proof.clone();
        changed.reduction[index] += F::ONE;
        assert_eq!(
            verify(&profile, &owner, source.mus(), &changed, &mut challenger()).err(),
            Some(Error::SourceValueMismatch),
            "reduction message {index}"
        );
    }
}

/// The statement binding fixes the public inputs, the owner and the shape before the first
/// draw; a proof for one statement is rejected under another.
#[test]
fn a_changed_statement_is_rejected() {
    let source = source(64, 34);
    let profile = *source.profile();
    let owner = owner(profile);
    let (proof, _) = prove(&source, &owner, &mut challenger()).unwrap();
    let mut mus = source.mus().to_vec();
    mus[17][3] ^= 0x04;
    assert_eq!(
        verify(&profile, &owner, &mus, &proof, &mut challenger()).err(),
        Some(Error::Permutation)
    );
    let other = BinarySourceOwner::new(&profile, vec![0x52; 48]).unwrap();
    assert_eq!(
        verify(&profile, &other, source.mus(), &proof, &mut challenger()).err(),
        Some(Error::Permutation)
    );
    assert_eq!(
        verify(&profile, &owner, &mus[1..], &proof, &mut challenger()).err(),
        Some(Error::PublicShape)
    );
}

/// The verifier checks both stream lengths before it observes any messages.
/// A mismatch in either count must return `Error::ProofLength`.
#[test]
fn streams_of_another_shape_are_rejected_by_length() {
    let source = source(64, 35);
    let profile = *source.profile();
    let owner = owner(profile);
    let (proof, _) = prove(&source, &owner, &mut challenger()).unwrap();
    let l = profile.log_records();
    // Each pair gives the permutation and reduction counts in field elements.
    let lengths = [
        (1094 + 24 * l, 128),
        (2367 + 56 * l, 36),
        (START + 12 * layer_len(l), proof.reduction.len()),
        (START + 24 * layer_len(l), proof.reduction.len()),
        (proof.permutation.len() - 1, proof.reduction.len()),
        (proof.permutation.len() + 1, proof.reduction.len()),
        (proof.permutation.len(), proof.reduction.len() - 1),
        (proof.permutation.len(), proof.reduction.len() + 1),
    ];
    for (permutation, reduction) in lengths {
        let changed = HashProof {
            permutation: vec![F::ONE; permutation],
            reduction: vec![F::ONE; reduction],
        };
        assert_eq!(
            verify(&profile, &owner, source.mus(), &changed, &mut challenger()).err(),
            Some(Error::ProofLength),
            "{permutation} and {reduction} elements"
        );
    }
}

super::super::super::tests_44! { mod altered_sources; }

/// One observation asked of a challenger, a slice as one entry.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Asked {
    Label(Vec<u8>),
    Field(F),
    Slice(Vec<F>),
}

/// A challenger that records what it is asked to observe.
#[derive(Default)]
struct Asks(Vec<Asked>);

impl Challenger for Asks {
    fn observe_label(&mut self, label: &[u8]) {
        self.0.push(Asked::Label(label.to_vec()));
    }

    fn observe(&mut self, x: F) {
        self.0.push(Asked::Field(x));
    }

    fn observe_slice(&mut self, values: &[F]) {
        self.0.push(Asked::Slice(values.to_vec()));
    }

    fn sample(&mut self) -> F {
        unreachable!("the binding draws nothing")
    }

    fn sample_at(&mut self, _: dovetail_keccak_gkr::Draw) -> F {
        unreachable!("the binding draws nothing")
    }
}

#[test]
fn public_digests_are_bound_in_record_order_as_little_endian_fields() {
    let profile = Profile::new(64).unwrap();
    let owner = owner(profile);
    let fills: [fn(usize) -> u8; 3] = [|_| 0, |_| 0xff, |at: usize| (at % 251) as u8];
    for digests in [0, 1, 2, 5, 32_768] {
        for fill in fills {
            let mus: Vec<[u8; MU_BYTES]> = (0..digests)
                .map(|digest| std::array::from_fn(|at| fill(digest * MU_BYTES + at)))
                .collect();
            let mut observed = Asks::default();
            bind(&mut observed, profile, &owner, &mus, Inputs::Unbound);
            let label = Asked::Label(hash_label!("public-mu").to_vec());
            let mut fields = observed.0.iter().skip_while(|event| **event != label);
            assert!(fields.next().is_some());
            assert_eq!(
                fields.next(),
                Some(&Asked::Field(F::new(digests as u64, 0)))
            );
            for chunk in mus.iter().flat_map(|mu| mu.as_chunks::<16>().0.iter()) {
                let Some(Asked::Field(value)) = fields.next() else {
                    panic!("missing digest field")
                };
                assert_eq!(value.to_le_bytes().as_slice(), chunk);
            }
            assert!(fields.next().is_none());
        }
    }
}

/// In a session that has fixed the relation's inputs the binding observes what [`bind`]
/// observes without the commitment and without the representatives: no label of the
/// commitment's bytes, no label of the representatives, not their count and none of them.
#[test]
fn the_binding_of_a_bound_session_leaves_out_the_commitment_and_the_digests() {
    let profile = Profile::new(64).unwrap();
    let owner = owner(profile);
    let mus: Vec<[u8; MU_BYTES]> = (0..64)
        .map(|digest| std::array::from_fn(|at| (digest * 7 + at) as u8))
        .collect();
    let mut unbound = Asks::default();
    bind(&mut unbound, profile, &owner, &mus, Inputs::Unbound);
    let mut bound = Asks::default();
    bind(&mut bound, profile, &owner, &mus, Inputs::BoundBySession);

    let commitment = Asked::Label(owner.commitment().to_vec());
    let digests_label = Asked::Label(hash_label!("public-mu").to_vec());
    let at = unbound
        .0
        .iter()
        .position(|asked| *asked == digests_label)
        .unwrap();
    assert_eq!(unbound.0.len(), at + 2 + 4 * mus.len());
    let expected: Vec<Asked> = unbound.0[..at]
        .iter()
        .filter(|asked| **asked != commitment)
        .cloned()
        .collect();
    assert_eq!(expected.len(), at - 1);
    assert_eq!(bound.0, expected);

    // Other representatives leave the observations of a bound session as they are.
    let mut other = Asks::default();
    bind(&mut other, profile, &owner, &[], Inputs::BoundBySession);
    assert_eq!(other.0, bound.0);
}

/// The relation in a bound session is complete, makes the proof messages of the claims
/// it returns, and still holds the verifier's representatives against the proof: a proof
/// replayed with another representative for one record is refused at the dense
/// reduction, and a proof of the other binding is refused.
#[test]
fn the_relation_in_a_bound_session_checks_the_representatives_it_does_not_absorb() {
    let source = source(64, 35);
    let profile = *source.profile();
    let owner = owner(profile);
    let (proof, claims) = prove_in_bound_session(&source, &owner, &mut challenger()).unwrap();
    let checked =
        verify_in_bound_session(&profile, &owner, source.mus(), &proof, &mut challenger()).unwrap();
    assert_eq!(checked, claims);

    for (record, byte) in [(0, 0), (33, 17), (63, 63)] {
        let mut mus = source.mus().to_vec();
        mus[record][byte] ^= 0x10;
        assert!(
            verify_in_bound_session(&profile, &owner, &mus, &proof, &mut challenger()).is_err(),
            "record {record}"
        );
    }

    // The two bindings do not accept each other's proofs.
    assert!(verify(&profile, &owner, source.mus(), &proof, &mut challenger()).is_err());
    let (unbound_proof, _) = prove(&source, &owner, &mut challenger()).unwrap();
    assert!(verify_in_bound_session(
        &profile,
        &owner,
        source.mus(),
        &unbound_proof,
        &mut challenger()
    )
    .is_err());
}

super::super::super::wide_tests! { mod wide_tests; }
