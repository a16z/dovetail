use super::super::claims::PackedBitEvaluation;
use super::super::fixture::TapeChallenger;
use super::super::testing::{native_source, reference_fold};
use super::super::PreparedSource;
use super::*;
use dovetail_keccak_gkr::TestChallenger;

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Label(Vec<u8>),
    Field(F),
    Draw(F),
}

struct Trace<C> {
    inner: C,
    events: Vec<Event>,
    draws: u32,
}

impl<C> Trace<C> {
    fn new(inner: C) -> Self {
        Self {
            inner,
            events: Vec::new(),
            draws: 0,
        }
    }
}

impl<C: Challenger> Challenger for Trace<C> {
    fn observe_label(&mut self, label: &[u8]) {
        self.events.push(Event::Label(label.to_vec()));
        self.inner.observe_label(label);
    }

    fn observe(&mut self, value: F) {
        self.events.push(Event::Field(value));
        self.inner.observe(value);
    }

    fn sample(&mut self) -> F {
        let value = self.inner.sample();
        self.events.push(Event::Draw(value));
        self.draws += 1;
        value
    }

    fn sample_at(&mut self, draw: dovetail_keccak_gkr::Draw) -> F {
        let value = self.inner.sample_at(draw);
        self.events.push(Event::Draw(value));
        self.draws += 1;
        value
    }
}

fn equivalence<C: Challenger>(new: impl Fn() -> C) {
    let source = native_source();
    let profile = *source.profile();
    let mus = source.mus().to_vec();
    let owner = BinarySourceOwner::new(&profile, vec![0x19; 48]).unwrap();
    let bound = || {
        let mut ch = new();
        ch.observe_label(owner.commitment());
        for mu in &mus {
            ch.observe_label(mu);
        }
        Trace::new(ch)
    };
    let mut prover = bound();
    let (proof, claims) = prove_in_bound_session(&source, &owner, &mut prover).unwrap();
    let mut verifier = bound();
    let checked = verify_in_bound_session(&profile, &owner, &mus, &proof, &mut verifier).unwrap();
    assert_eq!(claims, checked);
    assert_eq!(prover.events, verifier.events);
    let [permutation, dense] = HashProof::draw_counts(profile);
    let boundary = prover
        .events
        .iter()
        .position(|e| matches!(e, Event::Label(label) if label == HashProof::DENSE_LABEL))
        .unwrap();
    assert_eq!(
        prover.events[..boundary]
            .iter()
            .filter(|e| matches!(e, Event::Draw(_)))
            .count(),
        permutation as usize
    );
    assert_eq!(prover.draws, permutation + dense);
}

#[test]
fn bound_roles_match_on_claims_and_events() {
    equivalence(|| TestChallenger::new(b"hash compatibility"));
    equivalence(|| TapeChallenger::new(0x00ab_c123));
}

#[test]
fn bad_lengths_and_public_inputs_reject_before_any_observation() {
    let profile = Profile::new(64).unwrap();
    let owner = BinarySourceOwner::new(&profile, vec![5; 32]).unwrap();
    let [permutation, reduction] = HashProof::lengths(&profile);
    let proof = HashProof {
        permutation: vec![F::ZERO; permutation],
        reduction: vec![F::ZERO; reduction],
    };
    let mus = vec![[0; MU_BYTES]; profile.records()];
    for part in 0..2 {
        for extra in [false, true] {
            let mut changed = proof.clone();
            let fields = match part {
                0 => &mut changed.permutation,
                _ => &mut changed.reduction,
            };
            if extra {
                fields.push(F::ZERO);
            } else {
                fields.pop();
            }
            let mut trace = Trace::new(TapeChallenger::new(1));
            assert!(matches!(
                verify_in_bound_session(&profile, &owner, &mus, &changed, &mut trace),
                Err(Error::ProofLength)
            ));
            assert_eq!(trace.events.len(), 0);
        }
    }
    let mut trace = Trace::new(TapeChallenger::new(1));
    assert!(matches!(
        verify_in_bound_session(&profile, &owner, &mus[1..], &proof, &mut trace),
        Err(Error::PublicShape)
    ));
    assert_eq!(trace.events.len(), 0);
}

#[test]
fn dense_mutations_are_rejected() {
    let source = native_source();
    let profile = *source.profile();
    let owner = BinarySourceOwner::new(&profile, vec![0x29; 48]).unwrap();
    let new = || TestChallenger::new(b"hash mutations");
    let mut ch = new();
    let (proof, honest) = prove(&source, &owner, &mut ch).unwrap();
    for claim in honest.claims() {
        assert_eq!(source_evaluation(&source, claim), claim.value());
    }
    for index in [0, 1, 2, 3, 4, proof.reduction.len() - 1] {
        let mut changed = proof.clone();
        changed.reduction[index] += F::ONE;
        assert!(verify(&profile, &owner, source.mus(), &changed, &mut new()).is_err());
    }
}

fn source_evaluation(source: &PreparedSource, claim: &PackedBitEvaluation) -> F {
    let point = claim.bit_point().unwrap();
    let (inner, outer) = point.split_at(super::super::layout::LOG_BITS);
    reference_fold(source.words(), outer)
        .into_iter()
        .enumerate()
        .fold(F::ZERO, |sum, (index, value)| {
            let weight = inner.iter().enumerate().fold(F::ONE, |product, (bit, &x)| {
                product * if index >> bit & 1 == 0 { F::ONE + x } else { x }
            });
            sum + weight * value
        })
}

#[test]
fn an_earlier_commitment_is_replayed_and_a_changed_owner_or_commitment_rejects() {
    let source = native_source();
    let profile = *source.profile();
    let mus = source.mus().to_vec();
    let owner = BinarySourceOwner::new(&profile, vec![0x39; 48]).unwrap();
    let new = || {
        let mut ch = Trace::new(TestChallenger::new(b"hash after a commitment"));
        ch.observe_label(b"complete source commitment");
        ch
    };
    let mut prover = new();
    let (proof, claims) = prove(&source, &owner, &mut prover).unwrap();
    let mut verifier = new();
    let checked = verify(&profile, &owner, &mus, &proof, &mut verifier).unwrap();
    assert_eq!(checked, claims);
    assert_eq!(prover.events, verifier.events);
    let different = BinarySourceOwner::new(&profile, vec![0x40; 48]).unwrap();
    let mut verifier = new();
    assert!(verify(&profile, &different, &mus, &proof, &mut verifier).is_err());
    let mut verifier = Trace::new(TestChallenger::new(b"hash after a commitment"));
    verifier.observe_label(b"different source commitment");
    assert!(verify(&profile, &owner, &mus, &proof, &mut verifier).is_err());
}
