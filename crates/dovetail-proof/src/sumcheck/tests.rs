use super::*;
use crate::field::{decode_ext2, encode_ext2, Ext2, Fp, MODULUS};
use crate::transcript::{
    new_prover_channel, new_verifier_channel, with_site_ext2_override, ProverSession,
};
use crate::work::WorkClass;
use akita_transcript::SITE_FAMILY_SUMCHECK;
use jolt_field::{CanonicalBytes, One, Ring, Zero};
use jolt_poly::{OmittedConstantPoly, UnivariatePoly};

fn id() -> PolynomialId {
    PolynomialId::new(*b"sumcheck-test-v1", 3, 5).unwrap()
}

fn site() -> ProtocolSiteId {
    ProtocolSiteId {
        family: SITE_FAMILY_SUMCHECK,
        stage: 7,
        group: 3,
        ..ProtocolSiteId::default()
    }
}

fn value(n: u64) -> Ext2 {
    Ext2::new(Fp::from_u64(n), Fp::from_u64(n * n + 1))
}

fn fixture() -> (Vec<Ext2>, Vec<Ext2>) {
    (
        (1..=8).map(value).collect(),
        [11, 3, 17, 5, 23, 7, 29, 13]
            .into_iter()
            .map(value)
            .collect(),
    )
}

fn fold(table: &mut Vec<Ext2>, challenge: Ext2) {
    for i in 0..table.len() / 2 {
        table[i] = table[2 * i] + challenge * (table[2 * i + 1] - table[2 * i]);
    }
    table.truncate(table.len() / 2);
}

fn evaluate(table: &[Ext2], point: &[Ext2]) -> Result<Ext2, AkitaError> {
    if table.len() != 1 << point.len() {
        return Err(AkitaError::InvalidProof);
    }
    // Independent direct Boolean interpolation, rather than the prover's
    // in-place folding implementation.
    Ok(table
        .iter()
        .enumerate()
        .map(|(index, &entry)| {
            let weight = point.iter().enumerate().fold(Ext2::one(), |acc, (i, &r)| {
                acc * if (index >> i) & 1 == 0 {
                    Ext2::one() - r
                } else {
                    r
                }
            });
            weight * entry
        })
        .sum())
}

fn check_terminal(
    claim: &EvaluationClaim<Ext2>,
    left: &[Ext2],
    right: &[Ext2],
) -> Result<(), AkitaError> {
    if claim.polynomial() != id()
        || *claim.value() != evaluate(left, claim.point())? * evaluate(right, claim.point())?
    {
        return Err(AkitaError::InvalidProof);
    }
    Ok(())
}

struct Product {
    left: Vec<Ext2>,
    right: Vec<Ext2>,
    rounds: usize,
    claim: Ext2,
}

impl Product {
    fn new(left: Vec<Ext2>, right: Vec<Ext2>) -> Self {
        assert_eq!(left.len(), right.len());
        assert!(left.len().is_power_of_two());
        Self {
            rounds: left.len().ilog2() as usize,
            claim: left.iter().zip(&right).map(|(&a, &b)| a * b).sum(),
            left,
            right,
        }
    }

    fn coefficients(&self, weights: impl Iterator<Item = Ext2>) -> [Ext2; 3] {
        self.left
            .as_chunks::<2>()
            .0
            .iter()
            .zip(self.right.as_chunks::<2>().0)
            .zip(weights)
            .fold([Ext2::zero(); 3], |mut coefficients, ((a, b), weight)| {
                let da = a[1] - a[0];
                let db = b[1] - b[0];
                coefficients[0] += weight * a[0] * b[0];
                coefficients[1] += weight * (a[0] * db + da * b[0]);
                coefficients[2] += weight * da * db;
                coefficients
            })
    }
}

impl SumcheckKernel<Ext2> for Product {
    fn num_rounds(&self) -> usize {
        self.rounds
    }
    fn degree_bound(&self) -> usize {
        2
    }
    fn input_claim(&self) -> Ext2 {
        self.claim
    }
    fn round_polynomial(
        &mut self,
        _round: usize,
        _claim: Ext2,
    ) -> Result<UnivariatePoly<Ext2>, AkitaError> {
        Ok(UnivariatePoly::new(
            self.coefficients(std::iter::repeat(Ext2::one())).to_vec(),
        ))
    }
    fn bind_challenge(&mut self, _round: usize, challenge: Ext2) -> Result<(), AkitaError> {
        fold(&mut self.left, challenge);
        fold(&mut self.right, challenge);
        Ok(())
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        assert_eq!(self.left.len(), 1);
        Ok(())
    }
}

struct EqualityProduct {
    product: Product,
    equality: Vec<Ext2>,
    round: usize,
    claim: Ext2,
}

impl EqualityProduct {
    fn new(left: Vec<Ext2>, right: Vec<Ext2>, equality: Vec<Ext2>) -> Self {
        let entries = left
            .iter()
            .zip(&right)
            .map(|(&a, &b)| a * b)
            .collect::<Vec<_>>();
        let claim = evaluate(&entries, &equality).unwrap();
        Self {
            product: Product::new(left, right),
            equality,
            round: 0,
            claim,
        }
    }
}

impl EqFactoredSumcheckKernel<Ext2> for EqualityProduct {
    fn num_rounds(&self) -> usize {
        self.product.rounds
    }
    fn degree_bound(&self) -> usize {
        2
    }
    fn input_claim(&self) -> Ext2 {
        self.claim
    }
    fn current_tau(&self) -> Ext2 {
        self.equality[self.round]
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: Ext2,
    ) -> Result<OmittedConstantPoly<Ext2>, AkitaError> {
        let suffix = &self.equality[round + 1..];
        let weights = (0..self.product.left.len() / 2).map(|index| {
            suffix
                .iter()
                .enumerate()
                .fold(Ext2::one(), |acc, (i, &tau)| {
                    acc * if (index >> i) & 1 == 0 {
                        Ext2::one() - tau
                    } else {
                        tau
                    }
                })
        });
        let coefficients = self.product.coefficients(weights);
        let [c0, c1, c2] = coefficients;
        assert_eq!(c0 + self.current_tau() * (c1 + c2), claim);
        Ok(OmittedConstantPoly::from_q_coefficients(
            coefficients.to_vec(),
        ))
    }
    fn bind_challenge(&mut self, round: usize, challenge: Ext2) -> Result<(), AkitaError> {
        self.product.bind_challenge(round, challenge)?;
        self.round += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        self.product.finish()
    }
}

fn prove_product_fixture() -> (Vec<u8>, EvaluationClaim<Ext2>, Ext2) {
    let (left, right) = fixture();
    let mut kernel = Product::new(left, right);
    let input = kernel.input_claim();
    let mut channel = new_prover_channel(b"sumcheck-substrate", b"product").unwrap();
    let terminal = prove_product::<Fp, Ext2, _, _>(
        &mut kernel,
        &mut BorrowedProverChannel::<Fp, Ext2>::new(&mut channel, site()),
        13,
        SumcheckShape::new(3, 2).unwrap(),
        id(),
    )
    .unwrap();
    (channel.narg_string().to_vec(), terminal, input)
}

fn verify_product_fixture(
    proof: &[u8],
    shape: SumcheckShape,
    input: Ext2,
) -> Result<EvaluationClaim<Ext2>, AkitaError> {
    let mut channel = new_verifier_channel(b"sumcheck-substrate", b"product", proof)?;
    let terminal = replay_product::<Fp, Ext2, _>(
        &mut BorrowedVerifierChannel::<Fp, Ext2>::new(&mut channel, site()),
        13,
        shape,
        id(),
        input,
    )?;
    let (left, right) = fixture();
    check_terminal(&terminal, &left, &right)?;
    channel.check_eof().map_err(|_| AkitaError::InvalidProof)?;
    Ok(terminal)
}

fn mutate_coefficient(proof: &mut [u8], coefficient: usize) {
    let start = coefficient * Ext2::NUM_BYTES;
    let end = start + Ext2::NUM_BYTES;
    let value = decode_ext2(&proof[start..end]).unwrap() + Ext2::one();
    proof[start..end].copy_from_slice(&encode_ext2(value));
}

#[test]
fn product_compression_roundtrip_and_caller_terminal_check() {
    let (proof, expected, input) = prove_product_fixture();
    // Three degree-two rounds send c0,c2; c1 is reconstructed from claim.
    assert_eq!(proof.len(), 3 * 2 * Ext2::NUM_BYTES);
    assert_eq!(
        verify_product_fixture(&proof, SumcheckShape::new(3, 2).unwrap(), input).unwrap(),
        expected
    );
    let (left, right) = fixture();
    let mutated_terminal = EvaluationClaim::new(
        id(),
        3,
        expected.point().to_vec(),
        *expected.value() + Ext2::one(),
    )
    .unwrap();
    assert_eq!(
        check_terminal(&mutated_terminal, &left, &right),
        Err(AkitaError::InvalidProof)
    );
}

#[test]
fn product_rejects_mutated_round_wrong_degree_round_count_and_trailing_bytes() {
    let (proof, _, input) = prove_product_fixture();
    let shape = SumcheckShape::new(3, 2).unwrap();
    let mut mutated = proof.clone();
    mutate_coefficient(&mut mutated, 0);
    assert!(verify_product_fixture(&mutated, shape, input).is_err());
    for (rounds, degree) in [(3, 1), (3, 3), (2, 2), (4, 2)] {
        assert!(
            verify_product_fixture(&proof, SumcheckShape::new(rounds, degree).unwrap(), input,)
                .is_err()
        );
    }
    let mut trailing = proof;
    trailing.push(0);
    assert!(verify_product_fixture(&trailing, shape, input).is_err());
}

#[test]
fn prover_rejects_kernel_shape_and_equality_point_disagreement() {
    for (rounds, degree) in [(2, 2), (3, 1)] {
        let (left, right) = fixture();
        let mut kernel = Product::new(left, right);
        let mut channel = new_prover_channel(b"sumcheck-substrate", b"shape").unwrap();
        assert!(prove_product::<Fp, Ext2, _, _>(
            &mut kernel,
            &mut BorrowedProverChannel::<Fp, Ext2>::new(&mut channel, site()),
            13,
            SumcheckShape::new(rounds, degree).unwrap(),
            id(),
        )
        .is_err());
    }
    let (left, right) = fixture();
    let equality = vec![value(2), value(3), value(5)];
    let mut kernel = EqualityProduct::new(left, right, equality.clone());
    let mut wrong = equality;
    wrong[0] += Ext2::one();
    let mut channel = new_prover_channel(b"sumcheck-substrate", b"eq-shape").unwrap();
    assert!(prove_equality_factored::<Fp, Ext2, _, _>(
        &mut kernel,
        &mut BorrowedProverChannel::<Fp, Ext2>::new(&mut channel, site()),
        19,
        SumcheckShape::new(3, 2).unwrap(),
        id(),
        &wrong,
    )
    .is_err());
}

#[test]
fn equality_factored_complete_roundtrip_and_mutations() {
    let (left, right) = fixture();
    let equality = [value(2), value(3), value(5)];
    let mut kernel = EqualityProduct::new(left.clone(), right.clone(), equality.to_vec());
    let input = kernel.input_claim();
    let shape = SumcheckShape::new(3, 2).unwrap();
    let mut channel = new_prover_channel(b"sumcheck-substrate", b"eq-product").unwrap();
    let expected = prove_equality_factored::<Fp, Ext2, _, _>(
        &mut kernel,
        &mut BorrowedProverChannel::<Fp, Ext2>::new(&mut channel, site()),
        19,
        shape,
        id(),
        &equality,
    )
    .unwrap();
    let proof = channel.narg_string().to_vec();
    assert_eq!(proof.len(), 3 * 2 * Ext2::NUM_BYTES);
    let verify = |proof: &[u8], shape, point: &[Ext2]| {
        let mut channel = new_verifier_channel(b"sumcheck-substrate", b"eq-product", proof)?;
        let terminal = replay_equality_factored::<Fp, Ext2, _>(
            &mut BorrowedVerifierChannel::<Fp, Ext2>::new(&mut channel, site()),
            19,
            shape,
            id(),
            point,
            input,
        )?;
        check_terminal(&terminal, &left, &right)?;
        channel.check_eof().map_err(|_| AkitaError::InvalidProof)?;
        Ok::<_, AkitaError>(terminal)
    };
    assert_eq!(verify(&proof, shape, &equality).unwrap(), expected);
    let mut mutated = proof.clone();
    mutate_coefficient(&mut mutated, 2);
    assert!(verify(&mutated, shape, &equality).is_err());
    assert!(verify(&proof, SumcheckShape::new(3, 1).unwrap(), &equality).is_err());
    assert!(verify(&proof, SumcheckShape::new(2, 2).unwrap(), &equality).is_err());
    assert!(verify(&proof, shape, &equality[..2]).is_err());
    let mut wrong = equality;
    wrong[0] += Ext2::one();
    assert!(verify(&proof, shape, &wrong).is_err());
    let mutated_terminal = EvaluationClaim::new(
        id(),
        3,
        expected.point().to_vec(),
        *expected.value() + Ext2::one(),
    )
    .unwrap();
    assert!(check_terminal(&mutated_terminal, &left, &right).is_err());
}

// Exercise replay itself, without a terminal check masking decoder errors.
fn assert_replay_input_rejections(
    proof: &[u8],
    input: Ext2,
    honest: &EvaluationClaim<Ext2>,
    replay: impl Fn(&[u8], Ext2) -> Result<EvaluationClaim<Ext2>, AkitaError>,
) {
    assert_eq!(replay(proof, input).unwrap(), *honest);
    // Every incomplete prefix includes each sub-round byte length and
    // prefixes missing a complete round (32 bytes in this fixture).
    for length in 0..proof.len() {
        assert!(replay(&proof[..length], input).is_err(), "prefix {length}");
    }
    // Reject p in either base limb of every transmitted coefficient,
    // including coefficients in later rounds.
    for offset in (0..proof.len()).step_by(Fp::NUM_BYTES) {
        let mut malformed = proof.to_vec();
        malformed[offset..offset + Fp::NUM_BYTES]
            .copy_from_slice(&crate::field::MODULUS.to_le_bytes());
        assert!(replay(&malformed, input).is_err(), "limb at {offset}");
    }
    // Replay returns an obligation, not a terminal verification verdict.
    // A changed public claim may replay structurally, but cannot reproduce
    // the honest terminal record.
    if let Ok(changed) = replay(proof, input + Ext2::one()) {
        assert_ne!(changed, *honest);
    }
}

#[test]
fn product_replay_rejects_truncation_noncanonical_limbs_and_binds_initial_claim() {
    let (proof, honest, input) = prove_product_fixture();
    assert_replay_input_rejections(&proof, input, &honest, |bytes, claim| {
        let mut channel = new_verifier_channel(b"sumcheck-substrate", b"product", bytes)?;
        replay_product::<Fp, Ext2, _>(
            &mut BorrowedVerifierChannel::<Fp, Ext2>::new(&mut channel, site()),
            13,
            SumcheckShape::new(3, 2).unwrap(),
            id(),
            claim,
        )
    });
}

#[test]
fn equality_replay_rejects_truncation_noncanonical_limbs_and_binds_initial_claim() {
    let (left, right) = fixture();
    let equality = [value(2), value(3), value(5)];
    let mut kernel = EqualityProduct::new(left, right, equality.to_vec());
    let input = kernel.input_claim();
    let shape = SumcheckShape::new(3, 2).unwrap();
    let mut channel = new_prover_channel(b"sumcheck-substrate", b"eq-product").unwrap();
    let honest = prove_equality_factored::<Fp, Ext2, _, _>(
        &mut kernel,
        &mut BorrowedProverChannel::<Fp, Ext2>::new(&mut channel, site()),
        19,
        shape,
        id(),
        &equality,
    )
    .unwrap();
    let proof = channel.narg_string().to_vec();
    assert_replay_input_rejections(&proof, input, &honest, |bytes, claim| {
        let mut channel = new_verifier_channel(b"sumcheck-substrate", b"eq-product", bytes)?;
        replay_equality_factored::<Fp, Ext2, _>(
            &mut BorrowedVerifierChannel::<Fp, Ext2>::new(&mut channel, site()),
            19,
            shape,
            id(),
            &equality,
            claim,
        )
    });
}

// Test-only challenge scheduling deliberately reaches a measure-zero
// boundary. Both sides still use real Akita proof channels and consume the
// certified draws; only the challenges given to the arithmetic are fixed.
struct FixedProver<'a> {
    native: BorrowedProverChannel<'a, Fp, Ext2>,
    challenges: [Ext2; 3],
}

impl SumcheckProverChannel<Ext2> for FixedProver<'_> {
    fn state_mut(&mut self) -> &mut ProverSession {
        self.native.state_mut()
    }
    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        self.native.sumcheck_site(invocation, round, role)
    }
    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<Ext2, AkitaError> {
        self.native.round_challenge(invocation, round)?;
        Ok(self.challenges[round as usize])
    }
}

struct FixedVerifier<'a, 'proof> {
    native: BorrowedVerifierChannel<'a, 'proof, Fp, Ext2>,
    challenges: [Ext2; 3],
}

impl<'proof> SumcheckVerifierChannel<'proof, Ext2> for FixedVerifier<'_, 'proof> {
    fn state_mut(&mut self) -> &mut VerifierSession<'proof> {
        self.native.state_mut()
    }
    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        self.native.sumcheck_site(invocation, round, role)
    }
    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<Ext2, AkitaError> {
        self.native.round_challenge(invocation, round)?;
        Ok(self.challenges[round as usize])
    }
}

// The classes the worked-round tests use, by exponent.
const ONE_BIT: WorkClass = WorkClass::ArithmeticPoint;
const TWO_BITS: WorkClass = WorkClass::NativeRound;
const SIX_BITS: WorkClass = WorkClass::HashProductPoint;

fn worked_product(
    statement: &[u8],
    class: Option<WorkClass>,
) -> (Vec<u8>, EvaluationClaim<Ext2>, Ext2) {
    let (channel, terminal, input) = worked_product_channel(statement, class);
    (channel.narg_string().to_vec(), terminal, input)
}

/// Return the prover channel so a test can inspect the next squeeze before another absorb.
fn worked_product_channel(
    statement: &[u8],
    class: Option<WorkClass>,
) -> (
    crate::transcript::ProverChannel,
    EvaluationClaim<Ext2>,
    Ext2,
) {
    let (left, right) = fixture();
    let mut kernel = Product::new(left, right);
    let input = kernel.input_claim();
    let shape = SumcheckShape::new(3, 2).unwrap();
    let mut channel = new_prover_channel(b"sumcheck-substrate", statement).unwrap();
    let mut rounds = BorrowedProverChannel::<Fp, Ext2>::new(&mut channel, site());
    let terminal = match class {
        Some(class) => prove_product::<Fp, Ext2, _, _>(
            &mut kernel,
            &mut WorkedRounds::new(&mut rounds, class),
            13,
            shape,
            id(),
        ),
        None => prove_product::<Fp, Ext2, _, _>(&mut kernel, &mut rounds, 13, shape, id()),
    }
    .unwrap();
    (channel, terminal, input)
}

fn replay_worked(
    statement: &[u8],
    proof: &[u8],
    input: Ext2,
    class: Option<WorkClass>,
) -> Result<EvaluationClaim<Ext2>, AkitaError> {
    let shape = SumcheckShape::new(3, 2).unwrap();
    let mut channel = new_verifier_channel(b"sumcheck-substrate", statement, proof)?;
    let mut rounds = BorrowedVerifierChannel::<Fp, Ext2>::new(&mut channel, site());
    let terminal = match class {
        Some(class) => replay_product::<Fp, Ext2, _>(
            &mut WorkedRounds::new(&mut rounds, class),
            13,
            shape,
            id(),
            input,
        ),
        None => replay_product::<Fp, Ext2, _>(&mut rounds, 13, shape, id(), input),
    }?;
    channel.check_eof().map_err(|_| AkitaError::InvalidProof)?;
    Ok(terminal)
}

#[test]
fn worked_rounds_place_one_nonce_after_each_round_message() {
    assert_eq!(TWO_BITS.bits(), 2);
    let statement = b"worked";
    let round = 2 * Ext2::NUM_BYTES;
    let (plain, plain_terminal, input) = worked_product(statement, None);
    assert_eq!(plain.len(), 3 * round);
    assert_eq!(
        replay_worked(statement, &plain, input, None).unwrap(),
        plain_terminal
    );

    let (proof, terminal, _) = worked_product(statement, Some(TWO_BITS));
    assert!(proof.len() >= 3 * (round + 1));
    // The first round message is sent before any nonce; the nonce changes
    // the first challenge and with it every later message.
    assert_eq!(proof[..round], plain[..round]);
    assert_ne!(terminal.point(), plain_terminal.point());
    assert_eq!(
        replay_worked(statement, &proof, input, Some(TWO_BITS)).unwrap(),
        terminal
    );

    // A verifier with no work reads the nonce as the next round message,
    // and a verifier that expects work reads a round message as a nonce.
    assert!(replay_worked(statement, &proof, input, None).is_err());
    assert!(replay_worked(statement, &plain, input, Some(TWO_BITS)).is_err());
    for length in 0..proof.len() {
        assert!(
            replay_worked(statement, &proof[..length], input, Some(TWO_BITS)).is_err(),
            "prefix {length}"
        );
    }
}

#[test]
fn worked_rounds_reject_a_nonce_for_a_lower_exponent() {
    assert_eq!((ONE_BIT.bits(), SIX_BITS.bits()), (1, 6));
    // Three rounds at one bit each pass three checks at six bits with
    // probability 2^-15 per statement, so some early seed must fail.
    let rejected = (0..4u8).any(|seed| {
        let (proof, _, input) = worked_product(&[seed], Some(ONE_BIT));
        assert!(replay_worked(&[seed], &proof, input, Some(ONE_BIT)).is_ok());
        replay_worked(&[seed], &proof, input, Some(SIX_BITS)).is_err()
    });
    assert!(rejected);
}

#[test]
fn vanished_equality_prefix_preserves_later_constraints() {
    let (left, right) = fixture();
    let equality = [Ext2::zero(), value(3), value(5)];
    let challenges = [Ext2::one(), value(7), value(11)];
    let first_equality_factor =
        (Ext2::one() - equality[0]) * (Ext2::one() - challenges[0]) + equality[0] * challenges[0];
    assert_eq!(first_equality_factor, Ext2::zero());
    let mut kernel = EqualityProduct::new(left.clone(), right.clone(), equality.to_vec());
    let input = kernel.input_claim();
    let shape = SumcheckShape::new(3, 2).unwrap();
    let mut channel = new_prover_channel(b"sumcheck-substrate", b"zero-prefix").unwrap();
    let expected = prove_equality_factored::<Fp, Ext2, _, _>(
        &mut kernel,
        &mut FixedProver {
            native: BorrowedProverChannel::<Fp, Ext2>::new(&mut channel, site()),
            challenges,
        },
        23,
        shape,
        id(),
        &equality,
    )
    .unwrap();
    let proof = channel.narg_string().to_vec();
    let verify = |proof: &[u8]| {
        let mut channel = new_verifier_channel(b"sumcheck-substrate", b"zero-prefix", proof)?;
        let terminal = replay_equality_factored::<Fp, Ext2, _>(
            &mut FixedVerifier {
                native: BorrowedVerifierChannel::<Fp, Ext2>::new(&mut channel, site()),
                challenges,
            },
            23,
            shape,
            id(),
            &equality,
            input,
        )?;
        check_terminal(&terminal, &left, &right)?;
        channel.check_eof().map_err(|_| AkitaError::InvalidProof)?;
        Ok::<_, AkitaError>(terminal)
    };
    assert_eq!(verify(&proof).unwrap(), expected);
    let mut mutated = proof;
    mutate_coefficient(&mut mutated, 4);
    assert!(verify(&mutated).is_err());
}

/// Compare the two round decoders on one fixed out-of-range limb.
fn assert_borrowed_noncanonical_round0(
    statement: &[u8],
    proof: &[u8],
    got: &EvaluationClaim<Ext2>,
) {
    let (left, right) = fixture();
    let shape = SumcheckShape::new(3, 2).unwrap();
    let input = Product::new(left.clone(), right.clone()).input_claim();
    let mut noncanonical_32 = [0_u8; 32];
    for (idx, word) in [MODULUS, 11, 22, 33].into_iter().enumerate() {
        noncanonical_32[8 * idx..8 * (idx + 1)].copy_from_slice(&word.to_le_bytes());
    }
    assert!(decode_ext2(&noncanonical_32[..16]).is_err());
    assert!(Ext2::decode_challenges(&noncanonical_32, 1).is_some());
    let r0_site = round_site(site(), 13, 0, SumcheckRole::Challenge);

    let (strict_prover_res, consumed) =
        with_site_ext2_override(r0_site, None, noncanonical_32, || {
            let mut k = Product::new(left, right);
            let mut p = new_prover_channel(b"sumcheck-substrate", statement).unwrap();
            let mut adapter = BorrowedExt2ProverChannel16::new(&mut p, site());
            prove_product::<Fp, Ext2, _, _>(
                &mut k,
                &mut WorkedRounds::new(&mut adapter, TWO_BITS),
                13,
                shape,
                id(),
            )
        });
    assert!(consumed);
    assert!(matches!(strict_prover_res, Err(AkitaError::InvalidProof)));

    let ((nc_proof, nc_terminal, _), consumed) =
        with_site_ext2_override(r0_site, None, noncanonical_32, || {
            worked_product(statement, Some(TWO_BITS))
        });
    assert!(consumed);
    assert_ne!(nc_proof.as_slice(), proof);
    assert_ne!(nc_terminal.point(), got.point());

    let (strict_verify_res, consumed) =
        with_site_ext2_override(r0_site, None, noncanonical_32, || {
            let mut v = new_verifier_channel(b"sumcheck-substrate", statement, &nc_proof)?;
            let mut adapter = BorrowedExt2VerifierChannel16::new(&mut v, site());
            replay_product::<Fp, Ext2, _>(
                &mut WorkedRounds::new(&mut adapter, TWO_BITS),
                13,
                shape,
                id(),
                input,
            )
        });
    assert!(consumed);
    assert!(matches!(strict_verify_res, Err(AkitaError::InvalidProof)));

    let (pooled_verify_res, consumed) =
        with_site_ext2_override(r0_site, None, noncanonical_32, || {
            replay_worked(statement, &nc_proof, input, Some(TWO_BITS))
        });
    assert!(consumed);
    assert_eq!(pooled_verify_res.unwrap(), nc_terminal);
}

/// Check equal canonical points, distinct squeeze positions, and strict noncanonical rejection.
#[test]
fn ext2_16_byte_worked_rounds_replay_and_differ_from_32_byte_codec() {
    use crate::transcript::FieldChannel;

    let statement = b"worked-ext2-16";
    let (left, right) = fixture();
    let mut kernel = Product::new(left.clone(), right.clone());
    let input = kernel.input_claim();
    let shape = SumcheckShape::new(3, 2).unwrap();

    let mut prover = new_prover_channel(b"sumcheck-substrate", statement).unwrap();
    let mut prover_adapter = BorrowedExt2ProverChannel16::new(&mut prover, site());
    let expected = prove_product::<Fp, Ext2, _, _>(
        &mut kernel,
        &mut WorkedRounds::new(&mut prover_adapter, TWO_BITS),
        13,
        shape,
        id(),
    )
    .unwrap();
    let proof = prover.narg_string().to_vec();

    let mut verifier = new_verifier_channel(b"sumcheck-substrate", statement, &proof).unwrap();
    let mut verifier_adapter = BorrowedExt2VerifierChannel16::new(&mut verifier, site());
    let got = replay_product::<Fp, Ext2, _>(
        &mut WorkedRounds::new(&mut verifier_adapter, TWO_BITS),
        13,
        shape,
        id(),
        input,
    )
    .unwrap();
    check_terminal(&got, &left, &right).unwrap();
    assert_eq!(got, expected);

    // On canonical limbs, the 32-byte pooled codec agrees with the 16-byte
    // strict codec on both the proof bytes and the round challenges, while
    // advancing the sponge 16 bytes further before any subsequent absorb.
    let next = prover.challenge_bytes::<16>().unwrap();
    assert_eq!(verifier.challenge_bytes::<16>().unwrap(), next);
    verifier.check_eof().unwrap();
    let (mut pooled, pooled_terminal, _) = worked_product_channel(statement, Some(TWO_BITS));
    assert_eq!(pooled.narg_string(), proof.as_slice());
    assert_eq!(got.point(), pooled_terminal.point());
    assert_ne!(pooled.challenge_bytes::<16>().unwrap(), next);

    // On a controlled noncanonical first limb, the pooled 32-byte codec
    // succeeds and changes the proof, while the strict 16-byte codec aborts
    // on both prover and verifier and the 32-byte verifier accepts.
    assert_borrowed_noncanonical_round0(statement, &proof, &got);

    let mut wrong_work = new_verifier_channel(b"sumcheck-substrate", statement, &proof).unwrap();
    let mut plain = BorrowedExt2VerifierChannel16::new(&mut wrong_work, site());
    let replay = replay_product::<Fp, Ext2, _>(&mut plain, 13, shape, id(), input);
    assert!(replay.is_err() || wrong_work.check_eof().is_err());
}
