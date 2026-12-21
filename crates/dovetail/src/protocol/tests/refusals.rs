use super::*;

#[cfg(feature = "test-hooks")]
mod suite;
#[cfg(feature = "test-hooks")]
pub(super) use suite::run_refusal_suite;

/// The two provers that give one absorbed field another value, each with the
/// stages that may refuse its proof.
///
/// After the changed event every draw of the verifier is another. The
/// refusal does not depend on a coin: every later work step and check
/// passing has negligible probability. The stage that refuses does: the
/// work step that follows the bridge message has 9 bits and those of the
/// bit test one or two bits each, so a later stage may be the first to
/// refuse on another input. Each row lists the stages at or after its
/// changed event.
pub(super) fn absorbed_field_attacks() -> [(&'static str, ProverAttack, &'static [&'static str]); 2]
{
    [
        (
            "bridge widths",
            ProverAttack::Hash(HashFault::OtherBridgeWidths),
            &[
                "hash_and_bridge",
                "verify_native_rounds",
                "receive_v",
                "receive_clear_quotients",
                "verify_native_terminal",
                "verify_arithmetic_rounds",
                "finish_verify_arithmetic",
                "verify_sampler",
                "verify_bit_test",
                "verify_bit_test_seed_work",
                "verify_bit_test_pow",
                "verify_bit_test_terminal",
                "verify_opening",
            ],
        ),
        (
            "bit test header row",
            ProverAttack::OtherBitTestHeaderRow,
            &[
                "verify_bit_test",
                "verify_bit_test_seed_work",
                "verify_bit_test_pow",
                "verify_bit_test_terminal",
            ],
        ),
    ]
}

#[cfg(feature = "test-hooks")]
fn check_envelope_refusals(records: usize, statement: &Statement, control: &[u8]) {
    use akita_types::{
        sample_akita_setup_seed, AkitaSetupSeed, AkitaVerifierSetup, SetupPrefixVerifierRegistry,
        SmallModulusMatrix,
    };
    use dovetail_proof::field::PcsPrime;

    for (outer, inner) in [
        (b"FOREIGN-PROOF-01", b"OTHER-01"),
        (b"FOREIGN-PROOF-02", b"OTHER-02"),
    ] {
        let mut prior = control.to_vec();
        prior[..16].copy_from_slice(outer);
        prior[BODY_MAGIC_AT].copy_from_slice(inner);
        assert_eq!(verify(statement, &prior).unwrap_err(), Error::Magic);
        assert_eq!(last_fail_stage(), "envelope_decode");
        prior[..16].copy_from_slice(&control[..16]);
        assert_eq!(verify(statement, &prior).unwrap_err(), Error::Magic);
        assert_eq!(last_fail_stage(), "");
        let env = ProofEnvelope::decode_for::<P>(&prior).unwrap();
        let root = env.statement;
        let manifest = env.manifest;
        assert!(matches!(
            env.bind_and_decode_body_for::<P>(records, &root, &manifest),
            Err(Error::Magic)
        ));
    }

    // The setup of one installed count is refused for another: the other
    // count is the least installed count that is not `records`.
    let profile = ProofProfile::load(records).unwrap();
    let other_records = installed_sizes()
        .iter()
        .copied()
        .filter(|&count| count != records)
        .min()
        .expect("a second installed record count");
    assert_eq!(other_records, if records == 256 { 512 } else { 256 });
    let other = ProofProfile::load(other_records).unwrap();
    let prepare = || profile.verifier_matrix_job().prepare();
    assert!(other.verifier_setup_job_from_matrix(prepare()).is_err());
    assert!(prepare().setup_job(&other).run().is_err());
    let finish = || {
        profile
            .verifier_setup_job_from_matrix(prepare())
            .unwrap()
            .run()
            .unwrap()
    };
    assert!(finish().admit(&other).is_err());
    let setup = finish().admit(&profile).unwrap();
    let ordinary = sample_akita_setup_seed();
    let foreign = SetupPrefixVerifierRegistry::new(ordinary.clone());
    let expanded = std::sync::Arc::clone(setup.expanded());
    assert!(AkitaVerifierSetup::from_parts(expanded, foreign).is_err());

    let keys = profile.small_modulus_keys();
    if records == 256 {
        assert_eq!(keys.len(), 0);
        return;
    }
    // The rank-two matrix at ring degree 1,024 is that of 1,024 records.
    if records != 1024 {
        return;
    }
    assert_eq!(keys.len(), 1);
    let mut key = keys[0];
    assert_eq!(key.prime.modulus(), 8_404_993);
    assert_eq!((key.rows, key.cols, key.ring_dimension), (2, 512, 1024));
    let compact = setup.expanded().small_modulus_matrix(&key).unwrap();
    assert_eq!(compact.field().num_field_elements(), 0);
    let centered: &[i32] = compact.centered();
    assert_eq!(centered.len(), 2 * 512 * 1024);
    assert!(!compact.matches_seed(&ordinary).unwrap());
    let seed = AkitaSetupSeed::shake128_paged_v1(ordinary.seed);
    assert!(compact.matches_seed(&seed).unwrap());

    // Independent SHAKE128 vector for the other rank-two width. On page 78
    // word 4_294_963_648 must be discarded before accepted coefficient 1436.
    key.cols = 2048;
    let vector = SmallModulusMatrix::<PcsPrime>::derive_centered_only(
        &AkitaSetupSeed::shake128_paged_v1([11; 32]),
        key,
    )
    .unwrap();
    let at = 313 * 1024 + 412;
    assert_eq!(
        &vector.centered()[at - 2..at + 3],
        &[-2_688_227, -253_960, 2_587_850, 1_256_622, 3_397_440]
    );
}

/// The stage that refuses a false hint bit depends on the sign bit of the cell, a fact of
/// the witness and not of the record count: the arithmetic stage runs before the native
/// terminal and checks the weights of the native stage against the committed cells, in
/// which the step is `h(2s - 1)`. A prover that runs its native stage with the step `+1`
/// at a cell whose committed sign bit is zero is therefore refused at
/// `finish_verify_arithmetic`. The congruence is false for it too: with the arithmetic terminal
/// skipped it is refused at `verify_native_terminal`, and it is accepted only when both
/// are skipped.
pub(super) fn run_false_hint_against_sign(records: usize) {
    let (statement, sigs) = generate_real_batch(records, 4);
    let slices = sig_slices(&sigs);
    let honest = prove_inner(&statement, &slices, None, ProverAttack::Honest)
        .expect("the honest prover completes");
    verify(&statement, &honest).expect("honest proof accepted");
    let forged = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::FalseUseHintStepAgainstSign,
    )
    .expect("false hint against the sign bit proves");
    assert_ne!(
        forged, honest,
        "false hint against the sign bit must alter the proof"
    );
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "finish_verify_arithmetic");
    with_skip_arithmetic_terminal(|| {
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "verify_native_terminal");
        with_native_mutations(
            NativeVerifyMutations {
                skip_native_terminal: true,
                ..NativeVerifyMutations::default()
            },
            || {
                verify(&statement, &forged).expect(
                    "accepted only with the arithmetic and the native terminal both skipped",
                );
            },
        );
    });
}

/// The whole refusal suite with every verify of it reading one kept setup:
/// each honest control is accepted and each refused proof is refused with
/// the error and under the stage that the suite asserts for the verifier
/// that builds its setup. The count shows that every verify of the suite
/// that loads a profile on the suite's thread did read the kept setup.
#[cfg(feature = "test-hooks")]
pub(super) fn run_refusal_suite_with_kept_setup(records: usize) {
    let setup = std::sync::Arc::new(VerifierSetup::new(records).expect("kept setup"));
    assert_eq!(setup.records(), records);
    assert_eq!(
        setup.manifest_digest(),
        ProofProfile::load(records)
            .expect("load profile")
            .manifest_digest()
    );
    let ((), verifies) = with_setup_on_this_thread(setup, || run_refusal_suite(records));
    assert_eq!(
        verifies,
        kept_suite_verifies(),
        "records={records}: verifies of the suite that read the kept setup"
    );
}

/// The verifies of the refusal suite that read the setup placed on the
/// suite's thread, at any record count: every verify of the suite that
/// loads a profile on that thread. Eight reads exercise the false-claim seam. Four more run in a build without the
/// verifier's pool: the rows that set one and two workers side by side run
/// their verifies on a pool's own threads where the build has one, to take
/// the setup path of each worker count, and those verifies derive their
/// setup. A row added to the suite moves this count; a verify moved to
/// another thread lowers it, and that verify no longer reads the setup.
///
/// The main suite reads 61 profiles. Two prior body tags, two commitment
/// lengths, one cap control, two quartic bounds, two seed encodings and EOF
/// add ten. The additional rows count 8 framing, 18 hash, 29 native and clear,
/// 1 order, 20 codec and sampler, 6 quartic and 8 seed reads. The order
/// row observes the old-order prover and verifies once in production order.
/// Place 8 adds 12 reads (six binding, two indexed, four session)
/// plus two seam reads under `test-hooks`.
/// The root-row and opening controls add another 16.
#[cfg(feature = "test-hooks")]
fn kept_suite_verifies() -> usize {
    let with_the_seam = 8;
    let on_the_suite_thread_without_a_pool = if cfg!(feature = "parallel-verifier") {
        0
    } else {
        4
    };
    189 + with_the_seam + on_the_suite_thread_without_a_pool
}

/// Compare the actual stage as well as the refusal. For some proofs several
/// downstream stages are possible, depending on the transcript draws. Both
/// verifiers run before either answer is asserted, and the answer of the
/// kept setup is asserted first under its own message, so that a failure
/// names the path that gave the wrong answer.
#[track_caller]
pub(super) fn format_refusal_with_kept_setup(
    kept: &VerifierSetup,
    statement: &Statement,
    proof: &[u8],
    error: Error,
) -> &'static str {
    let cold = verify_admitting(statement, proof).map(|report| report.records());
    let cold_stage = last_fail_stage();
    let with_kept =
        verify_admitting_with_setup(kept, statement, proof).map(|report| report.records());
    let kept_stage = last_fail_stage();
    let wanted = Err(Refusal::Other(error));
    assert_eq!(
        with_kept, wanted,
        "kept setup: answer at stage {kept_stage:?}"
    );
    assert_eq!(cold, wanted, "fresh setup: answer at stage {cold_stage:?}");
    assert_eq!(
        kept_stage, cold_stage,
        "the kept setup and the fresh setup refuse at one stage"
    );
    cold_stage
}

/// Run `job` on a pool of `workers` threads of its own.
#[cfg(feature = "parallel-verifier")]
pub(super) fn on_pool<R: Send>(workers: usize, job: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .expect("rayon pool")
        .install(job)
}

/// The verifier's answer and the stage it names, on a pool of `workers` threads.
#[cfg(feature = "parallel-verifier")]
pub(super) fn verdict_on_pool(
    workers: usize,
    statement: &Statement,
    proof: &[u8],
    bad_key_at: Option<usize>,
) -> (Result<usize, Refusal>, &'static str) {
    on_pool(workers, || {
        let answer = verify_admitting_with_key_override(statement, proof, bad_key_at)
            .map(|report| report.records());
        (answer, last_fail_stage())
    })
}

/// Run `job` where the verifier takes the setup path of `workers` workers.
#[cfg(feature = "parallel-verifier")]
pub(super) fn on_setup_path<R: Send>(workers: usize, job: impl FnOnce() -> R + Send) -> R {
    on_pool(workers, job)
}

/// Run `job` on the calling thread: a build without the verifier's pool has
/// one setup path.
#[cfg(not(feature = "parallel-verifier"))]
pub(super) fn on_setup_path<R: Send>(_workers: usize, job: impl FnOnce() -> R + Send) -> R {
    job()
}

pub(super) fn assert_stage_order(
    records: usize,
    prover_events: Vec<&'static str>,
    verifier_events: Vec<&'static str>,
) {
    assert_eq!(
        prover_events,
        [
            "prover:commit-g",
            "prover:hash-relation",
            "prover:hash-batch-scalars",
            "prover:bridge-point",
            "prover:native-start",
            "prover:native-pair",
            "prover:commit-v",
            "prover:clear-quotients",
            "prover:record-point",
            "prover:linear-reduction-claim",
            "prover:linear-challenge-claim",
            "prover:usehint-point",
            "prover:sampler-read-claim",
            "prover:sampler-read-scalar",
            "prover:sampler-sign-claim",
            "prover:sampler-zero-check-points",
        ],
        "records={records}: prover order"
    );
    assert_eq!(
        verifier_events,
        [
            "verifier:commit-g",
            "verifier:hash-relation",
            "verifier:hash-batch-scalars",
            "verifier:bridge-point",
            "verifier:native-start",
            "verifier:native-pair",
            "verifier:commit-v",
            "verifier:clear-quotients",
            "verifier:record-point",
            "verifier:linear-reduction-claim",
            "verifier:linear-challenge-claim",
            "verifier:usehint-point",
            "verifier:sampler-read-claim",
            "verifier:sampler-read-scalar",
            "verifier:sampler-sign-claim",
            "verifier:sampler-zero-check-points",
        ],
        "records={records}: verifier order"
    );
}
