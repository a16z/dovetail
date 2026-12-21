use super::*;

#[cfg(feature = "parallel-verifier")]
mod parallel_refusals;

#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "check each retained refusal and its control at every size"
)]
#[cfg(feature = "test-hooks")]
pub(super) fn run_r2_rejection_rows(
    records: usize,
    statement: &Statement,
    slices: &[&[u8]],
    control: &[u8],
    hash_stage_offsets: (usize, usize),
    v_start: usize,
    arithmetic_start: usize,
    seed_nonce: usize,
    control_seed: [u8; 32],
    opening_start: usize,
    control_proof_ranges: &[akita_transcript::ProofMessageRange],
    control_verify_events: &[akita_transcript::TranscriptEvent],
    control_verify_census: &[dovetail_proof::work::census::Event],
    control_candidate_traces: &[dovetail_proof::work::census::CandidateTrace],
) {
    use dovetail_proof::work::census;

    let control_env = ProofEnvelope::decode_for::<P>(control).expect("control envelope");
    let (control_records, control_root, control_manifest) = (
        control_env.records,
        control_env.statement,
        control_env.manifest,
    );
    let control_body = control_env
        .bind_and_decode_body_for::<P>(records, &control_root, &control_manifest)
        .expect("control body");
    let honest_work_steps = census::work_steps(control_verify_census);
    let rows = RejectionRows {
        records,
        statement,
        slices,
        control,
        hash_stage_offsets,
        v_start,
        arithmetic_start,
        seed_nonce,
        control_seed,
        opening_start,
        control_proof_ranges,
        control_verify_events,
        control_verify_census,
        control_candidate_traces,
        control_records,
        control_root,
        control_manifest,
        control_body: &control_body,
        honest_work_steps: &honest_work_steps,
    };

    rejection_framing::envelope(&rows);
    rejection_framing::hash_and_bridge(&rows);
    rejection_framing::native_and_clear(&rows);
    rejection_framing::hash_order(&rows);
    rejection_challenges::codecs_and_sampler(&rows);
    rejection_challenges::quartic_work(&rows);
    rejection_opening::projection_seed(&rows);
    rejection_opening::root_row(&rows);
}

#[test]
fn protocol_false_hint_against_sign_is_refused_by_both_checks() {
    run_false_hint_against_sign(256);
}

#[test]
#[ignore = "proves 4,096 records"]
fn protocol_false_hint_against_sign_is_refused_by_both_checks_at_4096() {
    run_false_hint_against_sign(4096);
}

/// Section 6.2. A retry changes only the suffix starting at the seed
/// nonce. Exhaustion returns no proof, and the hook cannot leak to the
/// next proof on the same thread.
#[test]
fn projection_retry_replays_and_exhaustion_returns_no_proof() {
    let (statement, signatures) = generate_real_batch(256, 4);
    let slices = sig_slices(&signatures);
    let run = || prove(&statement, &slices);
    let first = run().expect("first proof");
    let start = last_seed_offset();
    let retried = with_forced_cap_failures(1, run).expect("retry");
    assert_eq!(last_seed_offset(), start);
    let prefix_and_nonce = |proof: &[u8]| {
        let env = ProofEnvelope::decode_for::<P>(proof).expect("envelope");
        let (root, manifest) = (env.statement, env.manifest);
        let body = env
            .bind_and_decode_body_for::<P>(256, &root, &manifest)
            .expect("body");
        let stream = body.native;
        // In the canonical 0..256 range the first byte equals the nonce.
        let nonce = stream[start];
        if nonce >= 128 {
            assert_eq!(stream[start + 1], 1);
        }
        (stream[..start].to_vec(), nonce)
    };
    let (before, first_nonce) = prefix_and_nonce(&first);
    let (after, later_nonce) = prefix_and_nonce(&retried);
    assert_eq!(before, after);
    assert!(later_nonce > first_nonce);
    verify(&statement, &first).expect("first proof verifies");
    verify(&statement, &retried).expect("retry verifies");
    assert_eq!(
        with_forced_cap_failures(256, run).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(run().expect("restored"), first);
}

#[cfg(feature = "test-hooks")]
#[test]
fn protocol_refusal_suite_with_honest_controls() {
    run_refusal_suite(256);
}

#[cfg(feature = "test-hooks")]
#[test]
fn protocol_refusal_suite_at_1024() {
    run_refusal_suite(1024);
}

#[cfg(feature = "test-hooks")]
#[test]
#[ignore = "runs the full protocol refusal suite at 4,096 records"]
fn protocol_refusal_suite_at_4096() {
    run_refusal_suite(4096);
}

#[cfg(feature = "test-hooks")]
#[test]
#[ignore = "runs the full protocol refusal suite at 32,768 records"]
fn protocol_refusal_suite_at_32768() {
    run_refusal_suite(32768);
}

/// Two verifies at once read one kept setup: an honest proof is accepted on
/// one thread while a changed proof is refused on another.
#[test]
fn kept_setup_serves_two_verifies_at_once() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let control = prove(&statement, &sig_slices(&sigs)).expect("honest proof");
    let mut changed = control.clone();
    let last = changed.len() - 1;
    changed[last] ^= 1;
    let kept = VerifierSetup::new(256).expect("setup of 256 records");
    let started = std::sync::Barrier::new(2);
    for _ in 0..4 {
        let (accepted, refused) = std::thread::scope(|scope| {
            let honest = scope.spawn(|| {
                started.wait();
                verify_with_setup(&kept, &statement, &control).map(|report| report.records())
            });
            let false_one = scope.spawn(|| {
                started.wait();
                verify_with_setup(&kept, &statement, &changed).map(|report| report.records())
            });
            (
                honest.join().expect("the accepting verify ends"),
                false_one.join().expect("the refusing verify ends"),
            )
        });
        assert_eq!(accepted, Ok(256));
        assert!(refused.is_err(), "{refused:?}");
    }
}

#[cfg(feature = "test-hooks")]
#[test]
fn protocol_refusal_suite_with_kept_setup() {
    run_refusal_suite_with_kept_setup(256);
}

#[cfg(feature = "test-hooks")]
#[test]
fn protocol_refusal_suite_with_kept_setup_at_4096() {
    run_refusal_suite_with_kept_setup(4096);
}

#[cfg(feature = "test-hooks")]
#[test]
fn protocol_refusal_suite_with_kept_setup_at_1024() {
    run_refusal_suite_with_kept_setup(1024);
}

#[cfg(feature = "test-hooks")]
#[test]
#[ignore = "runs the full protocol refusal suite at 32,768 records"]
fn protocol_refusal_suite_with_kept_setup_at_32768() {
    run_refusal_suite_with_kept_setup(32768);
}

/// The forced root opens the honest session on each changed statement.
#[cfg(feature = "test-hooks")]
#[test]
fn kept_setup_forced_root_refusals() {
    use dovetail_tables::{profile::LaneProfile, public::RecordKeys};

    let (statement, sigs) = generate_real_batch(256, 4);
    let proof = prove(&statement, &sig_slices(&sigs)).expect("honest proof");
    let (keys, messages) = StatementView::from(&statement).row_slices();
    let lane = LaneProfile::new(P::SET, 256).expect("lane");
    let admitted = RecordKeys::for_verifier(lane, &keys).expect("admit keys");
    let hashes = admitted.tables().key_hashes().unwrap();
    let mus = message_representatives(&messages, hashes).expect("honest representatives");
    let root = statement_root_of(&statement);
    let key = with_key_byte_changed(&statement);
    let message = with_message_byte_changed(&statement);

    let kept = std::sync::Arc::new(VerifierSetup::new(256).expect("kept setup"));
    let ((), reads) = with_setup_on_this_thread(kept, || {
        let verify_seam = |input: &Statement, forced_root, forced_mus| {
            let seam = StatementBindingSeam {
                forced_root,
                forced_mus,
            };
            let answer = verify_admitting_with_statement_seam(input, &proof, seam)
                .map(|report| report.records());
            (answer, last_fail_stage())
        };
        let refused = Err(Refusal::Other(Error::InvalidProof));
        assert_eq!(
            verify_seam(&statement, Some(root), Some(mus.clone())),
            (Ok(256), "")
        );
        for changed in [&message, &key] {
            assert_eq!(
                verify_seam(changed, Some(root), None),
                (refused, "hash_and_bridge")
            );
        }
        assert_eq!(
            verify_seam(&key, Some(root), Some(mus.clone())),
            (refused, "verify_native_terminal")
        );
        assert_eq!(
            verify_seam(&message, Some(root), Some(mus.clone())),
            (Ok(256), "")
        );
        // One bit of the upper half of the forced 32-byte digest: refused at
        // the binding against the honest envelope.
        let mut upper = root;
        upper[24] ^= 0x04;
        assert_eq!(
            verify_seam(&statement, Some(upper), Some(mus.clone())),
            (
                Err(Refusal::Other(Error::StatementMismatch)),
                "envelope_bind"
            )
        );
        let mut other_mus = mus;
        other_mus[255][63] ^= 0x80;
        assert_eq!(
            verify_seam(&statement, None, Some(other_mus)),
            (refused, "hash_and_bridge")
        );
    });
    assert_eq!(reads, 7, "each call through the seam read the kept setup");
}

#[test]
fn relabelled_session_is_refused_with_fresh_and_kept_setup() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let slices = sig_slices(&sigs);
    let own = prove(&statement, &slices).expect("honest proof");
    let kept = VerifierSetup::new(256).expect("kept setup");
    verify_admitting_with_setup(&kept, &statement, &own).expect("honest proof accepted");
    let refused =
        |proof: &[u8], error| format_refusal_with_kept_setup(&kept, &statement, proof, error);

    // Start with a proof that uses a different transcript even after all
    // framing fields have been restored. Each repair exposes the next check.
    let mut prior = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::SessionOfAnotherBuild(binding::SessionConstant::TranscriptVersion),
    )
    .expect("proof under another transcript version");
    prior[..16].copy_from_slice(b"FOREIGN-PROOF-01");
    prior[BODY_MAGIC_AT].copy_from_slice(b"OTHER-01");
    prior[ROOT_AT.start] ^= 1;
    prior[MANIFEST_AT.start] ^= 1;
    assert_eq!(refused(&prior, Error::Magic), "envelope_decode");
    prior[..16].copy_from_slice(&own[..16]);
    assert_eq!(refused(&prior, Error::StatementMismatch), "envelope_bind");
    #[cfg(feature = "test-hooks")]
    {
        let seam = StatementBindingSeam {
            forced_root: Some(prior[ROOT_AT].try_into().unwrap()),
            forced_mus: None,
        };
        assert_eq!(
            verify_admitting_with_statement_seam(&statement, &prior, seam).unwrap_err(),
            Refusal::Other(Error::StatementMismatch)
        );
        assert_eq!(last_fail_stage(), "envelope_bind");
    }
    prior[MANIFEST_AT].copy_from_slice(&own[MANIFEST_AT]);
    assert_eq!(refused(&prior, Error::StatementMismatch), "envelope_bind");
    prior[ROOT_AT].copy_from_slice(&own[ROOT_AT]);
    prior[MANIFEST_AT.start] ^= 1;
    assert_eq!(refused(&prior, Error::StatementMismatch), "envelope_bind");
    prior[MANIFEST_AT].copy_from_slice(&own[MANIFEST_AT]);
    refused(&prior, Error::Magic);
    prior[BODY_MAGIC_AT].copy_from_slice(&own[BODY_MAGIC_AT]);
    assert_eq!(refused(&prior, Error::InvalidProof), "hash_and_bridge");
}

/// Dovetail v1: the 32-byte statement digest of the envelope is compared with the
/// verifier's in its whole width, with a fresh setup and with a kept one: one
/// bit changed in any of its 32 bytes is refused at the envelope binding. An
/// envelope cut inside its fixed part of 96 bytes is refused while it is
/// decoded, and one carrying a 64-byte root (the old format width) is refused
/// at decoding or binding, including when the bytes read as its body length
/// are mended.
#[test]
fn statement_root_is_compared_in_its_whole_width() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let own = prove(&statement, &sig_slices(&sigs)).expect("honest proof");
    let kept = VerifierSetup::new(256).expect("kept setup");
    verify_admitting_with_setup(&kept, &statement, &own).expect("honest proof accepted");
    assert_eq!(own[ROOT_AT], statement_root_of(&statement));
    let refused =
        |proof: &[u8], error| format_refusal_with_kept_setup(&kept, &statement, proof, error);

    for at in ROOT_AT {
        let mut flipped = own.clone();
        flipped[at] ^= 0x10;
        assert_eq!(
            refused(&flipped, Error::StatementMismatch),
            "envelope_bind",
            "digest byte at {at}"
        );
    }

    // Cuts across the 32-byte digest, 32-byte manifest digest, 4-byte body
    // length, and right at the end of the 96-byte fixed part.
    for cut in [28, 43, 44, 59, 60, 91, 92, 95, 96] {
        assert_eq!(
            refused(&own[..cut], Error::Truncated),
            "envelope_decode",
            "cut at {cut}"
        );
    }

    // Inserting 32 extra bytes behind the 32-byte digest simulates old format's
    // 64-byte root width: the decoder reads the 32 extra bytes as the manifest
    // digest and the leading 4 bytes of the real manifest as the body length.
    let extra = [0xa5_u8; 32];
    let mut wide_root = own[..60].to_vec();
    wide_root.extend_from_slice(&extra);
    wide_root.extend_from_slice(&own[60..]);
    let decoded = ProofEnvelope::decode_for::<P>(&wide_root);
    match &decoded {
        Err(error) => {
            assert!(
                matches!(
                    error,
                    Error::ProofLength | Error::Truncated | Error::TrailingBytes
                ),
                "{error:?}"
            );
            assert_eq!(refused(&wide_root, *error), "envelope_decode");
        }
        Ok(envelope) => {
            assert_ne!(envelope.manifest, own[MANIFEST_AT]);
            assert_eq!(
                refused(&wide_root, Error::StatementMismatch),
                "envelope_bind"
            );
        }
    }

    // With the four bytes read as the body length (92..96) mended, decoding
    // succeeds with `extra` in the manifest slot and binding refuses it.
    let mended = with_the_body_length_read_here_mended(&wide_root);
    let read = ProofEnvelope::decode_for::<P>(&mended).expect("the mended envelope decodes");
    assert_eq!(read.statement, own[28..60]);
    assert_eq!(read.manifest, extra);
    assert_eq!(refused(&mended, Error::StatementMismatch), "envelope_bind");
}

/// Dovetail v1: owned `Statement` and indexed `BinaryStatement` produce identical
/// `ParallelHash256` statement digests and identical verifier verdicts.
#[test]
fn protocol_indexed_and_owned_statements_match_parallel_hash_binding() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let proof = prove(&statement, &sig_slices(&sigs)).expect("honest proof");
    let indexed = BinaryStatement::decode(statement.encode()).expect("decode binary statement");

    let (owned_keys, owned_msgs) = StatementView::Records(&statement).row_slices();
    let (indexed_keys, indexed_msgs) = StatementView::Binary(&indexed).row_slices();
    assert_eq!(owned_keys, indexed_keys);
    assert_eq!(owned_msgs, indexed_msgs);

    let owned_digest =
        binding::statement_digest_for::<P>(&owned_keys, &owned_msgs).expect("owned digest");
    let indexed_digest =
        binding::statement_digest_for::<P>(&indexed_keys, &indexed_msgs).expect("indexed digest");
    assert_eq!(owned_digest, statement.digest());
    assert_eq!(indexed_digest, owned_digest);
    assert_eq!(proof[ROOT_AT], indexed_digest);

    let owned_report = verify_admitting(StatementView::Records(&statement), &proof)
        .expect("owned statement verifies");
    let indexed_report = verify_admitting(StatementView::Binary(&indexed), &proof)
        .expect("indexed statement verifies");
    assert_eq!(owned_report.records(), 256);
    assert_eq!(indexed_report.records(), 256);

    let changed = with_message_byte_changed(&statement);
    let changed_indexed =
        BinaryStatement::decode(changed.encode()).expect("decode changed binary statement");
    assert_eq!(
        verify_admitting(StatementView::Binary(&changed_indexed), &proof).unwrap_err(),
        Refusal::Other(Error::StatementMismatch)
    );
    assert_eq!(last_fail_stage(), "envelope_bind");
}

/// A kept setup holds the whole shared matrix and, where the profile commits
/// `G` modulo the small prime, that group's matrix; a setup of 256 records
/// holds no small-modulus matrix.
#[test]
fn kept_setup_holds_the_matrices_of_its_profile() {
    let entry = std::mem::size_of::<dovetail_proof::field::PcsPrime>();
    let entries = 2 * 512 * 1024;
    for (records, small_modulus_entries) in [(256_usize, 0_usize), (1024, entries)] {
        let profile = ProofProfile::load(records).expect("load profile");
        let held = VerifierSetup::new(records)
            .expect("kept setup")
            .held_matrix_bytes();
        assert_eq!(
            held.shared_matrix,
            profile
                .verifier_matrix_capacity()
                .expect("verifier matrix capacity")
                .num_field_elements
                * entry,
            "records={records}: the shared matrix is held whole"
        );
        assert_eq!(
            held.small_modulus_matrices,
            small_modulus_entries * std::mem::size_of::<i32>(),
            "records={records}"
        );
        assert_eq!(
            held.total(),
            held.shared_matrix + held.small_modulus_matrices + held.terminal_matrices
        );
    }
    VerifierSetup::new(512).expect("setup of 512 records");
    for records in [513, 65_535, 65_537, 131_072] {
        assert_eq!(
            VerifierSetup::new(records).err(),
            Some(Error::RecordCount),
            "no layout is installed for {records} records"
        );
    }
}

/// Each installed count has a distinct manifest digest. Different catalogs
/// alone could explain this property even if the digest omitted the count.
#[test]
fn manifest_digests_of_the_installed_record_counts_are_pairwise_distinct() {
    let sizes = installed_sizes();
    assert_eq!(
        sizes,
        &[256, 512, 1_024, 2_048, 4_096, 8_192, 16_384, 32_768, 65_536]
    );
    let digests: Vec<[u8; 32]> = sizes
        .iter()
        .map(|&records| {
            *ProofProfile::load(records)
                .unwrap_or_else(|e| panic!("load profile of {records} records: {e:?}"))
                .manifest_digest()
        })
        .collect();
    for (i, first) in digests.iter().enumerate() {
        for (j, second) in digests.iter().enumerate().skip(i + 1) {
            assert_ne!(
                first, second,
                "the profiles of {} and {} records have one manifest digest",
                sizes[i], sizes[j]
            );
        }
    }
}

/// A setup for another count fails at `setup_manifest`. The same proof
/// passes with a setup for the statement's count.
#[test]
fn kept_setup_of_another_record_count_is_refused() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let control = prove(&statement, &sig_slices(&sigs)).expect("honest proof");
    let own = VerifierSetup::new(256).expect("setup of 256 records");
    let other = VerifierSetup::new(1024).expect("setup of 1,024 records");
    assert_ne!(own.manifest_digest(), other.manifest_digest());
    assert_eq!(
        verify_admitting_with_setup(&own, &statement, &control).map(|report| report.records()),
        Ok(256)
    );
    assert_eq!(last_fail_stage(), "");
    assert_eq!(
        verify_admitting_with_setup(&other, &statement, &control).map(|report| report.records()),
        Err(Refusal::Other(Error::ManifestUnavailable))
    );
    assert_eq!(last_fail_stage(), "setup_manifest");
    assert_eq!(
        verify_with_setup(&other, &statement, &control).map(|report| report.records()),
        Err(Error::ManifestUnavailable)
    );
    assert_eq!(
        verify_with_setup(&own, &statement, &control).map(|report| report.records()),
        Ok(256)
    );
    // The 256-record setup still serves its own count on the admitting path.
    assert_eq!(
        verify_admitting_with_setup(&own, &statement, &control).map(|report| report.records()),
        Ok(256)
    );
    // The setup that was refused is unchanged and still serves its own count (1,024).
    let (other_statement, other_sigs) = generate_real_batch(1024, 4);
    let other_control =
        prove(&other_statement, &sig_slices(&other_sigs)).expect("honest 1,024-record proof");
    assert_eq!(
        verify_admitting_with_setup(&other, &other_statement, &other_control)
            .map(|report| report.records()),
        Ok(1024)
    );
    assert_eq!(last_fail_stage(), "");
    assert_eq!(
        verify_with_setup(&other, &other_statement, &other_control).map(|report| report.records()),
        Ok(1024)
    );
}

/// Accepted and refused proofs get the same answer under the same stage from
/// the verifier that builds its setup and from the one that reads a kept
/// setup, on one thread and on fourteen, and one kept setup serves all of
/// them in turn. The last row is refused by the per-key pass, which on
/// fourteen workers starts beside the front and on one worker runs beside
/// the bit test and the opening.
#[cfg(feature = "parallel-verifier")]
#[test]
fn kept_setup_gives_the_same_answers_and_stages_on_1_and_14_threads() {
    parallel_refusals::compare_kept_and_fresh_setup();
}

#[test]
fn protocol_proof_bytes_deterministic_at_256() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let slices = sig_slices(&sigs);
    let p1 = prove(&statement, &slices).expect("first prove");
    let p2 = prove(&statement, &slices).expect("second prove");
    assert_eq!(
        p1, p2,
        "protocol prover must produce identical proof bytes across runs"
    );
}

/// A proof that the front refuses and that the per-key pass would refuse too
/// is refused by the front, with the front's stage, on one worker (where the
/// pass starts after the front) and on several (where it starts beside it).
/// The controls show that each refusal exists alone on the same pool: the
/// key refusal of the pass for an honest proof, which also shows that the
/// mutation reaches the pass on the pool's threads, and the terminal refusal
/// of the pass for the forged proof once the front's two checks are skipped.
/// Every row runs twice on each pool: with the setup built in the verify and
/// with a kept setup handed to the verify on the pool's thread.
#[cfg(feature = "parallel-verifier")]
#[test]
fn front_refusal_is_reported_before_a_refusal_of_the_key_pass_on_every_pool() {
    parallel_refusals::front_before_key_pass();
}

/// A proof that the opening refuses and whose per-key pass refuses too is
/// refused with the refusal and under the stage of the pass, on one worker
/// (where the pass runs after the bit test and the opening) and on several
/// (where it runs beside them): the verifier reads the result of the pass
/// before that of the bit test and the opening. The control shows the
/// opening's refusal alone on the same pool. Every row runs twice on each
/// pool: with the setup built in the verify and with a kept setup handed to
/// the verify on the pool's thread.
#[cfg(feature = "parallel-verifier")]
#[test]
fn key_pass_refusal_is_reported_before_a_refusal_of_the_opening_on_every_pool() {
    parallel_refusals::key_pass_before_opening();
}

/// The representatives that the verifier makes beside the statement digest are
/// those of hashing every record on its own, on one thread and on fourteen.
#[cfg(feature = "parallel-verifier")]
#[test]
#[allow(
    clippy::redundant_closure_for_method_calls,
    reason = "the closure keeps the receiver visible"
)]
fn message_representatives_match_per_record_hashing_on_1_and_14_threads() {
    use dovetail_mldsa::public::mu_from_tr;
    use dovetail_tables::{profile::LaneProfile, public::RecordKeys};

    let (statement, _) = generate_real_batch(256, 8);
    let lane = LaneProfile::new(P::SET, 256).expect("lane");
    let key_slices: Vec<&[u8]> = statement
        .records()
        .iter()
        .map(|r| r.public_key().as_slice())
        .collect();
    let admitted = RecordKeys::for_verifier(lane, &key_slices).expect("admit keys");
    let key_hashes = admitted.tables().key_hashes().unwrap();
    let messages: Vec<&[u8]> = statement.records().iter().map(|r| r.message()).collect();
    let expected: Vec<[u8; 64]> = messages
        .iter()
        .zip(key_hashes)
        .map(|(message, hash)| mu_from_tr(hash, message, b"").expect("representative"))
        .collect();
    for workers in [1, 14] {
        let made = on_pool(workers, || message_representatives(&messages, key_hashes));
        assert_eq!(made.as_ref(), Ok(&expected), "workers={workers}");
    }
    assert_eq!(
        message_representatives(&messages[1..], key_hashes),
        Err(Error::InvalidProof),
        "a representative needs the hash of its own record's key"
    );
}

/// A proof that is false only at the opening (the commitment of `G` is made
/// of a table with one cell changed, while every stage before the opening
/// runs on the unchanged table) is refused with `InvalidProof` under the stage `verify_opening` on every
/// path by which the build prepares the opening's setup, and the same prover
/// without the change is accepted on each. With the verifier's pool the
/// paths are the one of a single worker (the shared matrix is streamed) and
/// the one of several workers (the shared matrix is expanded on the pool);
/// a build without the pool has the serial path alone.
#[test]
fn a_proof_false_only_at_the_opening_is_refused_there_on_every_setup_path() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let slices = sig_slices(&sigs);
    let made = |flip: bool| {
        prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::CommitFlippedBitInG { idx: 17, flip },
        )
        .expect("the prover completes")
    };
    let (control, forged) = (made(false), made(true));
    assert_ne!(control, forged, "the changed cell must change the proof");

    #[cfg(feature = "parallel-verifier")]
    let paths = [("one worker", 1_usize), ("fourteen workers", 14)];
    #[cfg(not(feature = "parallel-verifier"))]
    let paths = [("serial build", 1_usize)];
    for (name, workers) in paths {
        let answer = |proof: &[u8]| {
            on_setup_path(workers, || {
                (verify(&statement, proof).map(|_| ()), last_fail_stage())
            })
        };
        assert_eq!(answer(&control), (Ok(()), ""), "{name}: control");
        assert_eq!(
            answer(&forged),
            (Err(Error::InvalidProof), "verify_opening"),
            "{name}: forged"
        );
    }
}

/// The default per-key expansion path (paired SHA3 on AArch64 with SHA3) and
/// the portable fallback must produce identical verification verdicts and
/// identical refusing stages across honest proofs and refusal rows at 256.
#[test]
fn paired_expansion_keeps_verify_result_and_refusing_stage_at_256() {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if !std::arch::is_aarch64_feature_detected!("sha3") {
        assert!(
            std::env::var_os("DOVETAIL_REQUIRE_AARCH64_SHA3").is_none(),
            "DOVETAIL_REQUIRE_AARCH64_SHA3 is set but CPU lacks sha3"
        );
        eprintln!(
            "SKIPPED paired SHA3 arm in paired_expansion_keeps_verify_result_and_refusing_stage_at_256: CPU lacks aarch64 sha3 feature (running portable-vs-portable fallback check only)"
        );
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )))]
    {
        eprintln!(
            "SKIPPED paired SHA3 arm in paired_expansion_keeps_verify_result_and_refusing_stage_at_256: target is not little-endian aarch64 with neon (running portable-vs-portable fallback check only)"
        );
    }

    let run_both = |statement: &Statement,
                    proof: &[u8],
                    bad_key_at: Option<usize>,
                    base_mutations: NativeVerifyMutations,
                    expected_ok: bool,
                    expected_refusal: Option<Refusal>,
                    expected_stage: &str,
                    label: &str| {
        let mut portable_mut = base_mutations;
        portable_mut.force_portable_expand = true;

        let default_res = with_native_mutations(base_mutations, || {
            let r = verify_admitting_with_key_override(statement, proof, bad_key_at)
                .map(|rep| rep.records());
            (r, last_fail_stage())
        });
        let portable_res = with_native_mutations(portable_mut, || {
            let r = verify_admitting_with_key_override(statement, proof, bad_key_at)
                .map(|rep| rep.records());
            (r, last_fail_stage())
        });
        assert_eq!(
            default_res, portable_res,
            "{label}: default vs portable verdict/stage"
        );
        if expected_ok {
            assert_eq!(default_res, (Ok(256), ""), "{label}: expected accept");
        } else {
            assert_eq!(
                default_res.0,
                Err(expected_refusal.expect("expected refusal")),
                "{label}: refusal"
            );
            assert_eq!(default_res.1, expected_stage, "{label}: refusing stage");
        }
    };

    let (statement, sigs) = generate_real_batch(256, 4);
    let slices = sig_slices(&sigs);
    let control = prove_inner(&statement, &slices, None, ProverAttack::Honest)
        .expect("honest control proves");

    // Honest proof (4 distinct keys, batched and single-key paths).
    run_both(
        &statement,
        &control,
        None,
        NativeVerifyMutations::default(),
        true,
        None,
        "",
        "honest-4keys-batched",
    );
    run_both(
        &statement,
        &control,
        None,
        NativeVerifyMutations {
            single_key_path: true,
            ..NativeVerifyMutations::default()
        },
        true,
        None,
        "",
        "honest-4keys-single",
    );

    // Honest proof with 20 distinct keys (spans more than one 16-key tile).
    let (stmt20, sigs20) = generate_real_batch(256, 20);
    let slices20 = sig_slices(&sigs20);
    let control20 = prove_inner(&stmt20, &slices20, None, ProverAttack::Honest)
        .expect("honest 20-key control proves");
    run_both(
        &stmt20,
        &control20,
        None,
        NativeVerifyMutations::default(),
        true,
        None,
        "",
        "honest-20keys-batched",
    );

    let invalid = Some(Refusal::Other(Error::InvalidProof));

    // Malformed verifier key length -> Refusal::Key.
    run_both(
        &statement,
        &control,
        Some(2),
        NativeVerifyMutations::default(),
        false,
        Some(Refusal::Key),
        "",
        "malformed-key-length",
    );

    // Flipped verifier key bytes (rho and t1) -> verify_native_terminal.
    for (label, key_idx, byte_idx) in [
        ("corrupt-rho-key0", 0_usize, 0_usize),
        ("corrupt-rho-key3", 3, 31),
        ("corrupt-t1-key3", 3, 40),
    ] {
        run_both(
            &statement,
            &control,
            None,
            NativeVerifyMutations {
                corrupt_verifier_key: Some((key_idx, byte_idx)),
                ..NativeVerifyMutations::default()
            },
            false,
            invalid,
            "verify_native_terminal",
            label,
        );
    }

    // Refusal proofs across verifier stages at 256.
    let attacks: [(&str, ProverAttack, &str); 8] = [
        (
            "false-z-coeff",
            ProverAttack::FalseZCoefficient,
            "verify_native_terminal",
        ),
        (
            "false-usehint-h",
            ProverAttack::FalseUseHintBit,
            "verify_native_terminal",
        ),
        (
            "false-hint-against-sign",
            ProverAttack::FalseUseHintStepAgainstSign,
            "finish_verify_arithmetic",
        ),
        (
            "perturb-native-wide0",
            ProverAttack::Native(NativeFault::PerturbWideEval(0)),
            "verify_native_terminal",
        ),
        (
            "perturb-native-round1",
            ProverAttack::Native(NativeFault::PerturbRoundC0(1)),
            "verify_native_terminal",
        ),
        (
            "perturb-native-terminal",
            ProverAttack::Native(NativeFault::PerturbTerminal(0)),
            "verify_native_terminal",
        ),
        (
            "kernel-shift",
            ProverAttack::Native(NativeFault::ShiftTerminalInKernel),
            "verify_bit_test_terminal",
        ),
        (
            "commit-flipped-g",
            ProverAttack::CommitFlippedBitInG {
                idx: 17,
                flip: true,
            },
            "verify_opening",
        ),
    ];
    for (label, attack, stage) in attacks {
        let forged = prove_inner(&statement, &slices, None, attack).expect("forged proves");
        run_both(
            &statement,
            &forged,
            None,
            NativeVerifyMutations::default(),
            false,
            invalid,
            stage,
            label,
        );
    }
}
