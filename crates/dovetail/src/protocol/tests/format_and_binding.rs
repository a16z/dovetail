use super::*;

#[test]
#[allow(
    clippy::uninlined_format_args,
    reason = "the arguments follow the format string"
)]
fn protocol_honest_round_trip_and_cross_format_refusals() {
    assert_eq!(UNCHECKED.len(), 0);
    let (statement, sigs) = generate_real_batch(256, 8);
    let slices = sig_slices(&sigs);

    // 1. Protocol prove + verify accepted.
    let protocol_proof = prove(&statement, &slices).expect("protocol prove succeeds");
    let report = verify(&statement, &protocol_proof).expect("protocol verify accepts");
    assert_eq!(report.records(), 256);
    assert_eq!(report.warning(), DOVETAIL_NOTICE);

    // G is the first native proof field. Reframe both enclosing lengths so
    // this exercises the nested length predicate, before hash or opening.
    let env = ProofEnvelope::decode_for::<P>(&protocol_proof).unwrap();
    let stmt = env.statement;
    let manifest = env.manifest;
    let body = env
        .bind_and_decode_body_for::<P>(256, &stmt, &manifest)
        .unwrap();
    let mut native = body.native.to_vec();
    let g_len = u32::from_le_bytes(native[..4].try_into().unwrap());
    if !WIDE {
        assert_eq!(g_len, 471);
    }
    native.insert(4 + g_len as usize, 0);
    native[..4].copy_from_slice(&(g_len + 1).to_le_bytes());
    let extended =
        ProofEnvelope::encode_for::<P>(256, &stmt, &manifest, &body.hash, &native).unwrap();
    assert_eq!(
        verify(&statement, &extended).unwrap_err(),
        Error::TrailingBytes
    );
    assert_eq!(last_fail_stage(), "receive_g");

    let tag = crate::parameter_set_byte(P::SET);
    assert_eq!(
        wire::proof_domain(P::SET),
        format!("dovetail/mldsa{tag}/signature-aggregation/v1").as_bytes()
    );
    assert_eq!(&protocol_proof[..16], b"DOVETAIL-PROOF\0\0");
    assert_eq!(&protocol_proof[BODY_MAGIC_AT], b"PROOF-V1");
    assert_eq!(&protocol_proof[108..116], b"HASH-V1\0");

    // These foreign bytes are rejection inputs only. Exercise both directions
    // with the generic header codec and the selected verifier.
    let reject = |foreign: &[u8; 16], marker: &[u8; 8]| {
        let mut reader = dovetail_types::codec::Reader::new(&protocol_proof);
        assert_eq!(
            dovetail_types::codec::decode_header_reader_expecting(&mut reader, foreign, P::SET),
            Err(Error::Magic)
        );
        let mut changed = protocol_proof.clone();
        changed[..16].copy_from_slice(foreign);
        changed[BODY_MAGIC_AT].copy_from_slice(marker);
        let mut reader = dovetail_types::codec::Reader::new(&changed);
        assert_eq!(
            dovetail_types::codec::decode_header_reader_expecting(&mut reader, foreign, P::SET),
            Ok(256)
        );
        assert_eq!(verify(&statement, &changed).unwrap_err(), Error::Magic);
        assert_eq!(last_fail_stage(), "envelope_decode");
        changed[..16].copy_from_slice(wire::PROOF_MAGIC);
        assert_eq!(verify(&statement, &changed).unwrap_err(), Error::Magic);
    };
    // Include every byte of the v1 identifier, including both padding bytes.
    for offset in 0..16 {
        let mut foreign = *wire::PROOF_MAGIC;
        foreign[offset] ^= 1;
        reject(&foreign, b"PROOF-V2");
    }

    // Keep the outer frame intact to exercise the independent body check.
    for offset in BODY_MAGIC_AT {
        for mask in [1, 128] {
            let mut changed = protocol_proof.clone();
            changed[offset] ^= mask;
            assert_eq!(verify(&statement, &changed).unwrap_err(), Error::Magic);
        }
    }
}

#[test]
fn protocol_proof_of_a_build_with_another_version_or_work_schedule_is_refused() {
    let (statement, signatures) = generate_real_batch(256, 4);
    let slices: Vec<&[u8]> = signatures.iter().map(Vec::as_slice).collect();
    let honest = prove_inner(&statement, &slices, None, ProverAttack::Honest).expect("honest");
    check_session_constants(&statement, &slices, &honest);
}

/// The session is opened on the session statement, and the statement enters
/// it through the statement root: a changed key byte, a changed message byte,
/// two records swapped and two keys swapped each give another root and
/// another first challenge, as do another parameter set, another record count
/// and another setup manifest. The verifier's session draws what the
/// prover's draws.
#[test]
fn protocol_session_is_opened_on_the_statement_root() {
    use dovetail_proof::{
        field::Ext2,
        transcript::{new_prover_channel, new_verifier_channel, FieldChannel},
    };
    use dovetail_types::binding::session_statement;
    use dovetail_types::wire::proof_domain;

    let (statement, _) = generate_real_batch(256, 4);
    let profile = ProofProfile::load(256).expect("profile 256");
    let manifest = *profile.manifest_digest();
    let first_challenge =
        |set: ParameterSet, records: usize, manifest: &[u8; 32], root: &[u8; 32]| -> Ext2 {
            let mut channel = new_prover_channel(
                proof_domain(set),
                &session_statement(set, records, manifest, root),
            )
            .expect("prover channel");
            channel.field_challenge::<Ext2>().expect("challenge")
        };

    let root = statement_root_of(&statement);
    let honest = first_challenge(P::SET, 256, &manifest, &root);
    let mut roots = vec![root];
    let mut challenges = vec![honest];
    for (what, changed) in [
        ("key byte", with_key_byte_changed(&statement)),
        ("message byte", with_message_byte_changed(&statement)),
        ("two records swapped", with_two_records_swapped(&statement)),
        ("two keys swapped", with_two_keys_swapped(&statement)),
    ] {
        let other = statement_root_of(&changed);
        assert!(!roots.contains(&other), "{what}: root");
        let challenge = first_challenge(P::SET, 256, &manifest, &other);
        assert!(!challenges.contains(&challenge), "{what}: challenge");
        roots.push(other);
        challenges.push(challenge);
    }
    let mut other_manifest = manifest;
    other_manifest[0] ^= 0x01;
    // The two parameter sets other than the selected one.
    let mut other_sets = 0;
    for set in [
        ParameterSet::MlDsa44,
        ParameterSet::MlDsa65,
        ParameterSet::MlDsa87,
    ] {
        let tag = crate::parameter_set_byte(set);
        if tag == crate::parameter_set_byte(P::SET) {
            continue;
        }
        let challenge = first_challenge(set, 256, &manifest, &root);
        assert!(!challenges.contains(&challenge), "ML-DSA-{tag}: challenge");
        challenges.push(challenge);
        other_sets += 1;
    }
    assert_eq!(other_sets, 2);
    for (what, challenge) in [
        (
            "record count",
            first_challenge(P::SET, 1024, &manifest, &root),
        ),
        (
            "setup manifest",
            first_challenge(P::SET, 256, &other_manifest, &root),
        ),
    ] {
        assert!(!challenges.contains(&challenge), "{what}: challenge");
        challenges.push(challenge);
    }
    // One bit of the 32-byte digest in each of its halves, at their first and
    // last bytes: the whole digest is in the session.
    for at in [0, 15, 16, 31] {
        let mut other = root;
        other[at] ^= 0x80;
        let challenge = first_challenge(P::SET, 256, &manifest, &other);
        assert!(
            !challenges.contains(&challenge),
            "root byte {at}: challenge"
        );
        challenges.push(challenge);
    }

    let mut verifier = new_verifier_channel(
        proof_domain(P::SET),
        &session_statement(P::SET, 256, &manifest, &root),
        &[],
    )
    .expect("verifier channel");
    assert_eq!(
        verifier
            .field_challenge::<Ext2>()
            .expect("verifier challenge"),
        honest
    );

    // A session of the same domain opened on no statement draws another
    // challenge: the session statement enters the session.
    let mut unbound = new_prover_channel(proof_domain(P::SET), &[]).expect("unbound channel");
    assert_ne!(
        unbound
            .field_challenge::<Ext2>()
            .expect("unbound challenge"),
        honest
    );
}

/// The verifier refuses a proof against a changed statement at the envelope
/// binding, where it compares its own statement root with the envelope's, and
/// refuses a changed binding field of the envelope there too. Behind the
/// seam, with the verifier's root replaced by the honest one, the session is
/// the honest proof's and the changed statement meets the checks that read
/// it: the hash relation reads the message representatives, and the keyed
/// terminal check reads the key bytes.
#[test]
fn protocol_statement_binding_refusals() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let slices = sig_slices(&sigs);
    let control = prove(&statement, &slices).expect("honest control proves");
    verify(&statement, &control).expect("honest control accepted");
    assert_eq!(control[ROOT_AT], statement_root_of(&statement));

    let stmt_pk_flip = with_key_byte_changed(&statement);
    let stmt_msg_flip = with_message_byte_changed(&statement);
    let stmt_swapped = with_two_records_swapped(&statement);
    let stmt_keys_swapped = with_two_keys_swapped(&statement);
    // The statement of another batch with the same keys in the first four
    // records: every later record of the honest statement is absent from
    // it, the count is the same.
    let (stmt_other_records, _) = generate_real_batch(256, 5);

    // Changed statements are refused at the envelope binding.
    for (what, changed) in [
        ("key byte", &stmt_pk_flip),
        ("message byte", &stmt_msg_flip),
        ("two records swapped", &stmt_swapped),
        ("two keys swapped", &stmt_keys_swapped),
        ("other records", &stmt_other_records),
    ] {
        assert_eq!(
            verify(changed, &control).unwrap_err(),
            Error::StatementMismatch,
            "{what}"
        );
        assert_eq!(last_fail_stage(), "envelope_bind", "{what}");
    }

    // Dropping a record leaves an unsupported count. Repeating the records
    // to reach 1,024 changes both the count and the statement root.
    assert_eq!(
        Statement::new(statement.records()[..255].to_vec()).unwrap_err(),
        Error::RecordCount
    );
    let appended = Statement::new(
        statement
            .records()
            .iter()
            .cycle()
            .take(1024)
            .cloned()
            .collect(),
    )
    .expect("statement with records appended");
    assert_eq!(
        verify(&appended, &control).unwrap_err(),
        Error::StatementMismatch
    );
    assert_eq!(last_fail_stage(), "envelope_bind");
    // With the count and the root of that statement in the envelope the
    // proof is refused there still: the setup manifest is another count's.
    let mut appended_count = control.clone();
    appended_count[24..28].copy_from_slice(&1024_u32.to_le_bytes());
    appended_count[ROOT_AT].copy_from_slice(&statement_root_of(&appended));
    assert_eq!(
        verify(&appended, &appended_count).unwrap_err(),
        Error::StatementMismatch
    );
    assert_eq!(last_fail_stage(), "envelope_bind");

    // Direct guards of `check_binding` (envelope header tamper rows):
    // (a) tampered envelope statement digest (bytes 28..60): the first and the
    //     last byte of each 16-byte half,
    // (b) tampered envelope manifest digest (bytes 60..92),
    // (c) envelope record count changed to another supported size (1,024 in a 256-record proof).
    for at in [28, 43, 44, 59] {
        let mut bad_root = control.clone();
        bad_root[at] ^= 0x01;
        assert_eq!(
            verify(&statement, &bad_root).unwrap_err(),
            Error::StatementMismatch,
            "root byte at {at}"
        );
        assert_eq!(last_fail_stage(), "envelope_bind", "root byte at {at}");
    }

    for at in [MANIFEST_AT.start, MANIFEST_AT.end - 1] {
        let mut bad_manifest_digest = control.clone();
        bad_manifest_digest[at] ^= 0x01;
        assert_eq!(
            verify(&statement, &bad_manifest_digest).unwrap_err(),
            Error::StatementMismatch,
            "manifest byte at {at}"
        );
        assert_eq!(last_fail_stage(), "envelope_bind", "manifest byte at {at}");
    }

    let mut other_supported_count = control.clone();
    other_supported_count[24..28].copy_from_slice(&1024_u32.to_le_bytes());
    assert_eq!(
        verify(&statement, &other_supported_count).unwrap_err(),
        Error::StatementMismatch
    );
    assert_eq!(last_fail_stage(), "envelope_bind");

    // An envelope that carries the root of the changed statement passes the
    // envelope binding for that statement and is refused on the channel: the
    // session is opened on another statement than the proof was made on.
    for (what, changed) in [
        ("key byte", &stmt_pk_flip),
        ("message byte", &stmt_msg_flip),
        ("two records swapped", &stmt_swapped),
        ("two keys swapped", &stmt_keys_swapped),
    ] {
        // Either half of the root of the changed statement beside the other
        // half of the honest root is no root of that statement: the binding
        // compares both halves.
        let changed_root = statement_root_of(changed);
        for half in [0..16, 16..32] {
            let mut half_relabelled = control.clone();
            half_relabelled[ROOT_AT.start + half.start..ROOT_AT.start + half.end]
                .copy_from_slice(&changed_root[half.clone()]);
            assert_eq!(
                verify(changed, &half_relabelled).unwrap_err(),
                Error::StatementMismatch,
                "{what}: root bytes {half:?}"
            );
            assert_eq!(last_fail_stage(), "envelope_bind", "{what}: {half:?}");
        }
        let mut relabelled = control.clone();
        relabelled[ROOT_AT].copy_from_slice(&changed_root);
        assert_eq!(
            verify(changed, &relabelled).unwrap_err(),
            Error::InvalidProof,
            "{what}"
        );
        assert_eq!(last_fail_stage(), "hash_and_bridge", "{what}");
    }

    // Behind the false-claim seam the verifier's own root, and optionally its
    // own message representatives, are replaced by those of the honest
    // statement. The session is then the honest proof's, so what refuses a
    // changed statement is a check that reads the statement itself.
    #[cfg(feature = "test-hooks")]
    {
        use dovetail_tables::{profile::LaneProfile, public::RecordKeys};

        let root_x = statement_root_of(&statement);
        let lane = LaneProfile::new(P::SET, statement.records().len()).expect("lane profile");
        let key_slices: Vec<&[u8]> = statement
            .records()
            .iter()
            .map(|r| r.public_key().as_slice())
            .collect();
        let admitted = RecordKeys::for_verifier(lane, &key_slices).expect("admit keys");
        let key_hashes_x = admitted.tables().key_hashes().unwrap();
        let messages_x: Vec<&[u8]> = statement
            .records()
            .iter()
            .map(PublicRecord::message)
            .collect();
        let mus_x = message_representatives(&messages_x, key_hashes_x).expect("honest mus");
        let seam = |forced_mus: bool| StatementBindingSeam {
            forced_root: Some(root_x),
            forced_mus: forced_mus.then(|| mus_x.clone()),
        };

        // Honest control through the seam must still accept.
        verify_admitting_with_statement_seam(&statement, &control, seam(true))
            .expect("honest statement through binding seam must accept");

        // Root forced, the verifier's own representatives: the representative
        // of record 0 is another for the changed message and for the changed
        // key, whose key hash it starts from. The hash relation computes the
        // public term of its queries from the verifier's representatives and
        // refuses both.
        for (what, changed) in [
            ("message byte", &stmt_msg_flip),
            ("key byte", &stmt_pk_flip),
        ] {
            assert_eq!(
                verify_admitting_with_statement_seam(changed, &control, seam(false)).unwrap_err(),
                Refusal::Other(Error::InvalidProof),
                "{what}"
            );
            assert_eq!(last_fail_stage(), "hash_and_bridge", "{what}");
        }

        // Root and representatives forced, a changed key byte: the key hash
        // and the representative of the changed key are never computed into
        // a check, and the keyed terminal check, which reads the key bytes,
        // refuses. The keys are bound through their hashes and checked in
        // their bytes.
        assert_eq!(
            verify_admitting_with_statement_seam(&stmt_pk_flip, &control, seam(true)).unwrap_err(),
            Refusal::Other(Error::InvalidProof)
        );
        assert_eq!(last_fail_stage(), "verify_native_terminal");

        // Root and representatives forced, a changed message byte: ACCEPTED.
        // The message enters the verifier through the statement root and
        // through its representative alone, so with both replaced nothing
        // reads it. This is the control of the rows above: without the
        // comparison of the root and without the representative the changed
        // message is not refused.
        verify_admitting_with_statement_seam(&stmt_msg_flip, &control, seam(true))
            .expect("a changed message is read through the root and the representative alone");

        // The verifier's digest with one bit of its upper half changed: against
        // the honest envelope the binding refuses, and with that digest in the
        // envelope too the session is another one and the channel refuses.
        // The upper half is compared and is in the session.
        let mut upper = root_x;
        upper[24] ^= 0x04;
        let forced_upper = || StatementBindingSeam {
            forced_root: Some(upper),
            forced_mus: Some(mus_x.clone()),
        };
        assert_eq!(
            verify_admitting_with_statement_seam(&statement, &control, forced_upper()).unwrap_err(),
            Refusal::Other(Error::StatementMismatch)
        );
        assert_eq!(last_fail_stage(), "envelope_bind");
        let mut upper_envelope = control.clone();
        upper_envelope[ROOT_AT].copy_from_slice(&upper);
        assert_eq!(
            verify_admitting_with_statement_seam(&statement, &upper_envelope, forced_upper())
                .unwrap_err(),
            Refusal::Other(Error::InvalidProof)
        );
        assert_eq!(last_fail_stage(), "hash_and_bridge");

        // A forced representative that is not the proof's is refused by the
        // hash relation in the honest session: the relation checks the
        // representatives it is given.
        let mut other_mus = mus_x.clone();
        other_mus[255][63] ^= 0x80;
        assert_eq!(
            verify_admitting_with_statement_seam(
                &statement,
                &control,
                StatementBindingSeam {
                    forced_root: None,
                    forced_mus: Some(other_mus),
                },
            )
            .unwrap_err(),
            Refusal::Other(Error::InvalidProof)
        );
        assert_eq!(last_fail_stage(), "hash_and_bridge");
    }
}

/// Dovetail v1: the envelope carries the 32-byte `ParallelHash256` statement digest, the
/// bridge event carries the three widths of the bridge shape and the bit test
/// header carries the parameter row of the projection. A proof with a wrong
/// digest in the statement slot is refused, as is a proof made with another
/// value of one of the two absorbed fields.
#[test]
fn protocol_refuses_a_proof_made_with_another_absorbed_field() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let slices = sig_slices(&sigs);
    let honest =
        prove_inner(&statement, &slices, None, ProverAttack::Honest).expect("honest proves");
    verify(&statement, &honest).expect("honest proof accepted");

    let kept = VerifierSetup::new(256).expect("kept setup");
    verify_admitting_with_setup(&kept, &statement, &honest).expect("honest proof accepted");

    assert_eq!(honest[ROOT_AT], statement_root_of(&statement));
    assert_eq!(honest[ROOT_AT], statement.digest());
    let mut wrong_digest = statement.digest();
    wrong_digest[0] ^= 0x01;
    let mut with_wrong_digest = honest;
    with_wrong_digest[ROOT_AT].copy_from_slice(&wrong_digest);
    assert_eq!(
        verify(&statement, &with_wrong_digest).unwrap_err(),
        Error::StatementMismatch
    );
    assert_eq!(last_fail_stage(), "envelope_bind");

    let mut wrong_digest = statement.digest();
    wrong_digest[31] ^= 0x80;
    with_wrong_digest[ROOT_AT].copy_from_slice(&wrong_digest);
    assert_eq!(
        format_refusal_with_kept_setup(
            &kept,
            &statement,
            &with_wrong_digest,
            Error::StatementMismatch
        ),
        "envelope_bind"
    );

    let mut seen = Vec::new();
    for (label, attack, stages) in absorbed_field_attacks() {
        let forged = prove_inner(&statement, &slices, None, attack)
            .unwrap_or_else(|e| panic!("{label}: the changed prover proves: {e:?}"));
        let refusal = verify(&statement, &forged);
        seen.push((label, refusal, last_fail_stage(), stages));
        let stage = format_refusal_with_kept_setup(&kept, &statement, &forged, Error::InvalidProof);
        assert!(stages.contains(&stage), "{label}: {stage}");
    }
    for (label, refusal, stage, stages) in &seen {
        assert!(
            *refusal == Err(Error::InvalidProof) && stages.contains(stage),
            "{label}: all rows {seen:?}"
        );
    }
}

/// The parameter row that the bit test header absorbs starts with the number
/// of variables of the table and differs between the installed sizes.
#[test]
fn bit_test_header_projection_row_known_answers() {
    use dovetail_bit_test::engine::Parameters;

    let mut rows = Vec::new();
    for &records in P::installed_record_counts() {
        let log_records = records.ilog2() as usize;
        let log_n = P::LAYOUT.log_n(log_records);
        let row = Parameters::new(log_n).expect("installed size").encode();
        assert!(row.len() > 16, "records 2^{log_records}");
        assert_eq!(
            row[..8],
            (log_n as u64).to_le_bytes(),
            "records 2^{log_records}"
        );
        assert_eq!(
            row,
            Parameters::new(log_n).unwrap().encode(),
            "records 2^{log_records}"
        );
        rows.push(row);
    }
    for (i, a) in rows.iter().enumerate() {
        for b in &rows[i + 1..] {
            assert_ne!(a, b);
        }
    }
}

/// A bit test substage label left by an earlier verify on the same thread must
/// not survive into a later `verify_bit_test` call that fails before receiving
/// the projection outputs.
#[test]
fn bit_test_clears_stale_substage_before_early_failure() {
    use dovetail_mldsa_arith::extension::{Ext6, DEGREE};
    use dovetail_proof::{
        field::{Ext2, Gf128},
        transcript::new_verifier_channel,
    };
    use dovetail_protocol::{bit_test::ResidueTieInput, claims::LinearPoints};
    use jolt_field::Zero;

    let records = 256;
    let (statement, sigs) = generate_real_batch(records, 4);
    let slices = sig_slices(&sigs);
    let forged = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::PerturbLinearTarget(0),
    )
    .expect("forged batched sum-check round-0 coefficient proves");
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "verify_bit_test_terminal");
    assert_eq!(last_bit_test_substage(), "verify_bit_test_terminal");

    // Enter `verify_bit_test` on the same thread with an empty channel so
    // `draw_seed` fails before receiving the projection outputs.
    let points = LinearPoints {
        r_i: vec![Ext2::zero(); 8],
        r_j: vec![Ext2::zero(); P::BLOCK_VARIABLES],
        r_t: vec![Ext2::zero(); 8],
        r_s_tau: vec![Ext2::zero(); P::SAMPLER_SLOT_BITS],
        r_s_t: vec![Ext2::zero(); 8],
        rho: vec![Ext2::zero(); 8],
        rho_r: [Ext2::zero(); DEGREE],
        r_e: vec![Ext2::zero(); 6],
        r_h: vec![Gf128::new(0, 0); P::HASH_RECORD_VARIABLES + 8],
        xi: Ext2::zero(),
    };
    let targets = [Ext2::zero(); P::LINEAR_CLAIMS];
    let record_weights = vec![Ext6::ZERO; records];
    let residue = ResidueTieInput {
        record_weights: &record_weights,
        target: Ext6::ZERO,
        clear: ClearQuotients::default(),
    };
    let mut empty =
        new_verifier_channel(b"bit-test-substage-reset", &[], &[]).expect("empty verifier channel");
    assert!(
        verify_bit_test_for::<P, { P::FILLER_SLICES }>(
            &mut empty, records, &points, &targets, &residue
        )
        .is_err(),
        "empty channel must fail inside draw_seed"
    );
    assert_eq!(last_bit_test_substage(), "verify_bit_test_seed_work");
    let honest = prove(&statement, &slices).expect("honest control");
    verify(&statement, &honest).expect("honest control accepted");
    assert_eq!(last_bit_test_substage(), "");
}

#[test]
fn protocol_whole_block_live_prefix_check() {
    for &records in installed_sizes() {
        let profile = ProofProfile::load(records).expect("load protocol profile");
        let g_expected = P::LAYOUT.v_slice * RING_COEFFICIENTS * records;
        let v_expected = V_SLICES * RING_COEFFICIENTS * records;

        // Honest controls accepted.
        check_whole_block_live_prefix(&profile.g_profile(), g_expected)
            .expect("honest G profile is whole blocks");
        check_whole_block_live_prefix(&profile.v_profile(), v_expected)
            .expect("honest V profile is whole blocks");

        // Refusal 1: partial block (live_ring_elements_per_claim not a multiple of positions_per_block).
        let mut bad_g = profile.g_profile();
        bad_g.blocks.live_ring_elements_per_claim -= 1;
        assert!(
            matches!(
                check_whole_block_live_prefix(
                    &bad_g,
                    g_expected - bad_g.inner.matrix.ring_dimension(),
                ),
                Err(akita_error::AkitaError::InvalidSetup(_))
            ),
            "partial-block G live prefix must be refused at records={records}"
        );

        let mut bad_v = profile.v_profile();
        bad_v.blocks.live_ring_elements_per_claim -= 1;
        assert!(
            matches!(
                check_whole_block_live_prefix(
                    &bad_v,
                    v_expected - bad_v.inner.matrix.ring_dimension(),
                ),
                Err(akita_error::AkitaError::InvalidSetup(_))
            ),
            "partial-block V live prefix must be refused at records={records}"
        );

        // Refusal 2: expected cell count mismatch even with whole-block profile.
        assert!(matches!(
            check_whole_block_live_prefix(&profile.g_profile(), g_expected + 256),
            Err(akita_error::AkitaError::InvalidSetup(_))
        ));
    }
}

/// Direct BitTest 2p-wrap-around norm-cap unit check (not a verifier mutation test):
/// construct a 1,605-cell integer vector with `sum_x b(x)(b(x)-1) = 2 * p = 0 (mod p)`,
/// project its first 64 cells under `engine::sample(&params, [0x42; 32])`, and verify
/// that `engine::check_outputs` refuses the resulting projection outputs.
#[test]
#[allow(
    clippy::cast_precision_loss,
    reason = "an approximate value is enough here"
)]
#[allow(clippy::useless_conversion, reason = "the conversion is kept explicit")]
fn protocol_bit_test_2p_wraparound_caps_check() {
    use dovetail_bit_test::engine::{self, Parameters, OUTPUTS};
    use dovetail_bit_test::field::from_i64;
    use dovetail_proof::field::{Fp, MODULUS};
    use jolt_field::{Ring, Zero};

    let params = Parameters::new(25).expect("d_U=25 params");
    // 1,600 cells at b = 151_850_025 plus 5 small remainder cells summing to 2 * p = 2^65 - 118.
    let two_p: u128 = 2 * u128::from(MODULUS);
    let big: u128 = 151_850_025;
    let count: usize = 1600;
    let mut rem = two_p - (count as u128) * big * (big - 1);
    let mut cells: Vec<i64> = vec![big as i64; count];
    while rem > 0 {
        // Largest b >= 2 with b*(b-1) <= rem.
        let mut b = ((rem as f64).sqrt() as u128).max(2);
        while (b + 1) * b <= rem {
            b += 1;
        }
        while b * (b - 1) > rem {
            b -= 1;
        }
        rem -= b * (b - 1);
        cells.push(b as i64);
    }
    let check_sum: u128 = cells.iter().map(|&b| (b as u128) * ((b - 1) as u128)).sum();
    assert_eq!(check_sum, two_p, "wrap-around defect must equal 2p");
    // Over F_p, sum_x b(x)(b(x)-1) == 0 identically!
    let mod_p_defect = cells.iter().fold(Fp::zero(), |acc, &b| {
        let fb = from_i64(b);
        acc + fb * (fb - Fp::from_u64(1))
    });
    assert_eq!(mod_p_defect, Fp::zero());

    // Compute exact projection outputs y = T * b on the first `cells.len()` coordinates
    // using a deterministic seed, and verify that the norm caps refuse y.
    let projection = engine::sample(&params, [0x42_u8; 32]).expect("sample projection");
    let mut outputs = vec![Fp::zero(); OUTPUTS];
    let mut any_exceeded_cap = false;
    // Evaluate T on unit vectors via `PackedBits` for the first 32 nonzero cells (already > sqrt(C)).
    let mut int_outputs = [0_i128; OUTPUTS];
    for (idx, &val) in cells.iter().take(64).enumerate() {
        let mut unit = vec![0_u64; 1_usize << (25 - 6)];
        unit[idx / 64] = 1_u64 << (idx % 64);
        let bits = dovetail_bit_test::packed_bits::PackedBits::from_words_zero_above(
            unit,
            1_usize << 25,
            (idx / 64) + 1,
        )
        .expect("unit bits");
        let fwd = engine::forward(&projection, &bits).expect("unit forward");
        for (j, &o) in fwd.outputs.iter().enumerate() {
            let entry = dovetail_bit_test::field::centered(o);
            int_outputs[j] += i128::from(entry) * i128::from(val);
        }
    }
    for (j, &v) in int_outputs.iter().enumerate() {
        outputs[j] = from_i64(v as i64);
        if (v.unsigned_abs()) * (v.unsigned_abs()) > params.cap {
            any_exceeded_cap = true;
        }
    }
    assert!(
        any_exceeded_cap,
        "wrap-around vector must exceed projection cap"
    );
    assert!(
        engine::check_outputs(&params, &outputs).is_err(),
        "BitTest group norm caps must refuse wrap-around vector"
    );
}

#[test]
fn foreign_headers_fail_before_setup() {
    let (statement, _) = generate_real_batch(256, 4);
    let kept = std::sync::Arc::new(VerifierSetup::new(256).expect("kept setup"));
    let mut proof = crate::encode_header_for(wire::PROOF_MAGIC, P::SET, 256)
        .unwrap()
        .to_vec();
    proof.resize(104, 0);
    proof[92..96].copy_from_slice(&8_u32.to_le_bytes());
    proof[BODY_MAGIC_AT].copy_from_slice(b"PROOF-V1");
    let ((), reads) = with_setup_on_this_thread(kept, || {
        for offset in 0..16 {
            for bit in 0..8 {
                proof[offset] ^= 1 << bit;
                assert_eq!(verify(&statement, &proof).unwrap_err(), Error::Magic);
                assert_eq!(last_fail_stage(), "envelope_decode");
                proof[offset] ^= 1 << bit;
            }
        }
    });
    assert_eq!(reads, 0);
}

/// Missing signatures must fail before the prover sends G.
#[test]
fn prover_requires_a_signature_for_every_record() {
    let (statement, signatures) = generate_real_batch(256, 4);
    let slices = sig_slices(&signatures);
    let _ = super::take_transcript_events();
    let honest = prove_inner(&statement, &slices, None, ProverAttack::Honest).unwrap();
    assert!(super::take_transcript_events().contains(&"prover:commit-g"));
    verify(&statement, &honest).unwrap();
    let _ = super::take_transcript_events();
    assert_eq!(
        prove(&statement, &slices[..slices.len() - 1]).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(super::take_transcript_events().len(), 0);
}

/// Sign each length-split prefix and cross the real proofs in both directions.
#[test]
fn message_lengths_separate_proofs_with_identical_lengthless_streams() {
    let (statement, mut signatures) = generate_real_batch(256, 4);
    let pair = length_split_pair(&statement);
    let key = real_key_pair(0);
    let kept = VerifierSetup::new(256).unwrap();
    for (own, other) in [(&pair[0], &pair[1]), (&pair[1], &pair[0])] {
        for (sig, row) in signatures[..2].iter_mut().zip(own.records()) {
            *sig = real_signature(&key, row.message(), 13);
        }
        let proof = prove(own, &sig_slices(&signatures)).expect("signed split");
        assert_eq!(proof[ROOT_AT], own.digest());
        verify(own, &proof).unwrap();
        verify_with_setup(&kept, own, &proof).unwrap();
        refuse_changed_rows(other, &proof);
        assert_eq!(
            verify_with_setup(&kept, other, &proof).unwrap_err(),
            Error::StatementMismatch
        );
        assert_eq!(last_fail_stage(), "envelope_bind");
    }
}
