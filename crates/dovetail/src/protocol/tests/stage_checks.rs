use super::*;

/// Section 5, Stages 1 to 4. After the early commitment `G`,
/// the hash relation, its batching scalars and the bridge point precede the
/// native sum-check, the late commitment `V` and the six clear quotients, in
/// the prover and in the verifier, at 256 and at 1,024 records. The events are
/// noted where they happen on the channel. The events of the arithmetic stage and
/// of the two sampler stages follow the clear quotients; their order is
/// asserted pair by pair in `assert_claims_precede_draws`.
#[test]
fn protocol_hash_stage_draws_precede_native_and_v() {
    for records in [256_usize, 1024] {
        let (statement, sigs) = generate_real_batch(records, 4);
        let slices = sig_slices(&sigs);
        let _ = super::take_transcript_events();
        let proof = prove(&statement, &slices).expect("prove");
        let prover_events = super::take_transcript_events();
        verify(&statement, &proof).expect("honest proof accepted");
        let verifier_events = super::take_transcript_events();
        eprintln!(
            "TRANSCRIPT_EVENTS records={records} prover={prover_events:?} verifier={verifier_events:?}"
        );
        assert_claims_precede_draws(records, &prover_events, &verifier_events);
        assert_stage_order(records, prover_events, verifier_events);
    }
}

/// Every claim of the arithmetic stage and of the two sampler stages reaches the
/// channel before the draws it is combined with, in the prover and in the
/// verifier, at 256 and at 1,024 records: the first-reduction claim
/// `tau_f7` and the challenge claim `s_c` before the UseHint point `r_uh`
/// (and so before `varsigma` and `alpha_uh`, which follow it); the read claim
/// `v_r` before the batching scalar `beta_b`; the sign claim `s_prime` before
/// the zero-check points `r_c_slot` and `r_c_record`. A claim event is noted
/// directly after the claim is sent or received and a draw event directly
/// before the first work step of the draw, so a stage that draws first fails
/// here on the side that does so.
fn assert_claims_precede_draws(records: usize, prover_events: &[&str], verifier_events: &[&str]) {
    const CLAIM_THEN_DRAW: [(&str, &str); 4] = [
        ("linear-reduction-claim", "usehint-point"),
        ("linear-challenge-claim", "usehint-point"),
        ("sampler-read-claim", "sampler-read-scalar"),
        ("sampler-sign-claim", "sampler-zero-check-points"),
    ];
    for (side, events) in [("prover", prover_events), ("verifier", verifier_events)] {
        let place = |name: &str| {
            let event = format!("{side}:{name}");
            let places: Vec<usize> = events
                .iter()
                .enumerate()
                .filter(|(_, noted)| **noted == event)
                .map(|(at, _)| at)
                .collect();
            assert_eq!(
                places.len(),
                1,
                "records={records}: {event} must be noted once, events={events:?}"
            );
            places[0]
        };
        for (claim, draw) in CLAIM_THEN_DRAW {
            assert!(
                place(claim) < place(draw),
                "records={records}: {side}:{claim} must precede {side}:{draw}, events={events:?}"
            );
        }
    }
}

/// Section 5, Stages 1 to 4. The hash stage precedes the late
/// commitment `V`, so two proofs of one statement that differ only in one
/// committed cell of `V` have an identical hash-stage span in the native stream
/// and first differ at or after the end of that span.
#[test]
fn protocol_hash_stage_bytes_are_independent_of_v() {
    let records = 256_usize;
    let (statement, sigs) = generate_real_batch(records, 4);
    let slices = sig_slices(&sigs);
    let native_and_span = |attack: ProverAttack| {
        let proof = prove_inner(&statement, &slices, None, attack).expect("prove");
        let (start, end) = last_hash_stage_offsets();
        let env = ProofEnvelope::decode_for::<P>(&proof).expect("envelope");
        let (stmt, manifest) = (env.statement, env.manifest);
        let body = env
            .bind_and_decode_body_for::<P>(records, &stmt, &manifest)
            .expect("body");
        let hash_end = proof.len() - body.native.len() - 4;
        let hash = proof[BODY_MAGIC_AT.end..hash_end].to_vec();
        (body.native.to_vec(), start, end, hash)
    };
    let (honest, start, end, hash) = native_and_span(ProverAttack::Honest);
    let (other, other_start, other_end, other_hash) =
        native_and_span(ProverAttack::CommitFlippedBitInV { idx: 0, flip: true });
    eprintln!(
        "HASH_STAGE_SPAN start={start} end={end} other_start={other_start} other_end={other_end} native_len={}",
        honest.len()
    );
    assert!(start < end && end <= honest.len());
    let first_difference = honest
        .iter()
        .zip(&other)
        .position(|(a, b)| a != b)
        .expect("the two proofs differ");
    eprintln!("HASH_STAGE_SPAN first_difference={first_difference}");
    assert_eq!(hash, other_hash);
    assert_eq!(start, other_start);
    assert_eq!(end, other_end);
    assert!(
        first_difference >= end,
        "the commitment of V (first differing byte {first_difference}) must follow the hash stage (ending at {end})"
    );
    assert_eq!(
        honest[start..end],
        other[start..end],
        "the hash stage precedes V and must agree on a V-only change"
    );
}

#[test]
fn protocol_non_ordinary_commitment_kind_refused_at_receipt() {
    use akita_serialization::AkitaSerialize;
    use akita_types::{Commitment, CommittedGroup, RingVec};
    use dovetail_proof::field::Fp;
    use jolt_field::Zero;

    let records = 256_usize;
    let (statement, sigs) = generate_real_batch(records, 8);
    let slices = sig_slices(&sigs);
    let proof = prove(&statement, &slices).expect("honest protocol proof");
    verify(&statement, &proof).expect("honest control accepts");

    let env = ProofEnvelope::decode_for::<P>(&proof).expect("decode envelope");
    let stmt = env.statement;
    let manifest = env.manifest;
    let body = env
        .bind_and_decode_body_for::<P>(records, &stmt, &manifest)
        .expect("decode body");
    let native = body.native;

    let profile = ProofProfile::load(records).expect("load 256 profile");
    let g_offset = 0_usize;
    let g_len = u32::from_le_bytes(native[..4].try_into().expect("g length")) as usize;
    // The lengths of the two commitments are those of the selected profile:
    // 471 bytes each for ML-DSA-44 at 256 records, of which the last 256 are
    // the 32 coefficients and the first 215 the profile prefix.
    const COEFFICIENT_BYTES: usize = 32 * 8;
    if !WIDE {
        assert_eq!(g_len, 471);
    }
    assert!(g_len > COEFFICIENT_BYTES);

    // Locate V's unique commitment frame via its 4-byte length and its profile prefix
    // (215 bytes for ML-DSA-44).
    let v_dummy = CommittedGroup::new(
        profile.v_profile(),
        Commitment::new(RingVec::from_coeffs(vec![Fp::zero(); 32])),
    )
    .expect("ordinary V dummy");
    let mut v_dummy_bytes = Vec::new();
    v_dummy
        .serialize_compressed(&mut v_dummy_bytes)
        .expect("serialize V dummy");
    let v_len = v_dummy_bytes.len();
    if !WIDE {
        assert_eq!(v_len, 471);
    }
    assert!(v_len > COEFFICIENT_BYTES);
    let v_prefix = v_len - COEFFICIENT_BYTES;
    let mut v_needle = Vec::with_capacity(4 + v_prefix);
    v_needle.extend_from_slice(&u32::try_from(v_len).expect("u32 len").to_le_bytes());
    v_needle.extend_from_slice(&v_dummy_bytes[..v_prefix]);
    let v_offsets: Vec<usize> = native
        .windows(v_needle.len())
        .enumerate()
        .filter_map(|(pos, window)| (window == v_needle.as_slice()).then_some(pos))
        .collect();
    assert_eq!(
        v_offsets.len(),
        1,
        "unique V commitment frame in native stream"
    );
    let v_offset = v_offsets[0];

    for (name, offset, expected_len, stage) in [
        ("G", g_offset, g_len, "receive_g"),
        ("V", v_offset, v_len, "receive_v"),
    ] {
        let prefix = expected_len - COEFFICIENT_BYTES;
        // 1. Re-encoded with binary kind tag 255 and minimal binary payload length
        //    (5 + 252 + 215 + 512 = 984 bytes), with both frame and envelope lengths
        //    fixed up: refused by the exact-length rule at frame bytes 0..4 before
        //    reading the commitment bytes.
        let mut binary_body = Vec::with_capacity(expected_len + 513);
        binary_body.push(255);
        binary_body.extend_from_slice(&252_u32.to_le_bytes());
        binary_body.extend_from_slice(b"AkitaBinaryCommitment\x02\x01");
        binary_body.resize(5 + 252, 0);
        binary_body.extend_from_slice(&native[offset + 4..offset + 4 + prefix]);
        binary_body.resize(expected_len + 513, 0);
        if !WIDE {
            assert_eq!(binary_body.len(), 984);
        }

        let mut forged_native = Vec::with_capacity(native.len() + 513);
        forged_native.extend_from_slice(&native[..offset]);
        forged_native.extend_from_slice(
            &u32::try_from(binary_body.len())
                .expect("u32 len")
                .to_le_bytes(),
        );
        forged_native.extend_from_slice(&binary_body);
        forged_native.extend_from_slice(&native[offset + 4 + expected_len..]);
        let forged_len =
            ProofEnvelope::encode_for::<P>(records, &stmt, &manifest, &body.hash, &forged_native)
                .expect("encode length-fixed binary commitment proof");
        assert_eq!(
            verify(&statement, &forged_len).unwrap_err(),
            Error::TrailingBytes,
            "group {name}: length-fixed binary commitment must refuse with TrailingBytes"
        );
        assert_eq!(last_fail_stage(), stage);

        // 2. Exact-length commitment with payload byte 0 (frame byte 4) set to binary
        //    kind tag 255: no valid binary commitment fits in 471 bytes, so receipt
        //    refuses during deserialization with InvalidProof.
        let mut tag_native = native.to_vec();
        tag_native[offset + 4] = 255;
        let forged_tag =
            ProofEnvelope::encode_for::<P>(records, &stmt, &manifest, &body.hash, &tag_native)
                .expect("encode tag-mutated commitment proof");
        assert_eq!(
            verify(&statement, &forged_tag).unwrap_err(),
            Error::InvalidProof,
            "group {name}: binary tag byte at exact ordinary length must refuse with InvalidProof"
        );
        assert_eq!(last_fail_stage(), stage);
    }
}

/// a proof that is honest through `G` and false in the hash stage
/// (record 0 carries a different message representative under the same public
/// key) is refused at `hash_and_bridge` immediately after `G`.
#[test]
fn protocol_wrong_message_representative_refused_at_hash_stage() {
    use super::hash::{record_from_prepared, PreparedSource};
    use dovetail_mldsa::bounded::BoundedVerifyingKey;

    let records = 256_usize;
    let (statement, sigs) = generate_real_batch(records, 4);
    let slices = sig_slices(&sigs);

    // Honest control accepts.
    let honest = prove(&statement, &slices).expect("honest prove");
    let (honest_hash_start, _) = last_hash_stage_offsets();
    verify(&statement, &honest).expect("honest proof accepted");

    // Build a valid PreparedSource identical to the honest batch on records
    // 1..records, but with record 0 signed on a different message under
    // record 0's own key so only its message representative (and hash chain)
    // differs.
    let pair0 = real_key_pair(0);
    let pk0 = pair0.0.as_slice();
    assert_eq!(pk0, statement.records()[0].public_key().as_slice());
    let wrong_msg = b"protocol-test/256/0/wrong-message";
    assert_ne!(wrong_msg.as_slice(), statement.records()[0].message());
    let wrong_sig = real_signature(&pair0, wrong_msg, 999);

    let hash_profile = hash::Profile::new(records).expect("hash profile");
    let mut alt_inputs = Vec::with_capacity(records);
    for (rec, sig) in statement.records().iter().zip(&sigs) {
        let key = BoundedVerifyingKey::new(P::SET, rec.public_key()).expect("admit key");
        let prepared = key.prepare(rec.message(), sig).expect("prepare honest");
        alt_inputs.push(record_from_prepared(&prepared).expect("honest record input"));
    }
    let key0 = BoundedVerifyingKey::new(P::SET, pk0).expect("admit key 0");
    let wrong_prepared = key0
        .prepare(wrong_msg, &wrong_sig)
        .expect("prepare wrong message");
    let wrong_input = record_from_prepared(&wrong_prepared).expect("wrong record input");
    assert_ne!(
        wrong_input.mu(),
        alt_inputs[0].mu(),
        "wrong message must produce a different message representative"
    );
    alt_inputs[0] = wrong_input;
    let alt_source = PreparedSource::new(hash_profile, &alt_inputs).expect("alt hash source");

    // Produce the proof: honest through G, then running the hash stage on
    // `alt_source` before native sum-check, V and clear quotients.
    let forged = with_alt_hash_source_for::<P, _>(alt_source, || {
        prove_inner(&statement, &slices, None, ProverAttack::WrongHashStageMu)
    })
    .expect("forged prove");
    let (forged_hash_start, _) = last_hash_stage_offsets();

    // Confirm the proof is byte-identical to the honest proof up to the hash
    // stage (commitment G).
    let honest_env = ProofEnvelope::decode_for::<P>(&honest).expect("honest envelope");
    let forged_env = ProofEnvelope::decode_for::<P>(&forged).expect("forged envelope");
    assert_eq!(forged_env.statement, honest_env.statement);
    assert_eq!(forged_env.manifest, honest_env.manifest);
    let (h_stmt, h_man) = (honest_env.statement, honest_env.manifest);
    let honest_body = honest_env
        .bind_and_decode_body_for::<P>(records, &h_stmt, &h_man)
        .expect("honest body");
    let (f_stmt, f_man) = (forged_env.statement, forged_env.manifest);
    let forged_body = forged_env
        .bind_and_decode_body_for::<P>(records, &f_stmt, &f_man)
        .expect("forged body");
    assert_eq!(forged_hash_start, honest_hash_start);
    assert_eq!(
        &forged_body.native[..forged_hash_start],
        &honest_body.native[..honest_hash_start],
        "native stream must be honest up to the hash stage"
    );

    // the verifier passes G and refuses immediately at the hash stage.
    let _ = super::take_transcript_events();
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "hash_and_bridge");
    assert_eq!(
        super::take_transcript_events(),
        ["verifier:commit-g", "verifier:hash-relation"]
    );
}

/// Wide sets report dimension errors directly. ML-DSA-44 preserves the
/// short-read classification for a short hash or missing native bytes.
#[test]
fn protocol_body_length_bounds_refused_through_verify() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let slices = sig_slices(&sigs);
    let honest = prove(&statement, &slices).expect("honest prove");
    verify(&statement, &honest).expect("honest proof accepted");

    assert_other_parameter_sets_refused(&statement, &honest);

    let hash_len_at = BODY_MAGIC_AT.end;
    let orig_hash_len =
        u32::from_le_bytes(honest[hash_len_at..hash_len_at + 4].try_into().unwrap()) as usize;
    let profile = crate::profile::AggregateProfile::new(256).expect("256-record profile");
    let expected_hash_len = wire::hash_bytes_for::<P>(&profile).expect("expected hash byte length");
    assert_eq!(orig_hash_len, expected_hash_len);

    let native_len_at = hash_len_at + 4 + orig_hash_len;
    let orig_native_len =
        u32::from_le_bytes(honest[native_len_at..native_len_at + 4].try_into().unwrap()) as usize;
    assert_eq!(native_len_at + 4 + orig_native_len, honest.len());

    // Both directions of a hash length mismatch are refused before decoding.
    for bad_hash_len in [orig_hash_len - 1, orig_hash_len + 1] {
        let mut altered = honest.clone();
        altered[hash_len_at..hash_len_at + 4]
            .copy_from_slice(&u32::try_from(bad_hash_len).unwrap().to_le_bytes());
        assert_ne!(altered, honest);
        assert_eq!(
            verify(&statement, &altered).unwrap_err(),
            if !WIDE && bad_hash_len < orig_hash_len {
                Error::Truncated
            } else {
                Error::Encoding
            },
            "bad_hash_len={bad_hash_len}"
        );
        assert_eq!(last_fail_stage(), "");
    }

    // At the exact cap both bounds pass and the native read is short on every set.
    let fixed_prefix = BODY_MAGIC_AT.len() + 8 + orig_hash_len;
    let max_native_at_cap = crate::MAX_PROOF_BODY_BYTES - fixed_prefix;
    assert!(max_native_at_cap + 1 < crate::MAX_PROOF_BODY_BYTES);

    let mut at_cap = honest.clone();
    at_cap[native_len_at..native_len_at + 4]
        .copy_from_slice(&u32::try_from(max_native_at_cap).unwrap().to_le_bytes());
    assert_ne!(at_cap, honest);
    assert_eq!(verify(&statement, &at_cap).unwrap_err(), Error::Truncated);
    assert_eq!(last_fail_stage(), "");

    for over_native_len in [max_native_at_cap + 1, crate::MAX_PROOF_BODY_BYTES] {
        let mut oversized = honest.clone();
        oversized[native_len_at..native_len_at + 4]
            .copy_from_slice(&u32::try_from(over_native_len).unwrap().to_le_bytes());
        assert_ne!(oversized, honest);
        assert_eq!(
            verify(&statement, &oversized).unwrap_err(),
            if WIDE {
                Error::ProofLength
            } else {
                Error::Truncated
            },
            "over_native_len={over_native_len}"
        );
        assert_eq!(last_fail_stage(), "");
    }
}

/// Replacing the envelope header's parameter-set byte with either of the other
/// two parameter sets is refused through `verify` with `Error::ParameterSet` at
/// `envelope_decode`.
fn assert_other_parameter_sets_refused(statement: &Statement, honest: &[u8]) {
    let selected_byte = crate::parameter_set_byte(P::SET);
    assert_eq!(honest[crate::PARAMETER_SET_OFFSET], selected_byte);

    let mut checked = 0_usize;
    for other_set in ParameterSet::ALL {
        if other_set == P::SET {
            continue;
        }
        checked += 1;
        let other_byte = crate::parameter_set_byte(other_set);
        let mut altered = honest.to_vec();
        altered[crate::PARAMETER_SET_OFFSET] = other_byte;
        assert_ne!(altered[crate::PARAMETER_SET_OFFSET], selected_byte);
        assert_ne!(altered, honest);
        assert_eq!(
            verify(statement, &altered).unwrap_err(),
            Error::ParameterSet,
            "other_set={other_set:?}"
        );
        assert_eq!(last_fail_stage(), "envelope_decode");
    }
    assert_eq!(checked, 2);
}

/// Applying the response, hint, and high-part false-witness defects at the last
/// live column (`SELECTED_COLUMNS - 1`) and last live row (`SELECTED_ROWS - 1`)
/// exercises upper columns and rows (columns 4/6 and rows 5/7 at the wide sets,
/// column 3 and row 3 at ML-DSA-44) and is refused by the same checks as row 0
/// and column 0.
#[test]
fn protocol_last_live_column_and_row_faults_refused() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let slices = sig_slices(&sigs);
    let honest =
        prove_inner(&statement, &slices, None, ProverAttack::Honest).expect("honest prove");
    verify(&statement, &honest).expect("honest proof accepted");

    let last_col = P::L - 1;
    let last_row = P::K - 1;
    assert!(last_col >= 3 && last_row >= 3);
    if WIDE {
        assert!(last_col >= 4 && last_row >= 5);
    }

    // 1. Response coefficient at last live column -> `verify_native_terminal`.
    // 2. Hint bit (with sign = 1) at last live row -> `verify_native_terminal`.
    for (name, attack) in [
        ("last_col_z", ProverAttack::FalseZAtColumn(last_col)),
        (
            "last_row_hint",
            ProverAttack::FalseUseHintBitAtRow(last_row),
        ),
    ] {
        let forged = prove_inner(&statement, &slices, None, attack)
            .unwrap_or_else(|e| panic!("{name} proves: {e:?}"));
        assert_ne!(forged, honest, "{name} must alter the proof");
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof,
            "{name} must be refused"
        );
        assert_eq!(last_fail_stage(), "verify_native_terminal", "{name}");
        with_native_mutations(
            NativeVerifyMutations {
                skip_native_terminal: true,
                ..NativeVerifyMutations::default()
            },
            || {
                verify(&statement, &forged).unwrap_or_else(|e| {
                    panic!("{name} must be accepted when only native terminal is skipped: {e:?}")
                });
            },
        );
    }

    // 3. Hint step against sign (sign = 0, step = +1) at last live row ->
    //    `finish_verify_arithmetic`, then `verify_native_terminal` under
    //    `with_skip_arithmetic_terminal`, then accepted when both are skipped.
    {
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::FalseUseHintStepAgainstSignAtRow(last_row),
        )
        .expect("last_row hint against sign proves");
        assert_ne!(forged, honest);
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
                    verify(&statement, &forged)
                        .expect("accepted with arithmetic and native terminals skipped");
                },
            );
        });
    }

    // 4. High part `w1` at last live row -> `hash_and_bridge`, then
    //    `verify_native_terminal` at wide sets (or `finish_verify_arithmetic` at
    //    ML-DSA-44) under `with_skip_bridge_parity`, then `verify_native_terminal`
    //    under both, then accepted when all three are skipped.
    {
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::FalseHighPartW1BitAtRow(last_row),
        )
        .expect("last_row high part proves");
        assert_ne!(forged, honest);
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "hash_and_bridge");
        with_skip_bridge_parity(|| {
            assert_eq!(
                verify(&statement, &forged).unwrap_err(),
                Error::InvalidProof
            );
            assert_eq!(
                last_fail_stage(),
                if WIDE {
                    "verify_native_terminal"
                } else {
                    "finish_verify_arithmetic"
                }
            );
        });
        with_skip_bridge_parity(|| {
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
                        verify(&statement, &forged)
                            .expect("accepted with bridge, arithmetic, and native checks skipped");
                    },
                );
            });
        });
    }
}

/// Every filler window of the live table (5 slices at ML-DSA-44, 6 slices at
/// ML-DSA-65 and ML-DSA-87 including the wide alignment slice `off_misc + 1`):
/// setting the first filler bit to `1` before committing `G` or `V` is refused
/// by the bit test's filler zero check at `verify_bit_test_terminal` (after
/// `hash_and_bridge` for the last `H` slice), and accepted when the terminal
/// equation (and bridge parity for the last `H` slice) is skipped.
#[test]
fn protocol_all_filler_windows_refused() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let slices = sig_slices(&sigs);
    let honest =
        prove_inner(&statement, &slices, None, ProverAttack::Honest).expect("honest prove");
    verify(&statement, &honest).expect("honest proof accepted");

    let windows: Vec<(usize, usize)> = (0..P::LAYOUT.live_slices)
        .filter_map(|slice| P::LAYOUT.filler_window(slice))
        .collect();
    assert_eq!(windows.len(), if WIDE { 6 } else { 5 });
    if WIDE {
        assert_eq!(
            P::LAYOUT.filler_window(P::LAYOUT.off_misc + 1),
            Some((P::LAYOUT.off_misc + 1, 0))
        );
    }

    for (slice, first_filler_bit) in windows {
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::FlipFillerBitCommitted {
                slice,
                bit: first_filler_bit,
            },
        )
        .unwrap_or_else(|e| panic!("filler slice={slice} bit={first_filler_bit} proves: {e:?}"));
        assert_ne!(
            forged, honest,
            "filler slice={slice} bit={first_filler_bit} must alter proof"
        );
        if slice < P::LAYOUT.h_slices {
            assert_eq!(
                verify(&statement, &forged).unwrap_err(),
                Error::InvalidProof,
                "H-tail filler slice={slice} must be refused"
            );
            assert_eq!(last_fail_stage(), "hash_and_bridge", "slice={slice}");
            with_skip_bridge_parity(|| {
                assert_eq!(
                    verify(&statement, &forged).unwrap_err(),
                    Error::InvalidProof,
                    "H-tail filler slice={slice} must still be refused by the filler check"
                );
                assert_eq!(
                    last_fail_stage(),
                    "verify_bit_test_terminal",
                    "slice={slice}"
                );
                with_bit_test_verify_mutation(BitTestVerifyMutation::SkipTerminalEq, || {
                    verify(&statement, &forged).unwrap_or_else(|e| {
                        panic!("H-tail filler slice={slice} must pass when skipped: {e:?}")
                    });
                });
            });
        } else {
            assert_eq!(
                verify(&statement, &forged).unwrap_err(),
                Error::InvalidProof,
                "filler slice={slice} bit={first_filler_bit} must be refused"
            );
            assert_eq!(
                last_fail_stage(),
                "verify_bit_test_terminal",
                "slice={slice}"
            );
            with_bit_test_verify_mutation(BitTestVerifyMutation::SkipTerminalEq, || {
                verify(&statement, &forged).unwrap_or_else(|e| {
                    panic!("filler slice={slice} must pass when skipped: {e:?}")
                });
            });
        }
    }
}

/// Carrying a perturbed `s_c` from the arithmetic wire into sampler Stage 1c via
/// `ForgingKernel` while keeping Stage 2 honest passes `verify_sampler` and is
/// refused at `finish_verify_arithmetic`, then at `finish_verify_sampler` when the
/// arithmetic terminal check is skipped.
#[test]
fn protocol_finish_verify_sampler_refused() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let slices = sig_slices(&sigs);
    let honest =
        prove_inner(&statement, &slices, None, ProverAttack::Honest).expect("honest prove");
    verify(&statement, &honest).expect("honest proof accepted");

    let forged = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::ForgedSamplerChallengeClaim,
    )
    .expect("forged sampler challenge claim proves");
    assert_ne!(forged, honest);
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
        assert_eq!(last_fail_stage(), "finish_verify_sampler");
    });
}
