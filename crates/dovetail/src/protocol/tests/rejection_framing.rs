use super::rejection_support::{first_census_diff, nonce_slice, overlong_of};
use super::*;
use akita_transcript::ProtocolSiteId;
use dovetail_mldsa_arith::extension::ELEMENT_BYTES;
use dovetail_proof::field::MODULUS;
use dovetail_proof::transcript::{DRAW_KIND_BINARY, DRAW_KIND_BLOCK, DRAW_KIND_EXTENSION};
use dovetail_proof::work::census;
use dovetail_types::wire::ENVELOPE_FIXED_BYTES;

pub(super) fn envelope(ctx: &RejectionRows<'_>) {
    let statement = ctx.statement;
    let control = ctx.control;

    // R2-1 (Row 78): foreign parameter-set byte and inner hash_len / native_len checks.
    {
        let mut foreign_set = control.to_vec();
        foreign_set[crate::PARAMETER_SET_OFFSET] = if P::SET == ParameterSet::MlDsa44 {
            crate::PARAMETER_SET_BYTE_65
        } else {
            crate::PARAMETER_SET_BYTE_44
        };
        assert_eq!(
            verify(statement, &foreign_set).unwrap_err(),
            Error::ParameterSet
        );
        assert_eq!(last_fail_stage(), "envelope_decode");

        let hash_len_at = ENVELOPE_FIXED_BYTES + 8;
        let hash_len = u32::from_le_bytes(
            control[hash_len_at..hash_len_at + 4]
                .try_into()
                .expect("4 bytes"),
        ) as usize;
        let native_len_at = hash_len_at + 4 + hash_len;
        let native_len = u32::from_le_bytes(
            control[native_len_at..native_len_at + 4]
                .try_into()
                .expect("4 bytes"),
        ) as usize;

        let mut hash_zero = control.to_vec();
        hash_zero[hash_len_at..hash_len_at + 4].copy_from_slice(&0_u32.to_le_bytes());
        assert_eq!(
            verify(statement, &hash_zero).unwrap_err(),
            Error::ProofLength
        );

        let mut hash_over = control.to_vec();
        let over_u32 = u32::try_from(crate::MAX_PROOF_BODY_BYTES + 1).expect("fits u32");
        hash_over[hash_len_at..hash_len_at + 4].copy_from_slice(&over_u32.to_le_bytes());
        assert_eq!(
            verify(statement, &hash_over).unwrap_err(),
            Error::ProofLength
        );

        // Shorten hash payload by 1 byte and repair both outer body_len and hash_len.
        let mut hash_short = control.to_vec();
        hash_short.remove(native_len_at - 1);
        let new_body_len = u32::try_from(hash_short.len() - ENVELOPE_FIXED_BYTES).expect("u32");
        hash_short[ENVELOPE_FIXED_BYTES - 4..ENVELOPE_FIXED_BYTES]
            .copy_from_slice(&new_body_len.to_le_bytes());
        hash_short[hash_len_at..hash_len_at + 4]
            .copy_from_slice(&u32::try_from(hash_len - 1).expect("u32").to_le_bytes());
        assert_eq!(
            verify(statement, &hash_short).unwrap_err(),
            if WIDE {
                Error::Encoding
            } else {
                Error::Truncated
            }
        );

        let mut native_zero = control.to_vec();
        native_zero[native_len_at..native_len_at + 4].copy_from_slice(&0_u32.to_le_bytes());
        assert_eq!(
            verify(statement, &native_zero).unwrap_err(),
            Error::ProofLength
        );

        let mut native_short = control.to_vec();
        native_short[native_len_at..native_len_at + 4]
            .copy_from_slice(&u32::try_from(native_len - 1).expect("u32").to_le_bytes());
        assert_eq!(
            verify(statement, &native_short).unwrap_err(),
            Error::TrailingBytes
        );

        let mut native_long = control.to_vec();
        native_long[native_len_at..native_len_at + 4]
            .copy_from_slice(&u32::try_from(native_len + 1).expect("u32").to_le_bytes());
        assert_eq!(
            verify(statement, &native_long).unwrap_err(),
            Error::Truncated
        );

        // At the per-field cap, the hash and framing push the body over the cap.
        let mut native_over_max = control.to_vec();
        native_over_max[native_len_at..native_len_at + 4].copy_from_slice(&over_u32.to_le_bytes());
        assert_eq!(
            verify(statement, &native_over_max).unwrap_err(),
            Error::ProofLength
        );

        let mut native_at_max = control.to_vec();
        let max_u32 = u32::try_from(crate::MAX_PROOF_BODY_BYTES).expect("fits u32");
        native_at_max[native_len_at..native_len_at + 4].copy_from_slice(&max_u32.to_le_bytes());
        assert_eq!(
            verify(statement, &native_at_max).unwrap_err(),
            if WIDE {
                Error::ProofLength
            } else {
                Error::Truncated
            }
        );
    }
}

pub(super) fn hash_and_bridge(ctx: &RejectionRows<'_>) {
    let RejectionRows {
        records,
        statement,
        slices,
        hash_stage_offsets,
        control_verify_census,
        control_root,
        control_manifest,
        control_body,
        honest_work_steps,
        ..
    } = *ctx;

    // R2-4 (Rows 84-85): malformed G payload & binary-length frame, GKR layer-0 product,
    // dense reduction terminal, GKR/batching work (parser, canonicality, and witnessed in-range
    // miss + bypass control), same-parity noncanonical bridge limb, and xi work.
    {
        let mut bad_g = control_body.native.to_vec();
        bad_g[4] = 255;
        let bad_g_proof = ctx.reframe(&bad_g);
        let _ = super::take_transcript_events();
        assert_eq!(
            verify(statement, &bad_g_proof).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "receive_g");
        assert_eq!(super::take_transcript_events().len(), 0);

        // Length-fixed binary-sized G commitment refused at receive_g length check (`TrailingBytes`).
        let g_len =
            u32::from_le_bytes(control_body.native[..4].try_into().expect("4 bytes")) as usize;
        let mut bin_g_stream = Vec::with_capacity(control_body.native.len() + 513);
        bin_g_stream.extend_from_slice(&u32::try_from(g_len + 513).expect("u32").to_le_bytes());
        bin_g_stream.push(255);
        bin_g_stream.resize(4 + g_len + 513, 0);
        bin_g_stream.extend_from_slice(&control_body.native[4 + g_len..]);
        let bin_g_proof = ctx.reframe(&bin_g_stream);
        let _ = super::take_transcript_events();
        assert_eq!(
            verify(statement, &bin_g_proof).unwrap_err(),
            Error::TrailingBytes
        );
        assert_eq!(last_fail_stage(), "receive_g");
        assert_eq!(super::take_transcript_events().len(), 0);

        let free_lanes = super::hash::Profile::new(records)
            .expect("hash profile")
            .shape()
            .params()
            .free_lanes();
        let mut bad_layer0 = control_body.hash.clone();
        bad_layer0.permutation[free_lanes + 1] += dovetail_keccak_gkr::F::ONE;
        let bad_layer0_proof = ProofEnvelope::encode_for::<P>(
            records,
            &control_root,
            &control_manifest,
            &bad_layer0,
            control_body.native,
        )
        .expect("reframe layer0");
        assert_eq!(
            verify(statement, &bad_layer0_proof).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "hash_and_bridge");
        assert_eq!(last_hash_substage(), "hash_first_product");

        let mut bad_dense_term = control_body.hash.clone();
        let last_red = bad_dense_term
            .reduction
            .last_mut()
            .expect("nonempty reduction");
        *last_red += dovetail_keccak_gkr::F::ONE;
        let bad_dense_proof = ProofEnvelope::encode_for::<P>(
            records,
            &control_root,
            &control_manifest,
            &bad_dense_term,
            control_body.native,
        )
        .expect("reframe dense terminal");
        assert_eq!(
            verify(statement, &bad_dense_proof).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "hash_and_bridge");
        assert_eq!(last_hash_substage(), "hash_dense_terminal");

        let h_offs = hash_work_offsets(
            control_body.native,
            hash::Profile::new(records)
                .expect("hash profile")
                .log_bits(),
            hash_stage_offsets.0,
            hash_stage_offsets.1,
        );
        // Step 0 is the first worked GKR draw (`HashLaneStart`, family "CHAS", bits = 1).
        let (first_gkr_at, first_gkr_bits, _, _) = honest_work_steps[0];
        assert_eq!(first_gkr_bits, 1);
        assert!(matches!(
            &control_verify_census[first_gkr_at - 1],
            census::Event::Public { len: 33, head }
                if ProtocolSiteId::from_bytes(head[..32].try_into().expect("32 B")).family
                    == 0x4348_4153
                    && head[32] == DRAW_KIND_BINARY
        ));
        let batch_round0_step = ctx.work_step_by_site(
            ProtocolSiteId {
                family: 0x4342_4154, // "CBAT"
                stage: 1,
                round: 0,
                ..ProtocolSiteId::default()
            },
            DRAW_KIND_BINARY,
            1,
        );
        let xi_step = ctx.work_step_by_site(
            ProtocolSiteId {
                family: 0x4342_5247, // "CBRG"
                ..ProtocolSiteId::default()
            },
            DRAW_KIND_EXTENSION,
            9,
        );

        for (step, work_off, substage, check_no_bridge_point) in [
            (0_usize, h_offs.first_gkr_work, "hash_gkr_work", false),
            (
                batch_round0_step,
                h_offs.batch_round0_work,
                "hash_batch_work",
                false,
            ),
            (xi_step, h_offs.xi_work, "hash_bridge_xi_work", true),
        ] {
            // 1. Overlong-zero parser probe.
            let overlong_zero = ctx.with_nonce(control_body.native, work_off, &[0x80, 0]);
            let _ = super::take_transcript_events();
            let (res, rec) = census::observe(|| verify(statement, &overlong_zero));
            assert_eq!(res.unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "hash_and_bridge");
            assert_eq!(last_hash_substage(), substage);
            assert_eq!(
                census::refused_at(control_verify_census, &rec, step),
                Ok(true),
                "records={records}: overlong-zero probe at {substage} must fail at step {step}"
            );
            if check_no_bridge_point {
                assert!(!super::take_transcript_events().contains(&"verifier:bridge-point"));
            }

            // 2. Canonicality probe: overlong re-encoding of the actual winning nonce.
            let overlong_win = overlong_of(nonce_slice(control_body.native, work_off));
            let overlong_win_proof = ctx.with_nonce(control_body.native, work_off, &overlong_win);
            let _ = super::take_transcript_events();
            let (res, rec) = census::observe(|| verify(statement, &overlong_win_proof));
            assert_eq!(res.unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "hash_and_bridge");
            assert_eq!(last_hash_substage(), substage);
            assert_eq!(
                census::refused_at(control_verify_census, &rec, step),
                Ok(true),
                "records={records}: overlong winner at {substage} must fail at step {step}"
            );

            // 3. Witnessed canonical in-range work miss with valid continuation + one-check bypass.
            let (miss_proof, _) = census::observe_failing_work(step, || {
                prove_inner(statement, slices, None, ProverAttack::Honest)
            });
            let miss_proof = miss_proof.expect("canonical work-miss proof completes");
            let _ = super::take_transcript_events();
            let (res, rec) = census::observe(|| verify(statement, &miss_proof));
            assert_eq!(res.unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "hash_and_bridge");
            assert_eq!(last_hash_substage(), substage);
            assert_eq!(
                census::refused_at(control_verify_census, &rec, step),
                Ok(true),
                "records={records}: canonical work miss at {substage} must fail at step {step} before draw"
            );
            if check_no_bridge_point {
                assert!(!super::take_transcript_events().contains(&"verifier:bridge-point"));
            }
            let (bypass_res, _) =
                census::observe_skip_work_check(step, || verify(statement, &miss_proof));
            bypass_res.unwrap_or_else(|e| {
                panic!(
                    "records={records}: canonical work miss at {substage} must accept when only step {step} work predicate is bypassed: {e:?}"
                )
            });
        }

        let noncanon_bridge = prove_inner(
            statement,
            slices,
            None,
            ProverAttack::Hash(HashFault::NonCanonicalBridgeLimbSameParity),
        )
        .expect("same-parity noncanonical bridge limb proves");
        let bad = ProofEnvelope::decode_for::<P>(&noncanon_bridge).unwrap();
        let bad = bad
            .bind_and_decode_body_for::<P>(records, &control_root, &control_manifest)
            .unwrap();
        let i = h_offs.bridge_msg;
        assert_eq!(&bad.native[..i], &control_body.native[..i]);
        assert!(u64::from_le_bytes(bad.native[i..i + 8].try_into().unwrap()) >= MODULUS);
        assert_eq!(bad.native[i] & 1, control_body.native[i] & 1);
        let _ = super::take_transcript_events();
        assert_eq!(
            verify(statement, &noncanon_bridge).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "hash_and_bridge");
        assert_eq!(last_hash_substage(), "hash_bridge_noncanonical");
        assert!(!super::take_transcript_events().contains(&"verifier:bridge-point"));
        with_skip_bridge_canonical(|| {
            let _ = super::take_transcript_events();
            assert_eq!(
                verify(statement, &noncanon_bridge).unwrap_err(),
                Error::InvalidProof
            );
            assert!(super::take_transcript_events().contains(&"verifier:bridge-point"));
            assert_eq!(last_fail_stage(), "verify_bit_test_terminal");
        });
    }
}

pub(super) fn native_and_clear(ctx: &RejectionRows<'_>) {
    let RejectionRows {
        records,
        statement,
        slices,
        control,
        hash_stage_offsets,
        v_start,
        control_verify_census,
        control_body,
        ..
    } = *ctx;

    // R2-5 (Rows 86-88): native pool/work/noncanonical/short C, wrong V kind & binary length,
    // clear encoding and range before arithmetic.
    {
        let wide_step = ctx.work_step_by_site(
            ProtocolSiteId {
                family: 0x434E_4154, // "CNAT"
                stage: 1,
                round: 0,
                ..ProtocolSiteId::default()
            },
            DRAW_KIND_BLOCK,
            2,
        );
        let round1_step = ctx.work_step_by_site(
            ProtocolSiteId {
                family: 0x434E_4154, // "CNAT"
                stage: 1,
                round: 1,
                ..ProtocolSiteId::default()
            },
            DRAW_KIND_BLOCK,
            2,
        );

        // R2-5b: isolate the initial draw, round-zero sampling after the wide
        // work step, and the pair draw after the terminal values.
        with_native_mutations(
            NativeVerifyMutations {
                override_native_draw_block: Some((NativeDrawTarget::Initial, 0xff)),
                ..NativeVerifyMutations::default()
            },
            || {
                akita_transcript::clear_thread_events();
                let (res, rec) = census::observe(|| verify(statement, control));
                assert_eq!(res.unwrap_err(), Error::InvalidProof);
                assert_eq!(last_fail_stage(), "verify_native_rounds");
                assert_eq!(observed_pair_rounds().len(), 0);
                assert!(census::work_steps(&rec).len() <= wide_step);
            },
        );
        with_native_mutations(
            NativeVerifyMutations {
                override_native_draw_block: Some((NativeDrawTarget::Initial, 0x00)),
                ..NativeVerifyMutations::default()
            },
            || {
                assert_eq!(verify(statement, control).unwrap_err(), Error::InvalidProof);
                assert_eq!(last_fail_stage(), "verify_native_terminal");
            },
        );
        with_native_mutations(
            NativeVerifyMutations {
                override_native_draw_block: Some((NativeDrawTarget::RoundZero, 0xff)),
                ..NativeVerifyMutations::default()
            },
            || {
                akita_transcript::clear_thread_events();
                let (res, rec) = census::observe(|| verify(statement, control));
                assert_eq!(res.unwrap_err(), Error::InvalidProof);
                assert_eq!(last_fail_stage(), "verify_native_rounds");
                assert_eq!(observed_pair_rounds().len(), 0);
                let steps = census::work_steps(&rec);
                assert_eq!(steps.len(), wide_step + 1);
                assert!(
                    steps[wide_step].2,
                    "wide_work must pass before r_top draw fails"
                );
            },
        );
        with_native_mutations(
            NativeVerifyMutations {
                override_native_draw_block: Some((NativeDrawTarget::Pair, 0xff)),
                ..NativeVerifyMutations::default()
            },
            || {
                akita_transcript::clear_thread_events();
                assert_eq!(verify(statement, control).unwrap_err(), Error::InvalidProof);
                assert_eq!(last_fail_stage(), "verify_native_rounds");
                assert_eq!(observed_pair_rounds(), vec![0_u32]);
            },
        );

        let (wide_work, round1_work, triple_off) =
            native_work_offsets::<P>(control_body.native, records, hash_stage_offsets.1, v_start);
        for (step, work_off, label) in [
            (wide_step, wide_work, "native_wide_work"),
            (round1_step, round1_work, "native_round1_work"),
        ] {
            // 1. Overlong-zero parser probe.
            let overlong_zero = ctx.with_nonce(control_body.native, work_off, &[0x80, 0]);
            akita_transcript::clear_thread_events();
            let (res, rec) = census::observe(|| verify(statement, &overlong_zero));
            assert_eq!(res.unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "verify_native_rounds");
            assert_eq!(observed_pair_rounds().len(), 0);
            assert_eq!(
                census::refused_at(control_verify_census, &rec, step),
                Ok(true),
                "records={records}: overlong-zero probe at {label} must fail at step {step}"
            );

            // 2. Canonicality probe: overlong re-encoding of the actual winning nonce.
            let overlong_win = overlong_of(nonce_slice(control_body.native, work_off));
            let overlong_win_proof = ctx.with_nonce(control_body.native, work_off, &overlong_win);
            akita_transcript::clear_thread_events();
            let (res, rec) = census::observe(|| verify(statement, &overlong_win_proof));
            assert_eq!(res.unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "verify_native_rounds");
            assert_eq!(observed_pair_rounds().len(), 0);
            assert_eq!(
                census::refused_at(control_verify_census, &rec, step),
                Ok(true),
                "records={records}: overlong winner at {label} must fail at step {step}"
            );

            // 3. Witnessed canonical in-range work miss + one-check bypass control.
            let (miss_proof, _) = census::observe_failing_work(step, || {
                prove_inner(statement, slices, None, ProverAttack::Honest)
            });
            let miss_proof = miss_proof.expect("native canonical work-miss proof completes");
            akita_transcript::clear_thread_events();
            let (res, rec) = census::observe(|| verify(statement, &miss_proof));
            assert_eq!(res.unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "verify_native_rounds");
            assert_eq!(observed_pair_rounds().len(), 0);
            assert_eq!(
                census::refused_at(control_verify_census, &rec, step),
                Ok(true),
                "records={records}: canonical work miss at {label} must fail at step {step} before draw"
            );
            let (bypass_res, _) =
                census::observe_skip_work_check(step, || verify(statement, &miss_proof));
            bypass_res.unwrap_or_else(|e| {
                panic!(
                    "records={records}: canonical work miss at {label} must accept when only step {step} work predicate is bypassed: {e:?}"
                )
            });
        }

        for fault in [
            NativeFault::NonCanonicalWideEvalWord {
                idx: 0,
                coordinate: 0,
            },
            NativeFault::NonCanonicalRoundWord {
                round: 1,
                second: false,
                coordinate: 0,
            },
            NativeFault::NonCanonicalTerminalWord {
                idx: 0,
                coordinate: 0,
            },
            NativeFault::NonCanonicalTerminalWord {
                idx: 1,
                coordinate: 0,
            },
            NativeFault::NonCanonicalTerminalWord {
                idx: 2,
                coordinate: 0,
            },
        ] {
            let forged = prove_inner(statement, slices, None, ProverAttack::Native(fault))
                .unwrap_or_else(|e| panic!("native noncanonical {fault:?} proves: {e:?}"));
            akita_transcript::clear_thread_events();
            assert_eq!(verify(statement, &forged).unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "verify_native_rounds");
            assert_eq!(observed_pair_rounds().len(), 0);
            with_native_mutations(
                NativeVerifyMutations {
                    skip_canonical_check: true,
                    ..NativeVerifyMutations::default()
                },
                || {
                    verify(statement, &forged)
                        .expect("noncanonical native word accepted with skip_canonical_check");
                },
            );
        }

        // Truncated terminal C inside the native triple (no pair drawn).
        let short_c = ctx.reframe(&control_body.native[..triple_off + 3 * ELEMENT_BYTES - 1]);
        akita_transcript::clear_thread_events();
        assert_eq!(
            verify(statement, &short_c).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "verify_native_rounds");
        assert_eq!(observed_pair_rounds().len(), 0);

        // Exact-length wrong V kind byte and length-fixed binary V frame (pair already drawn).
        let mut bad_v_kind = control_body.native.to_vec();
        bad_v_kind[v_start + 4] = 255;
        let bad_v_proof = ctx.reframe(&bad_v_kind);
        akita_transcript::clear_thread_events();
        assert_eq!(
            verify(statement, &bad_v_proof).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "receive_v");
        assert_eq!(observed_pair_rounds(), vec![0_u32, 1]);

        let v_len = u32::from_le_bytes(
            control_body.native[v_start..v_start + 4]
                .try_into()
                .expect("4 bytes"),
        ) as usize;
        let mut bin_v_stream = Vec::with_capacity(control_body.native.len() + 513);
        bin_v_stream.extend_from_slice(&control_body.native[..v_start]);
        bin_v_stream.extend_from_slice(&u32::try_from(v_len + 513).expect("u32").to_le_bytes());
        bin_v_stream.push(255);
        bin_v_stream.resize(v_start + 4 + v_len + 513, 0);
        bin_v_stream.extend_from_slice(&control_body.native[v_start + 4 + v_len..]);
        let bin_v_proof = ctx.reframe(&bin_v_stream);
        akita_transcript::clear_thread_events();
        assert_eq!(
            verify(statement, &bin_v_proof).unwrap_err(),
            Error::TrailingBytes
        );
        assert_eq!(last_fail_stage(), "receive_v");
        assert_eq!(observed_pair_rounds(), vec![0_u32, 1]);

        // Clear-quotient bound and negative low-word checks fire before arithmetic (`record-point`).
        let over_clear = prove_inner(
            statement,
            slices,
            None,
            ProverAttack::Native(NativeFault::ClearQuotientOverBound),
        )
        .expect("over-bound clear quotient proves");
        let _ = super::take_transcript_events();
        assert_eq!(
            verify(statement, &over_clear).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "receive_clear_quotients");
        assert!(!super::take_transcript_events().contains(&"verifier:record-point"));
        with_native_mutations(
            NativeVerifyMutations {
                skip_clear_bound: true,
                ..NativeVerifyMutations::default()
            },
            || {
                assert_eq!(
                    verify(statement, &over_clear).unwrap_err(),
                    Error::InvalidProof
                );
                assert_eq!(last_fail_stage(), "verify_bit_test_terminal");
            },
        );

        let neg_clear = prove_inner(
            statement,
            slices,
            None,
            ProverAttack::Native(NativeFault::NegativeClearLowWord),
        )
        .expect("negative clear low word proves");
        let _ = super::take_transcript_events();
        assert_eq!(
            verify(statement, &neg_clear).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "receive_clear_quotients");
        assert!(!super::take_transcript_events().contains(&"verifier:record-point"));
        with_native_mutations(
            NativeVerifyMutations {
                skip_clear_low_nonneg: true,
                ..NativeVerifyMutations::default()
            },
            || {
                verify(statement, &neg_clear)
                    .expect("negative clear low word accepted with skip_clear_low_nonneg");
            },
        );
    }
}

pub(super) fn hash_order(ctx: &RejectionRows<'_>) {
    let RejectionRows {
        statement,
        slices,
        control_verify_census,
        control_records,
        control_root,
        control_manifest,
        ..
    } = *ctx;

    // R2-6a. Move hash and bridge after native, V and clear under current framing.
    {
        let check_current_framing = |proof: &[u8]| {
            let env = ProofEnvelope::decode_for::<P>(proof).expect("current Dovetail v1 envelope");
            assert_eq!(env.records, control_records);
            assert_eq!(env.statement, control_root);
            assert_eq!(env.manifest, control_manifest);
        };

        let _ = super::take_transcript_events();
        let (proof, sent) = census::observe(|| {
            prove_inner(
                statement,
                slices,
                None,
                ProverAttack::OldOrderHashAfterNative,
            )
        });
        let old_hash_order = proof.expect("old global hash-after-native order proves");
        assert!(super::take_transcript_events().starts_with(&[
            "prover:commit-g",
            "prover:native-start",
            "prover:native-pair",
            "prover:commit-v",
            "prover:clear-quotients",
            "prover:hash-relation",
            "prover:hash-batch-scalars",
            "prover:bridge-point",
        ]));
        check_current_framing(&old_hash_order);
        let (res, refused_rec) = census::observe(|| verify(statement, &old_hash_order));
        assert_eq!(res.unwrap_err(), Error::InvalidProof);
        assert_eq!(last_fail_stage(), "hash_and_bridge");
        assert_eq!(
            super::take_transcript_events(),
            ["verifier:commit-g", "verifier:hash-relation"]
        );
        let split = first_census_diff(control_verify_census, &sent);
        assert!(split > 0 && split < control_verify_census.len());
        assert_eq!(&refused_rec[..split], &control_verify_census[..split]);
    }
}
