use super::rejection_support::{nonce_slice, overlong_of};
use super::*;
use akita_transcript::{
    ChallengeCodec, ProtocolMessageKind, ProtocolSiteId, TranscriptEvent, SITE_FAMILY_NEXT_WITNESS,
};
use dovetail_proof::field::{Ext2, MODULUS};
use dovetail_proof::transcript::{with_site_ext2_override, DRAW_KIND_EXTENSION};
use dovetail_proof::work::census;

pub(super) fn projection_seed(ctx: &RejectionRows<'_>) {
    let RejectionRows {
        records,
        statement,
        slices,
        control,
        seed_nonce,
        control_seed,
        control_verify_census,
        control_candidate_traces,
        control_body,
        ..
    } = *ctx;

    // R2-9 (Rows 96-98): work-passing out-of-bound seed nonce, overlong actual winning nonce,
    // witnessed canonical <256 seed work miss + bypass control, real word/group/centered-overflow
    // retries with preview/live equality, and exact 0..255 exhaustion trace with no live commit.
    {
        let seed_site = ProtocolSiteId {
            family: 0x4346_4E4C, // "CFNL"
            stage: 0,
            round: 1,
            ..ProtocolSiteId::default()
        };
        let seed_step = ctx.work_step_by_site(seed_site, DRAW_KIND_EXTENSION, 1);

        // Change only the second live element to a different canonical value.
        let mut forced = [0_u8; 32];
        forced[0] = u8::from(control_seed[16] == 0);
        let (result, consumed) =
            with_site_ext2_override(seed_site, None, forced, || prove(statement, slices));
        assert!(consumed);
        assert_eq!(result.unwrap_err(), Error::InvalidProof);
        let (trial, live) = last_projection_seeds().unwrap();
        assert_eq!(trial, control_seed);
        assert_eq!(&live[16..], &forced[..16]);
        assert_ne!(trial, live);

        let oob_seed = prove_inner(
            statement,
            slices,
            None,
            ProverAttack::ProjectionSeedOutOfBoundWorkPassing,
        )
        .expect("out-of-bound work-passing seed proves");
        let (res, rec) = census::observe(|| verify(statement, &oob_seed));
        assert_eq!(res.unwrap_err(), Error::InvalidProof);
        assert_eq!(last_fail_stage(), "verify_bit_test_seed_work");
        assert_eq!(
            census::refused_at(control_verify_census, &rec, seed_step),
            Ok(true)
        );
        with_projection_seed_work_bits(Some(2), || {
            verify(statement, &oob_seed)
                .expect("work-passing seed nonce in 256..512 accepted when seed widens to g=2");
        });

        // 9b: overlong re-encoding of actual passing winning seed nonce.
        let overlong_winner = overlong_of(nonce_slice(control_body.native, seed_nonce));
        let overlong_proof = ctx.with_nonce(control_body.native, seed_nonce, &overlong_winner);
        let (res, rec) = census::observe(|| verify(statement, &overlong_proof));
        assert_eq!(res.unwrap_err(), Error::InvalidProof);
        assert_eq!(last_fail_stage(), "verify_bit_test_seed_work");
        assert_eq!(
            census::refused_at(control_verify_census, &rec, seed_step),
            Ok(true)
        );

        // 9c: witnessed canonical <256 work-failing seed nonce with valid cap-passing
        // continuation on the exact prefix, refused at seed_step and accepted under bypass.
        let (seed_miss_proof, _) = census::observe_failing_work(seed_step, || {
            prove_inner(statement, slices, None, ProverAttack::Honest)
        });
        let seed_miss_proof = seed_miss_proof.expect("canonical seed work-miss proof completes");
        let (res, rec) = census::observe(|| verify(statement, &seed_miss_proof));
        assert_eq!(res.unwrap_err(), Error::InvalidProof);
        assert_eq!(last_fail_stage(), "verify_bit_test_seed_work");
        assert_eq!(
            census::refused_at(control_verify_census, &rec, seed_step),
            Ok(true),
            "records={records}: canonical seed work miss must fail at seed_step before draw"
        );
        let (bypass_res, _) =
            census::observe_skip_work_check(seed_step, || verify(statement, &seed_miss_proof));
        bypass_res.unwrap_or_else(|e| {
            panic!(
                "records={records}: canonical seed work miss must accept when only seed work predicate is bypassed: {e:?}"
            )
        });

        let seed_prefix = &control_body.native[..seed_nonce];
        let decode_seed_nonce = |proof: &[u8]| -> (Vec<u8>, u16) {
            let env = ProofEnvelope::decode_for::<P>(proof).expect("retry envelope");
            let (root, manifest) = (env.statement, env.manifest);
            let body = env
                .bind_and_decode_body_for::<P>(records, &root, &manifest)
                .expect("retry body");
            let b0 = body.native[seed_nonce];
            let nonce = if b0 < 128 {
                u16::from(b0)
            } else {
                assert_eq!(body.native[seed_nonce + 1], 1);
                u16::from(b0 & 0x7f) | 128
            };
            (body.native[..seed_nonce].to_vec(), nonce)
        };
        let (_, first_seed_nonce) = decode_seed_nonce(control);
        assert_eq!(
            control_candidate_traces.len(),
            1,
            "one try_work_candidates call in honest control"
        );
        assert_eq!(
            control_candidate_traces[0].committed,
            Some(u32::from(first_seed_nonce))
        );
        assert!(control_candidate_traces[0]
            .attempts
            .iter()
            .map(|&(cand, _)| cand)
            .eq(0_u32..=u32::from(first_seed_nonce)));

        for (kind, expected_reason) in [
            (ForcedRetryKind::WordCap, "word_cap"),
            (ForcedRetryKind::GroupCap, "group_cap"),
            (ForcedRetryKind::CenteredOverflow, "centered_overflow"),
        ] {
            let (retried_res, _, retry_traces) = census::observe_work_candidates(|| {
                with_forced_projection_failures(1, kind, || prove(statement, slices))
            });
            let retried = retried_res
                .unwrap_or_else(|e| panic!("records={records}: retry {kind:?} failed: {e:?}"));
            assert_eq!(last_seed_offset(), seed_nonce);
            assert_eq!(last_projection_retry_reason(), expected_reason);
            let (trial_seed, live_seed) =
                last_projection_seeds().expect("retry must record preview and live seeds");
            assert_eq!(trial_seed, live_seed);
            let (prefix, later_nonce) = decode_seed_nonce(&retried);
            assert_eq!(prefix.as_slice(), seed_prefix);
            assert!(later_nonce > first_seed_nonce);
            assert_eq!(retry_traces.len(), 1);
            assert_eq!(retry_traces[0].committed, Some(u32::from(later_nonce)));
            assert!(retry_traces[0]
                .attempts
                .iter()
                .map(|&(cand, _)| cand)
                .eq(0_u32..=u32::from(later_nonce)));
            verify(statement, &retried).unwrap_or_else(|e| {
                panic!("records={records}: retry {kind:?} verify failed: {e:?}")
            });
        }

        // Exact exhaustion: all 256 attempts 0..=255 traced once in ascending order (including
        // work misses and passing candidates), committed == None, zero live bytes emitted.
        let (exhaust_res, exhaust_census, exhaust_traces) = census::observe_work_candidates(|| {
            with_forced_projection_failures(256, ForcedRetryKind::WordCap, || {
                prove(statement, slices)
            })
        });
        assert_eq!(exhaust_res.unwrap_err(), Error::InvalidProof);
        assert_eq!(exhaust_traces.len(), 1);
        assert_eq!(exhaust_traces[0].attempts.len(), 256);
        assert!(exhaust_traces[0]
            .attempts
            .iter()
            .map(|&(cand, _)| cand)
            .eq(0_u32..256));
        assert!(exhaust_traces[0]
            .attempts
            .iter()
            .any(|&(_, passed)| !passed));
        assert!(exhaust_traces[0].attempts.iter().any(|&(_, passed)| passed));
        assert_eq!(exhaust_traces[0].committed, None);
        let exhaust_seed_work = census::work_steps(&exhaust_census)
            .into_iter()
            .last()
            .expect("exhausted seed work event");
        assert_eq!(exhaust_seed_work.1, 1);
        assert!(!exhaust_seed_work.2);
        let nonce_range = exhaust_seed_work.3.expect("prover nonce range");
        assert_eq!(
            nonce_range[0], nonce_range[1],
            "records={records}: exhausted seed search must commit zero bytes to live channel"
        );
    }
}

pub(super) fn root_row(ctx: &RejectionRows<'_>) {
    let RejectionRows {
        records,
        statement,
        slices,
        control,
        opening_start,
        control_proof_ranges,
        control_verify_events,
        control_records,
        control_root,
        control_manifest,
        control_body,
        ..
    } = *ctx;

    // R2-10 (Rows 99-100) + R3-10d (Step 4): root row [1, zeta] uniqueness & width, pinned
    // EvaluationBatch { level: 0 } predicates before squeeze, fold nonce & response polynomial
    // mutations, and whole-proof cross-refusal with the library's default independent rule.
    {
        const EVAL_BATCH_FAMILY: u32 = 100;
        const FOLD_RESPONSE_FAMILY: u32 = 104;

        let is_site = |ev: &TranscriptEvent, family: u32, kind: ProtocolMessageKind| -> bool {
            let TranscriptEvent::Context(rec) = ev;
            let site = ProtocolSiteId::from_bytes(rec.site_id);
            site.family == family && site.level == 0 && rec.kind == kind as u32
        };

        let eval_nonce_positions: Vec<usize> = control_verify_events
            .iter()
            .enumerate()
            .filter_map(|(idx, ev)| {
                is_site(ev, EVAL_BATCH_FAMILY, ProtocolMessageKind::GrindingNonce).then_some(idx)
            })
            .collect();
        assert_eq!(
            eval_nonce_positions.len(),
            1,
            "records={records}: unique EvaluationBatch {{ level: 0 }} GrindingNonce"
        );
        let eval_nonce_pos = eval_nonce_positions[0];
        let TranscriptEvent::Context(eval_nonce_rec) = control_verify_events[eval_nonce_pos];
        let eval_nonce_site = ProtocolSiteId::from_bytes(eval_nonce_rec.site_id);
        assert_eq!(eval_nonce_site.detail & 0xff, 2, "root row grind_bits == 2");
        assert_eq!(eval_nonce_site.detail >> 8, 9, "root row nonce_bits == 9");

        let eval_chal_positions: Vec<usize> = control_verify_events
            .iter()
            .enumerate()
            .filter_map(|(idx, ev)| {
                is_site(ev, EVAL_BATCH_FAMILY, ProtocolMessageKind::Challenge).then_some(idx)
            })
            .collect();
        assert_eq!(
            eval_chal_positions.len(),
            1,
            "records={records}: unique EvaluationBatch {{ level: 0 }} Challenge (no second draw)"
        );
        let eval_chal_pos = eval_chal_positions[0];
        let TranscriptEvent::Context(eval_chal_rec) = control_verify_events[eval_chal_pos];
        let one_ext2_bytes =
            u64::try_from(<Ext2 as ChallengeCodec>::challenge_bytes(1).expect("1 Ext2"))
                .expect("u64");
        let two_ext2_bytes =
            u64::try_from(<Ext2 as ChallengeCodec>::challenge_bytes(2).expect("2 Ext2"))
                .expect("u64");
        assert_eq!(one_ext2_bytes, 32);
        assert_eq!(two_ext2_bytes, 48);
        assert_eq!(
            eval_chal_rec.challenge_bytes, one_ext2_bytes,
            "records={records}: root row must draw one Ext2 challenge [1, zeta], not two"
        );
        assert_ne!(eval_chal_rec.challenge_bytes, two_ext2_bytes);

        let fold_resp_pos = control_verify_events
            .iter()
            .position(|ev| {
                is_site(
                    ev,
                    FOLD_RESPONSE_FAMILY,
                    ProtocolMessageKind::FoldResponseNonce,
                )
            })
            .expect("FoldResponse { level: 0 } must follow EvaluationBatch");
        assert!(eval_nonce_pos < eval_chal_pos && eval_chal_pos < fold_resp_pos);
        // No extra challenge event lies between EvaluationBatch { level: 0 } Challenge and FoldResponse.
        assert!(!control_verify_events[eval_chal_pos + 1..fold_resp_pos]
            .iter()
            .any(|ev| {
                let TranscriptEvent::Context(rec) = ev;
                rec.kind == ProtocolMessageKind::Challenge as u32
            }));

        let root_eval_range = control_proof_ranges
            .iter()
            .copied()
            .find(|r| {
                let site = ProtocolSiteId::from_bytes(r.context.site_id);
                site.family == EVAL_BATCH_FAMILY
                    && site.level == 0
                    && r.context.kind == ProtocolMessageKind::GrindingNonce as u32
            })
            .expect("prover range for EvaluationBatch { level: 0 }");
        let root_fold_range = control_proof_ranges
            .iter()
            .copied()
            .find(|r| {
                let site = ProtocolSiteId::from_bytes(r.context.site_id);
                site.family == FOLD_RESPONSE_FAMILY
                    && site.level == 0
                    && r.context.kind == ProtocolMessageKind::FoldResponseNonce as u32
            })
            .expect("prover range for FoldResponse { level: 0 }");
        let next_witness_poly_range = control_proof_ranges
            .iter()
            .copied()
            .find(|r| {
                let site = ProtocolSiteId::from_bytes(r.context.site_id);
                r.start > root_fold_range.start
                    && site.family == SITE_FAMILY_NEXT_WITNESS
                    && site.level == 0
                    && r.context.kind == ProtocolMessageKind::ProofAtoms as u32
            })
            .expect("prover range for level-0 NextWitnessPayload response polynomial");
        assert!(root_eval_range.start >= opening_start);
        assert!(root_fold_range.start > root_eval_range.start);
        assert!(next_witness_poly_range.len >= 8);

        let splice_range = |start: usize, len: usize, repl: &[u8]| -> Vec<u8> {
            let mut stream = control_body.native.to_vec();
            stream.splice(start..start + len, repl.iter().copied());
            ctx.reframe(&stream)
        };

        // R2-10b: overlong zero, overlong re-encoding of actual winning nonce, and out-of-range
        // 512 must all fail at EvaluationBatch { level: 0 } GrindingNonce BEFORE the Challenge
        // squeeze (and before FoldResponse).
        let orig_root_bytes = &control_body.native
            [root_eval_range.start..root_eval_range.start + root_eval_range.len];
        let overlong_root_winner = overlong_of(orig_root_bytes);
        for bad_nonce in [
            vec![0x80_u8, 0x00],
            overlong_root_winner,
            vec![0x80_u8, 0x04],
        ] {
            let forged = splice_range(root_eval_range.start, root_eval_range.len, &bad_nonce);
            akita_transcript::clear_thread_events();
            assert_eq!(verify(statement, &forged).unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "verify_opening");
            let events = akita_transcript::thread_events();
            assert!(events.iter().any(|ev| is_site(
                ev,
                EVAL_BATCH_FAMILY,
                ProtocolMessageKind::GrindingNonce
            )));
            assert!(
                !events.iter().any(|ev| is_site(
                    ev,
                    EVAL_BATCH_FAMILY,
                    ProtocolMessageKind::Challenge
                )),
                "records={records}: bad root nonce {bad_nonce:?} must stop BEFORE EvaluationBatch Challenge squeeze"
            );
            assert!(!events.iter().any(|ev| {
                is_site(
                    ev,
                    FOLD_RESPONSE_FAMILY,
                    ProtocolMessageKind::FoldResponseNonce,
                )
            }));
        }

        // Canonical <512 work miss at EvaluationBatch { level: 0 }, starting with
        // `orig_root_nonce - 1` when nonzero (guaranteed miss because prover searches ascending),
        // requiring refusal BEFORE EvaluationBatch Challenge squeeze.
        let orig_root_nonce: u16 = if root_eval_range.len == 1 {
            u16::from(control_body.native[root_eval_range.start])
        } else {
            assert_eq!(root_eval_range.len, 2);
            u16::from(control_body.native[root_eval_range.start] & 0x7f)
                | (u16::from(control_body.native[root_eval_range.start + 1]) << 7)
        };
        let mut root_work_misses = 0_usize;
        for step_idx in 0_u16..8 {
            let cand = if orig_root_nonce > 0 && step_idx == 0 {
                orig_root_nonce - 1
            } else {
                (orig_root_nonce + step_idx + 1) % 512
            };
            let enc: Vec<u8> = if cand < 128 {
                vec![cand as u8]
            } else {
                vec![(cand as u8 & 0x7f) | 0x80, (cand >> 7) as u8]
            };
            let forged = splice_range(root_eval_range.start, root_eval_range.len, &enc);
            akita_transcript::clear_thread_events();
            assert_eq!(verify(statement, &forged).unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "verify_opening");
            let events = akita_transcript::thread_events();
            assert!(events.iter().any(|ev| is_site(
                ev,
                EVAL_BATCH_FAMILY,
                ProtocolMessageKind::GrindingNonce
            )));
            if !events
                .iter()
                .any(|ev| is_site(ev, EVAL_BATCH_FAMILY, ProtocolMessageKind::Challenge))
            {
                assert!(!events.iter().any(|ev| {
                    is_site(
                        ev,
                        FOLD_RESPONSE_FAMILY,
                        ProtocolMessageKind::FoldResponseNonce,
                    )
                }));
                root_work_misses += 1;
            }
        }
        assert!(
            root_work_misses > 0,
            "records={records}: expected at least one canonical <512 root work miss stopping before Challenge squeeze"
        );

        // R2-10c: (1) FoldResponse { level: 0 } nonce mutation and (2) level-0 response polynomial
        // (`NextWitnessPayload { level: 0 }`) canonical coefficient perturbation.
        let mut bad_fold = control_body.native.to_vec();
        bad_fold[root_fold_range.start] ^= 1;
        let bad_fold_proof = ctx.reframe(&bad_fold);
        akita_transcript::clear_thread_events();
        assert_eq!(
            verify(statement, &bad_fold_proof).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "verify_opening");
        let events = akita_transcript::thread_events();
        assert!(events.iter().any(|ev| is_site(
            ev,
            EVAL_BATCH_FAMILY,
            ProtocolMessageKind::Challenge
        )));
        assert!(events.iter().any(|ev| {
            is_site(
                ev,
                FOLD_RESPONSE_FAMILY,
                ProtocolMessageKind::FoldResponseNonce,
            )
        }));

        let mut bad_poly = control_body.native.to_vec();
        let at = next_witness_poly_range.start;
        let word = u64::from_le_bytes(bad_poly[at..at + 8].try_into().expect("8 bytes"));
        let shifted = if word + 1 < MODULUS {
            word + 1
        } else {
            word - 1
        };
        bad_poly[at..at + 8].copy_from_slice(&shifted.to_le_bytes());
        let bad_poly_proof = ctx.reframe(&bad_poly);
        akita_transcript::clear_thread_events();
        assert_eq!(
            verify(statement, &bad_poly_proof).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "verify_opening");
        let poly_events = akita_transcript::thread_events();
        assert!(poly_events.iter().any(|ev| is_site(
            ev,
            EVAL_BATCH_FAMILY,
            ProtocolMessageKind::Challenge
        )));
        assert!(poly_events.iter().any(|ev| {
            is_site(
                ev,
                FOLD_RESPONSE_FAMILY,
                ProtocolMessageKind::FoldResponseNonce,
            )
        }));
        assert!(poly_events.iter().any(|ev| is_site(
            ev,
            SITE_FAMILY_NEXT_WITNESS,
            ProtocolMessageKind::ProofAtoms
        )));

        // R3-10d (Step 4): whole-proof cross-refusal with the library's default independent root
        // coefficients (`IndependentOpeningCfg`, differing from `OpeningCfg` ONLY in
        // `ROOT_ROW_BATCHING = RootRowBatching::Independent`).
        let old_root_proof = prove_inner(
            statement,
            slices,
            None,
            ProverAttack::IndependentRootRowOpening,
        )
        .expect("whole proof under default independent root rule proves");
        assert_ne!(old_root_proof.as_slice(), control);
        let old_root_env = ProofEnvelope::decode_for::<P>(&old_root_proof).expect("old root env");
        assert_eq!(old_root_env.records, control_records);
        assert_eq!(old_root_env.statement, control_root);
        assert_eq!(old_root_env.manifest, control_manifest);
        let old_root_body = old_root_env
            .bind_and_decode_body_for::<P>(records, &control_root, &control_manifest)
            .expect("old root body");
        assert_eq!(last_bit_test_offsets()[2] + 32, opening_start);
        assert_eq!(old_root_body.hash, control_body.hash);
        assert_eq!(
            &old_root_body.native[..opening_start],
            &control_body.native[..opening_start],
            "records={records}: different pre-opening proof bytes"
        );

        // Control: the default-rule verifier accepts the default-rule proof and draws TWO Ext2
        // coefficients (48 bytes) at EvaluationBatch { level: 0 }.
        akita_transcript::clear_thread_events();
        with_independent_root_row_opening(true, || {
            verify(statement, &old_root_proof)
                .expect("default-rule verifier accepts default-rule whole proof");
        });
        let indep_events = akita_transcript::thread_events();
        let indep_eval_chal = indep_events
            .iter()
            .find(|ev| is_site(ev, EVAL_BATCH_FAMILY, ProtocolMessageKind::Challenge))
            .expect("independent opening logs EvaluationBatch { level: 0 } Challenge");
        let TranscriptEvent::Context(indep_chal_rec) = *indep_eval_chal;
        assert_eq!(
            indep_chal_rec.challenge_bytes, two_ext2_bytes,
            "records={records}: default independent rule must draw two Ext2 challenges (48 B)"
        );

        // Direction 1: current (`TwoSingletonPowers`) verifier refuses the default-rule proof at
        // `verify_opening` (bound via `grinding.plan_digest`, refusing at EvaluationBatch work or
        // the first failing check after the root batch).
        akita_transcript::clear_thread_events();
        assert_eq!(
            verify(statement, &old_root_proof).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "verify_opening");
        let cross1_events = akita_transcript::thread_events();
        assert!(cross1_events.iter().any(|ev| is_site(
            ev,
            EVAL_BATCH_FAMILY,
            ProtocolMessageKind::GrindingNonce
        )));
        if let Some(&TranscriptEvent::Context(rec)) = cross1_events
            .iter()
            .find(|ev| is_site(ev, EVAL_BATCH_FAMILY, ProtocolMessageKind::Challenge))
        {
            assert_eq!(rec.challenge_bytes, one_ext2_bytes);
        }

        // Direction 2: default (`Independent`) verifier refuses the current (`TwoSingletonPowers`)
        // proof at `verify_opening`.
        akita_transcript::clear_thread_events();
        with_independent_root_row_opening(true, || {
            assert_eq!(verify(statement, control).unwrap_err(), Error::InvalidProof);
        });
        assert_eq!(last_fail_stage(), "verify_opening");
        let cross2_events = akita_transcript::thread_events();
        assert!(cross2_events.iter().any(|ev| is_site(
            ev,
            EVAL_BATCH_FAMILY,
            ProtocolMessageKind::GrindingNonce
        )));
        if let Some(&TranscriptEvent::Context(rec)) = cross2_events
            .iter()
            .find(|ev| is_site(ev, EVAL_BATCH_FAMILY, ProtocolMessageKind::Challenge))
        {
            assert_eq!(rec.challenge_bytes, two_ext2_bytes);
        }
    }
}
