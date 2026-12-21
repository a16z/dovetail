use super::rejection_support::{first_census_diff, nonce_slice, overlong_of};
use super::*;
use akita_transcript::{
    ChallengeCodec, ProtocolMessageKind, ProtocolSiteId, TranscriptEvent, SITE_FAMILY_SUMCHECK,
};
use dovetail_proof::field::{decode_ext2, Ext2, MODULUS};
use dovetail_proof::sumcheck::SumcheckRole;
use dovetail_proof::transcript::{with_site_ext2_override, DRAW_KIND_EXTENSION};
use dovetail_proof::work::census;

pub(super) fn codecs_and_sampler(ctx: &RejectionRows<'_>) {
    let RejectionRows {
        records,
        statement,
        slices,
        control,
        arithmetic_start,
        seed_nonce,
        control_verify_events,
        control_verify_census,
        control_body,
        honest_work_steps,
        ..
    } = *ctx;

    // R2-7 (Rows 92-94): intervening label after work, wrong 7-mixer site list,
    // old 32-byte Ext2 codec, old 32-byte borrowed sampler codec, and failed sampler round work.
    {
        let varsigma_site = ProtocolSiteId {
            family: 0x434C_494E, // "CLIN"
            stage: 4,
            round: 0,
            ..ProtocolSiteId::default()
        };
        let varsigma_step = ctx.work_step_by_site(varsigma_site, DRAW_KIND_EXTENSION, 3);
        let varsigma_work_at = honest_work_steps[varsigma_step].0;

        // 7a: intervening label directly after varsigma work before 16-byte Ext2 squeeze.
        let intervening = prove_inner(
            statement,
            slices,
            None,
            ProverAttack::Arithmetic(ArithmeticFault::InterveningLabelAfterWork),
        )
        .expect("intervening label proves");
        let (res, refused_rec) = census::observe(|| verify(statement, &intervening));
        assert_eq!(res.unwrap_err(), Error::InvalidProof);
        assert!(matches!(
            last_fail_stage(),
            "verify_arithmetic_rounds" | "finish_verify_arithmetic"
        ));
        let (alt_res, alt_rec) = census::observe(|| {
            with_arithmetic_verify_mutations(
                ArithmeticVerifyMutations {
                    intervening_label_after_work: true,
                    ..ArithmeticVerifyMutations::default()
                },
                || verify(statement, &intervening),
            )
        });
        alt_res.expect("intervening label accepted when verifier matches");
        let diff = first_census_diff(control_verify_census, &alt_rec);
        assert_eq!(diff, varsigma_work_at + 1);
        assert_eq!(&refused_rec[..=diff], &control_verify_census[..=diff]);
        assert_eq!(
            control_verify_census[diff],
            census::Event::ChallengeBytes(16)
        );
        assert!(matches!(
            &alt_rec[diff + 3],
            census::Event::Public { head, .. } if head.as_slice() == b"dovetail/test/intervening-label/v1"
        ));

        // 7b: wrong 7-mixer prebound site list in Stage 2.
        let wrong_mixers = prove_inner(
            statement,
            slices,
            None,
            ProverAttack::Sampler(SamplerFault::WrongSevenMixerList),
        )
        .expect("wrong 7-mixer list proves");
        let (res, refused_rec) = census::observe(|| verify(statement, &wrong_mixers));
        assert_eq!(res.unwrap_err(), Error::InvalidProof);
        assert_eq!(last_fail_stage(), "verify_sampler");
        let (alt_res, alt_rec) = census::observe(|| {
            with_sampler_verify_mutations(
                SamplerVerifyMutations {
                    wrong_seven_mixer_list: true,
                    ..SamplerVerifyMutations::default()
                },
                || verify(statement, &wrong_mixers),
            )
        });
        alt_res.expect("wrong 7-mixer list accepted when verifier matches");
        let diff = first_census_diff(control_verify_census, &alt_rec);
        assert!(diff >= 4 && diff + 31 < control_verify_census.len());
        assert_eq!(&refused_rec[..=diff], &control_verify_census[..=diff]);
        let list_base = diff - 4;
        for idx in 0_u32..7 {
            let site = ProtocolSiteId {
                family: SITE_FAMILY_SUMCHECK,
                stage: 102,
                group: 4,
                round: idx,
                ..ProtocolSiteId::default()
            };
            let mut want = [0_u8; 33];
            want[..32].copy_from_slice(&site.to_bytes());
            want[32] = DRAW_KIND_EXTENSION;
            assert!(matches!(
                &control_verify_census[list_base + 5 * idx as usize + 4],
                census::Event::Public { len: 33, head } if head.as_slice() == want
            ));
        }
        assert!(matches!(
            control_verify_census[list_base + 35],
            census::Event::Work {
                bits: 4,
                accepted: true,
                nonce: None
            }
        ));
        let swapped_site0 = ProtocolSiteId {
            family: SITE_FAMILY_SUMCHECK,
            stage: 102,
            group: 4,
            round: 1,
            ..ProtocolSiteId::default()
        };
        assert!(matches!(
            &alt_rec[diff],
            census::Event::Public { len: 33, head } if head[..32] == swapped_site0.to_bytes()
        ));

        // Fixed 32-byte challenge with limb 0 equal to MODULUS (noncanonical) and three
        // canonical reserve limbs: the strict 16-byte decoder must reject its prefix, while
        // the legacy 32-byte pooled codec accepts it and produces one Ext2 element.
        assert_eq!(<Ext2 as ChallengeCodec>::challenge_bytes(1), Some(32));
        assert_eq!(<Ext2 as ChallengeCodec>::challenge_bytes(2), Some(48));
        let mut noncanonical_32 = [0_u8; 32];
        for (idx, word) in [MODULUS, 11, 22, 33].into_iter().enumerate() {
            noncanonical_32[8 * idx..8 * (idx + 1)].copy_from_slice(&word.to_le_bytes());
        }
        assert!(
            decode_ext2(&noncanonical_32[..16]).is_err(),
            "16-byte strict Ext2 decoder must reject first limb == MODULUS"
        );
        let pooled_nc = <Ext2 as ChallengeCodec>::decode_challenges(&noncanonical_32, 1)
            .expect("32-byte pooled Ext2 codec accepts noncanonical first limb");
        assert_eq!(pooled_nc.len(), 1);

        // 7c: legacy 32-byte Ext2 challenge codec vs 16-byte rejecting prebound codec at varsigma.
        // Control: on canonical limbs the two decoders return the same element and the following
        // absorb resets the sponge cursor, so the proof is byte-equal to the honest control and
        // verifies.
        let (old_ext2_eq_res, old_ext2_eq_prove_rec) = census::observe(|| {
            prove_inner(
                statement,
                slices,
                None,
                ProverAttack::Arithmetic(ArithmeticFault::UseOldExt2Codec),
            )
        });
        let old_ext2_eq = old_ext2_eq_res.expect("old Ext2 codec proves on canonical input");
        let old_eq_p_steps = census::work_steps(&old_ext2_eq_prove_rec);
        assert_eq!(
            old_ext2_eq_prove_rec[old_eq_p_steps[varsigma_step].0 + 1],
            census::Event::Challenges(1)
        );
        assert_eq!(
            control_verify_census[varsigma_work_at + 1],
            census::Event::ChallengeBytes(16)
        );
        assert_eq!(
            old_ext2_eq.as_slice(),
            control,
            "records={records}: on canonical limbs old 32-byte and 16-byte codecs agree and yield the honest proof"
        );
        verify(statement, &old_ext2_eq).expect("equal-bytes old-codec control verifies");

        // Discriminator: present the same noncanonical 32-byte input at varsigma. The strict
        // 16-byte prover aborts; the pooled 32-byte prover succeeds and emits a different proof;
        // the unmodified verifier refuses it both on the live sponge and immediately at varsigma
        // on the controlled input; the one-check bypass accepts it on the same controlled input.
        let ((honest_nc_res, honest_nc_rec), consumed) =
            with_site_ext2_override(varsigma_site, Some(varsigma_step), noncanonical_32, || {
                census::observe(|| prove_inner(statement, slices, None, ProverAttack::Honest))
            });
        assert!(
            consumed,
            "records={records}: 7c honest prover override must fire"
        );
        assert_eq!(honest_nc_res.unwrap_err(), Error::InvalidProof);
        assert_eq!(
            honest_nc_rec.last(),
            Some(&census::Event::ChallengeBytes(16))
        );

        let ((old_nc_res, old_nc_prove_rec), consumed) =
            with_site_ext2_override(varsigma_site, Some(varsigma_step), noncanonical_32, || {
                census::observe(|| {
                    prove_inner(
                        statement,
                        slices,
                        None,
                        ProverAttack::Arithmetic(ArithmeticFault::UseOldExt2Codec),
                    )
                })
            });
        assert!(
            consumed,
            "records={records}: 7c faulted prover override must fire"
        );
        let old_ext2_nc = old_nc_res.expect("old 32-byte codec proves on noncanonical first limb");
        let old_nc_p_steps = census::work_steps(&old_nc_prove_rec);
        assert_eq!(
            old_nc_prove_rec[old_nc_p_steps[varsigma_step].0 + 1],
            census::Event::Challenges(1)
        );
        assert_ne!(
            old_ext2_nc.as_slice(),
            control,
            "records={records}: 7c noncanonical varsigma proof must differ from honest control"
        );

        assert_eq!(
            verify(statement, &old_ext2_nc).unwrap_err(),
            Error::InvalidProof
        );
        assert!(matches!(
            last_fail_stage(),
            "verify_arithmetic_rounds" | "finish_verify_arithmetic"
        ));

        let ((res, refused_rec), consumed) =
            with_site_ext2_override(varsigma_site, Some(varsigma_step), noncanonical_32, || {
                census::observe(|| verify(statement, &old_ext2_nc))
            });
        assert!(
            consumed,
            "records={records}: 7c verifier override must fire"
        );
        assert_eq!(res.unwrap_err(), Error::InvalidProof);
        assert_eq!(last_fail_stage(), "verify_arithmetic_rounds");
        let diff = varsigma_work_at + 1;
        assert_eq!(
            refused_rec.len(),
            diff + 1,
            "records={records}: 7c strict 16-byte decoder must abort immediately at varsigma"
        );
        assert_eq!(&refused_rec[..=diff], &control_verify_census[..=diff]);
        assert_eq!(
            control_verify_census[diff],
            census::Event::ChallengeBytes(16)
        );

        let ((alt_res, alt_rec), consumed) =
            with_site_ext2_override(varsigma_site, Some(varsigma_step), noncanonical_32, || {
                census::observe(|| {
                    with_arithmetic_verify_mutations(
                        ArithmeticVerifyMutations {
                            old_ext2_codec: true,
                            ..ArithmeticVerifyMutations::default()
                        },
                        || verify(statement, &old_ext2_nc),
                    )
                })
            });
        assert!(
            consumed,
            "records={records}: 7c bypass verifier override must fire"
        );
        alt_res.expect("old Ext2 codec accepted when verifier matches on noncanonical limb");
        assert_eq!(first_census_diff(control_verify_census, &alt_rec), diff);
        assert_eq!(alt_rec[diff], census::Event::Challenges(1));

        // 7d: legacy 32-byte borrowed sampler codec vs 16-byte rejecting borrowed codec.
        let s1_r0_site = ProtocolSiteId {
            family: SITE_FAMILY_SUMCHECK,
            stage: 101,
            group: 3,
            invocation: 0,
            round: 0,
            detail: SumcheckRole::Challenge as u32,
            ..ProtocolSiteId::default()
        };
        let s1_r1_site = ProtocolSiteId {
            round: 1,
            ..s1_r0_site
        };
        let s2_r0_site = ProtocolSiteId {
            family: SITE_FAMILY_SUMCHECK,
            stage: 102,
            group: 6,
            invocation: 1,
            round: 0,
            detail: SumcheckRole::Challenge as u32,
            ..ProtocolSiteId::default()
        };
        let s1_r0_step = ctx.work_step_by_round(s1_r0_site, 2);
        let s2_r0_step = ctx.work_step_by_round(s2_r0_site, 3);
        let s1_r0_round_at = honest_work_steps[s1_r0_step].0 + 1;
        let find_challenge_bytes = |events: &[TranscriptEvent], target: ProtocolSiteId| -> u64 {
            let matches: Vec<u64> = events
                .iter()
                .filter_map(|&ev| {
                    let TranscriptEvent::Context(rec) = ev;
                    (rec.site_id == target.to_bytes()
                        && rec.kind == ProtocolMessageKind::Challenge as u32)
                        .then_some(rec.challenge_bytes)
                })
                .collect();
            assert_eq!(matches.len(), 1, "unique challenge record for {target:?}");
            matches[0]
        };
        let has_challenge_event = |events: &[TranscriptEvent], target: ProtocolSiteId| -> bool {
            events.iter().any(|&ev| {
                let TranscriptEvent::Context(rec) = ev;
                rec.site_id == target.to_bytes()
                    && rec.kind == ProtocolMessageKind::Challenge as u32
            })
        };

        // Control: on canonical limbs the borrowed 32-byte and 16-byte codecs agree at every
        // Stage 1c round and yield the honest proof, which verifies.
        akita_transcript::clear_thread_events();
        let old_borrowed_eq = prove_inner(
            statement,
            slices,
            None,
            ProverAttack::Sampler(SamplerFault::UseOldBorrowedCodec),
        )
        .expect("old borrowed sampler codec proves on canonical input");
        let old_borrowed_eq_events = akita_transcript::thread_events();
        assert_eq!(
            find_challenge_bytes(&old_borrowed_eq_events, s1_r0_site),
            32,
            "records={records}: 7d equal-bytes control prover must squeeze 32 bytes at Stage 1c round 0"
        );
        assert_eq!(
            old_borrowed_eq.as_slice(),
            control,
            "records={records}: on canonical limbs old 32-byte and 16-byte borrowed codecs agree and yield the honest proof"
        );
        verify(statement, &old_borrowed_eq).expect("equal-bytes old-borrowed control verifies");

        // Discriminator: present the same noncanonical 32-byte input at Stage 1c round 0.
        let (honest_s1_nc, consumed) =
            with_site_ext2_override(s1_r0_site, None, noncanonical_32, || {
                prove_inner(statement, slices, None, ProverAttack::Honest)
            });
        assert!(
            consumed,
            "records={records}: 7d honest prover override must fire"
        );
        assert_eq!(honest_s1_nc.unwrap_err(), Error::InvalidProof);

        akita_transcript::clear_thread_events();
        let (old_borrowed_nc_res, consumed) =
            with_site_ext2_override(s1_r0_site, None, noncanonical_32, || {
                prove_inner(
                    statement,
                    slices,
                    None,
                    ProverAttack::Sampler(SamplerFault::UseOldBorrowedCodec),
                )
            });
        assert!(
            consumed,
            "records={records}: 7d faulted prover override must fire"
        );
        let old_borrowed_nc = old_borrowed_nc_res
            .expect("old pooled borrowed codec proves on noncanonical first limb");
        let old_borrowed_nc_prover_events = akita_transcript::thread_events();
        assert_eq!(
            find_challenge_bytes(&old_borrowed_nc_prover_events, s1_r0_site),
            32
        );
        assert_ne!(
            old_borrowed_nc.as_slice(),
            control,
            "records={records}: 7d noncanonical Stage 1c round 0 proof must differ from honest control"
        );

        assert_eq!(
            verify(statement, &old_borrowed_nc).unwrap_err(),
            Error::InvalidProof
        );
        assert!(matches!(
            last_fail_stage(),
            "verify_sampler" | "finish_verify_sampler"
        ));

        akita_transcript::clear_thread_events();
        let ((res, refused_rec), consumed) =
            with_site_ext2_override(s1_r0_site, None, noncanonical_32, || {
                census::observe(|| verify(statement, &old_borrowed_nc))
            });
        assert!(
            consumed,
            "records={records}: 7d verifier override must fire"
        );
        let refused_borrowed_events = akita_transcript::thread_events();
        assert_eq!(res.unwrap_err(), Error::InvalidProof);
        assert_eq!(last_fail_stage(), "verify_sampler");
        assert_eq!(
            refused_rec.len(),
            s1_r0_round_at + 2,
            "records={records}: 7d strict 16-byte borrowed decoder must abort immediately at Stage 1c round 0"
        );
        assert_eq!(
            &refused_rec[..=s1_r0_round_at + 1],
            &control_verify_census[..=s1_r0_round_at + 1]
        );
        assert_eq!(refused_rec[s1_r0_round_at + 1], census::Event::Native);
        assert_eq!(
            find_challenge_bytes(&refused_borrowed_events, s1_r0_site),
            16
        );
        assert!(
            !has_challenge_event(&refused_borrowed_events, s1_r1_site),
            "records={records}: 7d refusal must stop before Stage 1c round 1"
        );

        akita_transcript::clear_thread_events();
        let (alt_res, consumed) =
            with_site_ext2_override(s1_r0_site, None, noncanonical_32, || {
                with_sampler_verify_mutations(
                    SamplerVerifyMutations {
                        codec: SamplerCodec::BorrowedBytes32,
                        ..SamplerVerifyMutations::default()
                    },
                    || verify(statement, &old_borrowed_nc),
                )
            });
        assert!(
            consumed,
            "records={records}: 7d bypass verifier override must fire"
        );
        alt_res.expect("old borrowed codec accepted when verifier matches on noncanonical limb");
        let alt_borrowed_events = akita_transcript::thread_events();
        assert_eq!(
            find_challenge_bytes(control_verify_events, s1_r0_site),
            16,
            "honest Stage 1c round 0 must squeeze 16 bytes"
        );
        assert_eq!(
            find_challenge_bytes(&alt_borrowed_events, s1_r0_site),
            u64::try_from(<Ext2 as ChallengeCodec>::challenge_bytes(1).expect("1 Ext2"))
                .expect("u64"),
            "legacy borrowed Stage 1c round 0 squeezes 32 bytes"
        );
        assert_eq!(
            find_challenge_bytes(control_verify_events, s2_r0_site),
            16,
            "honest Stage 2 round 0 must also squeeze 16 bytes"
        );

        // 7e: sampler Stage 1c (group 3, round 0) and Stage 2 (group 6, round 0) work:
        // overlong-zero parser probe, overlong-winner canonicality probe, and witnessed
        // canonical in-range work miss + one-check bypass control.
        let (s1_work, s2_work) =
            sampler_work_offsets::<P>(control_body.native, records, arithmetic_start, seed_nonce);
        for (step, work_off, label) in [
            (s1_r0_step, s1_work, "sampler_stage1c_group3_round0"),
            (s2_r0_step, s2_work, "sampler_stage2_group6_round0"),
        ] {
            let overlong_zero = ctx.with_nonce(control_body.native, work_off, &[0x80, 0]);
            let (res, rec) = census::observe(|| verify(statement, &overlong_zero));
            assert_eq!(res.unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "verify_sampler");
            assert_eq!(
                census::refused_at(control_verify_census, &rec, step),
                Ok(true),
                "records={records}: overlong-zero probe at {label} must fail at step {step}"
            );

            let overlong_win = overlong_of(nonce_slice(control_body.native, work_off));
            let overlong_win_proof = ctx.with_nonce(control_body.native, work_off, &overlong_win);
            let (res, rec) = census::observe(|| verify(statement, &overlong_win_proof));
            assert_eq!(res.unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "verify_sampler");
            assert_eq!(
                census::refused_at(control_verify_census, &rec, step),
                Ok(true),
                "records={records}: overlong winner at {label} must fail at step {step}"
            );

            let (miss_proof, _) = census::observe_failing_work(step, || {
                prove_inner(statement, slices, None, ProverAttack::Honest)
            });
            let miss_proof = miss_proof.expect("sampler canonical work-miss proof completes");
            let (res, rec) = census::observe(|| verify(statement, &miss_proof));
            assert_eq!(res.unwrap_err(), Error::InvalidProof);
            assert_eq!(last_fail_stage(), "verify_sampler");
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
    }
}

pub(super) fn quartic_work(ctx: &RejectionRows<'_>) {
    let RejectionRows {
        statement,
        slices,
        control_verify_census,
        ..
    } = *ctx;

    // R2-8 (Row 95): quartic g2-only refusal, g3 success in 512..1023, and work-passing >= 1024.
    {
        let quartic0_step = ctx.work_step_by_site(
            ProtocolSiteId {
                family: 0x434C_494E, // "CLIN"
                stage: 5,
                round: 0,
                ..ProtocolSiteId::default()
            },
            DRAW_KIND_EXTENSION,
            3,
        );

        let g2_only = prove_inner(
            statement,
            slices,
            None,
            ProverAttack::Arithmetic(ArithmeticFault::QuarticTwoBitOnly),
        )
        .expect("quartic g2-only proves");
        let (res, rec) = census::observe(|| verify(statement, &g2_only));
        assert_eq!(res.unwrap_err(), Error::InvalidProof);
        assert_eq!(last_fail_stage(), "verify_arithmetic_rounds");
        assert_eq!(last_arithmetic_substage(), "verify_arithmetic_quartic_work");
        assert_eq!(
            census::refused_at(control_verify_census, &rec, quartic0_step),
            Ok(true)
        );
        with_arithmetic_verify_mutations(
            ArithmeticVerifyMutations {
                quartic_work_bits: Some((0, 2)),
                ..ArithmeticVerifyMutations::default()
            },
            || {
                verify(statement, &g2_only)
                    .expect("quartic g2-only proof accepted when round 0 is weakened to g=2");
            },
        );

        let hi_512 = prove_inner(
            statement,
            slices,
            None,
            ProverAttack::Arithmetic(ArithmeticFault::QuarticNonceIn512To1023),
        )
        .expect("quartic nonce in 512..1023 proves");
        verify(statement, &hi_512)
            .expect("quartic g3 nonce in 512..1023 must be accepted by honest verifier");
        with_arithmetic_verify_mutations(
            ArithmeticVerifyMutations {
                quartic_work_bits: Some((0, 2)),
                ..ArithmeticVerifyMutations::default()
            },
            || {
                assert_eq!(verify(statement, &hi_512).unwrap_err(), Error::InvalidProof);
                assert_eq!(last_fail_stage(), "verify_arithmetic_rounds");
                assert_eq!(last_arithmetic_substage(), "verify_arithmetic_quartic_work");
            },
        );

        let oob_pass = prove_inner(
            statement,
            slices,
            None,
            ProverAttack::Arithmetic(ArithmeticFault::QuarticOutOfBoundWorkPassing),
        )
        .expect("quartic out-of-bound work-passing nonce proves");
        let (res, rec) = census::observe(|| verify(statement, &oob_pass));
        assert_eq!(res.unwrap_err(), Error::InvalidProof);
        assert_eq!(last_fail_stage(), "verify_arithmetic_rounds");
        assert_eq!(last_arithmetic_substage(), "verify_arithmetic_quartic_work");
        assert_eq!(
            census::refused_at(control_verify_census, &rec, quartic0_step),
            Ok(true)
        );
        with_arithmetic_verify_mutations(
            ArithmeticVerifyMutations {
                quartic_work_bits: Some((0, 4)),
                ..ArithmeticVerifyMutations::default()
            },
            || {
                verify(statement, &oob_pass).expect(
                    "quartic >=1024 work-passing proof accepted when round 0 widens to g=4",
                );
            },
        );
    }
}
