use super::*;

pub(in super::super) fn run_refusal_suite(records: usize) {
    let suite_start = std::time::Instant::now();
    let log_step = |label: &str| {
        if records >= 4096 {
            eprintln!(
                "[refusal records={records} elapsed={:.2}s] {label}",
                suite_start.elapsed().as_secs_f64()
            );
        }
    };
    let (statement, sigs) = generate_real_batch(records, 4);
    let slices = sig_slices(&sigs);
    log_step("batch_generated");

    // Honest control through `prove_inner`, observed with work census and candidate trace.
    let _ = super::take_transcript_events();
    akita_transcript::clear_thread_events();
    let (control_res, control_prove_census, control_candidate_traces) =
        dovetail_proof::work::census::observe_work_candidates(|| {
            prove_inner(&statement, &slices, None, ProverAttack::Honest)
        });
    let control = control_res.expect("honest control proves");
    let control_proof_ranges = akita_transcript::thread_proof_ranges();
    let hash_stage_offsets = last_hash_stage_offsets();
    let [proj_off, round_off, term_off] = last_bit_test_offsets();
    let seed_nonce = last_seed_offset();
    let control_seeds = last_projection_seeds()
        .expect("honest control must record preview and live projection seeds");
    assert_eq!(
        control_seeds.0, control_seeds.1,
        "records={records}: live projection seed must match detached preview"
    );
    let (v_start, _, arithmetic_start) = last_v_and_clear_offsets();
    let sent = super::take_transcript_events();
    akita_transcript::clear_thread_events();
    let (verify_res, control_verify_census) =
        dovetail_proof::work::census::observe(|| verify(&statement, &control));
    verify_res.expect("honest control accepted by verifier");
    let control_verify_events = akita_transcript::thread_events();
    assert_eq!(
        observed_pair_rounds(),
        vec![0_u32, 1],
        "records={records}: honest control must draw native pair rounds 0 and 1"
    );
    // R2-8a: observe the enforced quartic work bits and nonce bound directly at
    // `VerifierSession::check_grind` for every quartic round.
    {
        use dovetail_proof::transcript::DRAW_KIND_EXTENSION;
        use dovetail_proof::work::census::{self, Event};
        let proved_steps = census::work_steps(&control_prove_census);
        let verified_steps = census::work_steps(&control_verify_census);
        assert_eq!(
            proved_steps.iter().map(|s| s.1).collect::<Vec<_>>(),
            verified_steps.iter().map(|s| s.1).collect::<Vec<_>>(),
            "records={records}: prover and verifier must agree on every enforced work exponent"
        );
        assert!(verified_steps.iter().all(|s| s.2));
        let quartic_rounds = records.ilog2() as usize + P::CELL_VARIABLES;
        assert_eq!(
            1_u32 << (3_u32 + u32::from(akita_transcript::GRINDING_NONCE_SLACK_BITS)),
            1024
        );
        for round in 0..quartic_rounds {
            let site = akita_transcript::ProtocolSiteId {
                family: 0x434C_494E, // "CLIN"
                stage: 5,
                round: round as u32,
                ..akita_transcript::ProtocolSiteId::default()
            };
            let mut payload = [0_u8; 33];
            payload[..32].copy_from_slice(&site.to_bytes());
            payload[32] = DRAW_KIND_EXTENSION;
            let matches: Vec<_> = verified_steps
                .iter()
                .filter(|&&(at, _, _, _)| {
                    at >= 5
                        && matches!(
                            (&control_verify_census[at - 2], &control_verify_census[at - 1]),
                            (
                                Event::Public { head: lbl, .. },
                                Event::Public { len: 33, head: pl }
                            ) if lbl.as_slice() == b"dovetail/challenge/v1" && pl.as_slice() == payload
                        )
                })
                .copied()
                .collect();
            assert_eq!(
                matches.len(),
                1,
                "records={records}: unique enforced work step for quartic round {round}"
            );
            let (_, bits, accepted, _) = matches[0];
            assert_eq!(
                bits, 3,
                "records={records}: quartic round {round} must enforce g=3"
            );
            assert!(accepted);
        }
    }
    assert_stage_order(records, sent, super::take_transcript_events());
    log_step("0_honest_control_ok");
    check_envelope_refusals(records, &statement, &control);
    for (offset, stage) in [(0, "receive_g"), (v_start, "receive_v")] {
        let bad = flip_native_stream_byte(&control, records, offset + 3);
        akita_transcript::clear_thread_events();
        assert_eq!(verify(&statement, &bad).unwrap_err(), Error::TrailingBytes);
        assert_eq!(last_fail_stage(), stage);
        assert_eq!(
            observed_pair_rounds(),
            if offset == 0 { vec![] } else { vec![0_u32, 1] }
        );
    }

    // 1. Table cell changed in G after commitment (opening mismatch) + honest control (flip=false).
    let ctrl_g = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::CommitFlippedBitInG {
            idx: 17,
            flip: false,
        },
    )
    .expect("G control proves");
    verify(&statement, &ctrl_g).expect("G flip=false control accepted");
    let forged = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::CommitFlippedBitInG {
            idx: 17,
            flip: true,
        },
    )
    .expect("forged bit G proves");
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "verify_opening");

    // 2. Non-bit committed cell in G (-2 and +1) genuinely committed via Akita's
    // relaxed signed-bound seam, run honestly through every later step (exact
    // single-cell sum-check, honest Akita opening with zero opening-value shift)
    // + honest control (0) + SkipTerminalEq mutation check proving Akita opening passes.
    // The cell is a filler cell of the last live slices: the bit test forces it to zero,
    // so a committed one there (digit -1) is refused as well, although it is a bit.
    {
        // Bit 10 of the slack slice of record 0 lies in the filler window of
        // that slice at every set: the window starts behind the slack bits.
        let (_, first_filler_bit) = P::LAYOUT
            .filler_window(P::LAYOUT.off_misc)
            .expect("the slack slice has a filler window");
        assert!(first_filler_bit <= 10);
        let unused_cell = P::LAYOUT.off_misc * records * RING_COEFFICIENTS + 10;
        {
            let ctrl_val = 0_i8;
            let ctrl_nb = prove_inner(
                &statement,
                &slices,
                None,
                ProverAttack::NonBitCellInG {
                    idx: unused_cell,
                    committed_val: ctrl_val,
                },
            )
            .unwrap_or_else(|e| panic!("non-bit control committed_val={ctrl_val} proves: {e:?}"));
            verify(&statement, &ctrl_nb).unwrap_or_else(|e| {
                panic!("records={records}: non-bit control committed_val={ctrl_val} must be accepted: {e:?}")
            });
        }
        {
            let filler_one = prove_inner(
                &statement,
                &slices,
                None,
                ProverAttack::NonBitCellInG {
                    idx: unused_cell,
                    committed_val: -1,
                },
            )
            .expect("committed one in a filler cell proves");
            assert_eq!(
                verify(&statement, &filler_one).unwrap_err(),
                Error::InvalidProof,
                "records={records}: a committed one in a filler cell must be refused"
            );
            assert_eq!(
                last_fail_stage(),
                "verify_bit_test_terminal",
                "records={records}: a committed one in a filler cell must be refused at bit-test terminal"
            );
        }
        for bad_val in [-2_i8, 1_i8] {
            let forged = prove_inner(
                &statement,
                &slices,
                None,
                ProverAttack::NonBitCellInG {
                    idx: unused_cell,
                    committed_val: bad_val,
                },
            )
            .expect("non-bit cell forging path proves");
            assert_eq!(
                verify(&statement, &forged).unwrap_err(),
                Error::InvalidProof,
                "records={records}: non-bit committed cell {bad_val} must be refused"
            );
            assert_eq!(
                last_fail_stage(),
                "verify_bit_test_terminal",
                "records={records}: non-bit committed cell {bad_val} must be refused at bit-test terminal"
            );
            // Mutation check: skipping ONLY the bit-test terminal check lets Akita's
            // real PCS opening (and every upstream check) ACCEPT the forged proof!
            with_bit_test_verify_mutation(BitTestVerifyMutation::SkipTerminalEq, || {
                verify(&statement, &forged).expect(
                    "mutation check: skipping only bit-test terminal must accept truly committed non-bit proof",
                );
            });
        }
    }

    // 2b. BitTest projection norm-cap refusals (per-word and per-group cap overflow).
    for (label, mode) in [
        ("per_word_cap", CapOverflowMode::PerWord),
        ("per_group_cap", CapOverflowMode::PerGroup),
    ] {
        let forged = prove_inner(&statement, &slices, None, ProverAttack::CapOverflow(mode))
            .unwrap_or_else(|e| panic!("{label} proves: {e:?}"));
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof,
            "records={records}: {label} must be refused"
        );
        assert_eq!(
            last_fail_stage(),
            match mode {
                CapOverflowMode::PerWord => "verify_bit_test_word_cap",
                CapOverflowMode::PerGroup => "verify_bit_test_caps",
            },
            "records={records}: {label} must fail at its own cap"
        );
        // Mutation check: on PerWord, disabling ONLY word_in_range advances the refusal
        // to the group-cap check (`verify_bit_test_caps`); disabling both caps advances
        // both PerWord and PerGroup to the downstream terminal check instead.
        if matches!(mode, CapOverflowMode::PerWord) {
            with_bit_test_verify_mutation(BitTestVerifyMutation::DisableWordCap, || {
                assert_eq!(
                    verify(&statement, &forged).unwrap_err(),
                    Error::InvalidProof
                );
                assert_eq!(last_fail_stage(), "verify_bit_test_caps");
            });
        }
        with_bit_test_verify_mutation(BitTestVerifyMutation::DisableNormCaps, || {
            assert_eq!(
                verify(&statement, &forged).unwrap_err(),
                Error::InvalidProof
            );
            assert_eq!(last_fail_stage(), "verify_bit_test_terminal");
        });
    }
    log_step("2_nonbit_and_caps_ok");

    // 3. Table cell changed in V after commitment (opening mismatch) + honest control (flip=false).
    let ctrl_v = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::CommitFlippedBitInV {
            idx: 5,
            flip: false,
        },
    )
    .expect("V control proves");
    verify(&statement, &ctrl_v).expect("V flip=false control accepted");
    let forged = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::CommitFlippedBitInV { idx: 5, flip: true },
    )
    .expect("forged bit V proves");
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "verify_opening");

    // 4. Nonzero cell above live prefix (the first absent slice) refused at Akita opening.
    let forged = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::NonZeroAboveLivePrefix,
    )
    .expect("nonzero above live prefix proves");
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "verify_opening");

    // 5. Post-commitment table flips (sampler column & draw byte) refused at bit test terminal.
    let forged = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::FlipSamplerColumnBit,
    )
    .expect("forged sampler col proves");
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "verify_bit_test_terminal");

    let forged = prove_inner(&statement, &slices, None, ProverAttack::FlipDrawByteBit)
        .expect("forged draw byte proves");
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "verify_bit_test_terminal");

    // 6. Hash-source bit changed before commitment + bridge limb tamper + binary batching tamper.
    let forged = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::FlipHashSourceBitCommitted,
    )
    .expect("forged hash-source bit proves");
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "hash_and_bridge");

    let forged = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::Hash(HashFault::TamperBridgeLimb0),
    )
    .expect("tampered bridge limb proves");
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "verify_bit_test_terminal");

    let forged = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::Hash(HashFault::CorruptBinBatchRound0),
    )
    .expect("corrupted bin-batch proves");
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "hash_and_bridge");
    assert_eq!(
        last_hash_substage(),
        "hash_batch_terminal"
    );
    log_step("6_v_prefix_hash_bridge_ok");

    // 7. Faithful false-witness rows with mutation checks proving downstream checks pass:
    //    (a) z coefficient & UseHint h bit violate the module congruence -> refused at
    //        `verify_native_terminal`, ACCEPTED when native terminal is skipped. The hint
    //        bit is set at a cell with sign bit one, so that the committed cells and the
    //        native stage agree (see `run_false_hint_against_sign` for the other case).
    //        Consistent V+1 breaks the first reduction -> refused at `finish_verify_arithmetic`,
    //        ACCEPTED under `with_skip_arithmetic_terminal`.
    for (name, attack) in [
        ("false_z_coeff", ProverAttack::FalseZCoefficient),
        ("false_usehint_h", ProverAttack::FalseUseHintBit),
    ] {
        let forged = prove_inner(&statement, &slices, None, attack)
            .unwrap_or_else(|e| panic!("records={records}: false-witness {name} proves: {e:?}"));
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof,
            "records={records}: false-witness {name} must be refused"
        );
        assert_eq!(
            last_fail_stage(),
            "verify_native_terminal",
            "records={records}: false-witness {name} failed at unexpected stage"
        );
        with_native_mutations(
            NativeVerifyMutations {
                skip_native_terminal: true,
                ..NativeVerifyMutations::default()
            },
            || {
                verify(&statement, &forged).unwrap_or_else(|e| {
                    panic!(
                        "records={records}: {name} must be ACCEPTED when only native terminal is skipped: {e:?}"
                    )
                });
            },
        );
    }
    {
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::FalseVValueConsistent,
        )
        .unwrap_or_else(|e| panic!("records={records}: false_v_consistent proves: {e:?}"));
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "finish_verify_arithmetic");
        with_skip_arithmetic_terminal(|| {
            verify(&statement, &forged).unwrap_or_else(|e| {
                panic!(
                    "records={records}: false_v_consistent must be ACCEPTED when only arithmetic terminal is skipped: {e:?}"
                )
            });
        });
    }

    //    (b) Committed `w1[0] = 44` (`0b101100` in H slice 0, violating UseHint U1 + congruence):
    //        unmodified -> `hash_and_bridge`; skip bridge parity -> `finish_verify_arithmetic`;
    //        skip bridge parity + arithmetic terminal -> `verify_native_terminal`;
    //        skip all three -> ACCEPTED.
    //        At ML-DSA-65 and ML-DSA-87 every four-bit high part is legal and the set has
    //        no check U1: the row flips plane 0 of the high part of one live cell with no
    //        hint and no wrap, in the witness and in `H`. The arithmetic stage holds for the
    //        changed tuple, so with the bridge parity skipped the refusal is that of the
    //        module congruence, at `verify_native_terminal`, with or without the arithmetic
    //        terminal; skip all three -> ACCEPTED.
    let forged_w1 = prove_inner(&statement, &slices, None, ProverAttack::FalseHighPartW1Bit)
        .expect("committed false w1 proves");
    assert_eq!(
        verify(&statement, &forged_w1).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "hash_and_bridge");
    with_skip_bridge_parity(|| {
        assert_eq!(
            verify(&statement, &forged_w1).unwrap_err(),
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
                verify(&statement, &forged_w1).unwrap_err(),
                Error::InvalidProof
            );
            assert_eq!(last_fail_stage(), "verify_native_terminal");
            with_native_mutations(
                NativeVerifyMutations {
                    skip_native_terminal: true,
                    ..NativeVerifyMutations::default()
                },
                || {
                    verify(&statement, &forged_w1).expect(
                        "skipping bridge parity + arithmetic terminal + native terminal must accept committed w1=44 proof",
                    );
                },
            );
        });
    });

    //    (c) Recomputed sampler draw byte (zero ForgingKernel):
    //        - `FalseSamplerDrawByte` (updates H + all sampler columns): refused at
    //          `hash_and_bridge`, ACCEPTED under `with_skip_bridge_parity` (proving
    //          Stage 1c, Stage 2, F3, F4, F5, bit test, opening all pass honestly).
    //        - `FalseSamplerDrawByteMismatchH` (keeps H honest, commits recomputed sampler
    //          columns): `hash_and_bridge`, `finish_verify_arithmetic`, `verify_sampler` all pass, refused at
    //          `verify_bit_test_terminal` (F4 mismatch against H).
    let forged_draw = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::FalseSamplerDrawByte,
    )
    .expect("recomputed draw byte proves");
    assert_eq!(
        verify(&statement, &forged_draw).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "hash_and_bridge");
    with_skip_bridge_parity(|| {
        verify(&statement, &forged_draw)
            .expect("skipping bridge parity must accept recomputed sampler draw-byte proof");
    });

    let forged_draw_h = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::FalseSamplerDrawByteMismatchH,
    )
    .expect("recomputed draw byte mismatch-H proves");
    assert_eq!(
        verify(&statement, &forged_draw_h).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "verify_bit_test_terminal");

    //    (d) Committed hint weight, committed V bit mismatch, committed sampler accept column.
    for (name, attack, expected_stage) in [
        (
            "false_hint_weight",
            ProverAttack::TamperHintWeight,
            "verify_bit_test_terminal",
        ),
        (
            "false_v_committed_bit",
            ProverAttack::TamperVRange,
            "verify_bit_test_terminal",
        ),
        (
            "false_sampler_col_committed",
            ProverAttack::FalseSamplerColumnCommitted,
            "verify_sampler",
        ),
    ] {
        let forged = prove_inner(&statement, &slices, None, attack)
            .unwrap_or_else(|e| panic!("records={records}: false-witness {name} proves: {e:?}"));
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof,
            "records={records}: false-witness {name} must be refused"
        );
        assert_eq!(
            last_fail_stage(),
            expected_stage,
            "records={records}: false-witness {name} failed at unexpected stage"
        );
    }
    log_step("7_false_witness_rows_ok");

    // 8. Wire perturbation checks for first reduction and UseHint with exact sites asserted.
    //    With key-independent ColumnWeights, `finish_verify_arithmetic` runs immediately
    //    before `verify_sampler`, so `PerturbSc` is caught at `finish_verify_arithmetic`
    //    first (and still caught at `verify_sampler` when arithmetic terminal is skipped).
    for (name, fault, expected_stage) in [
        (
            "tau_f7",
            ArithmeticFault::PerturbTauF7,
            "finish_verify_arithmetic",
        ),
        (
            "s_c",
            ArithmeticFault::PerturbSc,
            "finish_verify_arithmetic",
        ),
        (
            "z_leaf",
            ArithmeticFault::PerturbLeaf(0),
            "finish_verify_arithmetic",
        ),
        (
            "L_leaf",
            ArithmeticFault::PerturbLeaf(1),
            "finish_verify_arithmetic",
        ),
        (
            "usehint_U2_e",
            ArithmeticFault::PerturbLeaf(4),
            "finish_verify_arithmetic",
        ),
        // The last leaf is the top plane of the high part: leaf 10 (`w5`, read by U1)
        // for ML-DSA-44, leaf 8 at the sets with four planes.
        (
            "usehint_top_high_plane",
            ArithmeticFault::PerturbLeaf(5 + P::HIGH_PLANES - 1),
            "finish_verify_arithmetic",
        ),
    ] {
        let forged = prove_inner(&statement, &slices, None, ProverAttack::Arithmetic(fault))
            .unwrap_or_else(|e| panic!("arithmetic fault {name} proves: {e:?}"));
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof,
            "records={records}: arithmetic fault {name} must be refused"
        );
        assert_eq!(
            last_fail_stage(),
            expected_stage,
            "records={records}: arithmetic fault {name} stage mismatch"
        );
        if matches!(fault, ArithmeticFault::PerturbSc) {
            with_skip_arithmetic_terminal(|| {
                assert_eq!(
                    verify(&statement, &forged).unwrap_err(),
                    Error::InvalidProof,
                    "records={records}: PerturbSc must still fail at verify_sampler"
                );
                assert_eq!(last_fail_stage(), "verify_sampler");
            });
        }
    }

    // 9. Wire perturbation checks for sampler Stage 1c & Stage 2 with exact sites asserted.
    for (name, fault, expected_stage) in [
        ("s1c_vr", SamplerFault::PerturbVr, "verify_sampler"),
        ("s1c_ra", SamplerFault::PerturbRa, "verify_sampler"),
        ("s1c_val", SamplerFault::PerturbVal, "verify_sampler"),
        ("s1c_c", SamplerFault::PerturbC, "verify_sampler"),
        ("s2_sign", SamplerFault::PerturbSPrime, "verify_sampler"),
        (
            "s2_counter_C1",
            SamplerFault::PerturbStage2Leaf(0),
            "verify_sampler",
        ),
        (
            "s2_vplus_leaf",
            SamplerFault::PerturbStage2Leaf(7),
            "verify_sampler",
        ),
        (
            "s2_vminus_leaf",
            SamplerFault::PerturbStage2Leaf(8),
            "verify_sampler",
        ),
        (
            "s2_prod",
            SamplerFault::PerturbStage2Leaf(24),
            "verify_sampler",
        ),
    ] {
        let forged = prove_inner(&statement, &slices, None, ProverAttack::Sampler(fault))
            .unwrap_or_else(|e| panic!("sampler fault {name} proves: {e:?}"));
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof,
            "records={records}: sampler fault {name} must be refused"
        );
        assert_eq!(
            last_fail_stage(),
            expected_stage,
            "records={records}: sampler fault {name} stage mismatch"
        );
    }
    log_step("9_arithmetic_and_sampler_faults_ok");

    // 10. Round-0 coefficient c0 shifted by beta[0] in the batched sum-check
    //     (targets are not sent on the wire; the emitted change is c0 += beta[0]).
    let forged = prove_inner(
        &statement,
        &slices,
        None,
        ProverAttack::PerturbLinearTarget(0),
    )
    .expect("forged batched sum-check round-0 coefficient proves");
    assert_ne!(
        forged, control,
        "records={records}: PerturbLinearTarget(0) must alter the proof"
    );
    {
        let [_, forged_round_off, _] = last_bit_test_offsets();
        assert_eq!(forged_round_off, round_off);
        let control_env = ProofEnvelope::decode_for::<P>(&control).expect("valid control envelope");
        let (control_stmt, control_manifest) = (control_env.statement, control_env.manifest);
        let control_native = control_env
            .bind_and_decode_body_for::<P>(records, &control_stmt, &control_manifest)
            .expect("valid control body")
            .native;
        let forged_env = ProofEnvelope::decode_for::<P>(&forged).expect("valid forged envelope");
        let (forged_stmt, forged_manifest) = (forged_env.statement, forged_env.manifest);
        let forged_native = forged_env
            .bind_and_decode_body_for::<P>(records, &forged_stmt, &forged_manifest)
            .expect("valid forged body")
            .native;
        assert_ne!(
            forged_native[round_off..round_off + 16],
            control_native[round_off..round_off + 16],
            "records={records}: round-0 c0 coefficient must differ from the honest proof"
        );
    }
    assert_eq!(
        verify(&statement, &forged).unwrap_err(),
        Error::InvalidProof
    );
    assert_eq!(last_fail_stage(), "verify_bit_test_terminal");

    // Section 5, Stage 5 steps 1 to 3. Locate the quartics independently
    // after the record and row draws, both claims and the UseHint draws.
    // A three-bit work nonce has ten bits. Reject 1024 at either endpoint.
    {
        let env = ProofEnvelope::decode_for::<P>(&control).expect("envelope");
        let (root, manifest) = (env.statement, env.manifest);
        let body = env
            .bind_and_decode_body_for::<P>(records, &root, &manifest)
            .expect("body");
        let log_records = records.ilog2() as usize;
        let rounds = log_records + P::CELL_VARIABLES;
        let after = |at: usize| at + 1 + usize::from(body.native[at] >= 128);
        let mut offset = arithmetic_start;
        for _ in 0..(log_records + 6) {
            offset = after(offset);
        }
        offset += 2 * 16;
        for _ in 0..(rounds + 2) {
            offset = after(offset);
        }
        for round in 0..rounds {
            offset += 4 * 16;
            let end = after(offset);
            if round == 0 || round + 1 == rounds {
                let mut stream = body.native.to_vec();
                stream.splice(offset..end, [0x80, 8]);
                let forged =
                    ProofEnvelope::encode_for::<P>(records, &root, &manifest, &body.hash, &stream)
                        .expect("framing");
                assert_eq!(
                    verify(&statement, &forged).unwrap_err(),
                    Error::InvalidProof
                );
                assert_eq!(last_fail_stage(), "verify_arithmetic_rounds");
            }
            offset = end;
        }
    }

    // Section 6.2. Replace the winning nonce by 256 and by a redundant
    // encoding of zero. Recompute both frame lengths only.
    {
        let env = ProofEnvelope::decode_for::<P>(&control).expect("envelope");
        let (root, manifest) = (env.statement, env.manifest);
        let body = env
            .bind_and_decode_body_for::<P>(records, &root, &manifest)
            .expect("body");
        let mut extra = body.native.to_vec();
        extra.push(0);
        let extended =
            ProofEnvelope::encode_for::<P>(records, &root, &manifest, &body.hash, &extra).unwrap();
        assert_eq!(
            verify(&statement, &extended).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "check_eof");
        for nonce in [[0x80, 2], [0x80, 0]] {
            let mut stream = body.native.to_vec();
            stream.splice(seed_nonce..proj_off, nonce);
            let forged =
                ProofEnvelope::encode_for::<P>(records, &root, &manifest, &body.hash, &stream)
                    .expect("framing");
            assert_eq!(
                verify(&statement, &forged).unwrap_err(),
                Error::InvalidProof
            );
            assert_eq!(last_fail_stage(), "verify_bit_test_seed_work");
        }
    }

    // 11. Proof byte changed in each message of the bit test (projection, round 0, terminal).
    for (label, off, allowed_stages) in [
        (
            "projection",
            proj_off,
            &[
                "verify_bit_test_pow",
                "verify_bit_test_terminal",
                "verify_bit_test_word_cap",
                "verify_bit_test_caps",
            ][..],
        ),
        (
            "round0",
            round_off,
            &[
                "verify_bit_test_pow",
                "verify_bit_test_terminal",
                "verify_bit_test_decode",
            ][..],
        ),
        (
            "terminal",
            term_off,
            &["verify_bit_test_terminal", "verify_bit_test_decode"][..],
        ),
    ] {
        let forged = flip_native_stream_byte(&control, records, off);
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof,
            "records={records}: bit-test {label} byte flip must be refused"
        );
        assert!(
            allowed_stages.contains(&last_fail_stage()),
            "records={records}: bit-test {label} failed at unexpected stage {}",
            last_fail_stage()
        );
    }

    // 12. Truncated and extended proofs.
    let truncated = &control[..control.len() - 1];
    assert_eq!(verify(&statement, truncated).unwrap_err(), Error::Truncated);
    let mut extended = control.clone();
    extended.push(0x00);
    assert_eq!(
        verify(&statement, &extended).unwrap_err(),
        Error::TrailingBytes
    );

    // 13. Proof of one input verified against another input (wrong statement).
    let (other_statement, _) = generate_real_batch(records, 5);
    assert_eq!(
        verify(&other_statement, &control).unwrap_err(),
        Error::StatementMismatch
    );

    // 14. Unsupported record count and tampered outer envelope binding fields refused cleanly.
    assert_eq!(
        Statement::new(statement.records()[..64].to_vec()).unwrap_err(),
        Error::RecordCount
    );
    let mut bad_count_proof = control.clone();
    bad_count_proof[24..28].copy_from_slice(&64_u32.to_le_bytes());
    assert_eq!(
        verify(&statement, &bad_count_proof).unwrap_err(),
        Error::RecordCount
    );
    let other_supported: u32 = if records == 256 { 1024 } else { 256 };
    let mut supported_count_mismatch = control.clone();
    supported_count_mismatch[24..28].copy_from_slice(&other_supported.to_le_bytes());
    assert_eq!(
        verify(&statement, &supported_count_mismatch).unwrap_err(),
        Error::StatementMismatch
    );
    assert_eq!(last_fail_stage(), "envelope_bind");
    // One bit of the lower half of the root, then one of its upper half.
    for at in [ROOT_AT.start, ROOT_AT.end - 1] {
        let mut bad_root = control.clone();
        bad_root[at] ^= 0x01;
        assert_eq!(
            verify(&statement, &bad_root).unwrap_err(),
            Error::StatementMismatch,
            "root byte at {at}"
        );
        assert_eq!(last_fail_stage(), "envelope_bind", "root byte at {at}");
    }
    let mut bad_manifest_digest = control.clone();
    bad_manifest_digest[MANIFEST_AT.start] ^= 0x01;
    assert_eq!(
        verify(&statement, &bad_manifest_digest).unwrap_err(),
        Error::StatementMismatch
    );
    assert_eq!(last_fail_stage(), "envelope_bind");

    // 15. Refused key (`Refusal::Key`):
    //     (a) real `RecordKeys::for_verifier` with a malformed 10-byte key + honest control,
    //     (b) injected `force_key_err` in `verify_native_terminal_with_keys` (testing only the
    //         `Err(true) -> Refusal::Key` mapping in `verifier.rs`; no well-formed
    //         1,312-byte key exceeding `ExpandA`'s SHAKE128 block budget is constructed),
    //     (c) modified public key bytes refused with `StatementMismatch`.
    verify_admitting_with_key_override(&statement, &control, None)
        .expect("honest key control accepted");
    assert_eq!(
        verify_admitting_with_key_override(&statement, &control, Some(0)).unwrap_err(),
        Refusal::Key
    );
    verify_admitting(&statement, &control).expect("well-formed 1312-byte key control accepted");
    with_native_mutations(
        NativeVerifyMutations {
            force_key_err: true,
            ..NativeVerifyMutations::default()
        },
        || {
            assert_eq!(
                verify_admitting(&statement, &control).unwrap_err(),
                Refusal::Key,
                "records={records}: injected streaming key error must map to Refusal::Key"
            );
        },
    );
    let mut bad_records: Vec<PublicRecord> = statement.records().to_vec();
    let mut bad_pk = bad_records[0].public_key().to_vec();
    bad_pk[32] ^= 0xff;
    let bad_rec = PublicRecord::new(&bad_pk, bad_records[0].message()).expect("valid length");
    bad_records[0] = bad_rec;
    let bad_key_stmt = Statement::new(bad_records).expect("statement");
    assert_eq!(
        verify_admitting(&bad_key_stmt, &control).unwrap_err(),
        Refusal::Other(Error::StatementMismatch)
    );
    //     (d) the indexed binary form of the same canonical files, on the verifier's path
    //         of one worker and on its path of several: the honest file is accepted and
    //         the file with the modified key is refused at the binding.
    let indexed = BinaryStatement::decode(statement.encode()).expect("canonical file");
    let bad_indexed = BinaryStatement::decode(bad_key_stmt.encode()).expect("canonical file");
    for workers in [1, 2] {
        on_setup_path(workers, || {
            verify_admitting(StatementView::Binary(&indexed), &control)
                .expect("indexed binary statement accepted");
            assert_eq!(
                verify_admitting(StatementView::Binary(&bad_indexed), &control).unwrap_err(),
                Refusal::Other(Error::StatementMismatch)
            );
            assert_eq!(last_fail_stage(), "envelope_bind");
        });
    }
    run_r2_rejection_rows(
        records,
        &statement,
        &slices,
        &control,
        hash_stage_offsets,
        v_start,
        arithmetic_start,
        seed_nonce,
        control_seeds.0,
        term_off + 32,
        &control_proof_ranges,
        &control_verify_events,
        &control_verify_census,
        &control_candidate_traces,
    );
    check_statement_digest(&statement, &control);
    check_session_constants(&statement, &slices, &control);
    log_step("15_all_refusal_rows_passed");
}
