use super::*;

/// Complete refusal rows and mutation table for wide-fold linear quotient weights
/// in Dovetail v1. every explicit verifier check is shown load-bearing by
/// asserting refusal unmodified and acceptance (or exact next-stage catch) when its check is
/// mutated off. The `M` grid zeros on `D_M` are structural in
/// `eval_wide_round` (covered by `wide_lagrange_interpolation_matches_direct_evaluation_including_grid`),
/// while rows 2, 2b, and 2c exercise the terminal equation check via
/// `skip_native_terminal`.
#[test]
fn protocol_linear_weights_refusal_and_mutation_table() {
    let records = 256_usize;
    let (statement, sigs) = generate_real_batch(records, 4);
    let slices = sig_slices(&sigs);

    // 0. All-records-on-one-key (repeated key edge case) accepted.
    {
        let (one_key_stmt, one_key_sigs) = generate_real_batch(records, 1);
        let one_slices = sig_slices(&one_key_sigs);
        let p = prove(&one_key_stmt, &one_slices).expect("single repeated key proves");
        verify(&one_key_stmt, &p).expect("single repeated key accepted");
    }

    // 1. Verifier-side key binding: take an HONEST proof and flip one bit of what the
    //    verifier's dot pass reads for one distinct key (a byte of rho, or a byte of t1).
    //    Rows: key 0 and the last key of a batch of 4 keys, and keys of the first and of the
    //    second tile of a batch of 20 keys; each on the batched path and on the one-key path.
    //    Every row is refused at `verify_native_terminal` and ACCEPTED when
    //    `skip_native_terminal` is on. The same byte changed in the Statement is refused at
    //    the statement binding.
    {
        let (many_stmt, many_sigs) = generate_real_batch(records, 20);
        let many_slices = sig_slices(&many_sigs);
        let batches = [
            (
                &statement,
                prove(&statement, &slices).expect("honest proof, 4 keys"),
            ),
            (
                &many_stmt,
                prove(&many_stmt, &many_slices).expect("honest proof, 20 keys"),
            ),
        ];
        let rows: [(&str, usize, usize, usize); 7] = [
            ("key0_rho_byte", 0, 0, 0),
            ("key0_t1_byte", 0, 0, 32),
            ("key3_rho_byte", 0, 3, 31),
            ("key3_t1_byte", 0, 3, 700),
            ("key15_t1_byte", 1, 15, 33),
            ("key17_rho_byte", 1, 17, 5),
            ("key19_t1_byte", 1, 19, crate::public_key_bytes(P::SET) - 1),
        ];
        for (name, batch, key, byte) in rows {
            let (stmt, honest) = (batches[batch].0, &batches[batch].1);
            verify(stmt, honest).expect("honest control accepted");

            // Record `key` carries distinct key `key`: the byte changed in the statement
            // is refused at the statement binding.
            let mut mutated_recs: Vec<PublicRecord> = stmt.records().to_vec();
            let mut bad_pk = mutated_recs[key].public_key().to_vec();
            bad_pk[byte] ^= 0x01;
            mutated_recs[key] =
                PublicRecord::new(&bad_pk, mutated_recs[key].message()).expect("valid pk length");
            let mutated_stmt = Statement::new(mutated_recs).expect("mutated statement");
            assert_eq!(
                verify(&mutated_stmt, honest).unwrap_err(),
                Error::StatementMismatch,
                "{name} in statement must fail statement binding"
            );

            for single_key_path in [false, true] {
                let mut_cfg = NativeVerifyMutations {
                    corrupt_verifier_key: Some((key, byte)),
                    single_key_path,
                    ..NativeVerifyMutations::default()
                };
                // The one-key path alone accepts the honest proof.
                with_native_mutations(
                    NativeVerifyMutations {
                        single_key_path,
                        ..NativeVerifyMutations::default()
                    },
                    || {
                        verify(stmt, honest).expect("honest proof accepted on either path");
                    },
                );
                with_native_mutations(mut_cfg, || {
                    assert_eq!(verify(stmt, honest).unwrap_err(), Error::InvalidProof);
                    assert_eq!(
                        last_fail_stage(),
                        "verify_native_terminal",
                        "{name} (one-key path: {single_key_path}) must fail at verify_native_terminal"
                    );
                });
                with_native_mutations(
                    NativeVerifyMutations {
                        skip_native_terminal: true,
                        ..mut_cfg
                    },
                    || {
                        verify(stmt, honest).unwrap_or_else(|e| {
                            panic!("{name} must be accepted when native terminal is skipped: {e:?}")
                        });
                    },
                );
            }
        }
    }

    // 2. Wrong round message: every wide-round sent evaluation perturbed, and
    //    multilinear round 1 c0 perturbed -> refused at `verify_native_terminal`;
    //    ACCEPTED when `skip_native_terminal` is on.
    for eval_idx in 0..native::WIDE_EVALS {
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::Native(NativeFault::PerturbWideEval(eval_idx)),
        )
        .unwrap_or_else(|e| panic!("wrong wide eval {eval_idx} proves: {e:?}"));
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
                verify(&statement, &forged).unwrap_or_else(|e| {
                    panic!(
                        "wrong wide eval {eval_idx} accepted when native terminal skipped: {e:?}"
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
            ProverAttack::Native(NativeFault::PerturbRoundC0(1)),
        )
        .expect("wrong round message proves");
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
                    .expect("wrong round message accepted when native terminal skipped");
            },
        );
    }

    // 2b. Wide-fold per-residue-class module-congruence defect (f != 0 at one
    //     record in each residue class mod M, at both the first block q = 0 and
    //     the last block q = N/M - 1) while following the rest of the protocol
    //     honestly: refused at `verify_native_terminal`; ACCEPTED when
    //     `skip_native_terminal` is on.
    {
        let m_width = native::WIDE_FOLD;
        let last_block = records / m_width - 1;
        for (blk_name, block_idx) in [("first_block", 0_usize), ("last_block", last_block)] {
            for res_class in 0..m_width {
                let rec = block_idx * m_width + res_class;
                let forged =
                    prove_inner(&statement, &slices, None, ProverAttack::FalseZAtRecord(rec))
                        .unwrap_or_else(|e| {
                            panic!(
                                "f != 0 at {blk_name} class {res_class} (rec {rec}) proves: {e:?}"
                            )
                        });
                assert_eq!(
                    verify(&statement, &forged).unwrap_err(),
                    Error::InvalidProof,
                    "f != 0 at {blk_name} class {res_class} must be refused"
                );
                assert_eq!(
                    last_fail_stage(),
                    "verify_native_terminal",
                    "f != 0 at {blk_name} class {res_class} must fail at verify_native_terminal"
                );
                with_native_mutations(
                    NativeVerifyMutations {
                        skip_native_terminal: true,
                        ..NativeVerifyMutations::default()
                    },
                    || {
                        verify(&statement, &forged).unwrap_or_else(|e| {
                            panic!(
                                "f != 0 at {blk_name} class {res_class} must pass when native terminal skipped: {e:?}"
                            )
                        });
                    },
                );
            }
        }
    }

    // 2c. Wide-fold non-vanishing polynomial on the grid D_M: prover cheats in
    //     its own arithmetic by sending off-grid evaluations of g_top(X) + L_m(X)
    //     (which takes value 1 != 0 at grid point m). The verifier never reads
    //     grid values, yet refuses at `verify_native_terminal`; ACCEPTED when
    //     `skip_native_terminal` is on.
    for res_class in 0..native::WIDE_FOLD {
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::Native(NativeFault::CheatNonVanishingGrid(res_class)),
        )
        .unwrap_or_else(|e| panic!("non-vanishing grid class {res_class} proves: {e:?}"));
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof,
            "non-vanishing polynomial at grid point {res_class} must be refused"
        );
        assert_eq!(
            last_fail_stage(),
            "verify_native_terminal",
            "non-vanishing polynomial at grid point {res_class} must fail at verify_native_terminal"
        );
        with_native_mutations(
            NativeVerifyMutations {
                skip_native_terminal: true,
                ..NativeVerifyMutations::default()
            },
            || {
                verify(&statement, &forged).unwrap_or_else(|e| {
                    panic!(
                        "non-vanishing polynomial at grid point {res_class} must pass when native terminal skipped: {e:?}"
                    )
                });
            },
        );
    }

    // 2d. Wrong final-evaluation weight for one residue class mod M:
    //     (i) Verifier dot pass with perturbed Lagrange weight L_m(r_top) on an
    //         honest proof -> refused at `verify_native_terminal`; ACCEPTED when
    //         `skip_native_terminal` is on.
    //     (ii) Prover folding with perturbed L_m(r_top) -> refused at
    //         `verify_native_terminal`; with `skip_native_terminal` STILL refused
    //         at `verify_bit_test_terminal` (residue tie pins w_rec); ACCEPTED when
    //         both checks are skipped.
    {
        let honest = prove(&statement, &slices).expect("honest control for weight check");
        for res_class in 0..native::WIDE_FOLD {
            with_native_mutations(
                NativeVerifyMutations {
                    perturb_residue_class_weight: Some(res_class),
                    ..NativeVerifyMutations::default()
                },
                || {
                    assert_eq!(
                        verify(&statement, &honest).unwrap_err(),
                        Error::InvalidProof
                    );
                    assert_eq!(last_fail_stage(), "verify_native_terminal");
                },
            );
            with_native_mutations(
                NativeVerifyMutations {
                    perturb_residue_class_weight: Some(res_class),
                    skip_native_terminal: true,
                    ..NativeVerifyMutations::default()
                },
                || {
                    verify(&statement, &honest).unwrap_or_else(|e| {
                        panic!("perturbed verifier class {res_class} weight must pass when native terminal skipped: {e:?}")
                    });
                },
            );

            let forged = prove_inner(
                &statement,
                &slices,
                None,
                ProverAttack::Native(NativeFault::WrongResidueClassWeight(res_class)),
            )
            .unwrap_or_else(|e| panic!("wrong prover class {res_class} weight proves: {e:?}"));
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
                    assert_eq!(
                        verify(&statement, &forged).unwrap_err(),
                        Error::InvalidProof
                    );
                    assert_eq!(
                        last_fail_stage(),
                        "verify_bit_test_terminal",
                        "wrong prover class {res_class} weight must be caught by residue tie when native terminal skipped"
                    );
                    with_bit_test_verify_mutation(BitTestVerifyMutation::SkipTerminalEq, || {
                        verify(&statement, &forged).unwrap_or_else(|e| {
                            panic!("wrong prover class {res_class} weight must pass when both terminals skipped: {e:?}")
                        });
                    });
                },
            );
        }
    }

    // 2e. Non-aligned key pattern (5 distinct keys, coprime to M = 4): rows 2b
    //     (per-class f != 0 on first and last blocks) and 2d (verifier/prover
    //     residue-class weight perturbation) still refuse at the same stages.
    {
        let (non_aligned_stmt, non_aligned_sigs) = generate_real_batch(records, 5);
        let non_aligned_slices = sig_slices(&non_aligned_sigs);
        let honest5 =
            prove(&non_aligned_stmt, &non_aligned_slices).expect("honest 5-key proof proves");
        verify(&non_aligned_stmt, &honest5).expect("honest 5-key proof accepted");

        let m_width = native::WIDE_FOLD;
        let last_block = records / m_width - 1;
        for (blk_name, block_idx) in [("first_block", 0_usize), ("last_block", last_block)] {
            for res_class in 0..m_width {
                let rec = block_idx * m_width + res_class;
                let forged = prove_inner(
                    &non_aligned_stmt,
                    &non_aligned_slices,
                    None,
                    ProverAttack::FalseZAtRecord(rec),
                )
                .unwrap_or_else(|e| {
                    panic!("5-key f != 0 at {blk_name} class {res_class} proves: {e:?}")
                });
                assert_eq!(
                    verify(&non_aligned_stmt, &forged).unwrap_err(),
                    Error::InvalidProof
                );
                assert_eq!(last_fail_stage(), "verify_native_terminal");
            }
        }
        for res_class in 0..m_width {
            with_native_mutations(
                NativeVerifyMutations {
                    perturb_residue_class_weight: Some(res_class),
                    ..NativeVerifyMutations::default()
                },
                || {
                    assert_eq!(
                        verify(&non_aligned_stmt, &honest5).unwrap_err(),
                        Error::InvalidProof
                    );
                    assert_eq!(last_fail_stage(), "verify_native_terminal");
                },
            );
            let forged = prove_inner(
                &non_aligned_stmt,
                &non_aligned_slices,
                None,
                ProverAttack::Native(NativeFault::WrongResidueClassWeight(res_class)),
            )
            .unwrap_or_else(|e| panic!("5-key wrong prover class {res_class} weight: {e:?}"));
            assert_eq!(
                verify(&non_aligned_stmt, &forged).unwrap_err(),
                Error::InvalidProof
            );
            assert_eq!(last_fail_stage(), "verify_native_terminal");
            with_native_mutations(
                NativeVerifyMutations {
                    skip_native_terminal: true,
                    ..NativeVerifyMutations::default()
                },
                || {
                    assert_eq!(
                        verify(&non_aligned_stmt, &forged).unwrap_err(),
                        Error::InvalidProof
                    );
                    assert_eq!(last_fail_stage(), "verify_bit_test_terminal");
                },
            );
        }
    }

    // 3. Wrong terminal Z, Y, or C: refused at `verify_native_terminal`; when native
    //    terminal is skipped, STILL refused at `verify_bit_test_terminal` (second reduction
    //    catches T != T*); when both are skipped, ACCEPTED.
    for (name, idx) in [("wrong_Z", 0_usize), ("wrong_Y", 1), ("wrong_C", 2)] {
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::Native(NativeFault::PerturbTerminal(idx)),
        )
        .unwrap_or_else(|e| panic!("{name} proves: {e:?}"));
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
                assert_eq!(
                    verify(&statement, &forged).unwrap_err(),
                    Error::InvalidProof
                );
                assert_eq!(
                    last_fail_stage(),
                    "verify_bit_test_terminal",
                    "{name} must be caught by second reduction when native terminal is skipped"
                );
                with_bit_test_verify_mutation(BitTestVerifyMutation::SkipTerminalEq, || {
                    verify(&statement, &forged).unwrap_or_else(|e| {
                        panic!("{name} must be accepted when both terminals skipped: {e:?}")
                    });
                });
            },
        );
    }

    // 3b. `(Z, Y)` shifted by a nonzero vector in the kernel of the terminal equation:
    //     the native terminal check holds, the target `T` moves, and the proof is refused
    //     at `verify_bit_test_terminal` by the residue tie, which is what pins the triple;
    //     ACCEPTED when only the bit test terminal check is skipped.
    {
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::Native(NativeFault::ShiftTerminalInKernel),
        )
        .expect("kernel shift proves");
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "verify_bit_test_terminal");
        with_bit_test_verify_mutation(BitTestVerifyMutation::SkipTerminalEq, || {
            verify(&statement, &forged)
                .expect("kernel shift accepted when the bit test terminal check is skipped");
        });
    }

    // 4. Wrong carry: one residue bit of V flipped -> refused at `finish_verify_arithmetic`
    //    (first reduction); when arithmetic terminal is skipped, STILL refused at
    //    `verify_bit_test_terminal` (second reduction); when both skipped, ACCEPTED.
    {
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::FlipResidueBitConsistent,
        )
        .expect("flipped residue bit proves");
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
            assert_eq!(last_fail_stage(), "verify_bit_test_terminal");
            with_bit_test_verify_mutation(BitTestVerifyMutation::SkipTerminalEq, || {
                verify(&statement, &forged)
                    .expect("flipped residue bit accepted when both reduction checks skipped");
            });
        });
    }

    // 5. Wrong clear quotient V2 +/- 1, one row for each of the six coordinates of the
    //    residue tie -> refused at `verify_bit_test_terminal` (second reduction); ACCEPTED
    //    when bit test terminal check is skipped.
    for coordinate in 0..6_usize {
        for (name, delta) in [("clear_V2_plus_1", 1_i64), ("clear_V2_minus_1", -1_i64)] {
            let forged = prove_inner(
                &statement,
                &slices,
                None,
                ProverAttack::Native(NativeFault::PerturbClearQuotient { coordinate, delta }),
            )
            .unwrap_or_else(|e| panic!("{name} at {coordinate} proves: {e:?}"));
            assert_eq!(
                verify(&statement, &forged).unwrap_err(),
                Error::InvalidProof
            );
            assert_eq!(
                last_fail_stage(),
                "verify_bit_test_terminal",
                "{name} at coordinate {coordinate}"
            );
            with_bit_test_verify_mutation(BitTestVerifyMutation::SkipTerminalEq, || {
                verify(&statement, &forged).unwrap_or_else(|e| {
                    panic!("{name} at {coordinate} must pass when bit test terminal skipped: {e:?}")
                });
            });
        }
    }

    // 6. Non-range carries:
    //    (a) Clear quotient > B_2 -> refused at `receive_clear_quotients`;
    //        skipping bound check reaches `verify_bit_test_terminal`, skipping both ACCEPTS.
    {
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::Native(NativeFault::ClearQuotientOverBound),
        )
        .expect("over-bound clear quotient proves");
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "receive_clear_quotients");
        with_native_mutations(
            NativeVerifyMutations {
                skip_clear_bound: true,
                ..NativeVerifyMutations::default()
            },
            || {
                assert_eq!(
                    verify(&statement, &forged).unwrap_err(),
                    Error::InvalidProof
                );
                assert_eq!(last_fail_stage(), "verify_bit_test_terminal");
                with_bit_test_verify_mutation(BitTestVerifyMutation::SkipTerminalEq, || {
                    verify(&statement, &forged)
                        .expect("over-bound clear quotient accepted when bound + bit test skipped");
                });
            },
        );
    }

    //    (b) Negative `low` word in clear quotient (bit 31 set, encoding the exact same
    //        integer value) -> refused at `receive_clear_quotients`; ACCEPTED with ONLY
    //        `skip_clear_low_nonneg` (proving canonical encoding uniqueness is load-bearing).
    {
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::Native(NativeFault::NegativeClearLowWord),
        )
        .expect("negative clear low word proves");
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "receive_clear_quotients");
        with_native_mutations(
            NativeVerifyMutations {
                skip_clear_low_nonneg: true,
                ..NativeVerifyMutations::default()
            },
            || {
                verify(&statement, &forged).expect(
                    "non-canonical negative-low encoding of the same value must be accepted when low >= 0 is skipped",
                );
            },
        );
    }

    //    (c) Non-canonical word >= q in every class of native word: wide-round
    //        evaluations, `c0` and `c2` of a tail record round, of a block round
    //        and of a slot round, and each of `Z`, `Y`, `C`, at several coordinates
    //        -> refused immediately where read (`verify_native_rounds`); ACCEPTED
    //        when canonical check is skipped (word reduced mod q).
    let tail_vars = records.ilog2() as usize - native::WIDE_FOLD_LOG;
    let wide_word = |idx, coordinate| NativeFault::NonCanonicalWideEvalWord { idx, coordinate };
    let round_word = |round, second, coordinate| NativeFault::NonCanonicalRoundWord {
        round,
        second,
        coordinate,
    };
    let terminal_word = |idx, coordinate| NativeFault::NonCanonicalTerminalWord { idx, coordinate };
    for (name, fault) in [
        ("non_canonical_wide_eval_0", wide_word(0, 0)),
        (
            "non_canonical_wide_eval_last",
            wide_word(native::WIDE_EVALS - 1, 4),
        ),
        ("non_canonical_c0_tail_round_1", round_word(1, false, 0)),
        ("non_canonical_c2_tail_round_1", round_word(1, true, 1)),
        (
            "non_canonical_c0_last_tail_round",
            round_word(tail_vars, false, 2),
        ),
        ("non_canonical_c2_tail_round_3", round_word(3, true, 5)),
        (
            "non_canonical_c0_block_round",
            round_word(tail_vars + 1, false, 3),
        ),
        (
            "non_canonical_c2_block_round",
            round_word(tail_vars + 2, true, 4),
        ),
        // The first slot round follows the block rounds (two for ML-DSA-44, three
        // at the other sets) and the last round is the last slot round.
        (
            "non_canonical_c0_slot_round",
            round_word(tail_vars + P::BLOCK_VARIABLES + 1, false, 5),
        ),
        (
            "non_canonical_c2_last_round",
            round_word(tail_vars + P::CELL_VARIABLES, true, 0),
        ),
        ("non_canonical_Z_word_0", terminal_word(0, 0)),
        ("non_canonical_Z_word_5", terminal_word(0, 5)),
        ("non_canonical_Y_word_2", terminal_word(1, 2)),
        ("non_canonical_C_word_3", terminal_word(2, 3)),
    ] {
        let forged = prove_inner(&statement, &slices, None, ProverAttack::Native(fault))
            .unwrap_or_else(|e| panic!("{name} proves: {e:?}"));
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(
            last_fail_stage(),
            "verify_native_rounds",
            "{name} must be refused where read in verify_native_rounds"
        );
        with_native_mutations(
            NativeVerifyMutations {
                skip_canonical_check: true,
                ..NativeVerifyMutations::default()
            },
            || {
                verify(&statement, &forged).unwrap_or_else(|e| {
                    panic!("{name} must be accepted when canonical check is skipped: {e:?}")
                });
            },
        );
    }

    //    (d) One bit of the residue slice (slice 283, record 0, bit 5 of residue 0) flipped
    //        in the committed `V` while the later stages run on the honest table: refused
    //        at `verify_opening`; the same row without the flip is accepted.
    {
        let idx = RING_COEFFICIENTS * records + 5;
        let ctrl = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::CommitFlippedBitInV { idx, flip: false },
        )
        .expect("residue slice control proves");
        verify(&statement, &ctrl).expect("residue slice flip=false control accepted");
        let forged = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::CommitFlippedBitInV { idx, flip: true },
        )
        .expect("flipped residue slice bit proves");
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof
        );
        assert_eq!(last_fail_stage(), "verify_opening");
    }

    // 7. Acceptance case: residue shifted by +/- q with its quotient shifted by -/+ 1
    //    (staying inside the 23-bit range [-2^22, 2^22 - 1]). Expected verdict is ACCEPTED
    //    (v + qV = I is unchanged, v mod q is unchanged, and |V2| stays well below B_2).
    //    Prove the same rows honestly and assert that the two proofs, their committed V
    //    (before the 48-byte clear quotients), and their clear quotients all differ, so
    //    the test fails if the hook does nothing. Fails loudly via `expect` if the fixed
    //    1,024-record fixture has no shiftable boundary residue.
    {
        const CLEAR_QUOTIENT_BYTES: usize = 48;
        let (s_stmt, s_sigs) = generate_real_batch(1024, 8);
        let s_slices = sig_slices(&s_sigs);
        let honest_proof = prove_inner(&s_stmt, &s_slices, None, ProverAttack::Honest)
            .expect("honest control for shift-by-q acceptance case proves");
        let (honest_v_start, honest_v_end, honest_clear_end) = last_v_and_clear_offsets();
        verify(&s_stmt, &honest_proof)
            .expect("honest control for shift-by-q acceptance case must be accepted");
        let shifted_proof = prove_inner(&s_stmt, &s_slices, None, ProverAttack::ShiftResidueByQ)
            .expect("fixed 1,024-record fixture must contain a shiftable boundary residue");
        let (shifted_v_start, shifted_v_end, shifted_clear_end) = last_v_and_clear_offsets();
        verify(&s_stmt, &shifted_proof).expect(
            "acceptance case: in-range residue shifted by q with shifted V and valid B_2 must be accepted",
        );
        assert_ne!(
            shifted_proof, honest_proof,
            "acceptance case: ShiftResidueByQ must alter the proof"
        );
        assert_eq!(
            (honest_v_start, honest_v_end, honest_clear_end),
            (shifted_v_start, shifted_v_end, shifted_clear_end),
        );
        assert!(honest_v_start < honest_v_end);
        assert_eq!(honest_clear_end - honest_v_end, CLEAR_QUOTIENT_BYTES);
        let native_bytes = |proof: &[u8]| {
            let env = ProofEnvelope::decode_for::<P>(proof).expect("decode envelope");
            let (stmt, manifest) = (env.statement, env.manifest);
            env.bind_and_decode_body_for::<P>(1024, &stmt, &manifest)
                .expect("decode body")
                .native
                .to_vec()
        };
        let honest_native = native_bytes(&honest_proof);
        let shifted_native = native_bytes(&shifted_proof);
        assert_ne!(
            shifted_native[honest_v_start..honest_v_end],
            honest_native[honest_v_start..honest_v_end],
            "acceptance case: committed V (quotient and residue) must differ after shift"
        );
        assert_ne!(
            shifted_native[honest_v_end..honest_clear_end],
            honest_native[honest_v_end..honest_clear_end],
            "acceptance case: clear quotients V_2 must differ after residue shift by q"
        );
    }

    // 8. l = 17 refused by both native draw and clear-quotient admission.
    {
        let mut ch = dovetail_proof::transcript::new_prover_channel(b"l17", &[]).expect("ch");
        assert!(draw_native_for::<P, _>(1_usize << 17, &mut *ch).is_err());
        assert!(ClearQuotients::default().admit(17).is_err());
    }
}
