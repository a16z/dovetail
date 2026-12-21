use super::*;

pub(super) fn front_before_key_pass() {
    let (statement, sigs) = generate_real_batch(256, 8);
    let slices = sig_slices(&sigs);
    let control = prove(&statement, &slices).expect("honest proof");
    let (v_start, _, _) = last_v_and_clear_offsets();
    let bad_v = flip_native_stream_byte(&control, 256, v_start + 3);
    let forged = prove_inner(&statement, &slices, None, ProverAttack::FalseHighPartW1Bit)
        .expect("committed false w1 proves");
    let refused_key = NativeVerifyMutations {
        force_key_err: true,
        ..NativeVerifyMutations::default()
    };
    let kept = VerifierSetup::new(256).expect("kept setup");
    for (workers, with_kept) in [1, 2, 4, 8]
        .into_iter()
        .flat_map(|workers| [(workers, false), (workers, true)])
    {
        let answer = |statement: &Statement, proof: &[u8]| {
            if with_kept {
                verify_admitting_with_setup(&kept, statement, proof)
            } else {
                verify_admitting(statement, proof)
            }
        };
        on_pool(workers, || {
            answer(&statement, &control).unwrap_or_else(|e| {
                panic!("workers={workers}, kept={with_kept}: honest control: {e:?}")
            });
            assert_eq!(
                answer(&statement, &bad_v).unwrap_err(),
                Refusal::Other(Error::TrailingBytes),
                "workers={workers}, kept={with_kept}: bad V alone"
            );
            assert_eq!(last_fail_stage(), "receive_v");
            with_native_mutations(refused_key, || {
                assert_eq!(
                    answer(&statement, &control).unwrap_err(),
                    Refusal::Key,
                    "workers={workers}, kept={with_kept}: the pass alone"
                );
                assert_eq!(last_fail_stage(), "verify_native_keys");
                // Hash fails before dispatch. V fails after the launch callback.
                assert_eq!(
                    answer(&statement, &bad_v).unwrap_err(),
                    Refusal::Other(Error::TrailingBytes)
                );
                assert_eq!(last_fail_stage(), "receive_v");
            });
            with_skip_bridge_parity(|| {
                with_skip_arithmetic_terminal(|| {
                    assert_eq!(
                        answer(&statement, &forged).unwrap_err(),
                        Refusal::Other(Error::InvalidProof),
                        "workers={workers}, kept={with_kept}: the pass alone, forged proof"
                    );
                    assert_eq!(last_fail_stage(), "verify_native_terminal");
                });
            });

            assert_eq!(
                answer(&statement, &forged).unwrap_err(),
                Refusal::Other(Error::InvalidProof),
                "workers={workers}, kept={with_kept}: front and terminal"
            );
            assert_eq!(last_fail_stage(), "hash_and_bridge");
            with_native_mutations(refused_key, || {
                assert_eq!(
                    answer(&statement, &forged).unwrap_err(),
                    Refusal::Other(Error::InvalidProof),
                    "workers={workers}, kept={with_kept}: front and refused key"
                );
                assert_eq!(last_fail_stage(), "hash_and_bridge");
            });
        });
    }
}

pub(super) fn key_pass_before_opening() {
    let (statement, sigs) = generate_real_batch(256, 8);
    let slices = sig_slices(&sigs);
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
    let refused_key = NativeVerifyMutations {
        force_key_err: true,
        ..NativeVerifyMutations::default()
    };
    let kept = VerifierSetup::new(256).expect("kept setup");
    for (workers, with_kept) in [1, 4]
        .into_iter()
        .flat_map(|workers| [(workers, false), (workers, true)])
    {
        let answer = |statement: &Statement, proof: &[u8]| {
            if with_kept {
                verify_admitting_with_setup(&kept, statement, proof)
            } else {
                verify_admitting(statement, proof)
            }
        };
        on_pool(workers, || {
            assert_eq!(
                answer(&statement, &forged).unwrap_err(),
                Refusal::Other(Error::InvalidProof),
                "workers={workers}, kept={with_kept}: the opening alone"
            );
            assert_eq!(last_fail_stage(), "verify_opening");
            with_native_mutations(refused_key, || {
                assert_eq!(
                    answer(&statement, &forged).unwrap_err(),
                    Refusal::Key,
                    "workers={workers}, kept={with_kept}: refused key and opening"
                );
                assert_eq!(last_fail_stage(), "verify_native_keys");
            });
        });
    }
}

#[allow(
    clippy::type_complexity,
    reason = "the type is written out once where it is used"
)]
pub(super) fn compare_kept_and_fresh_setup() {
    for records in [256_usize, 1024] {
        let (statement, sigs) = generate_real_batch(records, 4);
        let slices = sig_slices(&sigs);
        let control = prove(&statement, &slices).expect("honest proof");
        let (other_statement, _) = generate_real_batch(records, 5);
        let attack = |fault: ProverAttack| {
            prove_inner(&statement, &slices, None, fault).expect("the prover completes")
        };
        let hash_forged = attack(ProverAttack::FlipHashSourceBitCommitted);
        let bridge_forged = attack(ProverAttack::Hash(HashFault::TamperBridgeLimb0));
        let opening_forged = attack(ProverAttack::CommitFlippedBitInG {
            idx: 17,
            flip: true,
        });
        // Refused by the per-key pass and by nothing in front of it.
        let key_pass_forged = attack(ProverAttack::FalseZCoefficient);
        let mut truncated = control.clone();
        truncated.truncate(control.len() - 1);

        let invalid = Err(Refusal::Other(Error::InvalidProof));
        let rows: [(&str, &Statement, &[u8], Result<usize, Refusal>, &str); 7] = [
            ("honest", &statement, &control, Ok(records), ""),
            (
                "other statement",
                &other_statement,
                &control,
                Err(Refusal::Other(Error::StatementMismatch)),
                "envelope_bind",
            ),
            (
                "hash source bit",
                &statement,
                &hash_forged,
                invalid,
                "hash_and_bridge",
            ),
            (
                "truncated envelope",
                &statement,
                &truncated,
                Err(Refusal::Other(Error::Truncated)),
                "envelope_decode",
            ),
            (
                "bridge limb",
                &statement,
                &bridge_forged,
                invalid,
                "verify_bit_test_terminal",
            ),
            (
                "committed bit",
                &statement,
                &opening_forged,
                invalid,
                "verify_opening",
            ),
            (
                "false z coefficient",
                &statement,
                &key_pass_forged,
                invalid,
                "verify_native_terminal",
            ),
        ];
        let kept = VerifierSetup::new(records).expect("kept setup");
        for workers in [1, 14] {
            // Only the fresh setup path accepts a key override.
            if records == 256 {
                assert_eq!(
                    verdict_on_pool(workers, &statement, &control, Some(3)),
                    (Err(Refusal::Key), ""),
                    "malformed key, workers={workers}"
                );
            }
            for (name, statement, proof, answer, stage) in rows {
                assert_eq!(
                    verdict_on_pool(workers, statement, proof, None),
                    (answer, stage),
                    "records={records}, {name}, workers={workers}: setup built in the verify"
                );
                let with_kept = on_pool(workers, || {
                    let answer = verify_admitting_with_setup(&kept, statement, proof)
                        .map(|report| report.records());
                    (answer, last_fail_stage())
                });
                assert_eq!(
                    with_kept,
                    (answer, stage),
                    "records={records}, {name}, workers={workers}: kept setup"
                );
            }
        }
    }
}
