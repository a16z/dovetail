use super::*;

/// Second sampler squeeze block (`slot >= 128`, across the sampler cut in `H`)
/// and 24th sampler tail slice (`slot = 256`, `off_sampler + 23`) at ML-DSA-65
/// and ML-DSA-87: applying the same draw-byte and column-bit defect kinds at
/// slots 128 and 256 is refused by the same checks as slot 0.
#[test]
fn protocol_second_squeeze_block_sampler_faults_refused() {
    let (statement, sigs) = generate_real_batch(256, 4);
    let slices = sig_slices(&sigs);
    let honest =
        prove_inner(&statement, &slices, None, ProverAttack::Honest).expect("honest prove");
    verify(&statement, &honest).expect("honest proof accepted");

    // Slot 128 is the first byte of the second squeeze block (across the sampler cut);
    // slot 256 is both in the second squeeze block and in the 24th sampler tail slice.
    assert_eq!(
        P::ROSTER.sampler_cell(0, 256),
        (P::LAYOUT.off_sampler + 23, 0)
    );

    for slot in [128_usize, 256_usize] {
        // 1. Consistent draw-byte mutation in H and sampler columns -> `hash_and_bridge`,
        //    accepted under `with_skip_bridge_parity`.
        let forged_draw = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::FalseSamplerDrawByteFromSlot(slot),
        )
        .unwrap_or_else(|e| panic!("slot={slot} draw byte proves: {e:?}"));
        assert_ne!(
            forged_draw, honest,
            "slot={slot} draw byte must alter proof"
        );
        assert_eq!(
            verify(&statement, &forged_draw).unwrap_err(),
            Error::InvalidProof,
            "slot={slot} draw byte must be refused"
        );
        assert_eq!(last_fail_stage(), "hash_and_bridge", "slot={slot}");
        with_skip_bridge_parity(|| {
            verify(&statement, &forged_draw).unwrap_or_else(|e| {
                panic!("slot={slot} draw byte must pass when bridge parity is skipped: {e:?}")
            });
        });

        // 2. Sampler-only draw-byte mutation (H honest) -> `verify_bit_test_terminal`
        //    (F4 mismatch against the second squeeze block in H), accepted under
        //    `SkipTerminalEq`.
        let forged_mismatch = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::FalseSamplerDrawByteMismatchHFromSlot(slot),
        )
        .unwrap_or_else(|e| panic!("slot={slot} mismatch-H proves: {e:?}"));
        assert_ne!(
            forged_mismatch, honest,
            "slot={slot} mismatch-H must alter proof"
        );
        assert_eq!(
            verify(&statement, &forged_mismatch).unwrap_err(),
            Error::InvalidProof,
            "slot={slot} mismatch-H must be refused"
        );
        assert_eq!(last_fail_stage(), "verify_bit_test_terminal", "slot={slot}");
        with_bit_test_verify_mutation(BitTestVerifyMutation::SkipTerminalEq, || {
            verify(&statement, &forged_mismatch).unwrap_or_else(|e| {
                panic!("slot={slot} mismatch-H must pass when bit test terminal is skipped: {e:?}")
            });
        });

        // 3. Committed COL_ACCEPT flip -> `verify_sampler`.
        let forged_col = prove_inner(
            &statement,
            &slices,
            None,
            ProverAttack::FalseSamplerColumnCommittedAtSlot(slot),
        )
        .unwrap_or_else(|e| panic!("slot={slot} committed accept flip proves: {e:?}"));
        assert_ne!(
            forged_col, honest,
            "slot={slot} committed accept flip must alter proof"
        );
        assert_eq!(
            verify(&statement, &forged_col).unwrap_err(),
            Error::InvalidProof,
            "slot={slot} committed accept flip must be refused"
        );
        assert_eq!(last_fail_stage(), "verify_sampler", "slot={slot}");
    }

    // 4. Post-commit single-bit flips in the second squeeze block (draw byte at slot 128)
    //    and in the 24th sampler tail slice (column 0 at slot 256) -> `verify_bit_test_terminal`.
    for (name, attack) in [
        (
            "draw_byte_slot_128",
            ProverAttack::FlipDrawByteBitAtSlot(128),
        ),
        (
            "sampler_col_slot_256",
            ProverAttack::FlipSamplerColumnBitAtSlot(256),
        ),
    ] {
        let forged = prove_inner(&statement, &slices, None, attack)
            .unwrap_or_else(|e| panic!("{name} proves: {e:?}"));
        assert_ne!(forged, honest, "{name} must alter proof");
        assert_eq!(
            verify(&statement, &forged).unwrap_err(),
            Error::InvalidProof,
            "{name} must be refused"
        );
        assert_eq!(last_fail_stage(), "verify_bit_test_terminal", "{name}");
    }
}
