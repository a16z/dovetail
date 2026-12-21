use super::super::*;
use dovetail_types::labels::{bit_test_header_label, projection_seed_label};

// Replay the commitment to count one-byte winners independently of the prover,
// then check the honest two-byte proof and all three mutation offsets.
pub(super) fn check_two_byte_seed<P: super::super::tests::Boundary<N>, const N: usize>() {
    use super::super::tests::{
        boundary_points, boundary_targets, boundary_words, verify_fixture, BOUNDARY_RECORDS,
    };
    use dovetail_proof::transcript::{new_prover_channel, new_verifier_channel};

    let layout = &P::LAYOUT;
    let records = BOUNDARY_RECORDS;
    let log_n = layout.log_n(records.ilog2() as usize);
    let words = boundary_words::<P, N>();
    let targets = boundary_targets::<P>(&words);
    let points = boundary_points::<P>();
    let record_weights = vec![Ext6::ZERO; records];
    let residue = ResidueTieInput {
        record_weights: &record_weights,
        target: Ext6::ZERO,
        clear: ClearQuotients([0; DEGREE]),
    };
    let mut prover = new_prover_channel(b"projection-mixed-offsets", &[]).unwrap();
    let receive = P::commit(&mut prover, &words);

    let bit_test_base_off = prover.narg_string().len();
    let g_prefix = prover.narg_string().to_vec();
    let params = Parameters::new(log_n).unwrap();
    let mut header = Vec::with_capacity(24);
    header.extend_from_slice(&(records as u64).to_le_bytes());
    header.extend_from_slice(&(log_n as u32).to_le_bytes());
    header.extend_from_slice(&(layout.live_slices as u32).to_le_bytes());
    header.extend_from_slice(&(P::TOTAL_CLAIMS as u32).to_le_bytes());
    header.extend_from_slice(&params.encode());

    let mut one_byte_hits = 0_usize;
    for candidate in 0_u8..=127 {
        let mut probe_proof = g_prefix.clone();
        probe_proof.push(candidate);
        let mut probe =
            new_verifier_channel(b"projection-mixed-offsets", &[], &probe_proof).unwrap();
        receive(&mut probe).unwrap();
        absorb_event(&mut probe, bit_test_header_label(P::SET), &header).unwrap();
        absorb_event(&mut probe, projection_seed_label(P::SET), &[]).unwrap();
        bind_draw_list(
            &mut probe,
            [
                (bit_test_site(0, 0), DRAW_KIND_EXTENSION),
                (bit_test_site(0, 1), DRAW_KIND_EXTENSION),
            ],
        )
        .unwrap();
        if probe.check_grind(WorkClass::ProjectionSeed.bits()).is_ok() {
            one_byte_hits += 1;
        }
    }
    assert!(one_byte_hits > 0);

    with_forced_cap_failures(one_byte_hits, || {
        prove_bit_test_for::<P, N>(
            &mut prover,
            records,
            words,
            &points,
            &targets,
            &record_weights,
            &[Ext2::zero(); DEGREE],
            BitTestFault::default(),
        )
        .unwrap();
    });
    let proof = prover.narg_string();
    assert!(
        proof[bit_test_base_off] >= 128 && proof[bit_test_base_off + 1] == 1,
        "expected canonical two-byte seed nonce after skipping {one_byte_hits} one-byte hits"
    );
    record_bit_test_offsets(bit_test_base_off, proof, log_n);
    let [proj_off, round_off, term_off] = last_bit_test_offsets();

    let verify_bytes = |stream: &[u8]| {
        verify_fixture::<P, N>(
            b"projection-mixed-offsets",
            stream,
            &receive,
            &points,
            &targets,
            &residue,
        )
    };
    verify_bytes(proof).expect("honest two-byte seed proof must verify");

    for end in [round_off, term_off, proof.len() - 1] {
        assert!(verify_bytes(&proof[..end]).is_err(), "truncated at {end}");
        assert_eq!(last_bit_test_substage(), "verify_bit_test_decode");
    }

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
        let mut forged = proof.to_vec();
        forged[off] ^= 1;
        assert!(
            matches!(verify_bytes(&forged), Err(AkitaError::InvalidProof)),
            "two-byte seed {label} mutation at offset {off} must be refused"
        );
        assert!(
            allowed_stages.contains(&last_bit_test_substage()),
            "two-byte seed {label} failed at unexpected substage {}",
            last_bit_test_substage()
        );
    }
}
