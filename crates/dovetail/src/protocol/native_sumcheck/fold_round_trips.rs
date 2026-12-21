use super::*;

pub(super) fn check_prepared_terminals<P: ParamSet, const K: usize, const CELLS: usize>() {
    use dovetail_mldsa::{hoisted::ExpandedVerifyingKey, scheme::keygen_internal};
    use dovetail_mldsa_arith::quotient_native::{expand_packed_keys_batch, pack_transformed_key};

    let batch = RectangularBatch::new::<P>();
    let set = P::SET;
    let public: Vec<_> = (1..=3)
        .map(|tag| keygen_internal(set, &[tag; 32]).0)
        .collect();
    let bytes: Vec<&[u8]> = public.iter().map(AsRef::as_ref).collect();
    let stride = packed_key_bytes(set);
    let mut packed = vec![0; bytes.len() * stride];
    expand_packed_keys_batch(set, &bytes, &mut packed).expect("three prepared keys");
    assert_eq!(batch.low_point.len(), P::CELL_VARIABLES);
    let low = equality_table(&batch.low_point);
    let shared = prepared_key_vectors::<P>(&batch.lambda, &low).expect("full low point");
    let slots = monomial_slots();
    let projections: Vec<_> = low
        .as_chunks::<RING_DEGREE>()
        .0
        .iter()
        .map(|b| project_slots(b, &slots))
        .collect();
    let lam_low = batch
        .lambda
        .iter()
        .zip(&low)
        .fold(Ext6::ZERO, |sum, (&l, &w)| sum + l * w);
    for rec in [1, 3] {
        let owner = batch.owners[rec];
        let expanded = ExpandedVerifyingKey::new(set, bytes[owner]).expect("bounded key");
        let mut one = vec![0; stride];
        pack_transformed_key(expanded.transformed_key(), &mut one);
        assert_eq!(&packed[owner * stride..][..stride], one.as_slice());
        let dots = shared
            .eval_transformed(expanded.transformed_key())
            .expect("selected key");
        let fresh = shared.eval_key(bytes[owner]).expect("packed public key");
        assert_eq!(fresh, dots);
        let top = Ext6::from_base(u32::try_from(rec).expect("grid index below four"));
        let built = batch.run::<P, K, CELLS>(top, Ext6::ZERO, &packed);
        let scale = Ext6::ONE - Ext6::from_base(3);
        let factors = [scale * dots[0], -scale * lam_low, -scale * dots[1]];
        assert_eq!(built.diagnostics.factors, factors);
        let mut z = Ext6::ZERO;
        let mut y = Ext6::ZERO;
        for (b, &v) in projections.iter().take(set.params().l()).enumerate() {
            let tag = u32::try_from((rec + 1) * (b + 1)).expect("tag at most 28");
            z = z + v.mul_base(tag);
        }
        for (a, &v) in projections.iter().take(set.params().k()).enumerate() {
            let tag = u32::try_from((rec + 2) * (a + 1)).expect("tag at most 40");
            y = y - v.mul_base(tag);
        }
        assert_eq!(built.terminal, [z, y, projections[0]]);
        let mut record_weights = vec![Ext6::ZERO; batch.owners.len()];
        record_weights[rec] = Ext6::ONE;
        assert_eq!(built.record_weights, record_weights);
        let mut native = built;
        let finish = |native: &NativeRoundOutput| {
            let pass = KeyPass::<P>::new();
            pass.run_in_order(native, &bytes, &batch.owners);
            pass.finish()
        };
        let weights = wide_record_weights(native.r_top, &native.r_tail);
        assert_eq!(weights, native.record_weights);
        assert_eq!(batched_target(native.terminal, native.pair), native.target);
        assert_eq!(finish(&native), Ok(()));
        let built_claim = native.last_claim;
        native.last_claim = native.last_claim + Ext6::ONE;
        assert_eq!(finish(&native), Err(false));
        native.last_claim = built_claim;
        native.r_low.clear();
        assert_eq!(finish(&native), Err(false));
    }
}

pub(super) fn check_draw_live_rows<P: ParamSet>() {
    use dovetail_proof::transcript::{new_prover_channel, new_verifier_channel};

    let domain = b"test/native-prepared";
    let label = native_draw_label(P::SET);
    for log in [2_u32, MAX_RECORD_VARIABLES] {
        let records = 1_usize << log;
        let tail = usize::try_from(log - 2).expect("at most fourteen tail variables");
        let live = P::SET.params().k() * RING_DEGREE;
        let blocks = (DEGREE * (live + tail)).div_ceil(RING_DEGREE) + 2;
        let mut expected = new_prover_channel(domain, &[]).expect("reference channel");
        let mut payload = Vec::new();
        let count = u64::try_from(records).expect("at most 65536 records");
        let requests = u32::try_from(blocks).expect("at most 51 squeezes");
        payload.extend_from_slice(&count.to_le_bytes());
        payload.extend_from_slice(&4_u32.to_le_bytes());
        payload.extend_from_slice(&requests.to_le_bytes());
        payload.extend_from_slice(&768_u32.to_le_bytes());
        absorb_event(&mut *expected, label, &payload).expect("public draw geometry");
        let mut calls = 0_u32;
        let elements = sample_elements(live + tail, |buf| {
            *buf = challenge_block(&mut *expected, native_site(0, calls))?;
            calls += 1;
            Ok::<(), AkitaError>(())
        })
        .expect("reference draw");
        assert_eq!(calls, requests);
        let probe = || native_site(1, 0);
        let next: [u8; 96] = challenge_block(&mut *expected, probe()).expect("reference probe");

        let mut prover = new_prover_channel(domain, &[]).expect("draw prover");
        let draws = draw_native_for::<P, _>(records, &mut *prover).expect("prover draw");
        assert_eq!(draws.rho_tail, elements[..tail]);
        assert_eq!(draws.lambda, elements[tail..]);
        let p_next: [u8; 96] = challenge_block(&mut *prover, probe()).expect("prover probe");
        assert_eq!(p_next, next);
        let mut verifier =
            new_verifier_channel(domain, &[], prover.narg_string()).expect("draw verifier");
        let replay = draw_native_for::<P, _>(records, &mut *verifier).expect("verifier draw");
        assert_eq!(replay.rho_tail, draws.rho_tail);
        assert_eq!(replay.lambda, draws.lambda);
        let v_next: [u8; 96] = challenge_block(&mut *verifier, probe()).expect("replay probe");
        assert_eq!(v_next, next);
        verifier.check_eof().expect("draw consumed");
    }
}

pub(super) fn check_signed_claim<P: ParamSet, const K: usize, const CELLS: usize, const G: i32>() {
    use dovetail_mldsa::scheme::keygen_internal;
    use dovetail_mldsa_arith::quotient_native::expand_packed_keys_batch;

    let batch = RectangularBatch::new::<P>();
    let set = P::SET;
    let keys: Vec<_> = (1..=3)
        .map(|tag| keygen_internal(set, &[tag; 32]))
        .collect();
    let witness = signed_native_witness::<P, G>(batch.owners.iter().map(|&owner| {
        let (pk, sk) = &keys[owner];
        (pk.as_slice(), sk.as_slice())
    }));
    let public: Vec<_> = keys.iter().map(|(pk, _)| pk.as_slice()).collect();
    let mut packed = vec![0; public.len() * packed_key_bytes(set)];
    expand_packed_keys_batch(set, &public, &mut packed).expect("three selected keys");
    let tail = [Ext6::reduced([2, 3, 4, 5, 6, 7])];
    for (records, r_tail) in [(4, &tail[..0]), (8, tail.as_slice())] {
        let owners = &batch.owners[..records];
        let native = run_prepared::<P, K, CELLS>(PreparedInput {
            record_keys: owners,
            witness: witness.as_ref(),
            draws: NativeDraws {
                rho_tail: vec![Ext6::from_base(3); r_tail.len()],
                lambda: batch.lambda.clone(),
            },
            r_top: Ext6::from_base(5),
            point: [r_tail, &batch.low_point].concat(),
            packed_keys: packed.clone(),
            pair: batch.pair,
        })
        .expect("prepared signed witness");
        assert_eq!(native.r_tail, r_tail);
        assert_eq!(native.r_low, batch.low_point);
        let [wz, wy, wc] = native.diagnostics.factors;
        let [z, y, c] = native.terminal;
        assert_ne!(native.last_claim, Ext6::ZERO);
        assert_eq!(native.last_claim, wz * z + wy * y + wc * c);
        let pass = KeyPass::<P>::new();
        pass.run_in_order(&native, &public, owners);
        assert_eq!(pass.finish(), Ok(()));
    }
}

pub(super) fn check_signed_replay<P: ParamSet, const K: usize, const CELLS: usize, const G: i32>() {
    use crate::protocol::arithmetic_stage::{
        compute_slices_for, finish_verify_arithmetic_for, prove_arithmetic_for,
        verify_arithmetic_rounds_for, ArithmeticFault,
    };
    use dovetail_mldsa::scheme::keygen_internal;
    use dovetail_mldsa_arith::quotient_bridge::{clear_quotients, combined, factor_lifts};
    use dovetail_proof::work::bind_schedule;
    use jolt_field::One;

    let owners = RECTANGULAR_OWNERS;
    let n = owners.len();
    let keys: Vec<_> = (1..=3)
        .map(|tag| keygen_internal(P::SET, &[tag; 32]))
        .collect();
    let key_bytes: Vec<_> = keys.iter().map(|(pk, _)| pk.as_slice()).collect();
    let distinct: Vec<_> = key_bytes.iter().copied().map(RecordKey::Own).collect();
    let rows = signed_native_witness::<P, G>(owners.iter().map(|&owner| {
        let (pk, sk) = &keys[owner];
        (pk.as_slice(), sk.as_slice())
    }));
    let mut p = new_prover_channel(DOMAIN, &[]).expect("prover");
    bind_schedule(&mut *p).expect("schedule");
    let native = prove_raw_native_sumcheck::<P, K, CELLS>(
        &mut p,
        n,
        &distinct,
        &owners,
        &rows.as_ref(),
        NativeFault::None,
    )
    .expect("native prover");
    let columns = native.column_weights_for::<P>();
    let arithmetic = rows.as_ref();
    let (q, v, _) = compute_slices_for::<P, CELLS, G>(
        &columns,
        n,
        &arithmetic,
        crate::protocol::prover::NoHooks,
    )
    .expect("V slices");
    let mut sums = [0_i128; DEGREE];
    for (&weight, row) in native.record_weights.iter().zip(v.as_chunks::<DEGREE>().0) {
        let term = combined(&factor_lifts(weight), row);
        for (sum, addend) in sums.iter_mut().zip(term) {
            *sum += i128::from(addend);
        }
    }
    let clear = ClearQuotients(clear_quotients(&sums, native.target).expect("exact division"));
    send_for::<P>(clear, &mut p, false).expect("clear quotients");
    let sent = prove_arithmetic_for::<P, CELLS, 6, 8, 4>(
        &mut p,
        n,
        &columns,
        &arithmetic,
        &q,
        &v,
        ArithmeticFault::None,
    )
    .expect("arithmetic prover");

    let mut verifier = new_verifier_channel(DOMAIN, &[], p.narg_string()).expect("verifier");
    bind_schedule(&mut *verifier).expect("schedule");
    let replay = verify_native_rounds_for::<P>(&mut verifier, n).expect("native replay");
    verify_native_terminal_with_slices::<P>(&replay, &key_bytes, &owners).expect("keys");
    assert_eq!(native.target, replay.target);
    assert_eq!(
        receive_clear_for::<P>(&mut verifier, n.ilog2()).expect("clear replay"),
        clear
    );
    let public = replay.column_weights_for::<P>();
    let pending =
        verify_arithmetic_rounds_for::<P, 4>(&mut verifier, n, &public).expect("arithmetic replay");
    finish_verify_arithmetic_for::<P, 4>(&pending, &public).expect("arithmetic terminal");
    verifier.check_eof().expect("all messages consumed");
    assert_eq!(sent.shared.f1_leaves, pending.output.f1_leaves);
    assert_eq!(sent.shared.f2_leaves, pending.output.f2_leaves);
    let mut tampered = p.narg_string().to_vec();
    let last = tampered.len() - 16;
    let high = sent.shared.f2_leaves[3] + dovetail_proof::field::Ext2::one();
    tampered[last..].copy_from_slice(&dovetail_proof::field::encode_ext2(high));
    let mut verifier = new_verifier_channel(DOMAIN, &[], &tampered).expect("verifier");
    bind_schedule(&mut *verifier).expect("schedule");
    let replay = verify_native_rounds_for::<P>(&mut verifier, n).expect("native replay");
    verify_native_terminal_with_slices::<P>(&replay, &key_bytes, &owners).expect("keys");
    receive_clear_for::<P>(&mut verifier, n.ilog2()).expect("clear replay");
    let public = replay.column_weights_for::<P>();
    let changed =
        verify_arithmetic_rounds_for::<P, 4>(&mut verifier, n, &public).expect("canonical leaf");
    verifier.check_eof().expect("all messages consumed");
    assert!(finish_verify_arithmetic_for::<P, 4>(&changed, &public).is_err());

    let mut malformed = p.narg_string().to_vec();
    malformed[..3].fill(0xff);
    let mut verifier = new_verifier_channel(DOMAIN, &[], &malformed).expect("verifier");
    bind_schedule(&mut *verifier).expect("schedule");
    assert!(verify_native_rounds_for::<P>(&mut verifier, n).is_err());

    // Use A[4,1] in place of A[1,4] for just one key. Let the faulty prover
    // serialize its transcript and check it against the original public keys.
    let mut packed = pack_keys::<P>(&distinct).expect("packed keys");
    let dst = (P::L + 4) * PACKED_POLY_BYTES;
    let src = (4 * P::L + 1) * PACKED_POLY_BYTES;
    assert_ne!(
        &packed[dst..dst + PACKED_POLY_BYTES],
        &packed[src..src + PACKED_POLY_BYTES]
    );
    packed.copy_within(src..src + PACKED_POLY_BYTES, dst);
    let mut p = new_prover_channel(DOMAIN, &[]).expect("faulty prover");
    bind_schedule(&mut *p).expect("schedule");
    let draws = draw_native_for::<P, _>(n, &mut *p).expect("native draws");
    run_native_rounds::<P, K, CELLS>(
        &mut p,
        &owners,
        &rows.as_ref(),
        draws,
        packed,
        NativeFault::AllowUnsatisfied,
        None,
    )
    .expect("serialize swapped entry");
    let mut verifier = new_verifier_channel(DOMAIN, &[], p.narg_string()).expect("verifier");
    bind_schedule(&mut *verifier).expect("schedule");
    let replay = verify_native_rounds_for::<P>(&mut verifier, n).expect("well-formed rounds");
    verifier.check_eof().expect("all messages consumed");
    assert_eq!(
        verify_native_terminal_with_slices::<P>(&replay, &key_bytes, &owners),
        Err(false)
    );

    let mut boundary = rows;
    let last = P::L * RING_DEGREE - 1;
    boundary.z[last] = -P::Z_SHIFT_I32;
    boundary
        .as_ref()
        .validate::<P>(n)
        .expect("negative endpoint");
    boundary.z[last] -= 1;
    assert!(boundary.as_ref().validate::<P>(n).is_err());
}
