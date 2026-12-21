use super::reference::{
    assert_prover_matches_reference, build_signed_witness, prove_native_sumcheck_reference,
};
use super::*;
use crate::input::RecordRowsFor;
use crate::statement::{PublicRecordFor, StatementFor};
use dovetail_mldsa_arith::quotient_bridge::quotient_bound;
use dovetail_verifier::native as production;

fn eval_poly(coeffs: &[Ext6], x: Ext6) -> Ext6 {
    let mut acc = Ext6::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

#[test]
fn wide_lagrange_interpolation_matches_direct_evaluation_including_grid() {
    let mut rng = Lcg(0xA4E1_E202_6121_1001);
    // 1. Random degree-(M-1) polynomial evaluated via `lagrange_grid`.
    for _ in 0..16 {
        let coeffs: [Ext6; WIDE_FOLD] = core::array::from_fn(|_| rng.ext6());
        let grid_vals: [Ext6; WIDE_FOLD] =
            core::array::from_fn(|m| eval_poly(&coeffs, Ext6::from_base(m as u32)));

        // Check on the grid D_M, on off-grid points {M..2M-2}, and on 32 random Ext6 points.
        let mut points = Vec::with_capacity(2 * WIDE_FOLD - 1 + 32);
        for j in 0..(2 * WIDE_FOLD - 1) {
            points.push(Ext6::from_base(j as u32));
        }
        for _ in 0..32 {
            points.push(rng.ext6());
        }
        for &r in &points {
            let lag = lagrange_grid(r);
            let mut sum_w = Ext6::ZERO;
            let mut interp = Ext6::ZERO;
            for m in 0..WIDE_FOLD {
                sum_w = sum_w + lag[m];
                interp = interp + lag[m] * grid_vals[m];
            }
            assert_eq!(sum_w, Ext6::ONE, "Lagrange weights must partition unity");
            assert_eq!(interp, eval_poly(&coeffs, r));
        }
        // Check exact Kronecker delta on the grid and exact OFF_GRID_MOD_Q off the grid.
        for m in 0..WIDE_FOLD {
            let lag = lagrange_grid(Ext6::from_base(m as u32));
            for j in 0..WIDE_FOLD {
                assert_eq!(lag[j], if j == m { Ext6::ONE } else { Ext6::ZERO });
            }
        }
        for i in 0..WIDE_EVALS {
            let lag = lagrange_grid(Ext6::from_base((WIDE_FOLD + i) as u32));
            for m in 0..WIDE_FOLD {
                assert_eq!(lag[m], Ext6::from_base(OFF_GRID_MOD_Q[i][m]));
            }
        }
    }

    // 2. Random degree-(2M-2) polynomial vanishing on D_M: g(X) = Z_{D_M}(X) * h(X).
    for _ in 0..16 {
        let h_coeffs: [Ext6; WIDE_EVALS] = core::array::from_fn(|_| rng.ext6());
        let eval_true = |x: Ext6| -> Ext6 {
            let mut z = Ext6::ONE;
            for m in 0..WIDE_FOLD {
                z = z * (x - Ext6::from_base(m as u32));
            }
            z * eval_poly(&h_coeffs, x)
        };
        let off_evals: [Ext6; WIDE_EVALS] =
            core::array::from_fn(|i| eval_true(Ext6::from_base((WIDE_FOLD + i) as u32)));

        // Grid points must evaluate to ZERO; off-grid points to off_evals; random points to eval_true.
        for m in 0..WIDE_FOLD {
            assert_eq!(
                eval_wide_round(&off_evals, Ext6::from_base(m as u32)),
                Ext6::ZERO
            );
        }
        for i in 0..WIDE_EVALS {
            assert_eq!(
                eval_wide_round(&off_evals, Ext6::from_base((WIDE_FOLD + i) as u32)),
                off_evals[i]
            );
        }
        for _ in 0..64 {
            let r = rng.ext6();
            assert_eq!(eval_wide_round(&off_evals, r), eval_true(r));
        }
    }
}

#[allow(clippy::implicit_clone, reason = "the copy of the bytes is intended")]
fn build_batch(records: usize, distinct_keys: usize) -> (StatementFor<MlDsa44>, Vec<Vec<u8>>) {
    let pairs: Vec<(Vec<u8>, Vec<u8>)> = (0..distinct_keys)
        .map(|k| {
            let mut seed = [0_u8; 32];
            seed[..8].copy_from_slice(&(k as u64 + 901).to_le_bytes());
            let (pk, sk) = keygen_internal(PARAMETER_SET, &seed);
            (pk.to_vec(), sk.to_vec())
        })
        .collect();
    let mut recs = Vec::with_capacity(records);
    let mut sigs = Vec::with_capacity(records);
    for i in 0..records {
        let ki = i % distinct_keys;
        let msg = format!("native-sc/{records}/{i}").into_bytes();
        let mut rnd = [0_u8; 32];
        rnd[..8].copy_from_slice(&(i as u64 + 31).to_le_bytes());
        let sig = sign(PARAMETER_SET, &pairs[ki].1, &msg, b"", &rnd).expect("sign");
        recs.push(PublicRecordFor::<MlDsa44>::new(&pairs[ki].0, &msg).expect("rec"));
        sigs.push(sig.to_vec());
    }
    (StatementFor::<MlDsa44>::new(recs).expect("stmt"), sigs)
}

fn run_dense_reference_check(records: usize, distinct: usize) {
    let batch_records = records.max(256);
    let (stmt, sigs) = build_batch(batch_records, distinct);
    let sig_refs: Vec<&[u8]> = sigs.iter().map(Vec::as_slice).collect();
    let key_slices: Vec<&[u8]> = stmt
        .records()
        .iter()
        .map(|r| r.public_key().as_slice())
        .collect();
    let lane = LaneProfile::new(PARAMETER_SET, batch_records).expect("lane");
    let messages: Vec<_> = stmt
        .records()
        .iter()
        .map(dovetail_types::PublicRecordFor::message)
        .collect();
    let pass =
        RecordRowsFor::<MlDsa44>::write_slices(&messages, &sig_refs, lane, &key_slices, None)
            .expect("record pass");
    let rows = pass.rows.expect("rows");
    let (batch, ()) = rows
        .prepare_protocol_with(pass.keys.tables(), |batch, _sampler| Ok(batch), |_| Ok(()))
        .expect("batch");
    let qw = batch.quotient_witness();
    let witness = NativeWitness {
        z: &qw.response[..records * CELLS_PER_RECORD],
        low: &qw.low[..records * CELLS_PER_RECORD],
        sign: &qw.sign[..records * CELLS_PER_RECORD],
        step: &qw.step[..records * CELLS_PER_RECORD],
        wrap: &qw.wrap[..records * CELLS_PER_RECORD],
        high: &qw.high[..records * CELLS_PER_RECORD],
        challenge: &qw.challenge[..records * RING_DEGREE],
    };
    let p_owners = &pass.keys.records()[..records];

    let mut p_chan = new_prover_channel(DOMAIN, &[]).expect("prover chan");
    let p_out =
        prove_native_sumcheck_for::<MlDsa44, { MlDsa44::K }, { MlDsa44::CELLS_PER_RECORD }>(
            &mut p_chan,
            pass.packed_keys.expect("small key batch"),
            p_owners,
            &witness,
            NativeFault::None,
        )
        .expect("prove native");
    let stream = p_chan.narg_string().to_vec();
    if distinct == batch_records {
        let mut reference = new_prover_channel(DOMAIN, &[]).expect("reference channel");
        prove_native_sumcheck_reference(
            &mut reference,
            records,
            &pass.keys.distinct(),
            p_owners,
            &witness,
            false,
        )
        .expect("unpacked reference");
        assert_eq!(stream, reference.narg_string().to_vec());
    }

    let mut v_chan = new_verifier_channel(DOMAIN, &[], &stream).expect("v chan");
    let v_out = verify_native_rounds_for::<MlDsa44>(&mut v_chan, records).expect("verify rounds");
    v_chan.check_eof().expect("eof");
    assert_eq!(p_out.r_top, v_out.r_top);
    assert_eq!(p_out.r_tail, v_out.r_tail);
    assert_eq!(p_out.record_weights, v_out.record_weights);
    assert_eq!(p_out.terminal, v_out.terminal);
    assert_eq!(p_out.target, v_out.target);
    assert_eq!(p_out.last_claim, v_out.last_claim);
    let fixed = fixed_replay(&stream, records, &v_out);
    if records == batch_records {
        let v_keys = RecordKeys::for_verifier(lane, &key_slices).expect("v keys");
        verify_native_terminal_with_keys_for::<MlDsa44>(&v_out, &v_keys)
            .expect("dot terminal passes");
        production::verify_native_terminal_with_keys_for::<MlDsa44>(&fixed, &v_keys)
            .expect("production terminal");
    } else {
        let v_distinct: Vec<_> = (0..distinct)
            .map(|k| stmt.records()[k].public_key().as_slice())
            .collect();
        let v_owners: Vec<usize> = (0..records).map(|i| i % distinct).collect();
        verify_native_terminal_with_slices::<MlDsa44>(&v_out, &v_distinct, &v_owners)
            .expect("dot terminal passes at N = M");
    }

    // Naive dense-table check of Z, Y, C with w_rec[Mq + m] = L_m(r_top) * eq(r_tail, q).
    let low = equality_table(&v_out.r_low);
    let gamma2 = i64::from(PARAMETER_SET.params().gamma2());
    let q_i64 = i64::from(Q);
    let mut ref_z = Ext6::ZERO;
    let mut ref_y = Ext6::ZERO;
    let mut ref_c = Ext6::ZERO;
    for rec in 0..records {
        let base = rec * CELLS_PER_RECORD;
        let w_rec = v_out.record_weights[rec];
        for blk in 0..MODULE_K {
            let off = blk * RING_DEGREE;
            let mut z_poly = [0_i32; RING_DEGREE];
            let mut y_poly = [0_i32; RING_DEGREE];
            for j in 0..RING_DEGREE {
                let idx = base + off + j;
                z_poly[j] = witness.z[idx];
                let y_val =
                    2 * gamma2 * (i64::from(witness.high[idx]) - i64::from(witness.step[idx]))
                        + gamma2 * i64::from(witness.sign[idx])
                        + i64::from(witness.low[idx])
                        - i64::from(witness.wrap[idx])
                        + 1
                        - gamma2;
                y_poly[j] = y_val.rem_euclid(q_i64) as i32;
            }
            let zh = slot_residues(&z_poly);
            let yh = slot_residues(&y_poly);
            for s in 0..RING_DEGREE {
                let w = w_rec * low[off + s];
                ref_z = ref_z + w.mul_base(zh[s]);
                ref_y = ref_y + w.mul_base(yh[s]);
            }
        }
        let mut c_poly = [0_i32; RING_DEGREE];
        for j in 0..RING_DEGREE {
            c_poly[j] = i32::from(witness.challenge[rec * RING_DEGREE + j]);
        }
        let ch = slot_residues(&c_poly);
        for s in 0..RING_DEGREE {
            let w = w_rec * low[s];
            ref_c = ref_c + w.mul_base(ch[s]);
        }
    }
    assert_eq!(v_out.terminal, [ref_z, ref_y, ref_c]);
}

#[test]
fn native_sumcheck_matches_dense_reference_and_verifier_dot_pass() {
    run_dense_reference_check(256, 7);
    run_dense_reference_check(256, 256);
}

fn fixed_replay(
    stream: &[u8],
    records: usize,
    v_out: &NativeRoundOutput,
) -> dovetail_protocol::native::NativeRoundOutput {
    let mut channel = new_verifier_channel(DOMAIN, &[], stream).expect("fixed replay");
    let fixed = production::verify_native_rounds_for::<MlDsa44>(&mut channel, records)
        .expect("production rounds");
    channel.check_eof().expect("eof");
    assert_eq!(fixed.draws, v_out.draws);
    assert_eq!(fixed.r_top, v_out.r_top);
    assert_eq!(fixed.r_tail, v_out.r_tail);
    assert_eq!(fixed.r_low, v_out.r_low);
    assert_eq!(fixed.record_weights, v_out.record_weights);
    assert_eq!(fixed.terminal, v_out.terminal);
    assert_eq!(fixed.pair, v_out.pair);
    assert_eq!(fixed.last_claim, v_out.last_claim);
    assert_eq!(fixed.target, v_out.target);
    fixed
}

/// The statement of an honest batch and the verifier's replay of the
/// native rounds of its proof.
#[cfg(feature = "parallel-verifier")]
fn honest_replay(
    records: usize,
    distinct: usize,
) -> (
    StatementFor<MlDsa44>,
    NativeRoundOutput,
    dovetail_protocol::native::NativeRoundOutput,
) {
    let (stmt, sigs) = build_batch(records, distinct);
    let (v_out, fixed) = {
        let sig_refs: Vec<&[u8]> = sigs.iter().map(Vec::as_slice).collect();
        let key_slices: Vec<&[u8]> = stmt
            .records()
            .iter()
            .map(|r| r.public_key().as_slice())
            .collect();
        let lane = LaneProfile::new(PARAMETER_SET, records).expect("lane");
        let messages: Vec<_> = stmt
            .records()
            .iter()
            .map(dovetail_types::PublicRecordFor::message)
            .collect();
        let pass =
            RecordRowsFor::<MlDsa44>::write_slices(&messages, &sig_refs, lane, &key_slices, None)
                .expect("record pass");
        let rows = pass.rows.expect("rows");
        let (batch, ()) = rows
            .prepare_protocol_with(pass.keys.tables(), |batch, _sampler| Ok(batch), |_| Ok(()))
            .expect("batch");
        let qw = batch.quotient_witness();
        let witness = NativeWitness {
            z: &qw.response[..records * CELLS_PER_RECORD],
            low: &qw.low[..records * CELLS_PER_RECORD],
            sign: &qw.sign[..records * CELLS_PER_RECORD],
            step: &qw.step[..records * CELLS_PER_RECORD],
            wrap: &qw.wrap[..records * CELLS_PER_RECORD],
            high: &qw.high[..records * CELLS_PER_RECORD],
            challenge: &qw.challenge[..records * RING_DEGREE],
        };
        let mut p_chan = new_prover_channel(DOMAIN, &[]).expect("prover chan");
        prove_native_sumcheck_for::<MlDsa44, { MlDsa44::K }, { MlDsa44::CELLS_PER_RECORD }>(
            &mut p_chan,
            pass.packed_keys.expect("small key batch"),
            &pass.keys.records()[..records],
            &witness,
            NativeFault::None,
        )
        .expect("prove native");
        let stream = p_chan.narg_string().to_vec();
        let mut v_chan = new_verifier_channel(DOMAIN, &[], &stream).expect("v chan");
        let v_out =
            verify_native_rounds_for::<MlDsa44>(&mut v_chan, records).expect("verify rounds");
        v_chan.check_eof().expect("eof");
        let fixed = fixed_replay(&stream, records, &v_out);
        (v_out, fixed)
    };
    (stmt, v_out, fixed)
}

#[cfg(feature = "parallel-verifier")]
pub(super) fn on_pool<R: Send>(workers: usize, job: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .expect("rayon pool")
        .install(job)
}

/// Four tasks of the per-key pass, with four distinct keys in the last task.
#[cfg(feature = "parallel-verifier")]
const PASS_TEST_KEYS: usize = 100;

#[cfg(feature = "parallel-verifier")]
#[test]
fn key_pass_gives_one_result_on_every_pool_and_every_task_reads_the_mutations() {
    let records = 256;
    let (stmt, v_out, fixed) = honest_replay(records, PASS_TEST_KEYS);
    let key_slices: Vec<&[u8]> = stmt
        .records()
        .iter()
        .map(|r| r.public_key().as_slice())
        .collect();
    let lane = LaneProfile::new(PARAMETER_SET, records).expect("lane");
    let keys = RecordKeys::for_verifier(lane, &key_slices).expect("keys");
    assert_eq!(keys.distinct().len(), PASS_TEST_KEYS);
    assert_eq!(PASS_TEST_KEYS.div_ceil(VERIFIER_TASK_KEYS), 4);

    for workers in [1, 2, 5] {
        on_pool(workers, || {
            assert_eq!(
                verify_native_terminal_with_keys_for::<MlDsa44>(&v_out, &keys),
                Ok(()),
                "workers={workers}: honest pass"
            );
            assert_eq!(
                production::verify_native_terminal_with_keys_for::<MlDsa44>(&fixed, &keys),
                Ok(())
            );
            let mut changed = fixed.clone();
            changed.last_claim = changed.last_claim + Ext6::ONE;
            assert_eq!(
                production::verify_native_terminal_with_keys_for::<MlDsa44>(&changed, &keys),
                Err(false)
            );
            // One changed bit of one key, in the first, an inner and the
            // last task: the task that reads the key must see the change.
            for index in [0, 31, 32, 63, 64, 99] {
                with_native_mutations(
                    NativeVerifyMutations {
                        corrupt_verifier_key: Some((index, 40)),
                        ..NativeVerifyMutations::default()
                    },
                    || {
                        assert_eq!(
                            verify_native_terminal_with_keys_for::<MlDsa44>(&v_out, &keys),
                            Err(false),
                            "workers={workers}: changed key {index}"
                        );
                    },
                );
            }
            with_native_mutations(
                NativeVerifyMutations {
                    force_key_err: true,
                    ..NativeVerifyMutations::default()
                },
                || {
                    assert_eq!(
                        verify_native_terminal_with_keys_for::<MlDsa44>(&v_out, &keys),
                        Err(true),
                        "workers={workers}: refused key"
                    );
                },
            );
            let mut false_claim = v_out.clone();
            false_claim.last_claim = false_claim.last_claim + Ext6::ONE;
            assert_eq!(
                verify_native_terminal_with_keys_for::<MlDsa44>(&false_claim, &keys),
                Err(false),
                "workers={workers}: false claim"
            );
        });
    }
}

#[cfg(feature = "parallel-verifier")]
#[test]
fn key_pass_reports_its_first_refused_task_in_key_order() {
    let records = 256;
    let (stmt, v_out, fixed) = honest_replay(records, PASS_TEST_KEYS);
    let key_slices: Vec<&[u8]> = stmt
        .records()
        .iter()
        .map(|r| r.public_key().as_slice())
        .collect();
    let lane = LaneProfile::new(PARAMETER_SET, records).expect("lane");
    let keys = RecordKeys::for_verifier(lane, &key_slices).expect("keys");

    // The verifier tests inspect each partial sum. Here the same reduction
    // must report the worker's key refusal ahead of a false terminal claim.
    on_pool(4, || {
        let mut changed = v_out.clone();
        changed.last_claim = changed.last_claim + Ext6::ONE;
        with_native_mutations(
            NativeVerifyMutations {
                force_key_err: true,
                ..NativeVerifyMutations::default()
            },
            || {
                let pass = KeyPass::<MlDsa44>::new();
                rayon::in_place_scope(|scope| {
                    pass.spawn(scope, &tracing::Span::none(), &changed, &keys);
                });
                assert_eq!(pass.finish(), Err(true));
            },
        );
        assert_eq!(
            production::verify_native_terminal_with_keys_for::<MlDsa44>(&fixed, &keys),
            Ok(())
        );
    });

    let pass = KeyPass::<MlDsa44>::new();
    pass.run_in_order(&v_out, keys.bytes(), keys.records());
    assert_eq!(pass.finish(), Ok(()));
    with_native_mutations(
        NativeVerifyMutations {
            force_key_err: true,
            ..NativeVerifyMutations::default()
        },
        || {
            let pass = KeyPass::<MlDsa44>::new();
            pass.run_in_order(&v_out, keys.bytes(), keys.records());
            assert_eq!(pass.finish(), Err(true));
        },
    );
}

#[cfg(feature = "parallel-verifier")]
#[test]
fn key_pass_stops_at_its_cancel_flag_and_does_not_accept_once_cancelled() {
    let records = 256;
    let (stmt, v_out, fixed) = honest_replay(records, PASS_TEST_KEYS);
    let key_slices: Vec<&[u8]> = stmt
        .records()
        .iter()
        .map(|r| r.public_key().as_slice())
        .collect();
    let lane = LaneProfile::new(PARAMETER_SET, records).expect("lane");
    let keys = RecordKeys::for_verifier(lane, &key_slices).expect("keys");

    on_pool(4, || {
        let pass = production::KeyPass::<MlDsa44>::new();
        rayon::in_place_scope(|scope| pass.spawn(scope, &tracing::Span::none(), &fixed, &keys));
        assert_eq!(pass.finish(), Ok(()));
        pass.cancel();
        assert_eq!(pass.finish(), Err(false));

        let pass = production::KeyPass::<MlDsa44>::new();
        pass.cancel();
        rayon::in_place_scope(|scope| pass.spawn(scope, &tracing::Span::none(), &fixed, &keys));
        assert_eq!(pass.finish(), Err(false));
    });

    let pass = KeyPass::<MlDsa44>::new();
    pass.cancel();
    pass.run_in_order(&v_out, keys.bytes(), keys.records());
    assert_eq!(pass.finish(), Err(false));
}

#[test]
fn native_sumcheck_degenerate_n_eq_m_and_refuses_n_lt_m() {
    // N = M (Q = 1, empty rho_tail and r_tail): both distinct keys and 1 repeated key.
    run_dense_reference_check(WIDE_FOLD, WIDE_FOLD);
    run_dense_reference_check(WIDE_FOLD, 1);

    // N < M must be refused by draw_native and by verify_native_rounds.
    for bad_n in [0_usize, 1, 2, WIDE_FOLD - 1] {
        let mut ch = new_prover_channel(DOMAIN, &[]).expect("ch");
        assert!(
            draw_native_for::<MlDsa44, _>(bad_n, &mut *ch).is_err(),
            "draw_native must refuse records={bad_n} < WIDE_FOLD={WIDE_FOLD}"
        );
        let mut fixed = new_verifier_channel(DOMAIN, &[], &[]).expect("fixed replay");
        assert!(production::verify_native_rounds_for::<MlDsa44>(&mut fixed, bad_n).is_err());
        let mut v_ch = new_verifier_channel(DOMAIN, &[], &[]).expect("v ch");
        assert!(
            verify_native_rounds_for::<MlDsa44>(&mut v_ch, bad_n).is_err(),
            "verify_native_rounds must refuse records={bad_n} < WIDE_FOLD={WIDE_FOLD}"
        );
    }
}

#[test]
fn clear_quotients_enforce_range_and_non_negative_low() {
    check_clear_quotients::<MlDsa44>();
    check_clear_quotients::<MlDsa65>();
    check_clear_quotients::<MlDsa87>();
}

fn check_clear_quotients<P: ParamSet>() {
    for log_records in [8_u32, 10, 12, 15, 16] {
        let bound = i64::try_from(quotient_bound(log_records)).expect("fits i64");
        let q_ok = ClearQuotients([0, 1, -1, bound, -bound, (1 << 31) - 1]);
        let mut p = new_prover_channel(DOMAIN, &[]).expect("p");
        send_for::<P>(q_ok, &mut p, false).expect("send");
        let wire = p.narg_string().to_vec();
        assert_eq!(wire.len(), 48);
        let mut v = new_verifier_channel(DOMAIN, &[], &wire).expect("v");
        assert_eq!(
            receive_clear_for::<P>(&mut v, log_records).expect("recv"),
            q_ok
        );
        v.check_eof().expect("eof");

        let mut fixed = new_verifier_channel(DOMAIN, &[], &wire).expect("fixed replay");
        assert_eq!(
            production::receive_clear_for::<P>(&mut fixed, log_records).expect("clear"),
            q_ok
        );
        fixed.check_eof().expect("eof");

        let mut q_bad = q_ok;
        q_bad.0[0] = bound + 1;
        let mut p2 = new_prover_channel(DOMAIN, &[]).expect("p2");
        send_for::<P>(q_bad, &mut p2, false).expect("send bad");
        let wire2 = p2.narg_string().to_vec();
        let mut v2 = new_verifier_channel(DOMAIN, &[], &wire2).expect("v2");
        assert!(receive_clear_for::<P>(&mut v2, log_records).is_err());
        let mut fixed = new_verifier_channel(DOMAIN, &[], &wire2).expect("fixed replay");
        assert!(production::receive_clear_for::<P>(&mut fixed, log_records).is_err());
        with_native_mutations(
            NativeVerifyMutations {
                skip_clear_bound: true,
                ..NativeVerifyMutations::default()
            },
            || {
                let mut v2_mut = new_verifier_channel(DOMAIN, &[], &wire2).expect("v2 mut");
                assert_eq!(
                    receive_clear_for::<P>(&mut v2_mut, log_records)
                        .expect("bypassing bound check admits bound + 1"),
                    q_bad
                );
            },
        );

        let mut p3 = new_prover_channel(DOMAIN, &[]).expect("p3");
        send_for::<P>(q_ok, &mut p3, true).expect("send neg low");
        let wire3 = p3.narg_string().to_vec();
        let mut v3 = new_verifier_channel(DOMAIN, &[], &wire3).expect("v3");
        assert!(receive_clear_for::<P>(&mut v3, log_records).is_err());
        let mut fixed = new_verifier_channel(DOMAIN, &[], &wire3).expect("fixed replay");
        assert!(production::receive_clear_for::<P>(&mut fixed, log_records).is_err());
        with_native_mutations(
            NativeVerifyMutations {
                skip_clear_low_nonneg: true,
                ..NativeVerifyMutations::default()
            },
            || {
                let mut v3_mut = new_verifier_channel(DOMAIN, &[], &wire3).expect("v3 mut");
                assert_eq!(
                    receive_clear_for::<P>(&mut v3_mut, log_records)
                        .expect("bypassing low >= 0 recovers identical clear quotient"),
                    q_ok
                );
            },
        );
    }
    let mut p = new_prover_channel(DOMAIN, &[]).expect("p");
    send_for::<P>(ClearQuotients::default(), &mut p, false).expect("send");
    let mut v = new_verifier_channel(DOMAIN, &[], p.narg_string()).expect("v");
    assert!(receive_clear_for::<P>(&mut v, 17).is_err());
    let mut fixed = new_verifier_channel(DOMAIN, &[], p.narg_string()).expect("fixed replay");
    assert!(production::receive_clear_for::<P>(&mut fixed, 17).is_err());
}

#[test]
#[allow(clippy::implicit_clone, reason = "the copy of the bytes is intended")]
fn native_sumcheck_matches_slow_reference_across_key_shapes_and_sizes() {
    use dovetail_mldsa::hoisted::ExpandedVerifyingKey;

    // 1. records = 4 (q_count < 2 fallback) and records = 8 (quarter = 2),
    //    over 1, 2, 3, 5 distinct keys:
    //    - all RecordKey::Own (exercises non-full 4-key batches of 1, 2, 3, and 4+1)
    //    - repeated keys as RecordKey::Shared
    //    - mixed tiles (Shared + Own in the same 16-key tile)
    for &(records, distinct) in &[(4, 1), (4, 2), (4, 3), (8, 1), (8, 2), (8, 3), (8, 5)] {
        let (pks, owners, wit) = build_signed_witness(records, distinct, |i| i % distinct);
        let own_keys: Vec<RecordKey<'_>> =
            pks.iter().map(|pk| RecordKey::Own(pk.as_slice())).collect();
        assert_prover_matches_reference(
            &format!("own-{records}-{distinct}"),
            records,
            &own_keys,
            &owners,
            &wit.as_ref(),
            false,
        );

        let expanded: Vec<ExpandedVerifyingKey> = pks
            .iter()
            .map(|pk| ExpandedVerifyingKey::new(PARAMETER_SET, pk).expect("expand"))
            .collect();
        let shared_keys: Vec<RecordKey<'_>> = expanded.iter().map(RecordKey::Shared).collect();
        assert_prover_matches_reference(
            &format!("shared-{records}-{distinct}"),
            records,
            &shared_keys,
            &owners,
            &wit.as_ref(),
            false,
        );

        if distinct >= 2 {
            // Mixed tile: key 0 Shared, remaining keys Own.
            let mut mixed: Vec<RecordKey<'_>> = Vec::with_capacity(distinct);
            mixed.push(RecordKey::Shared(&expanded[0]));
            for pk in &pks[1..] {
                mixed.push(RecordKey::Own(pk.as_slice()));
            }
            assert_prover_matches_reference(
                &format!("mixed-{records}-{distinct}"),
                records,
                &mixed,
                &owners,
                &wit.as_ref(),
                false,
            );
        }
    }

    // 2. records = 256:
    //    - 1 distinct key repeated across all 256 records
    //    - 5 distinct keys (both all-Own for non-full 4+1 batch and Shared)
    //    - 253 distinct keys: keys 0..3 repeated (Shared), keys 3..252 single-use (Own),
    //      so tile 0 mixes Shared and Own and the last tile has 13 Own keys (4+4+4+1)
    //    - StoredKeys on the 253-key batch (exercises RecordKey::Stored)
    {
        let (pks1, owners1, wit1) = build_signed_witness(256, 1, |_| 0);
        let own1 = [RecordKey::Own(pks1[0].as_slice())];
        assert_prover_matches_reference("own-256-1", 256, &own1, &owners1, &wit1.as_ref(), false);
    }
    {
        let (pks5, owners5, wit5) = build_signed_witness(256, 5, |i| i % 5);
        let own5: Vec<RecordKey<'_>> = pks5
            .iter()
            .map(|pk| RecordKey::Own(pk.as_slice()))
            .collect();
        assert_prover_matches_reference("own-256-5", 256, &own5, &owners5, &wit5.as_ref(), false);
    }
    {
        // 253 distinct keys over 256 records via RecordRows (real prover key classification):
        // records 0..253 use keys 0..253, records 253..256 reuse keys 0, 1, 2.
        let records = 256_usize;
        let distinct = 253_usize;
        let pairs: Vec<(Vec<u8>, Vec<u8>)> = (0..distinct)
            .map(|k| {
                let mut seed = [0_u8; 32];
                seed[..8].copy_from_slice(&(k as u64 + 2901).to_le_bytes());
                let (pk, sk) = keygen_internal(PARAMETER_SET, &seed);
                (pk.to_vec(), sk.to_vec())
            })
            .collect();
        let mut recs = Vec::with_capacity(records);
        let mut sigs = Vec::with_capacity(records);
        for i in 0..records {
            let ki = if i < distinct { i } else { i - distinct };
            let msg = format!("mixed-253/{i}").into_bytes();
            let mut rnd = [0_u8; 32];
            rnd[..8].copy_from_slice(&(i as u64 + 77).to_le_bytes());
            let sig = sign(PARAMETER_SET, &pairs[ki].1, &msg, b"", &rnd).expect("sign");
            recs.push(PublicRecordFor::<MlDsa44>::new(&pairs[ki].0, &msg).expect("rec"));
            sigs.push(sig.to_vec());
        }
        let stmt = StatementFor::<MlDsa44>::new(recs).expect("stmt");
        let sig_refs: Vec<&[u8]> = sigs.iter().map(Vec::as_slice).collect();
        let key_slices: Vec<&[u8]> = stmt
            .records()
            .iter()
            .map(|r| r.public_key().as_slice())
            .collect();
        let lane = LaneProfile::new(PARAMETER_SET, records).expect("lane");
        let messages: Vec<_> = stmt
            .records()
            .iter()
            .map(dovetail_types::PublicRecordFor::message)
            .collect();
        let pass =
            RecordRowsFor::<MlDsa44>::write_slices(&messages, &sig_refs, lane, &key_slices, None)
                .expect("record pass");
        let distinct_vec = pass.keys.distinct();
        assert!(matches!(distinct_vec[0], RecordKey::Shared(_)));
        assert!(matches!(distinct_vec[3], RecordKey::Own(_)));
        assert_eq!(distinct_vec.len(), distinct);
        let rows = pass.rows.expect("rows");
        let (batch, ()) = rows
            .prepare_protocol_with(pass.keys.tables(), |b, _| Ok(b), |_| Ok(()))
            .expect("batch");
        let qw = batch.quotient_witness();
        let wit = NativeWitness {
            z: qw.response,
            low: qw.low,
            sign: qw.sign,
            step: qw.step,
            wrap: qw.wrap,
            high: qw.high,
            challenge: qw.challenge,
        };
        assert_prover_matches_reference(
            "mixed-256-253",
            records,
            &distinct_vec,
            pass.keys.records(),
            &wit,
            false,
        );

        // Also exercise RecordKey::Stored on the same 253-key batch.
        let mut stored_buf = Vec::new();
        let written =
            dovetail_tables::public::StoredKeys::write(lane, &key_slices, &mut stored_buf)
                .expect("write stored keys");
        assert_eq!(written, distinct);
        let expanded_count = std::sync::atomic::AtomicUsize::new(0);
        let stored =
            dovetail_tables::public::StoredKeys::new(PARAMETER_SET, &stored_buf, &expanded_count)
                .expect("open stored keys");
        let pass_stored = RecordRowsFor::<MlDsa44>::write_slices(
            &messages,
            &sig_refs,
            lane,
            &key_slices,
            Some(stored),
        )
        .expect("record pass stored");
        assert_eq!(pass_stored.packed_keys, pass.packed_keys);
        let stored_distinct = pass_stored.keys.distinct_stored();
        assert!(
            stored_distinct
                .iter()
                .any(|k| matches!(k, RecordKey::Stored(..))),
            "must exercise RecordKey::Stored"
        );
        assert_prover_matches_reference(
            "stored-256-253",
            records,
            &stored_distinct,
            pass_stored.keys.records(),
            &wit,
            false,
        );
    }
}
