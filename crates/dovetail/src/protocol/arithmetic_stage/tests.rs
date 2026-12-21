use super::*;
use crate::bit_table::layout::{GAMMA2, MODULE_BITS, MODULE_K, Z_SHIFT};
use crate::params::MlDsa44;
use dovetail_mldsa_arith::extension::{equality_table, Ext6};
use dovetail_proof::transcript::{new_prover_channel, new_verifier_channel};

const CELLS_PER_RECORD: usize = MODULE_K * RING_COEFFICIENTS;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_range(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }
}

/// Brute-force reference implementation of `prove_arithmetic`:
/// materializes full dense 11-column witness and weight tables and evaluates
/// `eval_combined_summand` directly at `X in {0, 2, 3, 4}` in every round.
#[allow(
    clippy::type_complexity,
    reason = "the type is written out once where it is used"
)]
fn prove_arithmetic_slow_reference(
    channel: &mut ProverSession,
    records: usize,
    col_weights: &ColumnWeights,
    witness: &ArithmeticWitness<'_>,
    v_quots: &[i64],
    v_res: &[i32],
) -> Result<(Vec<[Ext2; 4]>, Vec<Ext2>, [Ext2; 5], [Ext2; 6], Ext2), AkitaError> {
    let log_records = records.ilog2() as usize;
    let total_rounds = COEFF_BITS + MODULE_BITS + log_records;
    let total_cells = records * CELLS_PER_RECORD;

    absorb_event(
        channel,
        arithmetic_start_label(MlDsa44::SET),
        &(records as u64).to_le_bytes(),
    )?;
    let rho = draw_ext2_vec_worked(channel, 1, log_records, WorkClass::ArithmeticPoint)?;
    let rho_r_vec = draw_ext2_vec_worked(channel, 2, LIVE_ROWS, WorkClass::ArithmeticPoint)?;
    let rho_r: [Ext2; LIVE_ROWS] = rho_r_vec.try_into().expect("6 row weights");
    let eq_rho = eq_table_lsb(&rho);
    let q_ext = Ext2::lift_base(Fp::from_u64(Q_MODULUS));

    let mut tau_f7 = Ext2::zero();
    for (t, &er) in eq_rho.iter().enumerate() {
        let mut inner = Ext2::zero();
        for (r, &rr) in rho_r.iter().enumerate() {
            let v_enc = (i64::from(v_res[t * LIVE_ROWS + r]) + V_RESIDUE_HALF_SHIFT) as u64;
            let q_enc = (v_quots[t * LIVE_ROWS + r] + V_HALF_SHIFT) as u64;
            inner +=
                rr * (Ext2::lift_base(Fp::from_u64(v_enc)) + q_ext.mul_base(Fp::from_u64(q_enc)));
        }
        tau_f7 += er * inner;
    }

    let mut wz_ij = vec![Ext2::zero(); CELLS_PER_RECORD];
    let mut wy_ij = vec![Ext2::zero(); CELLS_PER_RECORD];
    let mut wc_a = [Ext2::zero(); RING_COEFFICIENTS];
    for (r, &rr) in rho_r.iter().enumerate() {
        let resp = col_weights.response(r);
        let lift = col_weights.lifted(r);
        let samp = col_weights.sampled(r);
        for idx in 0..CELLS_PER_RECORD {
            wz_ij[idx] += rr.mul_base(Fp::from_i64(i64::from(resp[idx])));
            wy_ij[idx] += rr.mul_base(Fp::from_i64(i64::from(lift[idx])));
        }
        for idx in 0..RING_COEFFICIENTS {
            wc_a[idx] += rr.mul_base(Fp::from_i64(i64::from(samp[idx])));
        }
    }

    let mut w_c = vec![Ext2::zero(); records * RING_COEFFICIENTS];
    let mut s_c = Ext2::zero();
    for (t, &er) in eq_rho.iter().enumerate() {
        for idx in 0..RING_COEFFICIENTS {
            let w = er * wc_a[idx];
            let flat = t * RING_COEFFICIENTS + idx;
            w_c[flat] = w;
            s_c += w * Ext2::lift_base(Fp::from_i64(i64::from(witness.challenge[flat])));
        }
    }
    send_ext2(channel, tau_f7)?;
    send_ext2(channel, s_c)?;
    let r_uh = draw_ext2_vec_worked(channel, 3, total_rounds, WorkClass::UseHintPoint)?;
    bind_draw_list(channel, [(arithmetic_site(4, 0), DRAW_KIND_EXTENSION)])?;
    channel.work(WorkClass::UseHintScalar.bits())?;
    let varsigma = challenge_extension_prebound(channel, arithmetic_site(4, 0))?;
    bind_draw_list(channel, [(arithmetic_site(4, 1), DRAW_KIND_EXTENSION)])?;
    channel.work(WorkClass::UseHintScalar.bits())?;
    let alpha_uh = challenge_extension_prebound(channel, arithmetic_site(4, 1))?;

    let kappa = compute_kappa_for::<MlDsa44>(col_weights, &rho_r);
    let j_rho = tau_f7 - quotient_and_residue_offset(&rho_r);
    let mut running_claim = j_rho - kappa - s_c;

    let mut w_z = vec![Ext2::zero(); total_cells];
    let mut w_y = vec![Ext2::zero(); total_cells];
    let mut eq_uh = eq_table_lsb(&r_uh);
    let mut cols = vec![[Ext2::zero(); 11]; total_cells];
    for t in 0..records {
        let er = eq_rho[t];
        let base = t * CELLS_PER_RECORD;
        for idx in 0..CELLS_PER_RECORD {
            let flat = base + idx;
            w_z[flat] = er * wz_ij[idx];
            w_y[flat] = er * wy_ij[idx];
            let hi = witness.high[flat] as u8;
            cols[flat] = [
                Ext2::lift_base(Fp::from_i64(i64::from(witness.z[flat]) + Z_SHIFT)),
                Ext2::lift_base(Fp::from_i64(i64::from(witness.low[flat]))),
                Ext2::lift_base(Fp::from_u64(u64::from(witness.sign[flat] != 0))),
                Ext2::lift_base(Fp::from_u64(u64::from(witness.step[flat] != 0))),
                Ext2::lift_base(Fp::from_u64(u64::from(witness.wrap[flat] != 0))),
                Ext2::lift_base(Fp::from_u64(u64::from(hi & 1))),
                Ext2::lift_base(Fp::from_u64(u64::from((hi >> 1) & 1))),
                Ext2::lift_base(Fp::from_u64(u64::from((hi >> 2) & 1))),
                Ext2::lift_base(Fp::from_u64(u64::from((hi >> 3) & 1))),
                Ext2::lift_base(Fp::from_u64(u64::from((hi >> 4) & 1))),
                Ext2::lift_base(Fp::from_u64(u64::from((hi >> 5) & 1))),
            ];
        }
    }

    let xs = [
        Fp::from_u64(0),
        Fp::from_u64(2),
        Fp::from_u64(3),
        Fp::from_u64(4),
    ];
    let mut round_msgs = Vec::with_capacity(total_rounds);
    for round in 0..total_rounds {
        let half = cols.len() / 2;
        let mut evals_0234 = [Ext2::zero(); 4];
        for p in 0..half {
            let c0 = cols[2 * p];
            let c1 = cols[2 * p + 1];
            let wz0 = w_z[2 * p];
            let wz1 = w_z[2 * p + 1];
            let wy0 = w_y[2 * p];
            let wy1 = w_y[2 * p + 1];
            let eq0 = eq_uh[2 * p];
            let eq1 = eq_uh[2 * p + 1];
            for (slot, &x) in xs.iter().enumerate() {
                let interp = |a: Ext2, b: Ext2| a + (b - a).mul_base(x);
                let w_bits = [
                    interp(c0[5], c1[5]),
                    interp(c0[6], c1[6]),
                    interp(c0[7], c1[7]),
                    interp(c0[8], c1[8]),
                    interp(c0[9], c1[9]),
                    interp(c0[10], c1[10]),
                ];
                evals_0234[slot] += eval_combined_summand::<MlDsa44, _>(
                    interp(c0[0], c1[0]),
                    interp(c0[1], c1[1]),
                    interp(c0[2], c1[2]),
                    interp(c0[3], c1[3]),
                    interp(c0[4], c1[4]),
                    w_bits,
                    interp(wz0, wz1),
                    interp(wy0, wy1),
                    interp(eq0, eq1),
                    varsigma,
                    alpha_uh,
                );
            }
        }
        let evals = [
            evals_0234[0],
            running_claim - evals_0234[0],
            evals_0234[1],
            evals_0234[2],
            evals_0234[3],
        ];
        let coeffs = interpolate_deg4(evals);
        let msg = [coeffs[0], coeffs[2], coeffs[3], coeffs[4]];
        round_msgs.push(msg);
        for &c in &msg {
            send_ext2(channel, c)?;
        }
        let site = arithmetic_site(5, round as u32);
        bind_draw_list(channel, [(site, DRAW_KIND_EXTENSION)])?;
        channel.work(WorkClass::ArithmeticAndBitTestRound.bits())?;
        let r = challenge_extension_prebound(channel, site)?;
        running_claim =
            coeffs[0] + r * (coeffs[1] + r * (coeffs[2] + r * (coeffs[3] + r * coeffs[4])));

        for i in 0..half {
            for k in 0..11 {
                let a = cols[2 * i][k];
                cols[i][k] = a + r * (cols[2 * i + 1][k] - a);
            }
            let a = w_z[2 * i];
            w_z[i] = a + r * (w_z[2 * i + 1] - a);
            let a = w_y[2 * i];
            w_y[i] = a + r * (w_y[2 * i + 1] - a);
            let a = eq_uh[2 * i];
            eq_uh[i] = a + r * (eq_uh[2 * i + 1] - a);
        }
        cols.truncate(half);
        w_z.truncate(half);
        w_y.truncate(half);
        eq_uh.truncate(half);
    }

    let leaves = cols[0];
    absorb_event(channel, arithmetic_leaves_label(MlDsa44::SET), &[])?;
    for &leaf in &leaves {
        send_ext2(channel, leaf)?;
    }
    let f1 = [leaves[0], leaves[1], leaves[2], leaves[3], leaves[4]];
    let f2 = [
        leaves[5], leaves[6], leaves[7], leaves[8], leaves[9], leaves[10],
    ];
    Ok((round_msgs, w_c, f1, f2, running_claim))
}

fn decode_round_messages(
    transcript_bytes: &[u8],
    records: usize,
    col_weights: &ColumnWeights,
) -> (Vec<[Ext2; 4]>, Ext2) {
    let log_records = records.ilog2() as usize;
    let total_rounds = COEFF_BITS + MODULE_BITS + log_records;
    let mut vch = new_verifier_channel(b"linear-stage-ref-test", &[], transcript_bytes)
        .expect("verifier channel");
    dovetail_proof::work::bind_schedule(&mut *vch).expect("bind schedule");
    absorb_event(
        &mut *vch,
        arithmetic_start_label(MlDsa44::SET),
        &(records as u64).to_le_bytes(),
    )
    .expect("absorb start");
    let _rho =
        draw_ext2_vec_worked(&mut *vch, 1, log_records, WorkClass::ArithmeticPoint).expect("rho");
    let rho_r_vec =
        draw_ext2_vec_worked(&mut *vch, 2, LIVE_ROWS, WorkClass::ArithmeticPoint).expect("rho_r");
    let rho_r: [Ext2; LIVE_ROWS] = rho_r_vec.try_into().expect("6 row weights");
    let tau_f7 = receive_ext2(&mut *vch).expect("tau_f7");
    let s_c = receive_ext2(&mut *vch).expect("s_c");
    let _r_uh =
        draw_ext2_vec_worked(&mut *vch, 3, total_rounds, WorkClass::UseHintPoint).expect("r_uh");
    bind_draw_list(&mut *vch, [(arithmetic_site(4, 0), DRAW_KIND_EXTENSION)])
        .expect("bind varsigma");
    vch.work(WorkClass::UseHintScalar.bits()).expect("work");
    let _varsigma =
        challenge_extension_prebound(&mut *vch, arithmetic_site(4, 0)).expect("varsigma");
    bind_draw_list(&mut *vch, [(arithmetic_site(4, 1), DRAW_KIND_EXTENSION)])
        .expect("bind alpha_uh");
    vch.work(WorkClass::UseHintScalar.bits()).expect("work");
    let _alpha_uh =
        challenge_extension_prebound(&mut *vch, arithmetic_site(4, 1)).expect("alpha_uh");
    let mut running_claim = tau_f7
        - quotient_and_residue_offset(&rho_r)
        - compute_kappa_for::<MlDsa44>(col_weights, &rho_r)
        - s_c;
    let mut msgs = Vec::with_capacity(total_rounds);
    for round in 0..total_rounds {
        let c0 = receive_ext2(&mut *vch).expect("c0");
        let c2 = receive_ext2(&mut *vch).expect("c2");
        let c3 = receive_ext2(&mut *vch).expect("c3");
        let c4 = receive_ext2(&mut *vch).expect("c4");
        let c1 = running_claim - c0 - c0 - c2 - c3 - c4;
        msgs.push([c0, c2, c3, c4]);
        let site = arithmetic_site(5, round as u32);
        bind_draw_list(&mut *vch, [(site, DRAW_KIND_EXTENSION)]).expect("bind round");
        vch.work(WorkClass::ArithmeticAndBitTestRound.bits())
            .expect("work");
        let r = challenge_extension_prebound(&mut *vch, site).expect("r");
        running_claim = c0 + r * (c1 + r * (c2 + r * (c3 + r * c4)));
    }
    (msgs, running_claim)
}

#[test]
fn arithmetic_prover_matches_slow_reference_round_by_round_at_256() {
    compare_arithmetic_transcripts(256);
}

#[test]
fn arithmetic_prover_matches_slow_reference_round_by_round_small_cubes() {
    for records in [1, 2, 4, 16, 64, 128] {
        compare_arithmetic_transcripts(records);
    }
}

#[test]
fn arithmetic_prover_matches_slow_reference_round_by_round_at_1024() {
    compare_arithmetic_transcripts(1024);
}

#[allow(
    clippy::verbose_bit_mask,
    reason = "the mask states the one-in-four rate directly"
)]
fn compare_arithmetic_transcripts(records: usize) {
    let total_cells = records * CELLS_PER_RECORD;
    let seed = 0x1234_5678_9ABC_DEF0;
    let mut rng = SplitMix64(if records == 256 {
        seed
    } else {
        seed ^ records as u64
    });

    let r_low: Vec<Ext6> = (0..10)
        .map(|_| Ext6::reduced(core::array::from_fn(|_| rng.next_range(u64::from(Q)))))
        .collect();
    let low_eq = equality_table(&r_low);
    let pair: [Ext6; 2] = core::array::from_fn(|_| {
        Ext6::reduced(core::array::from_fn(|_| rng.next_range(u64::from(Q))))
    });
    let col_weights = ColumnWeights::new(&low_eq, pair);

    let mut z = vec![0_i32; total_cells];
    let mut low = vec![0_i32; total_cells];
    let mut sign = vec![0_i8; total_cells];
    let mut step = vec![0_i8; total_cells];
    let mut wrap = vec![0_i8; total_cells];
    let mut high = vec![0_i8; total_cells];
    let mut challenge = vec![0_i8; records * RING_COEFFICIENTS];
    let mut v_quots = vec![0_i64; records * LIVE_ROWS];
    let mut v_res = vec![0_i32; records * LIVE_ROWS];

    let mut saw_high_ge_44 = false;
    let mut saw_legal_top_bit = false;
    let mut saw_wrap_only = false;
    let mut saw_step_only = false;

    // Include an all-zero row when the cube has room. Include high parts
    // 44..63 and independent signed steps and wraps even in the smallest cube.
    for t in usize::from(records > 1)..records {
        for idx in 0..CELLS_PER_RECORD {
            let flat = t * CELLS_PER_RECORD + idx;
            z[flat] = (rng.next_range((2 * Z_SHIFT + 1) as u64) as i64 - Z_SHIFT) as i32;
            low[flat] = rng.next_range(GAMMA2) as i32;
            sign[flat] = (rng.next_u64() & 1) as i8;
            let mode = rng.next_range(16);
            match mode {
                0 => {
                    step[flat] = if (rng.next_u64() & 1) == 0 { 1 } else { -1 };
                    saw_step_only = true;
                }
                1 => {
                    wrap[flat] = if (rng.next_u64() & 1) == 0 { 1 } else { -1 };
                    saw_wrap_only = true;
                }
                2 => {
                    step[flat] = 1;
                    wrap[flat] = -1;
                }
                _ => {}
            }
            if t < 16 && (rng.next_u64() & 3) == 0 {
                high[flat] = (44 + rng.next_range(20)) as i8;
                saw_high_ge_44 = true;
            } else {
                high[flat] = rng.next_range(44) as i8;
                if high[flat] >= 32 {
                    saw_legal_top_bit = true;
                }
            }
        }
        for idx in 0..RING_COEFFICIENTS {
            let flat = t * RING_COEFFICIENTS + idx;
            challenge[flat] = (rng.next_range(3) as i8) - 1;
        }
        for r in 0..LIVE_ROWS {
            v_quots[t * LIVE_ROWS + r] = (rng.next_range(2001) as i64) - 1000;
            v_res[t * LIVE_ROWS + r] = (rng.next_range(2001) as i32) - 1000;
        }
    }
    assert!(saw_high_ge_44 && saw_legal_top_bit && saw_wrap_only && saw_step_only);

    let witness = ArithmeticWitness {
        z: &z,
        low: &low,
        sign: &sign,
        step: &step,
        wrap: &wrap,
        high: &high,
        challenge: &challenge,
    };

    let mut chan_ref = new_prover_channel(b"linear-stage-ref-test", &[]).expect("chan_ref");
    dovetail_proof::work::bind_schedule(&mut *chan_ref).expect("bind schedule");
    let (ref_msgs, ref_wc, ref_f1, ref_f2, ref_terminal) = prove_arithmetic_slow_reference(
        &mut *chan_ref,
        records,
        &col_weights,
        &witness,
        &v_quots,
        &v_res,
    )
    .expect("reference prove succeeds");

    let mut chan_new = new_prover_channel(b"linear-stage-ref-test", &[]).expect("chan_new");
    dovetail_proof::work::bind_schedule(&mut *chan_new).expect("bind schedule");
    let out_new = prove_arithmetic_for::<
        MlDsa44,
        { MlDsa44::CELLS_PER_RECORD },
        { MlDsa44::FOLDED_COLUMNS },
        { MlDsa44::RECORD_COLUMNS },
        6,
    >(
        &mut *chan_new,
        records,
        &col_weights,
        &witness,
        &v_quots,
        &v_res,
        ArithmeticFault::None,
    )
    .expect("prover succeeds");

    let (new_msgs, terminal) = decode_round_messages(chan_new.narg_string(), records, &col_weights);
    assert_eq!(
        terminal, ref_terminal,
        "terminal running claim for {records} records"
    );
    assert_eq!(new_msgs.len(), ref_msgs.len());
    for (round, (got, exp)) in new_msgs.iter().zip(&ref_msgs).enumerate() {
        assert_eq!(
            got, exp,
            "round {round} polynomial mismatch against slow reference"
        );
    }
    assert_eq!(out_new.shared.f1_leaves, ref_f1, "f1_leaves mismatch");
    assert_eq!(out_new.shared.f2_leaves, ref_f2, "f2_leaves mismatch");
    for (t, &wt) in eq_table_lsb(&out_new.shared.rho).iter().enumerate() {
        for (a, &wa) in out_new.w_c.address_weights().iter().enumerate() {
            assert_eq!(wt * wa, ref_wc[t * RING_COEFFICIENTS + a], "w_c mismatch");
        }
    }
    assert_eq!(
        chan_new.narg_string(),
        chan_ref.narg_string(),
        "full arithmetic-stage transcript bytes mismatch"
    );
    if let Some(dir) = std::env::var_os("DOVETAIL_LINEAR_TEST_TRANSCRIPTS") {
        let path = std::path::Path::new(&dir).join(format!("{records}.bin"));
        std::fs::write(path, chan_new.narg_string()).expect("write comparison transcript");
    }
}

#[test]
fn quartet_terms_cross_record_bands_and_stripes() {
    // The stage requires a cube. Its integer contraction also accepts
    // a partial last record band, which this focused test exercises.
    let records = 8193;
    let size = records * CELLS_PER_RECORD;
    let mut sign = vec![0_i8; size];
    let mut step = vec![0_i8; size];
    let mut wrap = vec![0_i8; size];
    let mut high = vec![0_i8; size];
    let mut rho = vec![Ext2::zero(); records];
    let mut eta = vec![Ext2::zero(); records];
    let mut rng = SplitMix64(872_341);
    let active = [0, 17, 8191, 8192];
    for t in active {
        rho[t] = Ext2::new(Fp::from_u64(rng.next_u64()), Fp::from_u64(rng.next_u64()));
        eta[t] = Ext2::new(Fp::from_u64(rng.next_u64()), Fp::from_u64(rng.next_u64()));
        for i in t * CELLS_PER_RECORD..(t + 1) * CELLS_PER_RECORD {
            high[i] = rng.next_u64() as i8;
            sign[i] = (rng.next_u64() & 1) as i8;
            step[i] = (rng.next_range(3) as i8) - 1;
            wrap[i] = (rng.next_range(3) as i8) - 1;
        }
    }
    let witness = ArithmeticWitness {
        z: &[],
        low: &[],
        challenge: &[],
        sign: &sign,
        step: &step,
        wrap: &wrap,
        high: &high,
    };
    let sigma = Ext2::new(Fp::from_u64(23), Fp::from_u64(11));
    let terms = quartet_terms::<MlDsa44>(&witness, &rho, &eta, sigma);
    for (x, y) in [
        (Ext2::zero(), Ext2::one()),
        (Ext2::one(), Ext2::zero()),
        (sigma, sigma + Ext2::from_u64(7)),
    ] {
        let weights = eq_table_lsb(&[x, y]);
        let w: [Ext2; 4] = weights.try_into().expect("quartet");
        for (p, term) in terms.iter().enumerate() {
            let (mut corr, mut uh) = (Ext2::zero(), Ext2::zero());
            for t in active {
                let b = t * CELLS_PER_RECORD + 4 * p;
                let dot = |f: &dyn Fn(usize) -> u64| -> Ext2 {
                    (0..4).map(|i| w[i].mul_base(Fp::from_u64(f(b + i)))).sum()
                };
                let h = dot(&|i| u64::from(step[i] != 0));
                let s = dot(&|i| u64::from(sign[i] != 0));
                let e = dot(&|i| u64::from(wrap[i] != 0));
                let mut bits = [Ext2::zero(); 6];
                for (k, bit) in bits.iter_mut().enumerate() {
                    *bit = dot(&|i| u64::from(((high[i] as u8) >> k) & 1));
                }
                let high_value = dot(&|i| u64::from((high[i] as u8) & 63));
                let down = h * (Ext2::one() - s);
                corr += rho[t]
                    * (h * (s + s - Ext2::one()).mul_base(Fp::from_u64(2 * GAMMA2))
                        + e * (Ext2::one() - down - down));
                uh += eta[t]
                    * (bits[5] * (bits[4] + bits[3] * bits[2])
                        + sigma * e * (high_value - down.mul_base(Fp::from_i64(TOP_HIGH_PART))));
            }
            assert_eq!(term.correction.eval(&w), corr, "correction quartet {p}");
            assert_eq!(term.usehint.eval(&w), uh, "UseHint quartet {p}");
        }
    }
}
