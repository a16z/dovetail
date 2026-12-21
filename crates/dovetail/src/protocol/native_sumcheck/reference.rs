use super::*;

/// Build a real signed batch of `records` ML-DSA-44 records using `distinct_keys`
/// distinct keys assigned by `owner_for_record(rec) -> key_idx`.
#[allow(clippy::implicit_clone, reason = "the copy of the bytes is intended")]
pub(super) fn build_signed_witness(
    records: usize,
    distinct_keys: usize,
    owner_for_record: impl Fn(usize) -> usize,
) -> (Vec<Vec<u8>>, Vec<usize>, OwnedNativeWitness) {
    use dovetail_mldsa::bounded::BoundedVerifyingKey;
    use dovetail_mldsa::hint_tuple::hint_tuple;

    let pairs: Vec<(Vec<u8>, Vec<u8>)> = (0..distinct_keys)
        .map(|k| {
            let mut seed = [0_u8; 32];
            seed[..8].copy_from_slice(&(k as u64 + 1701).to_le_bytes());
            let (pk, sk) = keygen_internal(PARAMETER_SET, &seed);
            (pk.to_vec(), sk.to_vec())
        })
        .collect();
    let bounded: Vec<BoundedVerifyingKey> = pairs
        .iter()
        .map(|(pk, _)| BoundedVerifyingKey::new(PARAMETER_SET, pk).expect("bounded key"))
        .collect();

    let mut owners = Vec::with_capacity(records);
    let mut z = Vec::with_capacity(records * CELLS_PER_RECORD);
    let mut low = Vec::with_capacity(records * CELLS_PER_RECORD);
    let mut sign = Vec::with_capacity(records * CELLS_PER_RECORD);
    let mut step = Vec::with_capacity(records * CELLS_PER_RECORD);
    let mut wrap = Vec::with_capacity(records * CELLS_PER_RECORD);
    let mut high = Vec::with_capacity(records * CELLS_PER_RECORD);
    let mut challenge = Vec::with_capacity(records * RING_DEGREE);

    for rec in 0..records {
        let owner = owner_for_record(rec);
        owners.push(owner);
        let msg = format!("ref-equiv/{records}/{distinct_keys}/{rec}").into_bytes();
        let mut rnd = [0_u8; 32];
        rnd[..8].copy_from_slice(&(rec as u64 + 41).to_le_bytes());
        let sig = dovetail_mldsa::scheme::sign(PARAMETER_SET, &pairs[owner].1, &msg, b"", &rnd)
            .expect("sign");
        let prep = bounded[owner].prepare(&msg, &sig).expect("prepare");
        let ver = prep.verified();

        for blk in 0..MODULE_K {
            let z_coeffs = ver.z().polys()[blk].coeffs();
            let w_coeffs = ver.w_approx().polys()[blk].coeffs();
            let h_coeffs = ver.hints().polys()[blk].coeffs();
            for j in 0..RING_DEGREE {
                z.push(z_coeffs[j]);
                let tup = hint_tuple(w_coeffs[j], h_coeffs[j]).expect("hint tuple");
                low.push(tup.low);
                sign.push(i8::try_from(tup.sign).expect("sign fits i8"));
                step.push(i8::try_from(tup.step).expect("step fits i8"));
                wrap.push(i8::try_from(tup.wrap).expect("wrap fits i8"));
                high.push(i8::try_from(tup.high).expect("high fits i8"));
            }
        }
        for &c in ver.challenge().coeffs() {
            challenge.push(i8::try_from(c).expect("challenge fits i8"));
        }
    }

    let pks = pairs.into_iter().map(|(pk, _)| pk).collect();
    (
        pks,
        owners,
        OwnedNativeWitness {
            z,
            low,
            sign,
            step,
            wrap,
            high,
            challenge,
        },
    )
}

/// Schoolbook product in `F_q[x]/(x^6 - 7)` with per-term reduction (no delayed sums).
pub(super) fn ext6_mul_ref(a: Ext6, b: Ext6) -> Ext6 {
    let q = u64::from(Q);
    let aw = a.words();
    let bw = b.words();
    let mut prod = [0_u64; 2 * DEGREE - 1];
    for i in 0..DEGREE {
        for j in 0..DEGREE {
            let term = (u64::from(aw[i]) * u64::from(bw[j])) % q;
            prod[i + j] = (prod[i + j] + term) % q;
        }
    }
    let words = core::array::from_fn(|k| {
        let hi = if k + DEGREE < prod.len() {
            prod[k + DEGREE]
        } else {
            0
        };
        ((prod[k] + 7 * hi) % q) as u32
    });
    Ext6::new(words).expect("canonical")
}

/// Extract canonical transform-domain `A^` (`4 * 4` polys) and `t1^` (`4` polys)
/// from `tk` via single-row unit `lambda` calls to `record_weights` (no packing).
pub(super) fn extract_transformed_key_unpacked(
    tk: dovetail_mldsa::hoisted::TransformedKey<'_>,
) -> (Vec<[u32; RING_DEGREE]>, Vec<[u32; RING_DEGREE]>) {
    use dovetail_mldsa_arith::quotient_native::record_weights;
    let mut a_mat = vec![[0_u32; RING_DEGREE]; MODULE_K * MODULE_K];
    let mut t1_vec = vec![[0_u32; RING_DEGREE]; MODULE_K];
    for row in 0..MODULE_K {
        let mut lam = vec![Ext6::ZERO; MODULE_K * RING_DEGREE];
        for s in 0..RING_DEGREE {
            lam[row * RING_DEGREE + s] = Ext6::ONE;
        }
        let mut resp: [Vec<u32>; DEGREE] =
            core::array::from_fn(|_| vec![0_u32; MODULE_K * RING_DEGREE]);
        let mut samp: [Vec<u32>; DEGREE] = core::array::from_fn(|_| vec![0_u32; RING_DEGREE]);
        {
            let mut r_refs: [&mut [u32]; DEGREE] = resp.each_mut().map(Vec::as_mut_slice);
            let mut s_refs: [&mut [u32]; DEGREE] = samp.each_mut().map(Vec::as_mut_slice);
            record_weights(tk, &lam, Ext6::ONE, &mut r_refs, &mut s_refs);
        }
        for col in 0..MODULE_K {
            a_mat[row * MODULE_K + col]
                .copy_from_slice(&resp[0][col * RING_DEGREE..(col + 1) * RING_DEGREE]);
        }
        for s in 0..RING_DEGREE {
            // `record_weights` writes `-t1^[row][s]`; negate back to `+t1^[row][s]`.
            t1_vec[row][s] = sub_residues(0, samp[0][s]);
        }
    }
    (a_mat, t1_vec)
}

/// Slow, straightforward reference prover for the wide-fold native sum-check:
/// dense `Vec<Ext6>` tables over all `records * 1024` cells, schoolbook
/// field arithmetic without delayed sums, no 3-byte packing, no backward
/// differences, and no `bind_y` shortcut.
pub(super) fn prove_native_sumcheck_reference(
    channel: &mut ProverSession,
    records: usize,
    distinct_keys: &[RecordKey<'_>],
    record_keys: &[usize],
    witness: &NativeWitness<'_>,
    allow_unsatisfied: bool,
) -> Result<NativeRoundOutput, AkitaError> {
    let log_records = records.ilog2() as usize;
    let tail_vars = log_records - WIDE_FOLD_LOG;
    let q_count = records / WIDE_FOLD;
    let draws = draw_native_for::<MlDsa44, _>(records, channel)?;
    let eq_tail = equality_table(&draws.rho_tail);
    let q_i64 = i64::from(Q);
    let gamma2 = i64::from(PARAMETER_SET.params().gamma2());

    // Expand each distinct key into canonical residues (no packing).
    let mut scratch = KeyScratch::new(PARAMETER_SET);
    let mut expanded_a: Vec<Vec<[u32; RING_DEGREE]>> = Vec::with_capacity(distinct_keys.len());
    let mut expanded_t1: Vec<Vec<[u32; RING_DEGREE]>> = Vec::with_capacity(distinct_keys.len());
    for key in distinct_keys {
        let (a_mat, t1_vec) = key
            .read_in(
                PARAMETER_SET,
                &mut scratch,
                extract_transformed_key_unpacked,
            )
            .map_err(|_| AkitaError::InvalidProof)?;
        expanded_a.push(a_mat);
        expanded_t1.push(t1_vec);
    }

    let total_cells = records * CELLS_PER_RECORD;
    let mut raw_uz = vec![Ext6::ZERO; total_cells];
    let mut raw_uc = vec![Ext6::ZERO; records * RING_DEGREE];
    let mut raw_z = vec![Ext6::ZERO; total_cells];
    let mut raw_y = vec![Ext6::ZERO; total_cells];
    let mut raw_c = vec![Ext6::ZERO; records * RING_DEGREE];

    for rec in 0..records {
        let owner = record_keys[rec];
        let base = rec * CELLS_PER_RECORD;

        for col in 0..MODULE_K {
            let off = col * RING_DEGREE;
            let z_poly: [i32; RING_DEGREE] = witness.z[base + off..base + off + RING_DEGREE]
                .try_into()
                .expect("256 z cells");
            let zh = slot_residues(&z_poly);

            let mut y_poly = [0_i32; RING_DEGREE];
            for j in 0..RING_DEGREE {
                let idx = base + off + j;
                let y_val =
                    2 * gamma2 * (i64::from(witness.high[idx]) - i64::from(witness.step[idx]))
                        + gamma2 * i64::from(witness.sign[idx])
                        + i64::from(witness.low[idx])
                        - i64::from(witness.wrap[idx])
                        + 1
                        - gamma2;
                y_poly[j] = y_val.rem_euclid(q_i64) as i32;
            }
            let yh = slot_residues(&y_poly);

            for s in 0..RING_DEGREE {
                let mut sum_a = Ext6::ZERO;
                for row in 0..MODULE_K {
                    let lam = draws.lambda[row * RING_DEGREE + s];
                    let a_word = expanded_a[owner][row * MODULE_K + col][s];
                    sum_a = sum_a + ext6_mul_ref(lam, Ext6::from_base(a_word));
                }
                raw_uz[base + off + s] = sum_a;
                raw_z[base + off + s] = Ext6::from_base(zh[s]);
                raw_y[base + off + s] = Ext6::from_base(yh[s]);
            }
        }

        let mut c_poly = [0_i32; RING_DEGREE];
        for j in 0..RING_DEGREE {
            c_poly[j] = i32::from(witness.challenge[rec * RING_DEGREE + j]);
        }
        let ch = slot_residues(&c_poly);
        let c_base = rec * RING_DEGREE;
        for s in 0..RING_DEGREE {
            let mut sum_t = Ext6::ZERO;
            for row in 0..MODULE_K {
                let lam = draws.lambda[row * RING_DEGREE + s];
                let t_word = expanded_t1[owner][row][s];
                sum_t = sum_t + ext6_mul_ref(lam, Ext6::from_base(t_word));
            }
            raw_uc[c_base + s] = Ext6::ZERO - sum_t;
            raw_c[c_base + s] = Ext6::from_base(ch[s]);
        }
    }

    // Round 0: wide univariate round over D_M, sending M - 1 off-grid values.
    let mut wide_evals = [Ext6::ZERO; WIDE_EVALS];
    for (p, eval_slot) in wide_evals.iter_mut().enumerate() {
        let lm: [Ext6; WIDE_FOLD] = core::array::from_fn(|m| Ext6::from_base(OFF_GRID_MOD_Q[p][m]));
        let mut sum_p = Ext6::ZERO;
        for q in 0..q_count {
            let mut block_sum = Ext6::ZERO;
            let rec_base = q * WIDE_FOLD;
            for cell in 0..CELLS_PER_RECORD {
                let mut uz_x = Ext6::ZERO;
                let mut z_x = Ext6::ZERO;
                let mut y_x = Ext6::ZERO;
                for m in 0..WIDE_FOLD {
                    let idx = (rec_base + m) * CELLS_PER_RECORD + cell;
                    uz_x = uz_x + ext6_mul_ref(lm[m], raw_uz[idx]);
                    z_x = z_x + ext6_mul_ref(lm[m], raw_z[idx]);
                    y_x = y_x + ext6_mul_ref(lm[m], raw_y[idx]);
                }
                block_sum =
                    block_sum + ext6_mul_ref(uz_x, z_x) - ext6_mul_ref(draws.lambda[cell], y_x);
            }
            for s in 0..RING_DEGREE {
                let mut uc_x = Ext6::ZERO;
                let mut c_x = Ext6::ZERO;
                for m in 0..WIDE_FOLD {
                    let idx = (rec_base + m) * RING_DEGREE + s;
                    uc_x = uc_x + ext6_mul_ref(lm[m], raw_uc[idx]);
                    c_x = c_x + ext6_mul_ref(lm[m], raw_c[idx]);
                }
                block_sum = block_sum + ext6_mul_ref(uc_x, c_x);
            }
            sum_p = sum_p + ext6_mul_ref(eq_tail[q], block_sum);
        }
        *eval_slot = sum_p;
    }
    for &val in &wide_evals {
        send_ext6(channel, val)?;
    }
    bind_draw_list(channel, [(native_site(1, 0), DRAW_KIND_BLOCK)])?;
    channel.work(WorkClass::NativeRound.bits())?;
    let r_top = draw_ext6_element_prebound(channel, 1, 0)?;
    let mut running_claim = eval_wide_round(&wide_evals, r_top);
    let w_top = lagrange_grid(r_top);

    // Fold records -> q_count at r_top using w_top.
    let folded_cells = q_count * CELLS_PER_RECORD;
    let mut wz = vec![Ext6::ZERO; folded_cells];
    let mut wy = vec![Ext6::ZERO; folded_cells];
    let mut wc = vec![Ext6::ZERO; folded_cells];
    let mut zv = vec![Ext6::ZERO; folded_cells];
    let mut yv = vec![Ext6::ZERO; folded_cells];
    let mut cv = vec![Ext6::ZERO; folded_cells];

    for q in 0..q_count {
        let eq = eq_tail[q];
        let neg_eq = Ext6::ZERO - eq;
        let rec_base = q * WIDE_FOLD;
        let dst_base = q * CELLS_PER_RECORD;
        for cell in 0..CELLS_PER_RECORD {
            let mut uz_f = Ext6::ZERO;
            let mut z_f = Ext6::ZERO;
            let mut y_f = Ext6::ZERO;
            for m in 0..WIDE_FOLD {
                let idx = (rec_base + m) * CELLS_PER_RECORD + cell;
                uz_f = uz_f + ext6_mul_ref(w_top[m], raw_uz[idx]);
                z_f = z_f + ext6_mul_ref(w_top[m], raw_z[idx]);
                y_f = y_f + ext6_mul_ref(w_top[m], raw_y[idx]);
            }
            wz[dst_base + cell] = ext6_mul_ref(eq, uz_f);
            zv[dst_base + cell] = z_f;
            wy[dst_base + cell] = ext6_mul_ref(neg_eq, draws.lambda[cell]);
            yv[dst_base + cell] = y_f;
        }
        for s in 0..RING_DEGREE {
            let mut uc_f = Ext6::ZERO;
            let mut c_f = Ext6::ZERO;
            for m in 0..WIDE_FOLD {
                let idx = (rec_base + m) * RING_DEGREE + s;
                uc_f = uc_f + ext6_mul_ref(w_top[m], raw_uc[idx]);
                c_f = c_f + ext6_mul_ref(w_top[m], raw_c[idx]);
            }
            wc[dst_base + s] = ext6_mul_ref(eq, uc_f);
            cv[dst_base + s] = c_f;
        }
    }

    let multilinear_rounds = tail_vars + CELL_VARIABLES;
    let mut challenges = Vec::with_capacity(multilinear_rounds);

    let fold_ref = |tbl: &mut Vec<Ext6>, r: Ext6| {
        let half = tbl.len() / 2;
        for i in 0..half {
            let lo = tbl[i];
            let hi = tbl[i + half];
            tbl[i] = lo + ext6_mul_ref(r, hi - lo);
        }
        tbl.truncate(half);
    };

    for idx in 0..multilinear_rounds {
        let round = 1 + idx;
        let half = wz.len() / 2;
        let mut c0 = Ext6::ZERO;
        let mut c2 = Ext6::ZERO;
        for i in 0..half {
            c0 = c0
                + ext6_mul_ref(wz[i], zv[i])
                + ext6_mul_ref(wy[i], yv[i])
                + ext6_mul_ref(wc[i], cv[i]);
            c2 = c2
                + ext6_mul_ref(wz[i + half] - wz[i], zv[i + half] - zv[i])
                + ext6_mul_ref(wy[i + half] - wy[i], yv[i + half] - yv[i])
                + ext6_mul_ref(wc[i + half] - wc[i], cv[i + half] - cv[i]);
        }
        send_ext6(channel, c0)?;
        send_ext6(channel, c2)?;
        bind_draw_list(channel, [(native_site(1, round as u32), DRAW_KIND_BLOCK)])?;
        channel.work(WorkClass::NativeRound.bits())?;
        let r = draw_ext6_element_prebound(channel, 1, round as u32)?;
        let c1 = running_claim - c0 - c0 - c2;
        running_claim = c0 + ext6_mul_ref(r, c1 + ext6_mul_ref(r, c2));
        challenges.push(r);

        fold_ref(&mut wz, r);
        fold_ref(&mut zv, r);
        fold_ref(&mut wy, r);
        fold_ref(&mut yv, r);
        fold_ref(&mut wc, r);
        fold_ref(&mut cv, r);
    }

    let terminal = [zv[0], yv[0], cv[0]];
    let honest_eval = ext6_mul_ref(wz[0], terminal[0])
        + ext6_mul_ref(wy[0], terminal[1])
        + ext6_mul_ref(wc[0], terminal[2]);
    if !allow_unsatisfied && honest_eval != running_claim {
        return Err(AkitaError::InvalidProof);
    }
    absorb_event(channel, native_terminal_label(PARAMETER_SET), &[])?;
    for &val in &terminal {
        send_ext6(channel, val)?;
    }
    let pair = draw_pair_for::<MlDsa44, _>(channel)?;
    let target = batched_target(terminal, pair);
    let r_low = challenges[tail_vars..].to_vec();
    let r_tail = challenges[..tail_vars].to_vec();
    let record_weights = wide_record_weights(r_top, &r_tail);
    Ok(NativeRoundOutput {
        draws,
        r_top,
        r_tail,
        r_low,
        record_weights,
        terminal,
        pair,
        target,
        last_claim: running_claim,
        diagnostics: crate::protocol::native_sumcheck::RoundDiagnostics {
            transformed: Default::default(),
            coefficients: Vec::new(),
            tables: Default::default(),
            factors: [Ext6::ZERO; 3],
            off_grid: wide_evals,
        },
    })
}

pub(super) fn assert_prover_matches_reference(
    label: &str,
    records: usize,
    distinct_keys: &[RecordKey<'_>],
    record_keys: &[usize],
    witness: &NativeWitness<'_>,
    allow_unsatisfied: bool,
) {
    let fault = if allow_unsatisfied {
        NativeFault::AllowUnsatisfied
    } else {
        NativeFault::None
    };
    let mut fast_ch = new_prover_channel(DOMAIN, label.as_bytes()).expect("fast chan");
    let fast_out =
        prove_raw_native_sumcheck::<MlDsa44, { MlDsa44::K }, { MlDsa44::CELLS_PER_RECORD }>(
            &mut fast_ch,
            records,
            distinct_keys,
            record_keys,
            witness,
            fault,
        )
        .unwrap_or_else(|e| panic!("{label}: fast prover failed: {e:?}"));
    let fast_stream = fast_ch.narg_string().to_vec();

    let mut ref_ch = new_prover_channel(DOMAIN, label.as_bytes()).expect("ref chan");
    let ref_out = prove_native_sumcheck_reference(
        &mut ref_ch,
        records,
        distinct_keys,
        record_keys,
        witness,
        allow_unsatisfied,
    )
    .unwrap_or_else(|e| panic!("{label}: reference prover failed: {e:?}"));
    let ref_stream = ref_ch.narg_string().to_vec();

    assert_eq!(
        fast_stream, ref_stream,
        "{label}: transcript stream mismatch"
    );
    assert_eq!(
        fast_out.terminal, ref_out.terminal,
        "{label}: terminal mismatch"
    );
    assert_eq!(fast_out.target, ref_out.target, "{label}: target mismatch");
    assert_eq!(
        fast_out.last_claim, ref_out.last_claim,
        "{label}: claim mismatch"
    );

    let mut v_ch = new_verifier_channel(DOMAIN, label.as_bytes(), &fast_stream).expect("v chan");
    let v_out = verify_native_rounds_for::<MlDsa44>(&mut v_ch, records).expect("verify rounds");
    v_ch.check_eof().expect("eof");
    assert_eq!(
        v_out.terminal, fast_out.terminal,
        "{label}: verifier terminal"
    );
    assert_eq!(
        v_out.last_claim, fast_out.last_claim,
        "{label}: verifier claim"
    );
}
