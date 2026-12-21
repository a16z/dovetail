use super::super::*;
use crate::bit_table::claims::{eq_at_index_lsb, eq_table_lsb, split_binding_point};
use crate::bit_table::layout::{TableLayout, V_RESIDUE_BITS};
use dovetail_mldsa::params::Q;
use dovetail_mldsa_arith::quotient_bridge::factor_lifts;
use dovetail_verifier::bit_test::{compute_residue_tie_targets, eval_residue_tie_weight};

fn compute_residue_tie_targets_ref(
    record_weights: &[Ext6],
    target: Ext6,
    clear: ClearQuotients,
) -> [Ext2; DEGREE] {
    let mut omega_sums = [0_i128; DEGREE];
    for &e_i in record_weights {
        let lifts = factor_lifts(e_i);
        for t in 0..DEGREE {
            let mut row_sum = 0_i64;
            for u in 0..DEGREE {
                row_sum += i64::from(lifts[t][u]);
            }
            omega_sums[t] += i128::from(row_sum);
        }
    }
    let t_words = target.words();
    let q_128 = i128::from(Q_MODULUS);
    let shift_128 = i128::from(V_RESIDUE_HALF_SHIFT);
    core::array::from_fn(|t| {
        let val =
            i128::from(t_words[t]) + q_128 * i128::from(clear.0[t]) + shift_128 * omega_sums[t];
        Ext2::lift_base(fp_from_i128(val))
    })
}

fn eval_residue_tie_weight_ref<P: ParamSet>(
    layout: &TableLayout<P>,
    log_records: usize,
    record_weights: &[Ext6],
    beta_res: &[Ext2; DEGREE],
    binding_point: &[Ext2],
) -> Ext2 {
    let (r_slice, r_t, r_i) = split_binding_point(layout, log_records, binding_point);
    let eq_s = eq_at_index_lsb(&r_slice, layout.v_res_slice());
    let eq_i = eq_table_lsb(&r_i);
    let mut b_u = [Ext2::zero(); DEGREE];
    for u in 0..DEGREE {
        let mut acc = Ext2::zero();
        for k in (0..V_RESIDUE_BITS).rev() {
            acc = acc + acc + eq_i[u * V_RESIDUE_BITS + k];
        }
        b_u[u] = eq_s * acc;
    }
    let eq_t = eq_table_lsb(&r_t);
    let half_q = ((Q - 1) / 2) as i32;
    let half_q_ext = Ext2::lift_base(Fp::from_u64(half_q as u64));
    let mut limb_sums = [[[0_u128; 4]; DEGREE]; DEGREE];
    for (eq_chunk, rec_chunk) in eq_t.chunks(256).zip(record_weights.chunks(256)) {
        let mut blk = [[[0_u64; 4]; DEGREE]; DEGREE];
        for (&eq_val, &e_i) in eq_chunk.iter().zip(rec_chunk) {
            let c0 = eq_val.c0().to_canonical_u64();
            let c1 = eq_val.c1().to_canonical_u64();
            let l0 = u64::from(c0 as u32);
            let l1 = c0 >> 32;
            let l2 = u64::from(c1 as u32);
            let l3 = c1 >> 32;
            let lifts = factor_lifts(e_i);
            for t in 0..DEGREE {
                for u in 0..DEGREE {
                    let sh = u64::from((lifts[t][u] + half_q) as u32);
                    blk[t][u][0] += l0 * sh;
                    blk[t][u][1] += l1 * sh;
                    blk[t][u][2] += l2 * sh;
                    blk[t][u][3] += l3 * sh;
                }
            }
        }
        for t in 0..DEGREE {
            for u in 0..DEGREE {
                for l in 0..4 {
                    limb_sums[t][u][l] += u128::from(blk[t][u][l]);
                }
            }
        }
    }
    let mut total = Ext2::zero();
    for t in 0..DEGREE {
        let mut row_acc = Ext2::zero();
        for u in 0..DEGREE {
            let ls = limb_sums[t][u];
            let s_tu = Ext2::new(
                Fp::from_u128(ls[0] + (ls[1] << 32)),
                Fp::from_u128(ls[2] + (ls[3] << 32)),
            ) - half_q_ext;
            row_acc += b_u[u] * s_tu;
        }
        total += beta_res[t] * row_acc;
    }
    total
}

pub(super) fn check_diagonal_form<P: ParamSet>() {
    let layout = &P::LAYOUT;
    let log_records = 9_usize;
    let n = 1_usize << log_records;
    let log_n = layout.log_n(log_records);
    let half = (Q - 1) / 2;

    // Crafted extremal Ext6 residues plus pseudo-random elements.
    let mut rng = 0x1234_5678_9abc_def1_u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut record_weights: Vec<Ext6> = (0..n)
        .map(|i| match i {
            0 => Ext6::ZERO,
            1 => Ext6::new([Q - 1; DEGREE]).unwrap(),
            2 => Ext6::new([half; DEGREE]).unwrap(),
            3 => Ext6::new([half + 1; DEGREE]).unwrap(),
            4 => Ext6::new([0, 1, half, half + 1, Q - 2, Q - 1]).unwrap(),
            _ => Ext6::reduced(core::array::from_fn(|_| next_u64())),
        })
        .collect();
    let target = Ext6::reduced(core::array::from_fn(|_| next_u64()));
    let clear = ClearQuotients([-123_456, 0, 77_777, -1, 9_999_999, -42]);
    let beta_res: [Ext2; DEGREE] =
        core::array::from_fn(|_| Ext2::new(Fp::from_u64(next_u64()), Fp::from_u64(next_u64())));
    let binding_point: Vec<Ext2> = (0..log_n)
        .map(|_| Ext2::new(Fp::from_u64(next_u64()), Fp::from_u64(next_u64())))
        .collect();

    assert_eq!(
        compute_residue_tie_targets(&record_weights, target, clear),
        compute_residue_tie_targets_ref(&record_weights, target, clear)
    );
    let expected_w = eval_residue_tie_weight_ref(
        layout,
        log_records,
        &record_weights,
        &beta_res,
        &binding_point,
    );
    let actual_w = eval_residue_tie_weight(
        layout,
        log_records,
        &record_weights,
        &beta_res,
        &binding_point,
    );
    assert_eq!(actual_w, expected_w);

    // Mutation control: altering one coordinate in `record_weights` changes both target and weight.
    let clean_t = compute_residue_tie_targets(&record_weights, target, clear);
    let mut words = record_weights[7].words();
    words[3] = (words[3] + 1) % Q;
    record_weights[7] = Ext6::new(words).unwrap();
    assert_ne!(
        compute_residue_tie_targets(&record_weights, target, clear),
        clean_t
    );
    assert_ne!(
        eval_residue_tie_weight(
            layout,
            log_records,
            &record_weights,
            &beta_res,
            &binding_point
        ),
        expected_w
    );
}

pub(super) fn check_wide_fold<P: ParamSet>() {
    use dovetail_protocol::native::{wide_record_weights, WIDE_FOLD_LOG};
    let layout = &P::LAYOUT;
    let log_records = 8;
    let top = Ext6::new([3, 1, 4, 1, 5, 9]).unwrap();
    let tail: Vec<_> = (0..log_records - WIDE_FOLD_LOG)
        .map(|i| Ext6::from_base(i as u32 + 11))
        .collect();
    let weights = wide_record_weights(top, &tail);
    assert_eq!(weights.len(), 1 << log_records);
    let clear = ClearQuotients([7, -3, 5, -11, 13, -17]);
    let beta = core::array::from_fn(|t| Ext2::from_u64(t as u64 + 2));
    let point: Vec<_> = (0..layout.log_n(log_records))
        .map(|i| Ext2::from_u64(i as u64 + 5))
        .collect();
    assert_eq!(
        compute_residue_tie_targets(&weights, top, clear),
        compute_residue_tie_targets_ref(&weights, top, clear),
    );
    assert_eq!(
        eval_residue_tie_weight(layout, log_records, &weights, &beta, &point),
        eval_residue_tie_weight_ref(layout, log_records, &weights, &beta, &point),
    );
}

#[cfg(feature = "parallel-verifier")]
pub(super) fn check_parallel_weight<P: ParamSet>() {
    let layout = &P::LAYOUT;
    let log_records = 12_usize;
    let n = 1_usize << log_records;
    let log_n = layout.log_n(log_records);
    let mut rng = 0x0123_4567_89ab_cdef_u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let record_weights: Vec<Ext6> = (0..n)
        .map(|_| Ext6::reduced(core::array::from_fn(|_| next_u64())))
        .collect();
    let beta_res: [Ext2; DEGREE] =
        core::array::from_fn(|_| Ext2::new(Fp::from_u64(next_u64()), Fp::from_u64(next_u64())));
    let binding_point: Vec<Ext2> = (0..log_n)
        .map(|_| Ext2::new(Fp::from_u64(next_u64()), Fp::from_u64(next_u64())))
        .collect();

    let run_on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                eval_residue_tie_weight(
                    layout,
                    log_records,
                    &record_weights,
                    &beta_res,
                    &binding_point,
                )
            })
    };
    let serial = run_on(1);
    let parallel = run_on(4);
    assert_eq!(parallel, serial);
    assert_eq!(
        serial,
        eval_residue_tie_weight_ref(
            layout,
            log_records,
            &record_weights,
            &beta_res,
            &binding_point
        )
    );
}
