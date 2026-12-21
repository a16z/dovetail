use super::{
    fold, run_jobs, sum_jobs, y_cell_residue, Columns, Ext6, ParamSet, Planes, PreparedLambda,
    TailRounds, DEGREE, FOLD_TASK_CELLS, OFF_GRID_MOD_Q, RING_DEGREE, ROUNDS_TARGET, WIDE_EVALS,
    WIDE_FOLD,
};
use dovetail_mldsa_arith::{
    extension::{equality_table, reduce55, sub_residues, BaseGroupedSumTask, BaseGroupedTask},
    perkey::dot_poly_planes,
    quotient_bridge::transposed,
    quotient_native::{packed_key_bytes, slot_residues, unpack_poly_3b, PACKED_POLY_BYTES},
};
use dovetail_protocol::native::NativeDraws;
use fold::{dispatch_fold_block_wide, dispatch_init_backward_diffs, dispatch_step_backward_diffs};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

type RecordTransform<'a, const CELLS: usize> = (
    usize,
    (
        (&'a mut [u32; CELLS], &'a mut [u32; RING_DEGREE]),
        &'a mut Ext6,
    ),
);

/// A group of transformed records and the packed keys for the wide round.
/// `DISPATCH` enables x86-64 runtime dispatch or `AArch64` NEON kernels where available.
pub(super) struct WideRound<'a, P, const K: usize, const CELLS: usize, const DISPATCH: bool> {
    record_keys: &'a [usize],
    packed_keys: Vec<u8>,
    prepared_lambda: PreparedLambda,
    eq_tail: Vec<Ext6>,
    z_hat: Vec<u32>,
    c_hat: Vec<u32>,
    l_rec: Vec<Ext6>,
    marker: core::marker::PhantomData<P>,
}

impl<'a, P: ParamSet, const K: usize, const CELLS: usize, const DISPATCH: bool>
    WideRound<'a, P, K, CELLS, DISPATCH>
{
    pub(super) fn prepare(
        record_keys: &'a [usize],
        packed_keys: Vec<u8>,
        witness: &Columns<'_>,
        draws: &NativeDraws,
    ) -> Self {
        // Stable Rust needs separate const parameters for stack arrays and array chunks.
        // Reject any mismatch with the sealed marker at monomorphization time.
        const {
            assert!(K == P::K && CELLS == P::CELLS_PER_RECORD);
            assert!(P::L <= K && P::LIVE_ROW_CELLS <= CELLS);
        }
        let records = record_keys.len();
        let prepared_lambda = PreparedLambda::new(P::K, &draws.lambda);
        let eq_tail = equality_table(&draws.rho_tail);

        // Forward transforms z^, c^ and L_i = <NTT^T(lambda), y_i> directly
        // from integer y in one parallel pass without materialising y^.
        let (z_hat, c_hat, l_rec) = {
            let _t =
                tracing::info_span!(target: ROUNDS_TARGET, "dovetail.stage4_module_congruence.ntt")
                    .entered();
            let mut z_hat = vec![0_u32; records * P::CELLS_PER_RECORD];
            let mut c_hat = vec![0_u32; records * RING_DEGREE];
            let mut l_rec = vec![Ext6::ZERO; records];

            let mut lambda_t_planes = [[[0_u32; RING_DEGREE]; DEGREE]; K];
            for blk in 0..P::K {
                let t_vec = transposed(&draws.lambda[blk * RING_DEGREE..(blk + 1) * RING_DEGREE]);
                for (j, elem) in t_vec.iter().enumerate() {
                    let words = elem.words();
                    for c in 0..DEGREE {
                        lambda_t_planes[blk][c][j] = words[c];
                    }
                }
            }

            // Each transform writes one padded response and one challenge polynomial.
            // The backing vectors stay flat for the grouped folds below.
            let z_records = z_hat.as_chunks_mut::<CELLS>().0;
            let c_records = c_hat.as_chunks_mut::<RING_DEGREE>().0;
            let transform_rec = |(rec, ((z_dst, c_dst), l_dst)): RecordTransform<'_, CELLS>| {
                let base = rec * P::CELLS_PER_RECORD;
                let mut sums = [0_u64; DEGREE];
                let mut y_poly = [0_i32; RING_DEGREE];
                // The rectangular sets transform all live columns first. The
                // square set interleaves each response with its lifted row.
                let mut transform_column = |col: usize| {
                    let off = col * RING_DEGREE;
                    let src = witness.z[base + off..base + off + RING_DEGREE]
                        .try_into()
                        .expect("256 response cells");
                    z_dst[off..off + RING_DEGREE].copy_from_slice(&slot_residues(src));
                };
                if P::K != P::L {
                    for col in 0..P::L {
                        transform_column(col);
                    }
                }
                for (blk, planes) in lambda_t_planes.iter().enumerate() {
                    let off = blk * RING_DEGREE;
                    if P::K == P::L {
                        transform_column(blk);
                    }
                    let y_off = base + off;
                    for j in 0..RING_DEGREE {
                        let idx = y_off + j;
                        y_poly[j] = y_cell_residue::<P>(
                            witness.hints.high[idx],
                            witness.hints.step[idx],
                            witness.hints.sign[idx],
                            witness.low[idx],
                            witness.hints.wrap[idx],
                        );
                    }
                    dot_poly_planes(&y_poly, planes, &mut sums);
                }
                let c_base = rec * RING_DEGREE;
                let mut c_poly = [0_i32; RING_DEGREE];
                for (dst, &val) in c_poly
                    .iter_mut()
                    .zip(&witness.challenge[c_base..c_base + RING_DEGREE])
                {
                    *dst = i32::from(val);
                }
                c_dst.copy_from_slice(&slot_residues(&c_poly));
                *l_dst = Ext6::reduced(sums);
            };

            #[cfg(feature = "parallel")]
            z_records
                .par_iter_mut()
                .zip(c_records.par_iter_mut())
                .zip(l_rec.par_iter_mut())
                .enumerate()
                .for_each(transform_rec);
            #[cfg(not(feature = "parallel"))]
            z_records
                .iter_mut()
                .zip(c_records)
                .zip(l_rec.iter_mut())
                .enumerate()
                .for_each(transform_rec);

            (z_hat, c_hat, l_rec)
        };

        Self {
            record_keys,
            packed_keys,
            prepared_lambda,
            eq_tail,
            z_hat,
            c_hat,
            l_rec,
            marker: core::marker::PhantomData,
        }
    }

    /// Transformed responses, challenges and lifted-row inner products in record order.
    #[must_use]
    pub(super) fn transforms(&self) -> (&[u32], &[u32], &[Ext6]) {
        (&self.z_hat, &self.c_hat, &self.l_rec)
    }

    /// Evaluate the wide polynomial at the M - 1 off-grid points.
    #[must_use]
    pub(super) fn evaluate(&self) -> [Ext6; WIDE_EVALS] {
        let Self {
            record_keys,
            packed_keys,
            prepared_lambda,
            eq_tail,
            ..
        } = self;
        let (z_hat, c_hat, l_rec) = self.transforms();
        let q_count = record_keys.len() / WIDE_FOLD;
        let key_bytes = packed_key_bytes(P::SET);
        let mut lambda_planes = [[[0_u32; RING_DEGREE]; DEGREE]; K];
        for row in 0..P::K {
            for k in 0..DEGREE {
                lambda_planes[row][k].copy_from_slice(prepared_lambda.row_plane(row, k));
            }
        }

        // The native draw admits only whole groups of WIDE_FOLD records.
        let z_blocks = z_hat.as_chunks::<CELLS>().0.as_chunks::<WIDE_FOLD>().0;
        let c_blocks = c_hat
            .as_chunks::<RING_DEGREE>()
            .0
            .as_chunks::<WIDE_FOLD>()
            .0;
        let eval_wide_block = |q: usize| -> [Ext6; WIDE_EVALS] {
            let base_rec = q * WIDE_FOLD;
            let owners: [usize; WIDE_FOLD] = core::array::from_fn(|m| record_keys[base_rec + m]);
            let z_recs = &z_blocks[q];
            let c_recs = &c_blocks[q];

            let mut z_x = [[0_u32; CELLS]; WIDE_EVALS];
            let mut c_x = [[0_u32; RING_DEGREE]; WIDE_EVALS];
            let mut a_m = [[0_u32; RING_DEGREE]; WIDE_FOLD];

            for col in 0..P::L {
                let col_off = col * RING_DEGREE;
                for m in 0..WIDE_FOLD {
                    a_m[m].copy_from_slice(&z_recs[m][col_off..col_off + RING_DEGREE]);
                }
                dispatch_init_backward_diffs::<K, DISPATCH>(&mut a_m);
                for p in 0..WIDE_EVALS {
                    dispatch_step_backward_diffs::<K, DISPATCH>(&mut a_m);
                    z_x[p][col_off..col_off + RING_DEGREE].copy_from_slice(&a_m[WIDE_FOLD - 1]);
                }
            }
            a_m.copy_from_slice(c_recs);
            dispatch_init_backward_diffs::<K, DISPATCH>(&mut a_m);
            for p in 0..WIDE_EVALS {
                dispatch_step_backward_diffs::<K, DISPATCH>(&mut a_m);
                c_x[p] = a_m[WIDE_FOLD - 1];
            }

            let mut sums = [[0_u64; DEGREE]; WIDE_EVALS];
            let mut v_buf = [0_i32; RING_DEGREE];
            for row in 0..P::K {
                let mut acc_x = [[0_u64; RING_DEGREE]; WIDE_EVALS];
                for col in 0..P::L {
                    for m in 0..WIDE_FOLD {
                        let poly_off =
                            owners[m] * key_bytes + (row * P::L + col) * PACKED_POLY_BYTES;
                        unpack_poly_3b(
                            &packed_keys[poly_off..poly_off + PACKED_POLY_BYTES],
                            &mut a_m[m],
                        );
                    }
                    dispatch_init_backward_diffs::<K, DISPATCH>(&mut a_m);
                    let col_off = col * RING_DEGREE;
                    for p in 0..WIDE_EVALS {
                        dispatch_step_backward_diffs::<K, DISPATCH>(&mut a_m);
                        let a_tilde = &a_m[WIDE_FOLD - 1];
                        let z_col = &z_x[p][col_off..col_off + RING_DEGREE];
                        let acc_p = &mut acc_x[p];
                        for s in 0..RING_DEGREE {
                            acc_p[s] += u64::from(a_tilde[s]) * u64::from(z_col[s]);
                        }
                    }
                }
                for m in 0..WIDE_FOLD {
                    let t1_off =
                        owners[m] * key_bytes + (P::MATRIX_POLYS + row) * PACKED_POLY_BYTES;
                    unpack_poly_3b(
                        &packed_keys[t1_off..t1_off + PACKED_POLY_BYTES],
                        &mut a_m[m],
                    );
                    for w in &mut a_m[m] {
                        *w = sub_residues(0, *w);
                    }
                }
                dispatch_init_backward_diffs::<K, DISPATCH>(&mut a_m);
                for p in 0..WIDE_EVALS {
                    dispatch_step_backward_diffs::<K, DISPATCH>(&mut a_m);
                    let neg_t1 = &a_m[WIDE_FOLD - 1];
                    let c_p = &c_x[p];
                    let acc_p = &mut acc_x[p];
                    for s in 0..RING_DEGREE {
                        acc_p[s] += u64::from(neg_t1[s]) * u64::from(c_p[s]);
                    }
                }
                let planes = &lambda_planes[row];
                for p in 0..WIDE_EVALS {
                    for s in 0..RING_DEGREE {
                        v_buf[s] = reduce55(acc_x[p][s]) as i32;
                    }
                    dot_poly_planes(&v_buf, planes, &mut sums[p]);
                }
            }

            let scale_q = eq_tail[q];
            core::array::from_fn(|p| {
                let mut l_tilde = Ext6::ZERO;
                for m in 0..WIDE_FOLD {
                    l_tilde = l_tilde + l_rec[base_rec + m].mul_base(OFF_GRID_MOD_Q[p][m]);
                }
                scale_q * (Ext6::reduced(sums[p]) - l_tilde)
            })
        };

        #[cfg(feature = "parallel")]
        let wide_evals = (0..q_count)
            .into_par_iter()
            .fold(
                || [Ext6::ZERO; WIDE_EVALS],
                |mut acc, q| {
                    let row = eval_wide_block(q);
                    for p in 0..WIDE_EVALS {
                        acc[p] = acc[p] + row[p];
                    }
                    acc
                },
            )
            .reduce(
                || [Ext6::ZERO; WIDE_EVALS],
                |mut a, b| {
                    for p in 0..WIDE_EVALS {
                        a[p] = a[p] + b[p];
                    }
                    a
                },
            );
        #[cfg(not(feature = "parallel"))]
        let wide_evals = {
            let mut acc = [Ext6::ZERO; WIDE_EVALS];
            for q in 0..q_count {
                let row = eval_wide_block(q);
                for p in 0..WIDE_EVALS {
                    acc[p] = acc[p] + row[p];
                }
            }
            acc
        };

        wide_evals
    }

    /// Fold M records into one and fuse the first tail-round pair sums.
    #[must_use]
    pub(super) fn fold(self, w_top: [Ext6; WIDE_FOLD]) -> TailRounds {
        let Self {
            record_keys,
            packed_keys,
            prepared_lambda,
            eq_tail,
            z_hat,
            c_hat,
            l_rec,
            ..
        } = self;
        let q_count = record_keys.len() / WIDE_FOLD;
        let key_bytes = packed_key_bytes(P::SET);
        let wy_rec: Vec<Ext6> = eq_tail.iter().map(|&e| -e).collect();
        let l_tail: Vec<Ext6> = (0..q_count)
            .map(|q| {
                let base_rec = q * WIDE_FOLD;
                let mut acc = Ext6::ZERO;
                for m in 0..WIDE_FOLD {
                    acc = acc + w_top[m] * l_rec[base_rec + m];
                }
                acc
            })
            .collect();
        drop(l_rec);

        let lam_fold: [PreparedLambda; WIDE_FOLD] =
            core::array::from_fn(|m| prepared_lambda.scaled(w_top[m]));

        let mut uz = Planes::zeroed(q_count * P::CELLS_PER_RECORD);
        let mut uc = Planes::zeroed(q_count * RING_DEGREE);
        {
            let z_chunks = uz.chunks_mut(P::CELLS_PER_RECORD);
            let c_chunks = uc.chunks_mut(RING_DEGREE);
            let tasks: Vec<_> = z_chunks.into_iter().zip(c_chunks).enumerate().collect();

            type WideRow<'a> = (usize, ([&'a mut [u32]; DEGREE], [&'a mut [u32]; DEGREE]));
            let build_block = |(q, (mut z_chunk, mut c_chunk)): WideRow<'_>| {
                let base_rec = q * WIDE_FOLD;
                let owners: [usize; WIDE_FOLD] =
                    core::array::from_fn(|m| record_keys[base_rec + m]);
                let eq_scale = eq_tail[q];
                let mut polys = [[[0_u32; RING_DEGREE]; K]; WIDE_FOLD];
                for col in 0..P::L {
                    for m in 0..WIDE_FOLD {
                        let key_off = owners[m] * key_bytes;
                        for row in 0..P::K {
                            let poly_off = key_off + (row * P::L + col) * PACKED_POLY_BYTES;
                            unpack_poly_3b(
                                &packed_keys[poly_off..poly_off + PACKED_POLY_BYTES],
                                &mut polys[m][row],
                            );
                        }
                    }
                    let base = col * RING_DEGREE;
                    let mut z_blk: [&mut [u32]; DEGREE] =
                        z_chunk.each_mut().map(|p| &mut p[base..base + RING_DEGREE]);
                    dispatch_fold_block_wide::<K, DISPATCH>(
                        &polys, &lam_fold, eq_scale, false, &mut z_blk,
                    );
                }
                for m in 0..WIDE_FOLD {
                    let key_off = owners[m] * key_bytes;
                    for row in 0..P::K {
                        let poly_off = key_off + (P::MATRIX_POLYS + row) * PACKED_POLY_BYTES;
                        unpack_poly_3b(
                            &packed_keys[poly_off..poly_off + PACKED_POLY_BYTES],
                            &mut polys[m][row],
                        );
                    }
                }
                dispatch_fold_block_wide::<K, DISPATCH>(
                    &polys,
                    &lam_fold,
                    eq_scale,
                    true,
                    &mut c_chunk,
                );
            };

            #[cfg(feature = "parallel")]
            tasks.into_par_iter().for_each(build_block);
            #[cfg(not(feature = "parallel"))]
            for task in tasks {
                build_block(task);
            }
        }
        drop(packed_keys);

        let (z_tbl, c_tbl, next_sums) = if q_count >= 2 {
            let ((z_tbl, sz), (c_tbl, sc)) = dovetail_proof::parallel::join(
                || {
                    Planes::fold_base_grouped_sum_with::<WIDE_FOLD, _>(
                        &uz,
                        &z_hat,
                        P::CELLS_PER_RECORD,
                        w_top,
                        FOLD_TASK_CELLS,
                        |tasks| sum_jobs(tasks, BaseGroupedSumTask::run),
                    )
                },
                || {
                    Planes::fold_base_grouped_sum_with::<WIDE_FOLD, _>(
                        &uc,
                        &c_hat,
                        RING_DEGREE,
                        w_top,
                        FOLD_TASK_CELLS,
                        |tasks| sum_jobs(tasks, BaseGroupedSumTask::run),
                    )
                },
            );
            drop(z_hat);
            drop(c_hat);
            (z_tbl, c_tbl, Some([sz[0] + sc[0], sz[1] + sc[1]]))
        } else {
            let z_tbl = Planes::folded_base_grouped::<WIDE_FOLD>(
                &z_hat,
                P::CELLS_PER_RECORD,
                w_top,
                FOLD_TASK_CELLS,
                |tasks| run_jobs(tasks, BaseGroupedTask::run),
            );
            drop(z_hat);
            let c_tbl = Planes::folded_base_grouped::<WIDE_FOLD>(
                &c_hat,
                RING_DEGREE,
                w_top,
                FOLD_TASK_CELLS,
                |tasks| run_jobs(tasks, BaseGroupedTask::run),
            );
            drop(c_hat);
            (z_tbl, c_tbl, None)
        };

        TailRounds {
            uz,
            uc,
            z_tbl,
            c_tbl,
            wy_rec,
            l_tail,
            next_zc_sums: next_sums,
        }
    }
}
