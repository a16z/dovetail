//! Native module-congruence prover rounds and clear quotients.

#![allow(
    clippy::cast_possible_wrap,
    clippy::items_after_statements,
    clippy::large_stack_arrays,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use crate::arithmetic::ArithmeticWitness as Columns;
use akita_error::AkitaError;
use dovetail_mldsa::params::{Q, RING_DEGREE};
use dovetail_mldsa_arith::{
    extension::{inner_product, pair_sums, reduce55, sub_residues, Ext6, Planes, DEGREE},
    quotient_native::{slot_residues, PreparedLambda},
};
use dovetail_protocol::native::{WIDE_EVALS, WIDE_FOLD};
use dovetail_types::ParamSet;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

mod fold;
mod grid;
mod hooks;
mod keys;
mod prover;
mod wide;
use fold::{lift_prepared_rows, y_cell_residue, BIND_TASK_RECORDS};
use grid::OFF_GRID_MOD_Q;
pub use hooks::NativeHooks;
pub use keys::KeyTransforms;
pub use prover::{prove_native_sumcheck_for, send_clear_for};
use wide::WideRound;

#[cfg(feature = "test-support")]
pub mod test_support {
    pub use super::fold::BIND_TASK_RECORDS;
    pub use super::fold::{
        fold_block_wide, init_backward_diffs, step_backward_diffs, y_cell_residue,
    };
    pub use super::grid::OFF_GRID_MOD_Q;
    pub use super::hooks::Observer;
    pub use super::keys::pack_keys;
    pub use super::prover::{prove_observed, run_native_rounds, send_ext6, send_words};
}

// Keep the original facade target for existing trace filters.
const ROUNDS_TARGET: &str = "dovetail::protocol::native_sumcheck::rounds";
const Q64: u64 = Q as u64;

const FOLD_TASK_CELLS: usize = 1 << 13;
const MIN_FOLD_TASK_CELLS: usize = 512;

#[inline]
fn adaptive_task_cells(pairs: usize) -> usize {
    pairs
        .div_ceil(56)
        .clamp(MIN_FOLD_TASK_CELLS, FOLD_TASK_CELLS)
}

fn run_jobs<T: Send>(jobs: Vec<T>, f: impl Fn(T) + Sync + Send) {
    #[cfg(feature = "parallel")]
    jobs.into_par_iter().for_each(f);
    #[cfg(not(feature = "parallel"))]
    jobs.into_iter().for_each(f);
}

fn sum_jobs<T: Send>(jobs: Vec<T>, f: impl Fn(T) -> [Ext6; 2] + Sync + Send) -> [Ext6; 2] {
    #[cfg(feature = "parallel")]
    {
        jobs.into_par_iter()
            .map(f)
            .reduce(|| [Ext6::ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
    }
    #[cfg(not(feature = "parallel"))]
    {
        jobs.into_iter()
            .map(f)
            .fold([Ext6::ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
    }
}

fn parallel_pair_sums(weights: &Planes, values: &Planes) -> [Ext6; 2] {
    let half = weights.len() / 2;
    let task_cells = adaptive_task_cells(half);
    if half <= task_cells {
        return pair_sums(weights, values, 0, half);
    }
    let starts: Vec<usize> = (0..half).step_by(task_cells).collect();
    sum_jobs(starts, |s| {
        pair_sums(weights, values, s, (s + task_cells).min(half))
    })
}

fn vec_pair_sums(w: &[Ext6], v: &[Ext6]) -> [Ext6; 2] {
    debug_assert_eq!(w.len(), v.len());
    let half = w.len() / 2;
    let mut c0 = Ext6::ZERO;
    let mut c2 = Ext6::ZERO;
    for i in 0..half {
        let w0 = w[i];
        let v0 = v[i];
        c0 = c0 + w0 * v0;
        c2 = c2 + (w[i + half] - w0) * (v[i + half] - v0);
    }
    [c0, c2]
}

fn fold_ext6_vec(table: &mut Vec<Ext6>, r: Ext6) {
    let half = table.len() / 2;
    for i in 0..half {
        let lo = table[i];
        table[i] = lo + r * (table[i + half] - lo);
    }
    table.truncate(half);
}

/// Record tables after the wide fold, including any fused pair sums.
struct TailRounds {
    uz: Planes,
    uc: Planes,
    z_tbl: Planes,
    c_tbl: Planes,
    wy_rec: Vec<Ext6>,
    l_tail: Vec<Ext6>,
    next_zc_sums: Option<[Ext6; 2]>,
}

impl TailRounds {
    /// Send each pair of coefficients and fold at the returned challenge.
    fn run(
        &mut self,
        tail_vars: usize,
        mut send_round: impl FnMut(Ext6, Ext6) -> Result<Ext6, AkitaError>,
    ) -> Result<(), AkitaError> {
        let Self {
            uz,
            uc,
            z_tbl,
            c_tbl,
            wy_rec,
            l_tail,
            next_zc_sums,
        } = self;
        let _r = tracing::info_span!(target: ROUNDS_TARGET, "dovetail.stage4_module_congruence.tail_rounds").entered();
        for round in 1..=tail_vars {
            let [c0_zc, c2_zc] = if let Some(s) = next_zc_sums.take() {
                s
            } else {
                let sz = parallel_pair_sums(uz, z_tbl);
                let sc = parallel_pair_sums(uc, c_tbl);
                [sz[0] + sc[0], sz[1] + sc[1]]
            };
            let [c0_y, c2_y] = vec_pair_sums(wy_rec, l_tail);
            let r = send_round(c0_zc + c0_y, c2_zc + c2_y)?;
            fold_ext6_vec(wy_rec, r);
            fold_ext6_vec(l_tail, r);

            if round < tail_vars && uz.len() >= 4 && uc.len() >= 4 {
                let z_cells = adaptive_task_cells(uz.len() / 4);
                let c_cells = adaptive_task_cells(uc.len() / 4);
                let (sz, sc) = dovetail_proof::parallel::join(
                    || {
                        uz.fold_sum_with(z_tbl, r, z_cells, |tasks| {
                            sum_jobs(tasks, dovetail_mldsa_arith::extension::FoldSumTask::run)
                        })
                    },
                    || {
                        uc.fold_sum_with(c_tbl, r, c_cells, |tasks| {
                            sum_jobs(tasks, dovetail_mldsa_arith::extension::FoldSumTask::run)
                        })
                    },
                );
                *next_zc_sums = Some([sz[0] + sc[0], sz[1] + sc[1]]);
            } else {
                let z_cells = adaptive_task_cells(uz.len() / 2);
                let c_cells = adaptive_task_cells(uc.len() / 2);
                dovetail_proof::parallel::join(
                    || {
                        uz.fold_with(r, z_cells, |tasks| {
                            run_jobs(tasks, dovetail_mldsa_arith::extension::FoldTask::run);
                        });
                        z_tbl.fold_with(r, z_cells, |tasks| {
                            run_jobs(tasks, dovetail_mldsa_arith::extension::FoldTask::run);
                        });
                    },
                    || {
                        uc.fold_with(r, c_cells, |tasks| {
                            run_jobs(tasks, dovetail_mldsa_arith::extension::FoldTask::run);
                        });
                        c_tbl.fold_with(r, c_cells, |tasks| {
                            run_jobs(tasks, dovetail_mldsa_arith::extension::FoldTask::run);
                        });
                    },
                );
            }
        }

        Ok(())
    }

    /// After the tail rounds, the remaining record weight scales every live row.
    #[must_use]
    fn into_cells<P: ParamSet>(self, lambda: &[Ext6], y_tbl: Planes) -> CellRounds {
        let Self {
            uz,
            uc,
            z_tbl,
            c_tbl,
            wy_rec,
            ..
        } = self;
        let wy_scale = wy_rec[0];
        let mut wy_elems: Vec<Ext6> = lambda.iter().map(|&l| wy_scale * l).collect();
        if P::K < P::BLOCKS {
            wy_elems.resize(P::CELLS_PER_RECORD, Ext6::ZERO);
        }
        let wy_tbl = Planes::from_elements(&wy_elems);

        CellRounds {
            uz,
            wy_tbl,
            uc,
            z_tbl,
            y_tbl,
            c_tbl,
        }
    }
}

/// Fold integer y with weights `L_m(r_top) * eq(r_tail, q)` for record `Mq + m`.
#[must_use]
fn bind_coefficients<P: ParamSet, const CELLS: usize>(
    witness: &Columns<'_>,
    record_weights: &[Ext6],
) -> Vec<[u32; DEGREE]> {
    // Each chunk accumulates at most BIND_TASK_RECORDS = 512 products of two
    // canonical words (< q): sums[k][cell] <= 512 * (q - 1)^2 < 2^55 < 2^64.
    let bind_chunk = |(chunk_idx, weights): (usize, &[Ext6])| -> Vec<[u32; DEGREE]> {
        // Zero the 48 or 96 KiB buffer on the heap without a worker-stack temporary.
        let mut storage = vec![0_u64; DEGREE * CELLS];
        let (sums, _) = storage.as_chunks_mut::<CELLS>();
        let rec_start = chunk_idx * BIND_TASK_RECORDS;
        let mut y_rec = [0_u32; CELLS];
        for (offset, &weight) in weights.iter().enumerate() {
            let base = (rec_start + offset) * P::CELLS_PER_RECORD;
            lift_prepared_rows::<P>(witness, base, &mut y_rec);
            let words = weight.words();
            for (plane, w) in sums.iter_mut().zip(words) {
                let factor = u64::from(w);
                for (acc, &y_val) in plane.iter_mut().zip(&y_rec) {
                    *acc += factor * u64::from(y_val);
                }
            }
        }
        (0..CELLS)
            .map(|cell| core::array::from_fn(|k| (sums[k][cell] % Q64) as u32))
            .collect()
    };

    let combine = |mut left: Vec<[u32; DEGREE]>, right: Vec<[u32; DEGREE]>| {
        for (l, r) in left.iter_mut().zip(&right) {
            for k in 0..DEGREE {
                let s = l[k] + r[k];
                l[k] = if s >= Q { s - Q } else { s };
            }
        }
        left
    };
    #[cfg(feature = "parallel")]
    {
        record_weights
            .par_chunks(BIND_TASK_RECORDS)
            .enumerate()
            .map(bind_chunk)
            .reduce(|| vec![[0_u32; DEGREE]; P::CELLS_PER_RECORD], combine)
    }
    #[cfg(not(feature = "parallel"))]
    record_weights
        .chunks(BIND_TASK_RECORDS)
        .enumerate()
        .map(bind_chunk)
        .fold(vec![[0_u32; DEGREE]; P::CELLS_PER_RECORD], combine)
}

/// By linearity, binding before the NTT needs only six transforms per live row.
#[must_use]
fn transform_y<P: ParamSet, const CELLS: usize>(coeff_bound: &[[u32; DEGREE]]) -> Planes {
    let mut y_elems = vec![Ext6::ZERO; CELLS];
    let mut y_words = vec![[0_u32; DEGREE]; CELLS];
    for k in 0..DEGREE {
        for blk in 0..P::K {
            let off = blk * RING_DEGREE;
            let mut poly = [0_i32; RING_DEGREE];
            for j in 0..RING_DEGREE {
                poly[j] = coeff_bound[off + j][k] as i32;
            }
            let ntt_res = slot_residues(&poly);
            for j in 0..RING_DEGREE {
                y_words[off + j][k] = ntt_res[j];
            }
        }
    }
    for (dst, words) in y_elems.iter_mut().zip(y_words) {
        *dst = Ext6::new(words).expect("ntt residues below q");
    }
    Planes::from_elements(&y_elems)
}

/// The three weight and value pairs for block and slot rounds.
struct CellRounds {
    uz: Planes,
    wy_tbl: Planes,
    uc: Planes,
    z_tbl: Planes,
    y_tbl: Planes,
    c_tbl: Planes,
}

fn fold_small(table: &mut Planes, r: Ext6, cells: usize) {
    table.fold_with(r, cells, |tasks| {
        for task in tasks {
            task.run();
        }
    });
}

impl CellRounds {
    /// Weights for z, y and c followed by their values in the same order.
    #[must_use]
    fn tables(&self) -> [&Planes; 6] {
        [
            &self.uz,
            &self.wy_tbl,
            &self.uc,
            &self.z_tbl,
            &self.y_tbl,
            &self.c_tbl,
        ]
    }

    /// Bind the block and slot coordinates, then return the terminal values
    /// and their weighted sum without another matrix pass.
    fn run<P: ParamSet>(
        &mut self,
        mut send_round: impl FnMut(Ext6, Ext6) -> Result<Ext6, AkitaError>,
    ) -> Result<([Ext6; 3], Ext6), AkitaError> {
        let Self {
            uz,
            wy_tbl,
            uc,
            z_tbl,
            y_tbl,
            c_tbl,
        } = self;
        // Bind every block coordinate. Both challenge tables live on block zero.
        for _ in 0..P::BLOCK_VARIABLES {
            let sz = pair_sums(uz, z_tbl, 0, uz.len() / 2);
            let sy = pair_sums(wy_tbl, y_tbl, 0, wy_tbl.len() / 2);
            let sc = inner_product(uc, c_tbl);
            let r = send_round(sz[0] + sy[0] + sc, sz[1] + sy[1] + sc)?;
            fold_small(uz, r, P::CELLS_PER_RECORD);
            fold_small(z_tbl, r, P::CELLS_PER_RECORD);
            fold_small(wy_tbl, r, P::CELLS_PER_RECORD);
            fold_small(y_tbl, r, P::CELLS_PER_RECORD);
            let one_minus_r = Ext6::ONE - r;
            uc.scale(one_minus_r);
            c_tbl.scale(one_minus_r);
        }

        // Eight slot rounds: all three pairs have the same length 256 -> ... -> 1.
        for _ in P::BLOCK_VARIABLES..P::CELL_VARIABLES {
            let half = uz.len() / 2;
            let sz = pair_sums(uz, z_tbl, 0, half);
            let sy = pair_sums(wy_tbl, y_tbl, 0, half);
            let sc = pair_sums(uc, c_tbl, 0, half);
            let r = send_round(sz[0] + sy[0] + sc[0], sz[1] + sy[1] + sc[1])?;
            fold_small(uz, r, RING_DEGREE);
            fold_small(z_tbl, r, RING_DEGREE);
            fold_small(wy_tbl, r, RING_DEGREE);
            fold_small(y_tbl, r, RING_DEGREE);
            fold_small(uc, r, RING_DEGREE);
            fold_small(c_tbl, r, RING_DEGREE);
        }

        let terminal = [z_tbl.get(0), y_tbl.get(0), c_tbl.get(0)];
        let honest_eval =
            uz.get(0) * terminal[0] + wy_tbl.get(0) * terminal[1] + uc.get(0) * terminal[2];
        Ok((terminal, honest_eval))
    }
}

const _: () = assert!(WIDE_FOLD == 4 && BIND_TASK_RECORDS == 512);
