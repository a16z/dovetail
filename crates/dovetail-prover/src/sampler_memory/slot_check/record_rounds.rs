use super::{
    ext_i64, scale_i64, AkitaError, Eval8, Ext2, Fold, One, ParamSet, SlotCheckStateFor, Zero,
    COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_SIGN, COL_SLACK, COL_V_MINUS, COL_V_PLUS,
    MAX_STAGE2_DEGREE, NUM_WEIGHTS, WEIGHT_ADDRESS, WEIGHT_CELL, WEIGHT_MEMORY, WEIGHT_PREFIX,
    WEIGHT_READ, WEIGHT_SIGN,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

impl<P: ParamSet> SlotCheckStateFor<P> {
    // The final partial slot pair and record pairs differ only in which
    // weights supply the line endpoints.
    pub(super) fn eval_row_pair(
        &self,
        lo: &[Ext2],
        hi: &[Ext2],
        w_val: [Ext2; NUM_WEIGHTS],
        w_step: [Ext2; NUM_WEIGHTS],
    ) -> Eval8 {
        let weighted6 = |first: usize| -> (Ext2, Ext2) {
            let mut val = lo[first + 5];
            let mut step = hi[first + 5] - val;
            for h in (0..5).rev() {
                let l = lo[first + h];
                val = val + val + l;
                step = step + step + (hi[first + h] - l);
            }
            (val, step)
        };

        let one = Ext2::one();
        let sixty_four = ext_i64(64);
        let sixty_three = ext_i64(63);
        let last_step = ext_i64((P::TAU - 1) as i64);

        let (counter0, counter_d) = weighted6(COL_COUNTER);
        let (slack0, slack_d) = weighted6(COL_SLACK);
        let (b_lo0, b_lo_d) = weighted6(COL_BYTE);

        let acc = lo[COL_ACCEPT];
        let acc_d = hi[COL_ACCEPT] - acc;
        let read_v = lo[COL_V_PLUS] - lo[COL_V_MINUS];
        let read_v_d = (hi[COL_V_PLUS] - hi[COL_V_MINUS]) - read_v;

        let counter_line = counter0 - last_step;
        let slack_line = slack0 + scale_i64(acc, 64) - sixty_four;
        let slack_line_d = slack_d + scale_i64(acc_d, 64);
        let margin = sixty_three - b_lo0 - counter0;
        let margin_d = -(b_lo_d + counter_d);
        let z_col = self.layout.z_hi_col();
        let z_hi = lo[z_col];
        let z_hi_d = hi[z_col] - z_hi;

        let num_b = self.byte_pieces.len();
        let num_i = self.target_pieces.len();
        let mut top_prod_v = [Eval8::zero(); 4];
        for idx in 0..num_i {
            let tc = self.layout.counter_pieces()[idx].top_prod_col();
            let v0 = lo[tc];
            top_prod_v[idx] = Eval8::line8(v0, hi[tc] - v0);
        }

        let mut prod_a0 = Ext2::zero();
        let mut prod_a1 = Ext2::zero();
        let mut prod_a2 = Ext2::zero();
        for (rule, &gamma) in self.layout.product_rules().iter().zip(&self.gamma_prod) {
            let p_lo = lo[rule.product];
            let p_hi = hi[rule.product];
            let u_lo = lo[rule.left];
            let u_hi = hi[rule.left];
            let w_lo = lo[rule.right];
            let w_hi = hi[rule.right];
            let a0 = p_lo - u_lo * w_lo;
            let v1 = p_hi - u_hi * w_hi;
            let a2 = -((u_hi - u_lo) * (w_hi - w_lo));
            let a1 = v1 - a0 - a2;
            prod_a0 += gamma * a0;
            prod_a1 += gamma * a1;
            prod_a2 += gamma * a2;
        }

        let live = !(acc.is_zero() && acc_d.is_zero());
        let has_read = !(read_v.is_zero() && read_v_d.is_zero());

        // The product residual shares the same cell weight as C1 and C2.
        // Evaluate the unweighted quadratic by forward differences.
        let mut value = prod_a0;
        let mut delta = prod_a1 + prod_a2;
        let delta2 = prod_a2 + prod_a2;
        let prod_evals = Eval8::from_array8(core::array::from_fn(|_| {
            let current = value;
            value += delta;
            delta += delta2;
            current
        }));

        let all_v = Eval8::mul_pieces(&top_prod_v, num_i);
        let all_64_v = all_v.mul_64();
        let c1_inner_v = Eval8::line8(counter_line, counter_d) - all_64_v;
        let c2_inner_v = Eval8::line8(slack_line, slack_line_d) + all_64_v
            - Eval8::line8(z_hi, z_hi_d)
                * (Eval8::splat(one) - all_v)
                * Eval8::line8(margin, margin_d);

        let w_cell_v = Eval8::line8(w_val[WEIGHT_CELL], w_step[WEIGHT_CELL]);
        let mut total = w_cell_v
            * (prod_evals
                + Eval8::splat(self.alpha_c1) * c1_inner_v
                + Eval8::splat(self.alpha_c2) * c2_inner_v);

        let read_v_vec = if has_read {
            let rv = Eval8::line8(read_v, read_v_d);
            total += Eval8::line8(w_val[WEIGHT_READ], w_step[WEIGHT_READ]) * rv;
            rv
        } else {
            Eval8::zero()
        };

        if live {
            let sg0 = lo[COL_SIGN];
            let sgd = hi[COL_SIGN] - sg0;
            let signed = one - sg0 - sg0;
            let signed_d = -(sgd + sgd);
            let signed_less_read = signed - read_v;
            let signed_less_read_d = signed_d - read_v_d;

            let mut bp_v = [Eval8::zero(); 4];
            for (idx, piece) in self.byte_pieces.iter().enumerate() {
                let (v, d) = piece.eval_line_slices(lo, hi);
                bp_v[idx] = Eval8::line8(v, d);
            }
            let byte_eq_v = Eval8::mul_pieces(&bp_v, num_b);

            let mut lp_v = [Eval8::zero(); 4];
            for idx in 0..num_i {
                let (lv, ld) = self.label_pieces[idx].eval_line_slices(lo, hi);
                lp_v[idx] = Eval8::line8(lv, ld);
            }
            let label_eq_v = Eval8::mul_pieces(&lp_v, num_i);

            let slr_v = Eval8::line8(signed_less_read, signed_less_read_d);
            let mem_inner_v = if has_read {
                let mut tp_v = [Eval8::zero(); 4];
                for idx in 0..num_i {
                    let (tv, td) = self.target_pieces[idx].eval_line_slices(lo, hi);
                    tp_v[idx] = Eval8::line8(tv, td);
                }
                Eval8::mul_pieces(&tp_v, num_i) * read_v_vec + byte_eq_v * slr_v
            } else {
                byte_eq_v * slr_v
            };

            let acc_v = Eval8::line8(acc, acc_d);
            let signed_v = Eval8::line8(signed, signed_d);
            let w_pref_v = Eval8::line8(w_val[WEIGHT_PREFIX], w_step[WEIGHT_PREFIX]);
            let w_addr_v = Eval8::line8(w_val[WEIGHT_ADDRESS], w_step[WEIGHT_ADDRESS]);
            let w_mem_v = Eval8::line8(w_val[WEIGHT_MEMORY], w_step[WEIGHT_MEMORY]);
            let w_sign_v = Eval8::line8(w_val[WEIGHT_SIGN], w_step[WEIGHT_SIGN]);

            total += w_pref_v * acc_v
                + acc_v
                    * Eval8::dot3(
                        w_addr_v,
                        byte_eq_v,
                        w_mem_v,
                        mem_inner_v,
                        w_sign_v * signed_v,
                        label_eq_v,
                    );
        }

        total
    }

    pub(super) fn eval_record_pair(&self, pair: usize, lo: &[Ext2], hi: &[Ext2]) -> Eval8 {
        let mut w_val = [Ext2::zero(); NUM_WEIGHTS];
        let mut w_step = [Ext2::zero(); NUM_WEIGHTS];
        for w in 0..NUM_WEIGHTS {
            (w_val[w], w_step[w]) = self.weights[w].record_pair(pair);
        }
        self.eval_row_pair(lo, hi, w_val, w_step)
    }

    /// Bind in the left child of each disjoint pair. The next pair's two
    /// freshly folded rows are already local, so evaluate them before leaving
    /// this block. The next pass visits only surviving rows at twice the stride.
    pub(super) fn bind_record(
        &mut self,
        r: Ext2,
    ) -> Result<Option<[Ext2; MAX_STAGE2_DEGREE + 1]>, AkitaError> {
        let cols = self.total_cols;
        let n = self.active_records;
        if n < 2 || self.tables.len() != self.records * cols {
            return Err(AkitaError::Internal(
                "invalid dense table shape during slot-check bind".into(),
            ));
        }
        let stride = self.records / n * cols;
        let ctx = Ext2::precompute(r);
        let fold = |pair: &mut [Ext2]| {
            let (left, right) = pair.split_at_mut(stride);
            for (lo, &hi) in left[..cols].iter_mut().zip(&right[..cols]) {
                *lo = Ext2::fold_one(&ctx, *lo, hi);
            }
        };
        let mut tables = core::mem::take(&mut self.tables);
        let sums = if n == 2 {
            fold(&mut tables);
            None
        } else {
            let eval = |(i, group): (usize, &mut [Ext2])| {
                let (lo, hi) = group.split_at_mut(2 * stride);
                fold(lo);
                fold(hi);
                self.eval_record_pair(i, &lo[..cols], &hi[..cols])
            };
            #[cfg(feature = "parallel")]
            let acc = if n >= 512 {
                tables
                    .par_chunks_exact_mut(4 * stride)
                    .enumerate()
                    .with_min_len(32)
                    .map(eval)
                    .reduce(Eval8::zero, |a, b| a + b)
            } else {
                tables
                    .chunks_exact_mut(4 * stride)
                    .enumerate()
                    .map(eval)
                    .fold(Eval8::zero(), |a, b| a + b)
            };
            #[cfg(not(feature = "parallel"))]
            let acc = tables
                .chunks_exact_mut(4 * stride)
                .enumerate()
                .map(eval)
                .fold(Eval8::zero(), |a, b| a + b);
            Some(acc.to_array8())
        };
        self.tables = tables;
        self.active_records = n / 2;
        Ok(sums)
    }

    pub(super) fn dense_record_round_evals(&self) -> [Ext2; MAX_STAGE2_DEGREE + 1] {
        let total_cols = self.total_cols;
        let pairs = self.active_records / 2;
        let stride = self.records / self.active_records * total_cols;
        let eval_pair = |pair: usize| -> Eval8 {
            let base = 2 * pair * stride;
            self.eval_record_pair(
                pair,
                &self.tables[base..base + total_cols],
                &self.tables[base + stride..base + stride + total_cols],
            )
        };

        #[cfg(feature = "parallel")]
        if pairs >= 128 {
            return (0..pairs)
                .into_par_iter()
                .with_min_len(64)
                .map(eval_pair)
                .reduce(Eval8::zero, |a, b| a + b)
                .to_array8();
        }

        let mut sums = Eval8::zero();
        for pair in 0..pairs {
            sums += eval_pair(pair);
        }
        sums.to_array8()
    }
}
