use super::{
    bounded_polynomial, compact_records, has_padding, strict_suffix, MlDsa87, ParamSet, MAX_SLOTS,
};

use super::{
    eq_table, eq_table_into, ext_i64, for_each_tile_with_scratches, lt_table_into, scale_i64,
    slot_masks, tile_size_for, worker_count, AkitaError, Eval6, Eval8, Ext2, FactoredWeight, One,
    PieceLayout, PieceLinear, Round0Acc, Round0ByteLut, Round1Acc, Round1ProdBasis, Round2Acc,
    Round3Acc, SlotCheckKernelFor, SlotCheckStateFor, SmallRoundAcc, Stage2Challenges,
    SumcheckKernel, UnivariatePoly, Unreduced, Zero, MAX_STAGE2_DEGREE, WEIGHT_ADDRESS,
    WEIGHT_CELL, WEIGHT_MEMORY, WEIGHT_PREFIX, WEIGHT_READ,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::sampler_memory::slot::{
    build_byte_subsets, extrapolate_deg3, extrapolate_deg6, round0_counter_tables,
    round1_counter_tables,
};

impl<P: ParamSet> SlotCheckKernelFor<P> {
    pub fn from_packed(
        packed: Vec<u64>,
        masks: Vec<u64>,
        layout: PieceLayout,
        ch: &Stage2Challenges,
        input_claim: Ext2,
    ) -> Self {
        let records = if has_padding::<P>() {
            compact_records::<P>(&packed).expect("whole compact sampler records")
        } else {
            packed.len() / P::LIVE_DRAWS
        };
        if has_padding::<P>() {
            assert!(
                records.is_power_of_two(),
                "nonempty power-of-two sampler batch"
            );
            assert_eq!(
                ch.r_t.len(),
                usize::try_from(records.ilog2()).expect("usize record width")
            );
            assert_eq!(ch.rho.len(), ch.r_t.len());
            assert_eq!(ch.r_c_record.len(), ch.r_t.len());
            assert_eq!(ch.r_read_record.len(), ch.r_t.len());
            assert_eq!(ch.r_a.len(), 8);
            assert_eq!(ch.r_e.len(), 6);
            // These were exact-width writes before sharing the basis builder.
            assert_eq!(ch.r_read_slot.len(), P::SAMPLER_SLOT_BITS);
            assert_eq!(ch.r_c_slot.len(), P::SAMPLER_SLOT_BITS);
            assert_eq!(ch.gamma_prod.len(), layout.num_products());
            if !masks.is_empty() {
                assert_eq!(
                    masks.len(),
                    records * P::SAMPLER_WORDS_PER_COLUMN * (layout.total_columns() + 1)
                );
            }
        }
        let num_rounds = P::SAMPLER_SLOT_BITS + records.ilog2() as usize;
        let total_cols = layout.total_columns();
        let degree = layout.stage2_degree();

        let scaled_eq = |point: &[Ext2], scalar: Ext2| -> Vec<Ext2> {
            eq_table(point).into_iter().map(|v| v * scalar).collect()
        };

        let mut addr_slot = [Ext2::zero(); MAX_SLOTS];
        eq_table_into(&ch.r_prime_slot, &mut addr_slot[..P::SAMPLER_SLOTS_PADDED]);
        for v in &mut addr_slot[..P::SAMPLER_SLOTS_PADDED] {
            *v *= ch.alpha_addr;
        }

        let mut mem_slot = [Ext2::zero(); MAX_SLOTS];
        lt_table_into(&ch.r_prime_slot, &mut mem_slot[..P::SAMPLER_SLOTS_PADDED]);
        for v in &mut mem_slot[..P::SAMPLER_SLOTS_PADDED] {
            *v = ch.beta_val * *v + ch.beta_final;
        }

        let mut cell_slot = [Ext2::zero(); MAX_SLOTS];
        eq_table_into(&ch.r_c_slot, &mut cell_slot[..P::SAMPLER_SLOTS_PADDED]);

        let mut prefix_slot = [Ext2::zero(); MAX_SLOTS];
        // Only live destinations contribute to the counter and its strict prefix.
        cell_slot[P::LIVE_DRAWS..P::SAMPLER_SLOTS_PADDED].fill(Ext2::zero());
        strict_suffix(
            &cell_slot[..P::SAMPLER_SLOTS_PADDED],
            &mut prefix_slot[..P::SAMPLER_SLOTS_PADDED],
        );
        for v in &mut prefix_slot[..P::SAMPLER_SLOTS_PADDED] {
            *v *= ch.alpha_c1;
        }

        let sign_slot = [Ext2::one(); MAX_SLOTS];

        let mut read_slot = [Ext2::zero(); MAX_SLOTS];
        eq_table_into(&ch.r_read_slot, &mut read_slot[..P::SAMPLER_SLOTS_PADDED]);
        for v in &mut read_slot[..P::SAMPLER_SLOTS_PADDED] {
            *v *= ch.alpha_read;
        }

        let eq_rt = eq_table(&ch.r_t);
        let eq_rc = eq_table(&ch.r_c_record);
        let weights = [
            FactoredWeight::from_slot_and_record::<P>(addr_slot, eq_rt.clone()),
            FactoredWeight::from_slot_and_record::<P>(mem_slot, eq_rt),
            FactoredWeight::from_slot_and_record::<P>(cell_slot, eq_rc.clone()),
            FactoredWeight::from_slot_and_record::<P>(prefix_slot, eq_rc),
            FactoredWeight::from_slot_and_record::<P>(sign_slot, scaled_eq(&ch.rho, ch.alpha_sign)),
            FactoredWeight::from_slot_and_record::<P>(read_slot, eq_table(&ch.r_read_record)),
        ];

        let byte_pieces = layout
            .byte_pieces()
            .iter()
            .map(|&spec| PieceLinear::from_point(spec, &ch.r_a, false))
            .collect();
        let mut target_pieces: Vec<PieceLinear> = layout
            .counter_pieces()
            .iter()
            .map(|&spec| PieceLinear::from_point(spec, &ch.r_a, true))
            .collect();
        target_pieces[0].scale(ch.r_a[6] * ch.r_a[7]);
        let label_pieces = layout
            .counter_pieces()
            .iter()
            .map(|&spec| PieceLinear::from_point(spec, &ch.r_e, false))
            .collect();

        Self {
            state: SlotCheckStateFor {
                marker: core::marker::PhantomData,
                records,
                layout,
                total_cols,
                degree,
                packed,
                masks,
                tables: Vec::new(),
                active_records: records,
                weights,
                byte_pieces,
                target_pieces,
                label_pieces,
                alpha_c1: ch.alpha_c1,
                alpha_c2: ch.alpha_c2,
                gamma_prod: ch.gamma_prod.clone(),
            },
            num_rounds,
            input_claim,
            bound_slot: [Ext2::zero(); MlDsa87::SAMPLER_SLOT_BITS],
            bound_slot_len: 0,
            pending_evals: None,
            bound_count: 0,
        }
    }

    /// Return all `layout.total_columns()` terminal column evaluations after `finish`.
    #[must_use]
    pub fn leaves(&self) -> Option<Vec<Ext2>> {
        if self.bound_count == self.num_rounds && self.state.active_records == 1 {
            Some(self.state.tables[..self.state.total_cols].to_vec())
        } else {
            None
        }
    }

    fn round0_evals(&mut self) -> [Ext2; MAX_STAGE2_DEGREE + 1] {
        let byte_lut = Round0ByteLut::build(&self.state.byte_pieces);
        let (label_pair_eq, target_pair_eq) =
            round0_counter_tables::<P>(&self.state.label_pieces, &self.state.target_pieces);

        let tile_records = tile_size_for(self.state.records);
        let num_tiles = self.state.records.div_ceil(tile_records);
        let state = &self.state;
        let mut scratches = round_scratches(num_tiles, Round0Acc::zero);

        let active = for_each_tile_with_scratches(
            num_tiles,
            &mut scratches,
            |_| {},
            |acc, tile| {
                let start = tile * tile_records;
                let end = (start + tile_records).min(state.records);
                for t in start..end {
                    state.accum_round0_record(
                        t,
                        &byte_lut,
                        &target_pair_eq[..P::R0_COUNTER_CLASSES],
                        acc,
                    );
                }
            },
        );

        let (first, rest) = scratches[..active].split_at_mut(1);
        let acc = &mut first[0];
        for other in rest {
            acc.merge_from::<P>(other);
        }

        let points = self.state.degree + 1;
        let num_prods = self.state.layout.num_products();
        let minus_steps = -ext_i64(P::TAU as i64);
        let mut sums = [Ext2::zero(); MAX_STAGE2_DEGREE + 1];

        let mut sign_total = acc.sign_fallback.to_array6();
        for cls in 0..P::R0_COUNTER_CLASSES {
            let [q0, q1, q2] = acc.sign_cls[cls];
            let step2 = q2 + q2;
            let mut val = q0;
            let mut diff = q1 + q2;
            for x in 0..6 {
                sign_total[x] += val * label_pair_eq[cls][x];
                val += diff;
                diff += step2;
            }
        }
        let sign_vals = extrapolate_deg6(sign_total, Ext2::zero());
        for x in 0..points {
            sums[x] += sign_vals[x];
        }

        for q in 0..P::SAMPLER_SLOTS_PADDED / 2 {
            let c1_inactive_q = self.state.alpha_c1 * minus_steps * acc.c1_const[q];
            let mut prod_gamma_q = Ext2::zero();
            for m in 0..num_prods {
                prod_gamma_q += self.state.gamma_prod[m] * acc.prod_quad[m][q];
            }
            let mut c1_pts = acc.c1[q];
            let [c1_0, c1_d] = acc.c1_lin[q];
            let mut c1_cur = c1_0;
            for v in &mut c1_pts {
                *v += c1_cur;
                c1_cur += c1_d;
            }
            let mut c2_pts = acc.c2[q];
            let c2_q = acc.c2_quad[q];
            for (x, v) in c2_pts.iter_mut().enumerate().skip(2) {
                let xi = x as i64;
                *v += scale_i64(c2_q, xi * (xi - 1));
            }
            let c1_vals = extrapolate_deg3(c1_pts);
            let c2_vals = extrapolate_deg6(c2_pts, Ext2::zero());
            let addr_vals = extrapolate_deg6(acc.addr[q].to_array6(), Ext2::zero());
            let mem_vals = extrapolate_deg6(acc.mem[q].to_array6(), acc.mem_lead[q]);
            let mut pref_at = acc.prefix[q][0];
            let pref_step = acc.prefix[q][1] - pref_at;
            let mut read_at = acc.read[q][0];
            let read_step = acc.read[q][1] - read_at;
            let [pf0, pf1, pf2] = acc.prod_fallback[q];

            let mut w_addr = self.state.weights[WEIGHT_ADDRESS].slot[2 * q];
            let dw_addr = self.state.weights[WEIGHT_ADDRESS].slot[2 * q + 1] - w_addr;
            let mut w_mem = self.state.weights[WEIGHT_MEMORY].slot[2 * q];
            let dw_mem = self.state.weights[WEIGHT_MEMORY].slot[2 * q + 1] - w_mem;
            let mut w_cell = self.state.weights[WEIGHT_CELL].slot[2 * q];
            let dw_cell = self.state.weights[WEIGHT_CELL].slot[2 * q + 1] - w_cell;
            let mut w_prefix = self.state.weights[WEIGHT_PREFIX].slot[2 * q];
            let dw_prefix = self.state.weights[WEIGHT_PREFIX].slot[2 * q + 1] - w_prefix;
            let mut w_read = self.state.weights[WEIGHT_READ].slot[2 * q];
            let dw_read = self.state.weights[WEIGHT_READ].slot[2 * q + 1] - w_read;

            for x in 0..points {
                let xi = x as i64;
                let quad = xi * (xi - 1);
                let pf_x = pf0 + scale_i64(pf1, xi) + scale_i64(pf2, xi * xi);
                let cell_inner = c1_inactive_q
                    + self.state.alpha_c1 * c1_vals[x]
                    + self.state.alpha_c2 * c2_vals[x]
                    + pf_x
                    + scale_i64(prod_gamma_q, quad);
                sums[x] += w_cell * cell_inner
                    + w_prefix * pref_at
                    + w_read * read_at
                    + w_addr * addr_vals[x]
                    + w_mem * mem_vals[x];

                pref_at += pref_step;
                read_at += read_step;
                w_addr += dw_addr;
                w_mem += dw_mem;
                w_cell += dw_cell;
                w_prefix += dw_prefix;
                w_read += dw_read;
            }
        }
        sums
    }

    fn finalize_small_round<const Q: usize>(
        state: &SlotCheckStateFor<P>,
        scratches: &mut [SmallRoundAcc<Q>],
    ) -> [Ext2; MAX_STAGE2_DEGREE + 1] {
        let (first, rest) = scratches.split_at_mut(1);
        let acc = &mut first[0];
        for other in rest {
            acc.merge_from(other, Q.min(state.weights[WEIGHT_CELL].slot_len / 2));
        }

        let points = state.degree + 1;
        let num_byte_prods = state.layout.num_byte_products();
        let minus_steps = -ext_i64(P::TAU as i64);
        let mut sums = acc.tail.to_array8();

        let sign_vals = extrapolate_deg6(acc.sign_acc.to_array6(), Ext2::zero());
        for x in 0..points {
            sums[x] += sign_vals[x];
        }

        for q in 0..Q.min(state.weights[WEIGHT_CELL].slot_len / 2) {
            let c1_inact_q = state.alpha_c1 * minus_steps * acc.c1_inactive[q];
            let mut bp0 = acc.prod_acc[q][0].reduce_product() + c1_inact_q;
            let mut bp1 = acc.prod_acc[q][1].reduce_product();
            let mut bp2 = acc.prod_acc[q][2].reduce_product();
            for m in 0..num_byte_prods {
                let g = state.gamma_prod[m];
                bp0 += g * acc.inactive_prod[m][q][0].reduce_product();
                bp1 += g * acc.inactive_prod[m][q][1].reduce_product();
                bp2 += g * acc.inactive_prod[m][q][2].reduce_product();
            }

            // bp0, bp1 and bp2 are the coefficients of the byte-product
            // polynomial. Each active term already includes its gamma weight.
            // The inactive terms acquire theirs in the loop above.
            // bp0 also carries the constant inactive C1 counter term.
            //
            // C1 and C2 are stored at interpolation nodes. Add the remaining
            // linear and quadratic terms at those nodes before extrapolating.
            let mut c1_pts = acc.c1_acc[q];
            let [c1_0, c1_d] = acc.c1_lin[q];
            let mut c1_cur = c1_0;
            for v in &mut c1_pts {
                *v += c1_cur;
                c1_cur += c1_d;
            }
            let mut c2_pts = acc.c2_acc[q];
            let [p0, p1, p2] = acc.c2_quad[q];
            let step2 = p2 + p2;
            let mut val = p0;
            let mut diff = p1 + p2;
            for v in &mut c2_pts {
                *v += val;
                val += diff;
                diff += step2;
            }
            let c1_vals = extrapolate_deg3(c1_pts);
            let c2_vals = extrapolate_deg6(c2_pts, Ext2::zero());
            let addr_vals = extrapolate_deg6(acc.addr_acc[q].to_array6(), Ext2::zero());
            let mem_vals = extrapolate_deg6(acc.mem_acc[q].to_array6(), acc.mem_lead[q]);
            let mut pref_at = acc.prefix_acc[q][0];
            let pref_step = acc.prefix_acc[q][1] - pref_at;
            let mut read_at = acc.read_acc[q][0];
            let read_step = acc.read_acc[q][1] - read_at;

            let mut w_addr = state.weights[WEIGHT_ADDRESS].slot[2 * q];
            let dw_addr = state.weights[WEIGHT_ADDRESS].slot[2 * q + 1] - w_addr;
            let mut w_mem = state.weights[WEIGHT_MEMORY].slot[2 * q];
            let dw_mem = state.weights[WEIGHT_MEMORY].slot[2 * q + 1] - w_mem;
            let mut w_cell = state.weights[WEIGHT_CELL].slot[2 * q];
            let dw_cell = state.weights[WEIGHT_CELL].slot[2 * q + 1] - w_cell;
            let mut w_prefix = state.weights[WEIGHT_PREFIX].slot[2 * q];
            let dw_prefix = state.weights[WEIGHT_PREFIX].slot[2 * q + 1] - w_prefix;
            let mut w_read = state.weights[WEIGHT_READ].slot[2 * q];
            let dw_read = state.weights[WEIGHT_READ].slot[2 * q + 1] - w_read;

            for x in 0..points {
                let xi = x as i64;
                let prod_x = bp0 + scale_i64(bp1, xi) + scale_i64(bp2, xi * xi);
                let cell_x = state.alpha_c1 * c1_vals[x] + state.alpha_c2 * c2_vals[x] + prod_x;
                sums[x] += w_cell * cell_x
                    + w_addr * addr_vals[x]
                    + w_mem * mem_vals[x]
                    + w_prefix * pref_at
                    + w_read * read_at;

                pref_at += pref_step;
                read_at += read_step;
                w_addr += dw_addr;
                w_mem += dw_mem;
                w_cell += dw_cell;
                w_prefix += dw_prefix;
                w_read += dw_read;
            }
        }
        sums
    }

    fn round1_evals(&mut self) -> [Ext2; MAX_STAGE2_DEGREE + 1] {
        let r0 = self.bound_slot[0];
        let one = Ext2::one();
        let lut1 = [Ext2::zero(), one - r0, r0, one];
        let mut eq2_u6 = [[Ext2::zero(); 64]; 2];
        for (j, step) in [one - r0, r0].into_iter().enumerate() {
            let mut cur = Ext2::zero();
            for entry in &mut eq2_u6[j] {
                *entry = cur;
                cur += step;
            }
        }

        let mut byte_luts = [[Ext2::zero(); 64]; 4];
        for (idx, p) in self.state.byte_pieces.iter().enumerate() {
            p.fill_pair_lut(r0, &mut byte_luts[idx]);
        }
        let r1_byte_eval6: Option<Vec<[Eval6; 256]>> = if self.state.byte_pieces.len() == 4 {
            let mut tbls = vec![[Eval6::zero(); 256]; 4];
            for (idx, tbl) in tbls.iter_mut().enumerate() {
                for lo_idx in 0..16 {
                    let lo = byte_luts[idx][lo_idx];
                    for hi_idx in 0..16 {
                        tbl[(lo_idx << 4) | hi_idx] = Eval6::line6(lo, byte_luts[idx][hi_idx] - lo);
                    }
                }
            }
            Some(tbls)
        } else {
            None
        };
        let r1_byte_eval6_ref = r1_byte_eval6.as_deref();
        let mut target_luts = [[Ext2::zero(); 64]; 4];
        for (idx, p) in self.state.target_pieces.iter().enumerate() {
            p.fill_pair_lut(r0, &mut target_luts[idx]);
        }
        let mut label_luts = [[Ext2::zero(); 64]; 4];
        for (idx, p) in self.state.label_pieces.iter().enumerate() {
            p.fill_pair_lut(r0, &mut label_luts[idx]);
        }

        let (label_r1_eq, target_r1_eq) =
            round1_counter_tables::<P>(&self.state.label_pieces, &label_luts, &target_luts);

        let tile_records = tile_size_for(self.state.records);
        let num_tiles = self.state.records.div_ceil(tile_records);
        let mut scratches = round_scratches(num_tiles, Round1Acc::zero);
        let active = scratches.len().min(num_tiles).max(1);
        let state = &self.state;
        let mut worker_state: Vec<(&mut Round1Acc, Round1ProdBasis)> = scratches[..active]
            .iter_mut()
            .map(|acc| (acc, Round1ProdBasis::zero()))
            .collect();

        for_each_tile_with_scratches(
            num_tiles,
            &mut worker_state,
            |_| {},
            |(acc, pbasis), tile| {
                let start = tile * tile_records;
                let end = (start + tile_records).min(state.records);
                for t in start..end {
                    state.accum_round1_record(
                        t,
                        r0,
                        &lut1,
                        &eq2_u6,
                        &byte_luts,
                        r1_byte_eval6_ref,
                        &target_luts,
                        &label_luts,
                        &target_r1_eq,
                        acc,
                        pbasis,
                    );
                }
            },
        );

        let (first_w, rest_w) = worker_state.split_at_mut(1);
        let pb = &mut first_w[0].1;
        for (_, other_pb) in rest_w {
            pb.merge_from::<P>(other_pb);
        }
        let mut sign_cls_sum = [Ext2::zero(); 6];
        for cls in 0..P::R1_COUNTER_CLASSES {
            let [q0, q1, q2] = pb.sign_cls[cls];
            let step2 = q2 + q2;
            let mut val = q0;
            let mut diff = q1 + q2;
            for x in 0..6 {
                sign_cls_sum[x] += val * label_r1_eq[cls][x];
                val += diff;
                diff += step2;
            }
        }
        first_w[0].0.sign_acc += Eval6::from_array6(sign_cls_sum);
        let c = r0 * (one - r0);
        let r0_sq = r0 * r0;
        let num_prods = self.state.layout.num_products();
        for q in 0..P::SAMPLER_SLOTS_PADDED / 4 {
            let mut pa0 = Ext2::zero();
            let mut pa1 = Ext2::zero();
            let mut pa2 = Ext2::zero();
            for m in 0..num_prods {
                let g = self.state.gamma_prod[m];
                let [d01, d23, k0, k1, k2] = pb.basis[m][q];
                let a0 = c * d01;
                let v1 = c * d23;
                let neg_a2 = k0 + r0 * k1 + r0_sq * k2;
                let a2 = -neg_a2;
                let a1 = v1 - a0 + neg_a2;
                pa0 += g * a0;
                pa1 += g * a1;
                pa2 += g * a2;
            }
            first_w[0].0.prod_acc[q][0] += one.mul_unreduced(pa0);
            first_w[0].0.prod_acc[q][1] += one.mul_unreduced(pa1);
            first_w[0].0.prod_acc[q][2] += one.mul_unreduced(pa2);
        }
        drop(worker_state);

        Self::finalize_small_round(&self.state, &mut scratches[..active])
    }

    fn round2_evals(&mut self) -> [Ext2; MAX_STAGE2_DEGREE + 1] {
        let mut eq4 = [Ext2::zero(); 4];
        eq_table_into(&self.bound_slot[..2], &mut eq4);
        let mut subsets4 = [Ext2::zero(); 16];
        for (pattern, entry) in subsets4.iter_mut().enumerate() {
            let mut sum = Ext2::zero();
            for (bit, &w) in eq4.iter().enumerate() {
                if (pattern >> bit) & 1 == 1 {
                    sum += w;
                }
            }
            *entry = sum;
        }
        let mut prod4_lut = [Ext2::zero(); 256];
        for mu in 0..16 {
            let u = subsets4[mu];
            for mw in 0..16 {
                prod4_lut[(mu << 4) | mw] = subsets4[mu & mw] - u * subsets4[mw];
            }
        }
        let mut eq4_u6 = [[Ext2::zero(); 64]; 4];
        for j in 0..4 {
            let step = eq4[j];
            let mut cur = Ext2::zero();
            for entry in &mut eq4_u6[j] {
                *entry = cur;
                cur += step;
            }
        }

        let mut byte_luts = [[[Ext2::zero(); 8]; 4]; 4];
        for (idx, p) in self.state.byte_pieces.iter().enumerate() {
            p.fill_group_lut(&eq4, &mut byte_luts[idx]);
        }
        let mut target_luts = [[[Ext2::zero(); 8]; 4]; 4];
        for (idx, p) in self.state.target_pieces.iter().enumerate() {
            p.fill_group_lut(&eq4, &mut target_luts[idx]);
        }
        let mut label_luts = [[[Ext2::zero(); 8]; 4]; 4];
        for (idx, p) in self.state.label_pieces.iter().enumerate() {
            p.fill_group_lut(&eq4, &mut label_luts[idx]);
        }

        let tile_records = tile_size_for(self.state.records);
        let num_tiles = self.state.records.div_ceil(tile_records);
        let state = &self.state;
        let mut scratches = round_scratches(num_tiles, Round2Acc::zero);

        let active = for_each_tile_with_scratches(
            num_tiles,
            &mut scratches,
            |_| {},
            |acc, tile| {
                let start = tile * tile_records;
                let end = (start + tile_records).min(state.records);
                for t in start..end {
                    state.accum_round2_record(
                        t,
                        &eq4,
                        &subsets4,
                        &prod4_lut,
                        &eq4_u6,
                        &byte_luts,
                        &target_luts,
                        &label_luts,
                        acc,
                    );
                }
            },
        );

        Self::finalize_small_round(&self.state, &mut scratches[..active])
    }

    fn round3_evals(&mut self) -> [Ext2; MAX_STAGE2_DEGREE + 1] {
        let mut eq8 = [Ext2::zero(); 8];
        eq_table_into(&self.bound_slot[..3], &mut eq8);
        let subsets8_vec = build_byte_subsets(&eq8);
        let subsets8 = &subsets8_vec[0];
        let mut eq8_u6 = [[Ext2::zero(); 64]; 8];
        for j in 0..8 {
            let step = eq8[j];
            let mut cur = Ext2::zero();
            for entry in &mut eq8_u6[j] {
                *entry = cur;
                cur += step;
            }
        }

        let mut byte_luts = [[[Ext2::zero(); 8]; 8]; 4];
        for (idx, p) in self.state.byte_pieces.iter().enumerate() {
            p.fill_group_lut(&eq8, &mut byte_luts[idx]);
        }
        let mut target_luts = [[[Ext2::zero(); 8]; 8]; 4];
        for (idx, p) in self.state.target_pieces.iter().enumerate() {
            p.fill_group_lut(&eq8, &mut target_luts[idx]);
        }
        let mut label_luts = [[[Ext2::zero(); 8]; 8]; 4];
        for (idx, p) in self.state.label_pieces.iter().enumerate() {
            p.fill_group_lut(&eq8, &mut label_luts[idx]);
        }

        let tile_records = tile_size_for(self.state.records);
        let num_tiles = self.state.records.div_ceil(tile_records);
        let state = &self.state;
        let mut scratches = round_scratches(num_tiles, Round3Acc::zero);

        let active = for_each_tile_with_scratches(
            num_tiles,
            &mut scratches,
            |_| {},
            |acc, tile| {
                let start = tile * tile_records;
                let end = (start + tile_records).min(state.records);
                for t in start..end {
                    state.accum_round3_record(
                        t,
                        &eq8,
                        subsets8,
                        &eq8_u6,
                        &byte_luts,
                        &target_luts,
                        &label_luts,
                        acc,
                    );
                    if has_padding::<P>() {
                        acc.tail += state.eval_tail_pair(t, &subsets8_vec);
                    }
                }
            },
        );

        Self::finalize_small_round(&self.state, &mut scratches[..active])
    }

    fn packed_slot_round_evals<const HALF_BYTES: usize>(
        &self,
        round: usize,
    ) -> [Ext2; MAX_STAGE2_DEGREE + 1] {
        let half_slots = 8 * HALF_BYTES;
        let mut storage = [Ext2::zero(); MAX_SLOTS / 2];
        let eq_half = &mut storage[..half_slots];
        eq_table_into(&self.bound_slot[..round], eq_half);
        let subsets = build_byte_subsets(eq_half);

        let records = self.state.records;
        let tile_records = tile_size_for(records);
        let num_tiles = records.div_ceil(tile_records);
        let mut worker_accs = round_scratches(num_tiles, SmallRoundAcc::<MAX_PAIRS>::zero);
        let state = &self.state;

        let active = for_each_tile_with_scratches(
            num_tiles,
            &mut worker_accs,
            |_| {},
            |acc, tile| {
                let start = tile * tile_records;
                let end = (start + tile_records).min(records);
                for t in start..end {
                    state.accum_packed_slot_record::<MAX_PAIRS, HALF_BYTES>(t, &subsets, acc);
                    if has_padding::<P>() {
                        acc.tail += state.eval_tail_pair(t, &subsets);
                    }
                }
            },
        );

        Self::finalize_small_round(&self.state, &mut worker_accs[..active])
    }

    fn materialize_records_and_eval_first_record_round(&mut self) {
        self.state.packed = Vec::new();
        let mut eq = [Ext2::zero(); MAX_SLOTS];
        eq_table_into(
            &self.bound_slot[..P::SAMPLER_SLOT_BITS],
            &mut eq[..P::SAMPLER_SLOTS_PADDED],
        );
        let subsets = build_byte_subsets(&eq[..P::SAMPLER_SLOTS_PADDED]);
        let mut word_masses = [Ext2::zero(); MlDsa87::SAMPLER_WORDS_PER_COLUMN];
        for (mass, word) in word_masses.iter_mut().zip(eq[..P::LIVE_DRAWS].chunks(64)) {
            *mass = word.iter().copied().sum();
        }

        let records = self.state.records;
        let total_cols = self.state.total_cols;
        let mut compact = vec![Ext2::zero(); records * total_cols];

        let state = &self.state;
        let fold_record = |t: usize, dst: &mut [Ext2]| {
            state.fold_mask_record(t, dst, &subsets, &word_masses);
        };

        if records == 1 {
            fold_record(0, &mut compact[..total_cols]);
            self.pending_evals = None;
        } else {
            let eval_pair = |(pair, dst_pair): (usize, &mut [Ext2])| -> Eval8 {
                let (dst_lo, dst_hi) = dst_pair.split_at_mut(total_cols);
                fold_record(2 * pair, dst_lo);
                fold_record(2 * pair + 1, dst_hi);
                state.eval_record_pair(pair, dst_lo, dst_hi)
            };

            #[cfg(feature = "parallel")]
            let sums = compact
                .par_chunks_exact_mut(2 * total_cols)
                .enumerate()
                .with_min_len(64)
                .map(eval_pair)
                .reduce(Eval8::zero, |a, b| a + b)
                .to_array8();
            #[cfg(not(feature = "parallel"))]
            let sums = compact
                .chunks_exact_mut(2 * total_cols)
                .enumerate()
                .map(eval_pair)
                .fold(Eval8::zero(), |a, b| a + b)
                .to_array8();
            self.pending_evals = Some(sums);
        }

        self.state.tables = compact;
        self.state.masks = Vec::new();
    }
}

impl<P: ParamSet> SumcheckKernel<Ext2> for SlotCheckKernelFor<P> {
    fn num_rounds(&self) -> usize {
        self.num_rounds
    }

    fn degree_bound(&self) -> usize {
        self.state.degree
    }

    fn input_claim(&self) -> Ext2 {
        self.input_claim
    }

    fn round_polynomial(
        &mut self,
        round: usize,
        _claim: Ext2,
    ) -> Result<UnivariatePoly<Ext2>, AkitaError> {
        let points = self.state.degree + 1;
        if has_padding::<P>() {
            assert_eq!(round, self.bound_count);
            assert!(round < self.num_rounds);
        }
        let sums = if let Some(evals) = self.pending_evals.take() {
            evals
        } else {
            match round {
                0 => self.round0_evals(),
                1 => self.round1_evals(),
                2 => self.round2_evals(),
                3 => self.round3_evals(),
                4 => self.packed_slot_round_evals::<2>(4),
                5 => self.packed_slot_round_evals::<4>(5),
                6 => self.packed_slot_round_evals::<8>(6),
                7 if P::SAMPLER_SLOT_BITS > 7 => self.packed_slot_round_evals::<16>(7),
                8 if P::SAMPLER_SLOT_BITS > 8 => self.packed_slot_round_evals::<32>(8),
                _ => self.state.dense_record_round_evals(),
            }
        };
        Ok(bounded_polynomial(&sums[..points]))
    }

    fn bind_challenge(&mut self, round: usize, challenge: Ext2) -> Result<(), AkitaError> {
        if has_padding::<P>() {
            assert_eq!(round, self.bound_count);
            assert!(round < self.num_rounds);
        }
        for weight in &mut self.state.weights {
            weight.bind(challenge);
        }
        if round < P::SAMPLER_SLOT_BITS {
            self.bound_slot[self.bound_slot_len] = challenge;
            self.bound_slot_len += 1;
            if self.bound_slot_len == 4 && self.state.masks.is_empty() {
                self.state.masks = slot_masks::<P>(&self.state.packed, self.state.total_cols);
            }
            if self.bound_slot_len == 4 && !has_padding::<P>() {
                self.state.packed = Vec::new();
            }
            if self.bound_slot_len == P::SAMPLER_SLOT_BITS {
                self.materialize_records_and_eval_first_record_round();
            }
        } else {
            self.pending_evals = self.state.bind_record(challenge)?;
        }
        self.bound_count += 1;
        Ok(())
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        if self.bound_count != self.num_rounds || self.state.active_records != 1 {
            return Err(AkitaError::Internal(
                "slot-check kernel finished in an inconsistent state".into(),
            ));
        }
        Ok(())
    }
}

// The accumulators are large. Allocate only the current round's workers.
fn round_scratches<S>(num_tiles: usize, zero: impl Fn() -> S) -> Vec<S> {
    let workers = worker_count().min(num_tiles);
    let mut scratches = Vec::with_capacity(workers);
    for _ in 0..workers {
        scratches.push(zero());
    }
    scratches
}

// Round four has the most complete pairs of all mask rounds.
const MAX_PAIRS: usize = MlDsa87::LIVE_DRAWS / 32;
