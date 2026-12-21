use super::{Eval8, Ext2Prod, ParamSet};

use super::{
    ext_i64, fold_mask, scale_i64, Ext2, One, Round2Acc, Round3Acc, SlotCheckStateFor,
    SlotPairLines, SmallRoundAcc, Unreduced, Zero, COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_PRODUCTS,
    COL_SIGN, COL_SLACK, COL_V_MINUS, COL_V_PLUS, FLAG_HONEST_PRODS, FLAG_INACTIVE,
    MAX_TOTAL_COLUMNS, NUM_WEIGHTS, WEIGHT_ADDRESS, WEIGHT_CELL, WEIGHT_MEMORY, WEIGHT_PREFIX,
    WEIGHT_READ, WEIGHT_SIGN,
};

/// Transpose an 8x8 bit matrix stored row-major in `x` (row `i` in byte `i`,
/// col `j` at bit `j`) into 8 column bytes (`out[j]` has bit `i` = input `(i, j)`).
#[inline(always)]
fn transpose8_u64(mut x: u64) -> [u8; 8] {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^= t ^ (t << 28);
    x.to_le_bytes()
}

/// Extract 8-bit slot masks for columns in `8 * byte_start .. 8 * byte_end`
/// from 8 packed slot words `s[0..8]`.
#[inline(always)]
fn transpose_slot_bytes(s: &[u64], byte_start: usize, byte_end: usize, out: &mut [u8; 40]) {
    debug_assert_eq!(s.len(), 8);
    for b in byte_start..byte_end {
        let shift = 8 * b;
        let x = ((s[0] >> shift) & 0xFF)
            | (((s[1] >> shift) & 0xFF) << 8)
            | (((s[2] >> shift) & 0xFF) << 16)
            | (((s[3] >> shift) & 0xFF) << 24)
            | (((s[4] >> shift) & 0xFF) << 32)
            | (((s[5] >> shift) & 0xFF) << 40)
            | (((s[6] >> shift) & 0xFF) << 48)
            | (((s[7] >> shift) & 0xFF) << 56);
        let bytes = transpose8_u64(x);
        out[8 * b..8 * b + 8].copy_from_slice(&bytes);
    }
}

impl<P: ParamSet> SlotCheckStateFor<P> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn accum_round2_record(
        &self,
        t: usize,
        eq4: &[Ext2; 4],
        subsets4: &[Ext2; 16],
        prod4_lut: &[Ext2; 256],
        eq4_u6: &[[Ext2; 64]; 4],
        byte_luts: &[[[Ext2; 8]; 4]; 4],
        target_luts: &[[[Ext2; 8]; 4]; 4],
        label_luts: &[[[Ext2; 8]; 4]; 4],
        out: &mut Round2Acc,
    ) {
        let num_b = self.byte_pieces.len();
        let num_i = self.target_pieces.len();
        let num_byte_prods = self.layout.num_byte_products();
        let rules = self.layout.product_rules();
        let one = Ext2::one();
        let sixty_four = ext_i64(64);
        let sixty_three = ext_i64(63);
        let last_step = ext_i64((P::TAU - 1) as i64);
        let acc_mask = 1_u64 << COL_ACCEPT;

        let mask4 = |s: &[u64; 8], col: usize| -> (usize, usize) {
            let m0 = (((s[0] >> col) & 1)
                | (((s[1] >> col) & 1) << 1)
                | (((s[2] >> col) & 1) << 2)
                | (((s[3] >> col) & 1) << 3)) as usize;
            let m1 = (((s[4] >> col) & 1)
                | (((s[5] >> col) & 1) << 1)
                | (((s[6] >> col) & 1) << 2)
                | (((s[7] >> col) & 1) << 3)) as usize;
            (m0, m1)
        };

        let bit_pair4 = |s: &[u64; 8], col: usize| -> (Ext2, Ext2) {
            let (m0, m1) = mask4(s, col);
            let lo = subsets4[m0];
            (lo, subsets4[m1] - lo)
        };

        let prod_rule_r2 = |s: &[u64; 8],
                            honest: bool,
                            rule: &super::layout::ProductRule|
         -> Option<(Ext2, Ext2, Ext2)> {
            if honest {
                let (mu0, mu1) = mask4(s, rule.left);
                let (mw0, mw1) = mask4(s, rule.right);
                if mu0 == mu1 && mw0 == mw1 && (mu0 == 0 || mu0 == 15 || mw0 == 0 || mw0 == 15) {
                    return None;
                }
                let a0 = prod4_lut[(mu0 << 4) | mw0];
                let v1 = prod4_lut[(mu1 << 4) | mw1];
                let a2 = if mu0 == mu1 || mw0 == mw1 {
                    Ext2::zero()
                } else {
                    -((subsets4[mu1] - subsets4[mu0]) * (subsets4[mw1] - subsets4[mw0]))
                };
                Some((a0, v1 - a0 - a2, a2))
            } else {
                let (p_lo, dp) = bit_pair4(s, rule.product);
                let (u_lo, du) = bit_pair4(s, rule.left);
                let (w_lo, dw) = bit_pair4(s, rule.right);
                let a0 = p_lo - u_lo * w_lo;
                let v1 = (p_lo + dp) - (u_lo + du) * (w_lo + dw);
                let a2 = -(du * dw);
                Some((a0, v1 - a0 - a2, a2))
            }
        };

        let folded_bits6_4 = |s: &[u64; 8], shift: usize| -> (Ext2, Ext2) {
            let lo = eq4_u6[0][((s[0] >> shift) & 0x3F) as usize]
                + eq4_u6[1][((s[1] >> shift) & 0x3F) as usize]
                + eq4_u6[2][((s[2] >> shift) & 0x3F) as usize]
                + eq4_u6[3][((s[3] >> shift) & 0x3F) as usize];
            let hi = eq4_u6[0][((s[4] >> shift) & 0x3F) as usize]
                + eq4_u6[1][((s[5] >> shift) & 0x3F) as usize]
                + eq4_u6[2][((s[6] >> shift) & 0x3F) as usize]
                + eq4_u6[3][((s[7] >> shift) & 0x3F) as usize];
            (lo, hi - lo)
        };

        let base = P::LIVE_DRAWS * t;
        let rw = [
            self.weights[WEIGHT_ADDRESS].record[t],
            self.weights[WEIGHT_MEMORY].record[t],
            self.weights[WEIGHT_CELL].record[t],
            self.weights[WEIGHT_PREFIX].record[t],
            self.weights[WEIGHT_SIGN].record[t],
            self.weights[WEIGHT_READ].record[t],
        ];

        for q in 0..P::LIVE_DRAWS / 8 {
            let b8 = base + 8 * q;
            let s: [u64; 8] = [
                self.packed[b8],
                self.packed[b8 + 1],
                self.packed[b8 + 2],
                self.packed[b8 + 3],
                self.packed[b8 + 4],
                self.packed[b8 + 5],
                self.packed[b8 + 6],
                self.packed[b8 + 7],
            ];
            let and8 = s[0] & s[1] & s[2] & s[3] & s[4] & s[5] & s[6] & s[7];
            let honest = (and8 & FLAG_HONEST_PRODS) != 0;

            if (and8 & FLAG_INACTIVE) != 0 {
                out.c1_inactive[q] += rw[WEIGHT_CELL];
                for (m, rule) in rules.iter().enumerate().take(num_byte_prods) {
                    if let Some((a0, a1, a2)) = prod_rule_r2(&s, honest, rule) {
                        if !a0.is_zero() {
                            out.inactive_prod[m][q][0] += rw[WEIGHT_CELL].mul_unreduced(a0);
                        }
                        if !a1.is_zero() {
                            out.inactive_prod[m][q][1] += rw[WEIGHT_CELL].mul_unreduced(a1);
                        }
                        if !a2.is_zero() {
                            out.inactive_prod[m][q][2] += rw[WEIGHT_CELL].mul_unreduced(a2);
                        }
                    }
                }
                continue;
            }

            let (counter0, counter_d) = folded_bits6_4(&s, COL_COUNTER);
            let (slack0, slack_d) = folded_bits6_4(&s, COL_SLACK);
            let (b_lo0, b_lo_d) = folded_bits6_4(&s, COL_BYTE);

            let (acc, acc_d) = bit_pair4(&s, COL_ACCEPT);
            let (vp0, vpd) = bit_pair4(&s, COL_V_PLUS);
            let (vm0, vmd) = bit_pair4(&s, COL_V_MINUS);
            let read_v = vp0 - vm0;
            let read_v_d = vpd - vmd;
            let (z_hi, z_hi_d) = bit_pair4(&s, self.layout.z_hi_col());

            let mut top_prod_val = [Ext2::zero(); 4];
            let mut top_prod_step = [Ext2::zero(); 4];
            for idx in 0..num_i {
                let tc = self.layout.counter_pieces()[idx].top_prod_col();
                let (v, d) = bit_pair4(&s, tc);
                top_prod_val[idx] = v;
                top_prod_step[idx] = d;
            }

            let mut prod_a0 = Ext2Prod::zero();
            let mut prod_a1 = Ext2Prod::zero();
            let mut prod_a2 = Ext2Prod::zero();
            for (rule, &gamma) in rules.iter().zip(&self.gamma_prod) {
                if let Some((a0, a1, a2)) = prod_rule_r2(&s, honest, rule) {
                    if !a0.is_zero() {
                        prod_a0 += gamma.mul_unreduced(a0);
                    }
                    if !a1.is_zero() {
                        prod_a1 += gamma.mul_unreduced(a1);
                    }
                    if !a2.is_zero() {
                        prod_a2 += gamma.mul_unreduced(a2);
                    }
                }
            }
            out.prod_acc[q][0] += rw[WEIGHT_CELL].mul_unreduced(prod_a0.reduce_product());
            out.prod_acc[q][1] += rw[WEIGHT_CELL].mul_unreduced(prod_a1.reduce_product());
            out.prod_acc[q][2] += rw[WEIGHT_CELL].mul_unreduced(prod_a2.reduce_product());

            let or_all = s[0] | s[1] | s[2] | s[3] | s[4] | s[5] | s[6] | s[7];
            let live = (or_all & acc_mask) != 0;
            let has_read = !(read_v.is_zero() && read_v_d.is_zero());
            let mut signed = Ext2::zero();
            let mut signed_d = Ext2::zero();
            let mut signed_less_read = Ext2::zero();
            let mut signed_less_read_d = Ext2::zero();
            let mut bp_val = [Ext2::zero(); 4];
            let mut bp_step = [Ext2::zero(); 4];
            let mut tp_val = [Ext2::zero(); 4];
            let mut tp_step = [Ext2::zero(); 4];
            let mut lp_val = [Ext2::zero(); 4];
            let mut lp_step = [Ext2::zero(); 4];

            if live {
                let (sg0, sgd) = bit_pair4(&s, COL_SIGN);
                signed = one - sg0 - sg0;
                signed_d = -(sgd + sgd);
                signed_less_read = signed - read_v;
                signed_less_read_d = signed_d - read_v_d;
                let s_lo = &s[..4];
                let s_hi = &s[4..];
                for idx in 0..num_b {
                    let lo =
                        self.byte_pieces[idx].eval_group_packed(s_lo, honest, eq4, &byte_luts[idx]);
                    let hi =
                        self.byte_pieces[idx].eval_group_packed(s_hi, honest, eq4, &byte_luts[idx]);
                    bp_val[idx] = lo;
                    bp_step[idx] = hi - lo;
                }
                if has_read {
                    for idx in 0..num_i {
                        let tlo = self.target_pieces[idx].eval_group_packed(
                            s_lo,
                            honest,
                            eq4,
                            &target_luts[idx],
                        );
                        let thi = self.target_pieces[idx].eval_group_packed(
                            s_hi,
                            honest,
                            eq4,
                            &target_luts[idx],
                        );
                        tp_val[idx] = tlo;
                        tp_step[idx] = thi - tlo;
                    }
                }
                for idx in 0..num_i {
                    let llo = self.label_pieces[idx].eval_group_packed(
                        s_lo,
                        honest,
                        eq4,
                        &label_luts[idx],
                    );
                    let lhi = self.label_pieces[idx].eval_group_packed(
                        s_hi,
                        honest,
                        eq4,
                        &label_luts[idx],
                    );
                    lp_val[idx] = llo;
                    lp_step[idx] = lhi - llo;
                }
            }

            let lines = SlotPairLines {
                counter_line: counter0 - last_step,
                counter_d,
                slack_line: slack0 + scale_i64(acc, 64) - sixty_four,
                slack_line_d: slack_d + scale_i64(acc_d, 64),
                margin: sixty_three - b_lo0 - counter0,
                margin_d: -(b_lo_d + counter_d),
                z_hi,
                z_hi_d,
                acc,
                acc_d,
                read_v,
                read_v_d,
                signed,
                signed_d,
                signed_less_read,
                signed_less_read_d,
                top_prod_val,
                top_prod_step,
                bp_val,
                bp_step,
                tp_val,
                tp_step,
                lp_val,
                lp_step,
                live,
                has_read,
            };
            self.eval_slot_inner(q, &rw, lines, out);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn accum_round3_record(
        &self,
        t: usize,
        eq8: &[Ext2; 8],
        subsets8: &[Ext2; 256],
        eq8_u6: &[[Ext2; 64]; 8],
        byte_luts: &[[[Ext2; 8]; 8]; 4],
        target_luts: &[[[Ext2; 8]; 8]; 4],
        label_luts: &[[[Ext2; 8]; 8]; 4],
        out: &mut Round3Acc,
    ) {
        let num_b = self.byte_pieces.len();
        let num_i = self.target_pieces.len();
        let num_byte_prods = self.layout.num_byte_products();
        let byte_end = COL_PRODUCTS + num_byte_prods;
        let total_cols = self.total_cols;
        let rules = self.layout.product_rules();
        let one = Ext2::one();
        let sixty_four = ext_i64(64);
        let sixty_three = ext_i64(63);
        let last_step = ext_i64((P::TAU - 1) as i64);
        let acc_mask = 1_u64 << COL_ACCEPT;

        let prod_rule_r3 = |m_lo: &[u8; 40],
                            m_hi: &[u8; 40],
                            honest: bool,
                            rule: &super::layout::ProductRule|
         -> Option<(Ext2, Ext2, Ext2)> {
            let ul_m = m_lo[rule.left];
            let uh_m = m_hi[rule.left];
            let wl_m = m_lo[rule.right];
            let wh_m = m_hi[rule.right];
            if honest
                && ul_m == uh_m
                && wl_m == wh_m
                && (ul_m == 0 || ul_m == 255 || wl_m == 0 || wl_m == 255)
            {
                return None;
            }
            let u_lo = subsets8[ul_m as usize];
            let u_hi = subsets8[uh_m as usize];
            let w_lo = subsets8[wl_m as usize];
            let w_hi = subsets8[wh_m as usize];
            let a0 = if honest && (ul_m == 0 || ul_m == 255 || wl_m == 0 || wl_m == 255) {
                Ext2::zero()
            } else {
                subsets8[m_lo[rule.product] as usize] - u_lo * w_lo
            };
            let v1 = if honest && (uh_m == 0 || uh_m == 255 || wh_m == 0 || wh_m == 255) {
                Ext2::zero()
            } else {
                subsets8[m_hi[rule.product] as usize] - u_hi * w_hi
            };
            let a2 = if ul_m == uh_m || wl_m == wh_m {
                Ext2::zero()
            } else {
                -((u_hi - u_lo) * (w_hi - w_lo))
            };
            Some((a0, v1 - a0 - a2, a2))
        };

        let folded_bits6_8 = |s: &[u64], shift: usize| -> (Ext2, Ext2) {
            let mut lo = Ext2::zero();
            let mut hi = Ext2::zero();
            for j in 0..8 {
                lo += eq8_u6[j][((s[j] >> shift) & 0x3F) as usize];
                hi += eq8_u6[j][((s[8 + j] >> shift) & 0x3F) as usize];
            }
            (lo, hi - lo)
        };

        let base = P::LIVE_DRAWS * t;
        let rw = [
            self.weights[WEIGHT_ADDRESS].record[t],
            self.weights[WEIGHT_MEMORY].record[t],
            self.weights[WEIGHT_CELL].record[t],
            self.weights[WEIGHT_PREFIX].record[t],
            self.weights[WEIGHT_SIGN].record[t],
            self.weights[WEIGHT_READ].record[t],
        ];
        let mut m_lo = [0_u8; 40];
        let mut m_hi = [0_u8; 40];
        let all_byte_end = total_cols.div_ceil(8);
        let inact_byte_start = COL_BYTE / 8;
        let inact_byte_end = byte_end.div_ceil(8);

        for q in 0..P::LIVE_DRAWS / 16 {
            let s = &self.packed[base + 16 * q..base + 16 * (q + 1)];
            let (mut and_all, mut or_all) = (!0_u64, 0_u64);
            for &word in s {
                and_all &= word;
                or_all |= word;
            }
            let honest = (and_all & FLAG_HONEST_PRODS) != 0;

            if (and_all & FLAG_INACTIVE) != 0 {
                transpose_slot_bytes(&s[..8], inact_byte_start, inact_byte_end, &mut m_lo);
                transpose_slot_bytes(&s[8..], inact_byte_start, inact_byte_end, &mut m_hi);
                out.c1_inactive[q] += rw[WEIGHT_CELL];
                for (m, rule) in rules.iter().enumerate().take(num_byte_prods) {
                    if let Some((a0, a1, a2)) = prod_rule_r3(&m_lo, &m_hi, honest, rule) {
                        if !a0.is_zero() {
                            out.inactive_prod[m][q][0] += rw[WEIGHT_CELL].mul_unreduced(a0);
                        }
                        if !a1.is_zero() {
                            out.inactive_prod[m][q][1] += rw[WEIGHT_CELL].mul_unreduced(a1);
                        }
                        if !a2.is_zero() {
                            out.inactive_prod[m][q][2] += rw[WEIGHT_CELL].mul_unreduced(a2);
                        }
                    }
                }
                continue;
            }

            transpose_slot_bytes(&s[..8], 0, all_byte_end, &mut m_lo);
            transpose_slot_bytes(&s[8..], 0, all_byte_end, &mut m_hi);
            let bit_pair8 = |col: usize| -> (Ext2, Ext2) {
                let lo = subsets8[m_lo[col] as usize];
                (lo, subsets8[m_hi[col] as usize] - lo)
            };

            let (counter0, counter_d) = folded_bits6_8(s, COL_COUNTER);
            let (slack0, slack_d) = folded_bits6_8(s, COL_SLACK);
            let (b_lo0, b_lo_d) = folded_bits6_8(s, COL_BYTE);

            let (acc, acc_d) = bit_pair8(COL_ACCEPT);
            let (vp0, vpd) = bit_pair8(COL_V_PLUS);
            let (vm0, vmd) = bit_pair8(COL_V_MINUS);
            let read_v = vp0 - vm0;
            let read_v_d = vpd - vmd;
            let (z_hi, z_hi_d) = bit_pair8(self.layout.z_hi_col());

            let mut top_prod_val = [Ext2::zero(); 4];
            let mut top_prod_step = [Ext2::zero(); 4];
            for idx in 0..num_i {
                let tc = self.layout.counter_pieces()[idx].top_prod_col();
                let (v, d) = bit_pair8(tc);
                top_prod_val[idx] = v;
                top_prod_step[idx] = d;
            }

            let mut prod_a0 = Ext2Prod::zero();
            let mut prod_a1 = Ext2Prod::zero();
            let mut prod_a2 = Ext2Prod::zero();
            for (rule, &gamma) in rules.iter().zip(&self.gamma_prod) {
                if let Some((a0, a1, a2)) = prod_rule_r3(&m_lo, &m_hi, honest, rule) {
                    if !a0.is_zero() {
                        prod_a0 += gamma.mul_unreduced(a0);
                    }
                    if !a1.is_zero() {
                        prod_a1 += gamma.mul_unreduced(a1);
                    }
                    if !a2.is_zero() {
                        prod_a2 += gamma.mul_unreduced(a2);
                    }
                }
            }
            out.prod_acc[q][0] += rw[WEIGHT_CELL].mul_unreduced(prod_a0.reduce_product());
            out.prod_acc[q][1] += rw[WEIGHT_CELL].mul_unreduced(prod_a1.reduce_product());
            out.prod_acc[q][2] += rw[WEIGHT_CELL].mul_unreduced(prod_a2.reduce_product());

            let live = (or_all & acc_mask) != 0;
            let has_read = !(read_v.is_zero() && read_v_d.is_zero());
            let mut signed = Ext2::zero();
            let mut signed_d = Ext2::zero();
            let mut signed_less_read = Ext2::zero();
            let mut signed_less_read_d = Ext2::zero();
            let mut bp_val = [Ext2::zero(); 4];
            let mut bp_step = [Ext2::zero(); 4];
            let mut tp_val = [Ext2::zero(); 4];
            let mut tp_step = [Ext2::zero(); 4];
            let mut lp_val = [Ext2::zero(); 4];
            let mut lp_step = [Ext2::zero(); 4];

            if live {
                let (sg0, sgd) = bit_pair8(COL_SIGN);
                signed = one - sg0 - sg0;
                signed_d = -(sgd + sgd);
                signed_less_read = signed - read_v;
                signed_less_read_d = signed_d - read_v_d;
                let s_lo = &s[..8];
                let s_hi = &s[8..];
                for idx in 0..num_b {
                    let lo =
                        self.byte_pieces[idx].eval_group_packed(s_lo, honest, eq8, &byte_luts[idx]);
                    let hi =
                        self.byte_pieces[idx].eval_group_packed(s_hi, honest, eq8, &byte_luts[idx]);
                    bp_val[idx] = lo;
                    bp_step[idx] = hi - lo;
                }
                if has_read {
                    for idx in 0..num_i {
                        let tlo = self.target_pieces[idx].eval_group_packed(
                            s_lo,
                            honest,
                            eq8,
                            &target_luts[idx],
                        );
                        let thi = self.target_pieces[idx].eval_group_packed(
                            s_hi,
                            honest,
                            eq8,
                            &target_luts[idx],
                        );
                        tp_val[idx] = tlo;
                        tp_step[idx] = thi - tlo;
                    }
                }
                for idx in 0..num_i {
                    let llo = self.label_pieces[idx].eval_group_packed(
                        s_lo,
                        honest,
                        eq8,
                        &label_luts[idx],
                    );
                    let lhi = self.label_pieces[idx].eval_group_packed(
                        s_hi,
                        honest,
                        eq8,
                        &label_luts[idx],
                    );
                    lp_val[idx] = llo;
                    lp_step[idx] = lhi - llo;
                }
            }

            let lines = SlotPairLines {
                counter_line: counter0 - last_step,
                counter_d,
                slack_line: slack0 + scale_i64(acc, 64) - sixty_four,
                slack_line_d: slack_d + scale_i64(acc_d, 64),
                margin: sixty_three - b_lo0 - counter0,
                margin_d: -(b_lo_d + counter_d),
                z_hi,
                z_hi_d,
                acc,
                acc_d,
                read_v,
                read_v_d,
                signed,
                signed_d,
                signed_less_read,
                signed_less_read_d,
                top_prod_val,
                top_prod_step,
                bp_val,
                bp_step,
                tp_val,
                tp_step,
                lp_val,
                lp_step,
                live,
                has_read,
            };
            self.eval_slot_inner(q, &rw, lines, out);
        }
    }

    // The packed caller supplies two fully populated halves.
    fn eval_row_pair_slot<const Q: usize>(
        &self,
        q: usize,
        lo: &[Ext2],
        hi: &[Ext2],
        rw: &[Ext2; NUM_WEIGHTS],
        out: &mut SmallRoundAcc<Q>,
    ) {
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
        let last_step = ext_i64(i64::try_from(P::TAU - 1).expect("six-bit counter"));

        let (counter0, counter_d) = weighted6(COL_COUNTER);
        let (slack0, slack_d) = weighted6(COL_SLACK);
        let (b_lo0, b_lo_d) = weighted6(COL_BYTE);

        let acc = lo[COL_ACCEPT];
        let acc_d = hi[COL_ACCEPT] - acc;
        let read_v = lo[COL_V_PLUS] - lo[COL_V_MINUS];
        let read_v_d = (hi[COL_V_PLUS] - hi[COL_V_MINUS]) - read_v;
        let z_col = self.layout.z_hi_col();
        let z_hi = lo[z_col];
        let z_hi_d = hi[z_col] - z_hi;

        let num_i = self.target_pieces.len();
        let mut top_prod_val = [Ext2::zero(); 4];
        let mut top_prod_step = [Ext2::zero(); 4];
        for idx in 0..num_i {
            let tc = self.layout.counter_pieces()[idx].top_prod_col();
            let v0 = lo[tc];
            top_prod_val[idx] = v0;
            top_prod_step[idx] = hi[tc] - v0;
        }

        let mut prod_a0 = Ext2Prod::zero();
        let mut prod_a1 = Ext2Prod::zero();
        let mut prod_a2 = Ext2Prod::zero();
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
            prod_a0 += gamma.mul_unreduced(a0);
            prod_a1 += gamma.mul_unreduced(a1);
            prod_a2 += gamma.mul_unreduced(a2);
        }
        out.prod_acc[q][0] += rw[WEIGHT_CELL].mul_unreduced(prod_a0.reduce_product());
        out.prod_acc[q][1] += rw[WEIGHT_CELL].mul_unreduced(prod_a1.reduce_product());
        out.prod_acc[q][2] += rw[WEIGHT_CELL].mul_unreduced(prod_a2.reduce_product());

        let live = !(acc.is_zero() && acc_d.is_zero());
        let has_read = !(read_v.is_zero() && read_v_d.is_zero());
        let mut signed = Ext2::zero();
        let mut signed_d = Ext2::zero();
        let mut signed_less_read = Ext2::zero();
        let mut signed_less_read_d = Ext2::zero();
        let mut bp_val = [Ext2::zero(); 4];
        let mut bp_step = [Ext2::zero(); 4];
        let mut tp_val = [Ext2::zero(); 4];
        let mut tp_step = [Ext2::zero(); 4];
        let mut lp_val = [Ext2::zero(); 4];
        let mut lp_step = [Ext2::zero(); 4];

        if live {
            let sg0 = lo[COL_SIGN];
            let sgd = hi[COL_SIGN] - sg0;
            signed = one - sg0 - sg0;
            signed_d = -(sgd + sgd);
            signed_less_read = signed - read_v;
            signed_less_read_d = signed_d - read_v_d;
            for (idx, piece) in self.byte_pieces.iter().enumerate() {
                let (v, d) = piece.eval_line_slices(lo, hi);
                bp_val[idx] = v;
                bp_step[idx] = d;
            }
            if has_read {
                for idx in 0..num_i {
                    let (tv, td) = self.target_pieces[idx].eval_line_slices(lo, hi);
                    tp_val[idx] = tv;
                    tp_step[idx] = td;
                }
            }
            for idx in 0..num_i {
                let (lv, ld) = self.label_pieces[idx].eval_line_slices(lo, hi);
                lp_val[idx] = lv;
                lp_step[idx] = ld;
            }
        }

        let lines = SlotPairLines {
            counter_line: counter0 - last_step,
            counter_d,
            slack_line: slack0 + scale_i64(acc, 64) - sixty_four,
            slack_line_d: slack_d + scale_i64(acc_d, 64),
            margin: sixty_three - b_lo0 - counter0,
            margin_d: -(b_lo_d + counter_d),
            z_hi,
            z_hi_d,
            acc,
            acc_d,
            read_v,
            read_v_d,
            signed,
            signed_d,
            signed_less_read,
            signed_less_read_d,
            top_prod_val,
            top_prod_step,
            bp_val,
            bp_step,
            tp_val,
            tp_step,
            lp_val,
            lp_step,
            live,
            has_read,
        };
        self.eval_slot_inner(q, rw, lines, out);
    }

    pub(super) fn accum_packed_slot_record<const Q: usize, const HALF_BYTES: usize>(
        &self,
        t: usize,
        subsets: &[[Ext2; 256]],
        out: &mut SmallRoundAcc<Q>,
    ) {
        let half_slots = 8 * HALF_BYTES;
        let total_cols = self.total_cols;
        let num_byte_prods = self.layout.num_byte_products();
        let byte_end = COL_PRODUCTS + num_byte_prods;
        let rules = self.layout.product_rules();
        let rw = [
            self.weights[WEIGHT_ADDRESS].record[t],
            self.weights[WEIGHT_MEMORY].record[t],
            self.weights[WEIGHT_CELL].record[t],
            self.weights[WEIGHT_PREFIX].record[t],
            self.weights[WEIGHT_SIGN].record[t],
            self.weights[WEIGHT_READ].record[t],
        ];
        let stride = total_cols + 1;
        let masks = self.mask_record(t);
        let mut lo_row = [Ext2::zero(); MAX_TOTAL_COLUMNS];
        let mut hi_row = [Ext2::zero(); MAX_TOTAL_COLUMNS];

        for q in 0..P::LIVE_DRAWS / (2 * half_slots) {
            let low_byte = 2 * q * HALF_BYTES;
            let both_inactive = (low_byte..low_byte + 2 * HALF_BYTES)
                .all(|byte| plane_byte(masks, stride, total_cols, byte) == u8::MAX);
            let columns = if both_inactive {
                COL_BYTE..byte_end
            } else {
                0..total_cols
            };
            for c in columns {
                lo_row[c] = folded_bytes(masks, stride, c, low_byte, subsets);
                hi_row[c] = folded_bytes(masks, stride, c, low_byte + HALF_BYTES, subsets);
            }
            if both_inactive {
                out.c1_inactive[q] += rw[WEIGHT_CELL];
                for (m, rule) in rules.iter().enumerate().take(num_byte_prods) {
                    let p_lo = lo_row[rule.product];
                    let p_hi = hi_row[rule.product];
                    let u_lo = lo_row[rule.left];
                    let u_hi = hi_row[rule.left];
                    let w_lo = lo_row[rule.right];
                    let w_hi = hi_row[rule.right];
                    let a0 = p_lo - u_lo * w_lo;
                    let v1 = p_hi - u_hi * w_hi;
                    let a2 = -((u_hi - u_lo) * (w_hi - w_lo));
                    let a1 = v1 - a0 - a2;
                    if !a0.is_zero() {
                        out.inactive_prod[m][q][0] += rw[WEIGHT_CELL].mul_unreduced(a0);
                    }
                    if !a1.is_zero() {
                        out.inactive_prod[m][q][1] += rw[WEIGHT_CELL].mul_unreduced(a1);
                    }
                    if !a2.is_zero() {
                        out.inactive_prod[m][q][2] += rw[WEIGHT_CELL].mul_unreduced(a2);
                    }
                }
                continue;
            }

            self.eval_row_pair_slot(q, &lo_row[..total_cols], &hi_row[..total_cols], &rw, out);
        }
    }
}

impl<P: ParamSet> SlotCheckStateFor<P> {
    // In the padded sets, rounds 3 through 7 pair the last eight draws with
    // zeros. Round 8 pairs the complete first half with those eight draws.
    // In either position they use the first byte of the half's basis.
    pub(super) fn eval_tail_pair(&self, t: usize, subsets: &[[Ext2; 256]]) -> Eval8 {
        const {
            assert!(!super::has_padding::<P>() || P::LIVE_DRAWS == P::SAMPLER_SLOTS_PADDED / 2 + 8);
        }
        let half = 8 * subsets.len();
        let pair = P::LIVE_DRAWS / (2 * half);
        let mut lo = [Ext2::zero(); MAX_TOTAL_COLUMNS];
        let mut hi = [Ext2::zero(); MAX_TOTAL_COLUMNS];
        let tail = if pair == 0 {
            let masks = self.mask_record(t);
            for (c, value) in lo[..self.total_cols].iter_mut().enumerate() {
                *value = folded_bytes(masks, self.total_cols + 1, c, 0, subsets);
            }
            &mut hi
        } else {
            &mut lo
        };
        let end = (t + 1) * P::LIVE_DRAWS;
        let mut bytes = [0; MAX_TOTAL_COLUMNS];
        transpose_slot_bytes(
            &self.packed[end - 8..end],
            0,
            self.total_cols.div_ceil(8),
            &mut bytes,
        );
        for (value, byte) in tail[..self.total_cols].iter_mut().zip(bytes) {
            *value = subsets[0][usize::from(byte)];
        }

        let mut values = [Ext2::zero(); NUM_WEIGHTS];
        let mut steps = [Ext2::zero(); NUM_WEIGHTS];
        for (k, w) in self.weights.iter().enumerate() {
            let left = w.slot[2 * pair];
            values[k] = left * w.record[t];
            steps[k] = (w.slot[2 * pair + 1] - left) * w.record[t];
        }
        self.eval_row_pair(
            &lo[..self.total_cols],
            &hi[..self.total_cols],
            values,
            steps,
        )
    }

    fn mask_record(&self, t: usize) -> &[u64] {
        let words = P::SAMPLER_WORDS_PER_COLUMN * (self.total_cols + 1);
        &self.masks[t * words..(t + 1) * words]
    }

    pub(super) fn fold_mask_record(
        &self,
        t: usize,
        dst: &mut [Ext2],
        subsets: &[[Ext2; 256]],
        masses: &[Ext2],
    ) {
        let stride = self.total_cols + 1;
        for (word, plane) in self.mask_record(t).chunks_exact(stride).enumerate() {
            let tables = &subsets[word * 8..][..8];
            let full = (word + 1) * 64 <= P::LIVE_DRAWS;
            for (value, &bits) in dst.iter_mut().zip(plane) {
                *value += if full {
                    fold_mask::<8>(bits, tables, masses[word])
                } else {
                    fold_mask::<1>(bits, tables, masses[word])
                };
            }
        }
    }
}

fn plane_byte(masks: &[u64], stride: usize, column: usize, byte: usize) -> u8 {
    masks[(byte / 8) * stride + column].to_le_bytes()[byte % 8]
}

fn folded_bytes(
    masks: &[u64],
    stride: usize,
    column: usize,
    start_byte: usize,
    subsets: &[[Ext2; 256]],
) -> Ext2 {
    let mut sum = Ext2::zero();
    for (j, table) in subsets.iter().enumerate() {
        let byte = plane_byte(masks, stride, column, start_byte + j);
        sum += table[usize::from(byte)];
    }
    sum
}
