use super::ParamSet;

use super::{
    ext_i64, mul_pieces, scale_i64, Eval6, Ext2, Fp, One, Ring, Round0Acc, Round0ByteLut,
    Round1Acc, Round1ProdBasis, SlotCheckStateFor, SlotPairLines, SmallRoundAcc, Unreduced, Zero,
    COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_SIGN, COL_SLACK, COL_V_MINUS, COL_V_PLUS,
    FLAG_HONEST_PRODS, FLAG_INACTIVE, NUM_WEIGHTS, WEIGHT_ADDRESS, WEIGHT_CELL, WEIGHT_MEMORY,
    WEIGHT_PREFIX, WEIGHT_READ, WEIGHT_SIGN,
};

const R1_PROD_LUT: [[i8; 5]; 256] = {
    let mut table = [[0_i8; 5]; 256];
    let mut mu = 0_usize;
    while mu < 16 {
        let u0 = (mu & 1) as i8;
        let u1 = ((mu >> 1) & 1) as i8;
        let u2 = ((mu >> 2) & 1) as i8;
        let u3 = ((mu >> 3) & 1) as i8;
        let du01 = u1 - u0;
        let du23 = u3 - u2;
        let au = u2 - u0;
        let bu = du23 - du01;
        let mut mw = 0_usize;
        while mw < 16 {
            let w0 = (mw & 1) as i8;
            let w1 = ((mw >> 1) & 1) as i8;
            let w2 = ((mw >> 2) & 1) as i8;
            let w3 = ((mw >> 3) & 1) as i8;
            let dw01 = w1 - w0;
            let dw23 = w3 - w2;
            let aw = w2 - w0;
            let bw = dw23 - dw01;
            table[(mu << 4) | mw] = [
                du01 * dw01,
                du23 * dw23,
                au * aw,
                au * bw + bu * aw,
                bu * bw,
            ];
            mw += 1;
        }
        mu += 1;
    }
    table
};

#[inline]
fn bit_of(s: u64, col: usize) -> i64 {
    ((s >> col) & 1) as i64
}

impl<P: ParamSet> SlotCheckStateFor<P> {
    pub(super) fn accum_round0_record(
        &self,
        t: usize,
        byte_lut: &Round0ByteLut,
        target_pair_eq: &[Eval6],
        out: &mut Round0Acc,
    ) {
        let pairs_per_rec = P::LIVE_DRAWS / 2;
        let num_i = self.target_pieces.len();
        let num_byte_prods = self.layout.num_byte_products();
        let z_hi_col = self.layout.z_hi_col();
        let last_step = (P::TAU - 1) as i64;
        let rules = self.layout.product_rules();
        let acc_mask = 1_u64 << COL_ACCEPT;

        let base = P::LIVE_DRAWS * t;
        // During slot rounds, WEIGHT_ADDRESS and WEIGHT_MEMORY share record weight eq(r_t, t),
        // and WEIGHT_CELL and WEIGHT_PREFIX share record weight eq(r_{C,t}, t).
        let rw_t = self.weights[WEIGHT_MEMORY].record[t];
        let rw_cell = self.weights[WEIGHT_CELL].record[t];
        let rw_sign = self.weights[WEIGHT_SIGN].record[t];
        let rw_read = self.weights[WEIGHT_READ].record[t];

        // Hoist the three possible `(acc0, acc1)` weight vectors once per record.
        let rwt_11 = Eval6::splat(rw_t);
        let rwt_10 = {
            let neg = -rw_t;
            let n2 = neg + neg;
            Eval6::from_array6([rw_t, Ext2::zero(), neg, n2, n2 + neg, n2 + n2])
        };
        let rwt_01 = {
            let p2 = rw_t + rw_t;
            Eval6::from_array6([Ext2::zero(), rw_t, p2, p2 + rw_t, p2 + p2, p2 + p2 + rw_t])
        };

        let accum_prod_rule_fallback =
            |out: &mut Round0Acc,
             m: usize,
             q: usize,
             s0: u64,
             s1: u64,
             rule: super::layout::ProductRule| {
                let p0 = bit_of(s0, rule.product);
                let p1 = bit_of(s1, rule.product);
                let u0 = bit_of(s0, rule.left);
                let u1 = bit_of(s1, rule.left);
                let w0 = bit_of(s0, rule.right);
                let w1 = bit_of(s1, rule.right);
                if p0 == u0 * w0 && p1 == u1 * w1 {
                    let cross = (u1 - u0) * (w1 - w0);
                    if cross == 1 {
                        out.prod_quad[m][q] -= rw_cell;
                    } else if cross == -1 {
                        out.prod_quad[m][q] += rw_cell;
                    }
                } else {
                    let du = u1 - u0;
                    let dw = w1 - w0;
                    let a0 = p0 - u0 * w0;
                    let v1 = p1 - u1 * w1;
                    let a2 = -(du * dw);
                    let a1 = v1 - a0 - a2;
                    let scaled_rw = rw_cell * self.gamma_prod[m];
                    if a0 != 0 {
                        out.prod_fallback[q][0] += scale_i64(scaled_rw, a0);
                    }
                    if a1 != 0 {
                        out.prod_fallback[q][1] += scale_i64(scaled_rw, a1);
                    }
                    if a2 != 0 {
                        out.prod_fallback[q][2] += scale_i64(scaled_rw, a2);
                    }
                }
            };

        for q in 0..pairs_per_rec {
            let s0 = self.packed[base + 2 * q];
            let s1 = self.packed[base + 2 * q + 1];
            let and_s = s0 & s1;
            let honest = (and_s & FLAG_HONEST_PRODS) != 0;

            if (and_s & FLAG_INACTIVE) != 0 {
                out.c1_const[q] += rw_cell;
                if honest {
                    let diff = s0 ^ s1;
                    for (m, &rule) in rules.iter().enumerate().take(num_byte_prods) {
                        if ((diff >> rule.left) & (diff >> rule.right) & 1) != 0 {
                            if (((s0 >> rule.left) ^ (s0 >> rule.right)) & 1) == 0 {
                                out.prod_quad[m][q] -= rw_cell;
                            } else {
                                out.prod_quad[m][q] += rw_cell;
                            }
                        }
                    }
                } else {
                    for (m, &rule) in rules.iter().enumerate().take(num_byte_prods) {
                        accum_prod_rule_fallback(out, m, q, s0, s1, rule);
                    }
                }
                continue;
            }

            if honest {
                let diff = s0 ^ s1;
                for (m, &rule) in rules.iter().enumerate() {
                    if ((diff >> rule.left) & (diff >> rule.right) & 1) != 0 {
                        if (((s0 >> rule.left) ^ (s0 >> rule.right)) & 1) == 0 {
                            out.prod_quad[m][q] -= rw_cell;
                        } else {
                            out.prod_quad[m][q] += rw_cell;
                        }
                    }
                }
            } else {
                for (m, &rule) in rules.iter().enumerate() {
                    accum_prod_rule_fallback(out, m, q, s0, s1, rule);
                }
            }

            let cnt0 = (s0 & 0x3F) as i64;
            let cnt1 = (s1 & 0x3F) as i64;
            let cnt_d = cnt1 - cnt0;
            let slk0 = ((s0 >> COL_SLACK) & 0x3F) as i64;
            let slk1 = ((s1 >> COL_SLACK) & 0x3F) as i64;
            let slk_d = slk1 - slk0;
            let blo0 = ((s0 >> COL_BYTE) & 0x3F) as i64;
            let blo1 = ((s1 >> COL_BYTE) & 0x3F) as i64;
            let blo_d = blo1 - blo0;

            let v0 = bit_of(s0, COL_V_PLUS) - bit_of(s0, COL_V_MINUS);
            let v1 = bit_of(s1, COL_V_PLUS) - bit_of(s1, COL_V_MINUS);
            let has_read = v0 != 0 || v1 != 0;
            if v0 != 0 {
                out.read[q][0] += scale_i64(rw_read, v0);
            }
            if v1 != 0 {
                out.read[q][1] += scale_i64(rw_read, v1);
            }

            let zhi0 = bit_of(s0, z_hi_col);
            let zhi1 = bit_of(s1, z_hi_col);
            let zhi_d = zhi1 - zhi0;

            let mut tp0 = [0_i64; 4];
            let mut tpd = [0_i64; 4];
            let mut all_zero = false;
            for idx in 0..num_i {
                let tc = self.layout.counter_pieces()[idx].top_prod_col();
                let a = bit_of(s0, tc);
                let b = bit_of(s1, tc);
                tp0[idx] = a;
                tpd[idx] = b - a;
                if a == 0 && b == 0 {
                    all_zero = true;
                }
            }

            let acc0 = bit_of(s0, COL_ACCEPT);
            let acc1 = bit_of(s1, COL_ACCEPT);
            let acc_d = acc1 - acc0;

            if all_zero {
                let c1_0 = cnt0 - last_step;
                if c1_0 != 0 {
                    out.c1_lin[q][0] += scale_i64(rw_cell, c1_0);
                }
                if cnt_d != 0 {
                    out.c1_lin[q][1] += scale_i64(rw_cell, cnt_d);
                }
                let c2_0 = slk0 - zhi0 * (63 - blo0 - cnt0) - 64 * (1 - acc0);
                let c2_1 = slk1 - zhi1 * (63 - blo1 - cnt1) - 64 * (1 - acc1);
                if c2_0 == 0 && c2_1 == 0 {
                    let a2 = zhi_d * (blo_d + cnt_d);
                    if a2 != 0 {
                        out.c2_quad[q] += scale_i64(rw_cell, a2);
                    }
                } else {
                    let a2 = zhi_d * (blo_d + cnt_d);
                    let a1 = c2_1 - c2_0 - a2;
                    for x in 0..6 {
                        let xi = x as i64;
                        let c2_int = c2_0 + xi * (a1 + xi * a2);
                        if c2_int != 0 {
                            out.c2[q][x] += scale_i64(rw_cell, c2_int);
                        }
                    }
                }
            } else {
                let mut cnt = cnt0;
                let mut slk = slk0;
                let mut blo = blo0;
                let mut acc = acc0;
                let mut zhi = zhi0;
                let mut tp = tp0;
                for x in 0..6 {
                    let mut all = 1_i64;
                    for idx in 0..num_i {
                        all *= tp[idx];
                    }
                    let active = 1 - all;
                    if x < 4 {
                        let c1_int = cnt - 64 * all - last_step;
                        if c1_int != 0 {
                            out.c1[q][x] += scale_i64(rw_cell, c1_int);
                        }
                    }
                    let c2_int = slk - zhi * active * (63 - blo - cnt) - 64 * (active - acc);
                    if c2_int != 0 {
                        out.c2[q][x] += scale_i64(rw_cell, c2_int);
                    }
                    cnt += cnt_d;
                    slk += slk_d;
                    blo += blo_d;
                    acc += acc_d;
                    zhi += zhi_d;
                    for idx in 0..num_i {
                        tp[idx] += tpd[idx];
                    }
                }
            }

            if ((s0 | s1) & acc_mask) == 0 {
                continue;
            }

            if acc0 != 0 {
                out.prefix[q][0] += rw_cell;
            }
            if acc1 != 0 {
                out.prefix[q][1] += rw_cell;
            }

            let sgn0 = 1 - 2 * bit_of(s0, COL_SIGN);
            let sgn1 = 1 - 2 * bit_of(s1, COL_SIGN);
            let sgn_d = sgn1 - sgn0;
            let slr0 = sgn0 - v0;
            let slr1 = sgn1 - v1;
            let slr_d = slr1 - slr0;

            let cnt1_u = cnt1 as usize;
            let cnt_cls = if honest && cnt0 < P::TAU as i64 {
                let c0 = cnt0 as usize;
                if cnt1_u == c0 {
                    Some(c0)
                } else if c0 > 0 && cnt1_u == c0 - 1 {
                    Some(P::TAU + c0 - 1)
                } else {
                    None
                }
            } else {
                None
            };

            let byte_eq_v = byte_lut.eval_pair(
                &self.byte_pieces,
                s0,
                s1,
                honest,
                rw_t,
                acc_d,
                slr_d,
                &mut out.mem_lead[q],
            );

            if let Some(cls) = cnt_cls {
                let q0 = acc0 * sgn0;
                let q2 = acc_d * sgn_d;
                let q1 = (acc0 + acc_d) * (sgn0 + sgn_d) - q0 - q2;
                if q0 != 0 {
                    out.sign_cls[cls][0] += scale_i64(rw_sign, q0);
                }
                if q1 != 0 {
                    out.sign_cls[cls][1] += scale_i64(rw_sign, q1);
                }
                if q2 != 0 {
                    out.sign_cls[cls][2] += scale_i64(rw_sign, q2);
                }
            }

            let rwt_acc_v = if acc_d == 0 {
                rwt_11
            } else if acc0 == 1 {
                rwt_10
            } else {
                rwt_01
            };
            let rwt_acc_byte = rwt_acc_v * byte_eq_v;
            out.addr[q] += rwt_acc_byte;
            if slr_d == 0 {
                match slr0 {
                    0 => {}
                    1 => out.mem[q] += rwt_acc_byte,
                    -1 => out.mem[q] -= rwt_acc_byte,
                    2 => out.mem[q] += rwt_acc_byte + rwt_acc_byte,
                    -2 => out.mem[q] -= rwt_acc_byte + rwt_acc_byte,
                    other => out.mem[q] += rwt_acc_byte.mul_base6([Fp::from_i64(other); 6]),
                }
            } else {
                out.mem[q] += byte_lut.scale_by_sign_minus_read(rwt_acc_byte, slr0, slr1);
            }

            if has_read {
                let target_eq_v = if let Some(cls) = cnt_cls {
                    target_pair_eq[cls]
                } else {
                    let mut tp_lines = [Eval6::zero(); 4];
                    for idx in 0..num_i {
                        let a0 = self.target_pieces[idx].eval_packed_fast(s0, honest);
                        let a1 = self.target_pieces[idx].eval_packed_fast(s1, honest);
                        tp_lines[idx] = Eval6::line6(a0, a1 - a0);
                    }
                    Eval6::mul_pieces(&tp_lines, num_i)
                };
                // The same table covers every line with endpoints in
                // -2..=2, including read and sign lines with values in -1..=1.
                let read = byte_lut.scale_by_sign_minus_read(rwt_acc_v, v0, v1);
                out.mem[q] += read * target_eq_v;
            }
            if cnt_cls.is_none() {
                let mut lp_lines = [Eval6::zero(); 4];
                for idx in 0..num_i {
                    let b0_l = self.label_pieces[idx].eval_packed_fast(s0, honest);
                    let b1_l = self.label_pieces[idx].eval_packed_fast(s1, honest);
                    lp_lines[idx] = Eval6::line6(b0_l, b1_l - b0_l);
                }
                let label_eq_v = Eval6::mul_pieces(&lp_lines, num_i);
                let start = if acc0 == 0 { Ext2::zero() } else { rw_sign };
                let end = if acc1 == 0 { Ext2::zero() } else { rw_sign };
                let rws_as =
                    byte_lut.scale_by_sign_minus_read(Eval6::line6(start, end - start), sgn0, sgn1);
                out.sign_fallback += rws_as * label_eq_v;
            }
        }
    }

    #[inline(always)]
    fn eval_slot_c1_c2_read<const Q: usize>(
        &self,
        q: usize,
        rw: &[Ext2; NUM_WEIGHTS],
        l: &mut SlotPairLines,
        out: &mut SmallRoundAcc<Q>,
    ) {
        let num_i = self.target_pieces.len();
        let one = Ext2::one();
        let rw_cell = rw[WEIGHT_CELL];

        if l.has_read {
            out.read_acc[q][0] += rw[WEIGHT_READ] * l.read_v;
            out.read_acc[q][1] += rw[WEIGHT_READ] * (l.read_v + l.read_v_d);
        }

        let all_zero =
            (0..num_i).any(|idx| l.top_prod_val[idx].is_zero() && l.top_prod_step[idx].is_zero());
        let z_hi_zero = l.z_hi.is_zero() && l.z_hi_d.is_zero();

        if all_zero {
            out.c1_lin[q][0] += rw_cell * l.counter_line;
            out.c1_lin[q][1] += rw_cell * l.counter_d;
            if z_hi_zero {
                out.c2_quad[q][0] += rw_cell * l.slack_line;
                out.c2_quad[q][1] += rw_cell * l.slack_line_d;
            } else {
                let a0 = l.slack_line - l.z_hi * l.margin;
                let a1 = l.slack_line_d - l.z_hi * l.margin_d - l.z_hi_d * l.margin;
                let a2 = -(l.z_hi_d * l.margin_d);
                out.c2_quad[q][0] += rw_cell * a0;
                out.c2_quad[q][1] += rw_cell * a1;
                out.c2_quad[q][2] += rw_cell * a2;
            }
        } else {
            for x in 0..6 {
                let all = mul_pieces(&l.top_prod_val, num_i);
                let all_64 = scale_i64(all, 64);
                if x < 4 {
                    out.c1_acc[q][x] += rw_cell * (l.counter_line - all_64);
                }
                let c2_inner = if z_hi_zero {
                    l.slack_line + all_64
                } else {
                    l.slack_line + all_64 - l.z_hi * (one - all) * l.margin
                };
                out.c2_acc[q][x] += rw_cell * c2_inner;

                l.counter_line += l.counter_d;
                l.slack_line += l.slack_line_d;
                l.margin += l.margin_d;
                l.z_hi += l.z_hi_d;
                for idx in 0..num_i {
                    l.top_prod_val[idx] += l.top_prod_step[idx];
                }
            }
        }
    }

    #[inline(always)]
    fn eval_slot_inner_r1_cls(
        &self,
        q: usize,
        rw: &[Ext2; NUM_WEIGHTS],
        mut l: SlotPairLines,
        out: &mut Round1Acc,
        sign_cls_dst: &mut [Ext2; 3],
        target_eq: Eval6,
        precomputed_bp: Option<[Eval6; 4]>,
    ) {
        self.eval_slot_c1_c2_read(q, rw, &mut l, out);
        if !l.live {
            return;
        }
        let num_b = self.byte_pieces.len();
        let rw_cell = rw[WEIGHT_CELL];
        let rw_t = rw[WEIGHT_MEMORY];

        out.prefix_acc[q][0] += rw_cell * l.acc;
        out.prefix_acc[q][1] += rw_cell * (l.acc + l.acc_d);
        let rm_acc = rw_t * l.acc;
        let rm_acc_d = rw_t * l.acc_d;
        let rs_acc = rw[WEIGHT_SIGN] * l.acc;
        let rs_acc_d = rw[WEIGHT_SIGN] * l.acc_d;
        let sq0 = rs_acc * l.signed;
        let sq2 = rs_acc_d * l.signed_d;
        let sq1 = (rs_acc + rs_acc_d) * (l.signed + l.signed_d) - sq0 - sq2;
        sign_cls_dst[0] += sq0;
        sign_cls_dst[1] += sq1;
        sign_cls_dst[2] += sq2;
        if num_b == 4 && !rm_acc_d.is_zero() && !l.signed_less_read_d.is_zero() {
            let bp_prod_d = (l.bp_step[0] * l.bp_step[1]) * (l.bp_step[2] * l.bp_step[3]);
            out.mem_lead[q] += rm_acc_d * l.signed_less_read_d * bp_prod_d;
        }

        let bp_v = match precomputed_bp {
            Some(v) => v,
            None => {
                let mut v = [Eval6::zero(); 4];
                for idx in 0..num_b {
                    v[idx] = Eval6::line6(l.bp_val[idx], l.bp_step[idx]);
                }
                v
            }
        };
        let byte_eq_v = Eval6::mul_pieces(&bp_v, num_b);
        let rm_acc_v = if rm_acc_d.is_zero() {
            Eval6::splat(rm_acc)
        } else {
            Eval6::line6(rm_acc, rm_acc_d)
        };
        let slr_v = if l.signed_less_read_d.is_zero() {
            Eval6::splat(l.signed_less_read)
        } else {
            Eval6::line6(l.signed_less_read, l.signed_less_read_d)
        };
        let rm_acc_byte = rm_acc_v * byte_eq_v;
        out.addr_acc[q] += rm_acc_byte;
        out.mem_acc[q].add_product(rm_acc_byte, slr_v);
        if l.has_read {
            let rv0 = rm_acc * l.read_v;
            let rv2 = rm_acc_d * l.read_v_d;
            let rv1 = (rm_acc + rm_acc_d) * (l.read_v + l.read_v_d) - rv0 - rv2;
            out.mem_acc[q].add_product(Eval6::quad6(rv0, rv1, rv2), target_eq);
        }
    }

    #[inline(always)]
    pub(super) fn eval_slot_inner<const Q: usize>(
        &self,
        q: usize,
        rw: &[Ext2; NUM_WEIGHTS],
        mut l: SlotPairLines,
        out: &mut SmallRoundAcc<Q>,
    ) {
        self.eval_slot_c1_c2_read(q, rw, &mut l, out);
        if !l.live {
            return;
        }
        let num_b = self.byte_pieces.len();
        let num_i = self.target_pieces.len();
        let rw_cell = rw[WEIGHT_CELL];
        let rw_t = rw[WEIGHT_MEMORY];

        out.prefix_acc[q][0] += rw_cell * l.acc;
        out.prefix_acc[q][1] += rw_cell * (l.acc + l.acc_d);
        let rm_acc = rw_t * l.acc;
        let rm_acc_d = rw_t * l.acc_d;
        let rs_acc = rw[WEIGHT_SIGN] * l.acc;
        let rs_acc_d = rw[WEIGHT_SIGN] * l.acc_d;
        let sq0 = rs_acc * l.signed;
        let sq2 = rs_acc_d * l.signed_d;
        let sq1 = (rs_acc + rs_acc_d) * (l.signed + l.signed_d) - sq0 - sq2;
        if num_b == 4 && !rm_acc_d.is_zero() && !l.signed_less_read_d.is_zero() {
            let bp_prod_d = (l.bp_step[0] * l.bp_step[1]) * (l.bp_step[2] * l.bp_step[3]);
            out.mem_lead[q] += rm_acc_d * l.signed_less_read_d * bp_prod_d;
        }

        let mut bp_v = [Eval6::zero(); 4];
        for idx in 0..num_b {
            bp_v[idx] = Eval6::line6(l.bp_val[idx], l.bp_step[idx]);
        }
        let byte_eq_v = Eval6::mul_pieces(&bp_v, num_b);
        let rm_acc_v = if rm_acc_d.is_zero() {
            Eval6::splat(rm_acc)
        } else {
            Eval6::line6(rm_acc, rm_acc_d)
        };
        let slr_v = if l.signed_less_read_d.is_zero() {
            Eval6::splat(l.signed_less_read)
        } else {
            Eval6::line6(l.signed_less_read, l.signed_less_read_d)
        };
        let rm_acc_byte = rm_acc_v * byte_eq_v;
        out.addr_acc[q] += rm_acc_byte;
        out.mem_acc[q].add_product(rm_acc_byte, slr_v);
        if l.has_read {
            let mut tp_v = [Eval6::zero(); 4];
            for idx in 0..num_i {
                tp_v[idx] = if l.tp_step[idx].is_zero() {
                    Eval6::splat(l.tp_val[idx])
                } else {
                    Eval6::line6(l.tp_val[idx], l.tp_step[idx])
                };
            }
            let target_eq_v = Eval6::mul_pieces(&tp_v, num_i);
            let rv0 = rm_acc * l.read_v;
            let rv2 = rm_acc_d * l.read_v_d;
            let rv1 = (rm_acc + rm_acc_d) * (l.read_v + l.read_v_d) - rv0 - rv2;
            out.mem_acc[q].add_product(Eval6::quad6(rv0, rv1, rv2), target_eq_v);
        }

        let mut lp_v = [Eval6::zero(); 4];
        for idx in 0..num_i {
            lp_v[idx] = if l.lp_step[idx].is_zero() {
                Eval6::splat(l.lp_val[idx])
            } else {
                Eval6::line6(l.lp_val[idx], l.lp_step[idx])
            };
        }
        let label_eq_v = Eval6::mul_pieces(&lp_v, num_i);
        out.sign_acc += Eval6::quad6(sq0, sq1, sq2) * label_eq_v;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn accum_round1_record(
        &self,
        t: usize,
        r0: Ext2,
        lut1: &[Ext2; 4],
        eq2_u6: &[[Ext2; 64]; 2],
        byte_luts: &[[Ext2; 64]; 4],
        r1_byte_eval6: Option<&[[Eval6; 256]]>,
        target_luts: &[[Ext2; 64]; 4],
        label_luts: &[[Ext2; 64]; 4],
        target_r1_eq: &[Eval6],
        out: &mut Round1Acc,
        prod_basis: &mut Round1ProdBasis,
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

        let bit_pair = |s0: u64, s1: u64, s2: u64, s3: u64, col: usize| -> (Ext2, Ext2) {
            let lo = lut1[(((s0 >> col) & 1) | (((s1 >> col) & 1) << 1)) as usize];
            let hi = lut1[(((s2 >> col) & 1) | (((s3 >> col) & 1) << 1)) as usize];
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
        let rw_cell = rw[WEIGHT_CELL];
        let rw_cell_2 = rw_cell + rw_cell;
        let rw_cell_3 = rw_cell_2 + rw_cell;
        let rw_cell_4 = rw_cell_2 + rw_cell_2;
        let rw_cell_tbl = [
            -rw_cell_4,
            -rw_cell_3,
            -rw_cell_2,
            -rw_cell,
            Ext2::zero(),
            rw_cell,
            rw_cell_2,
            rw_cell_3,
            rw_cell_4,
        ];

        let accum_r1_prod = |out: &mut Round1Acc,
                             prod_basis: &mut Round1ProdBasis,
                             m: usize,
                             q: usize,
                             s0: u64,
                             s1: u64,
                             s2: u64,
                             s3: u64,
                             honest: bool,
                             rule: super::layout::ProductRule| {
            if honest {
                let lc = rule.left;
                let rc = rule.right;
                let mu = (((s0 >> lc) & 1)
                    | (((s1 >> lc) & 1) << 1)
                    | (((s2 >> lc) & 1) << 2)
                    | (((s3 >> lc) & 1) << 3)) as usize;
                let mw = (((s0 >> rc) & 1)
                    | (((s1 >> rc) & 1) << 1)
                    | (((s2 >> rc) & 1) << 2)
                    | (((s3 >> rc) & 1) << 3)) as usize;
                if mu == 0 || mu == 15 || mw == 0 || mw == 15 {
                    return;
                }
                let coeffs = R1_PROD_LUT[(mu << 4) | mw];
                let dst = &mut prod_basis.basis[m][q];
                for k in 0..5 {
                    let c = coeffs[k];
                    if c != 0 {
                        dst[k] += rw_cell_tbl[(c + 4) as usize];
                    }
                }
                return;
            }
            let u0 = bit_of(s0, rule.left);
            let u1 = bit_of(s1, rule.left);
            let u2 = bit_of(s2, rule.left);
            let u3 = bit_of(s3, rule.left);
            let w0 = bit_of(s0, rule.right);
            let w1 = bit_of(s1, rule.right);
            let w2 = bit_of(s2, rule.right);
            let w3 = bit_of(s3, rule.right);
            let p0 = bit_of(s0, rule.product);
            let p1 = bit_of(s1, rule.product);
            let p2 = bit_of(s2, rule.product);
            let p3 = bit_of(s3, rule.product);
            if p0 == u0 * w0 && p1 == u1 * w1 && p2 == u2 * w2 && p3 == u3 * w3 {
                let d01 = (u1 - u0) * (w1 - w0);
                let d23 = (u3 - u2) * (w3 - w2);
                let au = u2 - u0;
                let bu = (u3 - u2) - (u1 - u0);
                let aw = w2 - w0;
                let bw = (w3 - w2) - (w1 - w0);
                let k0 = au * aw;
                let k1 = au * bw + bu * aw;
                let k2 = bu * bw;
                let dst = &mut prod_basis.basis[m][q];
                if d01 != 0 {
                    dst[0] += rw_cell_tbl[(d01 + 4) as usize];
                }
                if d23 != 0 {
                    dst[1] += rw_cell_tbl[(d23 + 4) as usize];
                }
                if k0 != 0 {
                    dst[2] += rw_cell_tbl[(k0 + 4) as usize];
                }
                if k1 != 0 {
                    dst[3] += rw_cell_tbl[(k1 + 4) as usize];
                }
                if k2 != 0 {
                    dst[4] += rw_cell_tbl[(k2 + 4) as usize];
                }
            } else {
                let (p_lo, dp) = bit_pair(s0, s1, s2, s3, rule.product);
                let (u_lo, du) = bit_pair(s0, s1, s2, s3, rule.left);
                let (w_lo, dw) = bit_pair(s0, s1, s2, s3, rule.right);
                let a0 = p_lo - u_lo * w_lo;
                let v1 = (p_lo + dp) - (u_lo + du) * (w_lo + dw);
                let a2 = -(du * dw);
                let a1 = v1 - a0 - a2;
                let rg = rw_cell * self.gamma_prod[m];
                out.prod_acc[q][0] += rg.mul_unreduced(a0);
                out.prod_acc[q][1] += rg.mul_unreduced(a1);
                out.prod_acc[q][2] += rg.mul_unreduced(a2);
            }
        };

        for q in 0..P::LIVE_DRAWS / 4 {
            let b4 = base + 4 * q;
            let s0 = self.packed[b4];
            let s1 = self.packed[b4 + 1];
            let s2 = self.packed[b4 + 2];
            let s3 = self.packed[b4 + 3];
            let and4 = s0 & s1 & s2 & s3;
            let honest = (and4 & FLAG_HONEST_PRODS) != 0;

            if (and4 & FLAG_INACTIVE) != 0 {
                out.c1_inactive[q] += rw_cell;
                for (m, &rule) in rules.iter().enumerate().take(num_byte_prods) {
                    accum_r1_prod(out, prod_basis, m, q, s0, s1, s2, s3, honest, rule);
                }
                continue;
            }

            for (m, &rule) in rules.iter().enumerate() {
                accum_r1_prod(out, prod_basis, m, q, s0, s1, s2, s3, honest, rule);
            }

            let folded_bits6 = |shift: usize| -> (Ext2, Ext2) {
                let lo = eq2_u6[0][((s0 >> shift) & 0x3F) as usize]
                    + eq2_u6[1][((s1 >> shift) & 0x3F) as usize];
                let hi = eq2_u6[0][((s2 >> shift) & 0x3F) as usize]
                    + eq2_u6[1][((s3 >> shift) & 0x3F) as usize];
                (lo, hi - lo)
            };

            let (counter0, counter_d) = folded_bits6(COL_COUNTER);
            let (slack0, slack_d) = folded_bits6(COL_SLACK);
            let (b_lo0, b_lo_d) = folded_bits6(COL_BYTE);

            let (acc, acc_d) = bit_pair(s0, s1, s2, s3, COL_ACCEPT);
            let (vp0, vpd) = bit_pair(s0, s1, s2, s3, COL_V_PLUS);
            let (vm0, vmd) = bit_pair(s0, s1, s2, s3, COL_V_MINUS);
            let read_v = vp0 - vm0;
            let read_v_d = vpd - vmd;
            let (z_hi, z_hi_d) = bit_pair(s0, s1, s2, s3, self.layout.z_hi_col());

            let mut top_prod_val = [Ext2::zero(); 4];
            let mut top_prod_step = [Ext2::zero(); 4];
            for idx in 0..num_i {
                let tc = self.layout.counter_pieces()[idx].top_prod_col();
                let (v, d) = bit_pair(s0, s1, s2, s3, tc);
                top_prod_val[idx] = v;
                top_prod_step[idx] = d;
            }

            let live = ((s0 | s1 | s2 | s3) & acc_mask) != 0;
            let has_read = !(read_v.is_zero() && read_v_d.is_zero());
            let r1_cls = if live && honest {
                let c0 = (s0 & 0x3F) as usize;
                let c1 = (s1 & 0x3F) as usize;
                let c2 = (s2 & 0x3F) as usize;
                let c3 = (s3 & 0x3F) as usize;
                if c0 < P::TAU && c0 >= c1 && c1 >= c2 && c2 >= c3 {
                    let d1 = c0 - c1;
                    let d2 = c1 - c2;
                    let d3 = c2 - c3;
                    if d1 <= 1 && d2 <= 1 && d3 <= 1 {
                        Some((c0 << 3) | (d1 << 2) | (d2 << 1) | d3)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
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

            let mut precomputed_bp: Option<[Eval6; 4]> = None;
            if live {
                let (sg0, sgd) = bit_pair(s0, s1, s2, s3, COL_SIGN);
                signed = one - sg0 - sg0;
                signed_d = -(sgd + sgd);
                signed_less_read = signed - read_v;
                signed_less_read_d = signed_d - read_v_d;
                if let (Some(eval6_luts), Some(_)) = (r1_byte_eval6, r1_cls) {
                    let mut bp_v = [Eval6::zero(); 4];
                    let need_step = !acc_d.is_zero() && !signed_less_read_d.is_zero();
                    for idx in 0..4 {
                        let b = COL_BYTE + 2 * idx;
                        let lo_idx = (((s0 >> b) & 3) | (((s1 >> b) & 3) << 2)) as usize;
                        let hi_idx = (((s2 >> b) & 3) | (((s3 >> b) & 3) << 2)) as usize;
                        bp_v[idx] = eval6_luts[idx][(lo_idx << 4) | hi_idx];
                        if need_step {
                            bp_step[idx] = byte_luts[idx][hi_idx] - byte_luts[idx][lo_idx];
                        }
                    }
                    precomputed_bp = Some(bp_v);
                } else {
                    for idx in 0..num_b {
                        let lo = self.byte_pieces[idx].eval_pair_packed(
                            s0,
                            s1,
                            honest,
                            r0,
                            &byte_luts[idx],
                        );
                        let hi = self.byte_pieces[idx].eval_pair_packed(
                            s2,
                            s3,
                            honest,
                            r0,
                            &byte_luts[idx],
                        );
                        bp_val[idx] = lo;
                        bp_step[idx] = hi - lo;
                    }
                }
                if r1_cls.is_none() {
                    if has_read {
                        for idx in 0..num_i {
                            let tlo = self.target_pieces[idx].eval_pair_packed(
                                s0,
                                s1,
                                honest,
                                r0,
                                &target_luts[idx],
                            );
                            let thi = self.target_pieces[idx].eval_pair_packed(
                                s2,
                                s3,
                                honest,
                                r0,
                                &target_luts[idx],
                            );
                            tp_val[idx] = tlo;
                            tp_step[idx] = thi - tlo;
                        }
                    }
                    for idx in 0..num_i {
                        let llo = self.label_pieces[idx].eval_pair_packed(
                            s0,
                            s1,
                            honest,
                            r0,
                            &label_luts[idx],
                        );
                        let lhi = self.label_pieces[idx].eval_pair_packed(
                            s2,
                            s3,
                            honest,
                            r0,
                            &label_luts[idx],
                        );
                        lp_val[idx] = llo;
                        lp_step[idx] = lhi - llo;
                    }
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
            if let Some(cls) = r1_cls {
                self.eval_slot_inner_r1_cls(
                    q,
                    &rw,
                    lines,
                    out,
                    &mut prod_basis.sign_cls[cls],
                    target_r1_eq[cls],
                    precomputed_bp,
                );
            } else {
                self.eval_slot_inner(q, &rw, lines, out);
            }
        }
    }
}
