//! First reduction and combined arithmetic sum-check rounds.

use super::folding::{
    accum_pair_deg4_0234, bind_witness_pair, build_octet_luts, eq_round_factor_0234,
    eval_deg2_inner, eval_slab_tile, fold_raw_tile, raw_round, FoldedWitness, LimbWeights,
    RecordRow, SuffixCubics, SWITCH_ROUND, TILE_CELLS,
};
use super::quartets::{quartet_terms, quartet_weights, QuartetCubic, QuartetTerms};
use super::{contract_challenge_records, ChallengeProduct, HintColumns};
use akita_error::AkitaError;
use core::marker::PhantomData;
use dovetail_mldsa_arith::quotient_bridge::ColumnWeights;
use dovetail_proof::{
    field::{encode_ext2, Ext2, Fp},
    transcript::{exchange_bytes, ProverSession},
};
use dovetail_protocol::{
    arithmetic::{draw_quartic, ArithmeticStageOutput},
    claims::eq_table_lsb,
};
use dovetail_types::{
    bit_table::layout::{
        COEFF_BITS, QUOTIENT_ROWS as LIVE_ROWS, Q_MODULUS, RING_COEFFICIENTS, V_HALF_SHIFT,
        V_RESIDUE_HALF_SHIFT,
    },
    ParamSet,
};
use jolt_field::{ExtField, Field, One, Ring, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub fn send_ext2(channel: &mut ProverSession, v: Ext2) -> Result<(), AkitaError> {
    let mut buf = encode_ext2(v);
    exchange_bytes(channel, &mut buf)
}

pub fn interpolate_deg4(p: [Ext2; 5]) -> [Ext2; 5] {
    let inv2 = Fp::from_u64(2).inverse().expect("2 invertible");
    let inv6 = Fp::from_u64(6).inverse().expect("6 invertible");
    let inv24 = Fp::from_u64(24).inverse().expect("24 invertible");

    let d1_0 = p[1] - p[0];
    let d1_1 = p[2] - p[1];
    let d1_2 = p[3] - p[2];
    let d1_3 = p[4] - p[3];

    let d2_0 = d1_1 - d1_0;
    let d2_1 = d1_2 - d1_1;
    let d2_2 = d1_3 - d1_2;

    let d3_0 = d2_1 - d2_0;
    let d3_1 = d2_2 - d2_1;

    let d4 = d3_1 - d3_0;

    let a2 = d2_0.mul_base(inv2);
    let a3 = d3_0.mul_base(inv6);
    let a4 = d4.mul_base(inv24);

    let c0 = p[0];
    let c1 = d1_0 - a2 + a3.mul_base(Fp::from_u64(2)) - a4.mul_base(Fp::from_u64(6));
    let c2 = a2 - a3.mul_base(Fp::from_u64(3)) + a4.mul_base(Fp::from_u64(11));
    let c3 = a3 - a4.mul_base(Fp::from_u64(6));
    let c4 = a4;
    [c0, c1, c2, c3, c4]
}

/// Section 5, Stage 5 step 3 and Section 6.3, Table 4. Bind four coefficients
/// and the draw label before the three-bit quartic work step.
pub fn send_arithmetic_round(
    channel: &mut ProverSession,
    round: usize,
    values: [Ext2; 4],
    claim: &mut Ext2,
) -> Result<Ext2, AkitaError> {
    let [p0, p2, p3, p4] = values;
    let [c0, c1, c2, c3, c4] = interpolate_deg4([p0, *claim - p0, p2, p3, p4]);
    for c in [c0, c2, c3, c4] {
        send_ext2(channel, c)?;
    }
    let r = draw_quartic(channel, round)?;
    *claim = c0 + r * (c1 + r * (c2 + r * (c3 + r * c4)));
    Ok(r)
}

/// Linear weights and claims retained across the UseHint point draw.
pub struct Reduction<P: ParamSet> {
    marker: PhantomData<P>,
    wz_ij: Vec<Ext2>,
    wy_ij: Vec<Ext2>,
    records: usize,
    rho: Vec<Ext2>,
    rho_r: [Ext2; LIVE_ROWS],
    challenge: ChallengeProduct,
    pub tau_f7: Ext2,
    pub s_c: Ext2,
}

impl<P: ParamSet> Reduction<P> {
    pub fn new(
        records: usize,
        col_weights: &ColumnWeights,
        raw: &[i8],
        v_quots: &[i64],
        v_res: &[i32],
        rho: Vec<Ext2>,
        rho_r: [Ext2; LIVE_ROWS],
    ) -> Self {
        let eq_rho = eq_table_lsb(&rho);
        let q_ext = Ext2::lift_base(Fp::from_u64(Q_MODULUS));

        let tau_f7 = reduction_claim(records, v_quots, v_res, &rho_r, &eq_rho, q_ext);
        let (wz_ij, wy_ij, wc_a) = column_weights::<P>(col_weights, &rho_r);

        // W_c(a,t) = wc_a[a] * eq_rho[t]. Sum out t once for S_c and
        // retain the same address tables for the sampler's first eight address binds.
        let c_by_address = contract_challenge_records(&eq_rho, raw);
        let challenge = ChallengeProduct::new(wc_a, c_by_address, eq_rho);
        let s_c: Ext2 = challenge
            .address_weights()
            .iter()
            .zip(&challenge.values)
            .map(|(&w, &c)| w * c)
            .sum();

        Self {
            marker: PhantomData,
            wz_ij,
            wy_ij,
            records,
            rho,
            rho_r,
            challenge,
            tau_f7,
            s_c,
        }
    }

    pub fn record_weights(&self) -> &[Ext2] {
        &self.challenge.record_weights
    }

    /// The caller sends the first two round messages and builds physical
    /// record rows from the final pair of folded cells for each record.
    pub fn finish<const C: usize, const F: usize, const R: usize, const H: usize>(
        self,
        channel: &mut ProverSession,
        witness: HintColumns<'_>,
        r_uh: &[Ext2],
        alpha_uh: Ext2,
        varsigma: Ext2,
        mut running_claim: Ext2,
        [mut z_agg, mut y_agg]: [Vec<Ext2>; 2],
        send_quartet: impl Fn(
            &mut ProverSession,
            usize,
            [Ext2; 4],
            &mut Ext2,
        ) -> Result<Ext2, AkitaError>,
        build_rows: impl FnOnce(&[Ext2], &FoldedCells<'_, F>) -> Result<Vec<RecordRow<R>>, AkitaError>,
    ) -> Result<(ArithmeticStageOutput<H>, ChallengeProduct), AkitaError> {
        let Self {
            records,
            rho,
            rho_r,
            mut wz_ij,
            mut wy_ij,
            challenge,
            tau_f7,
            s_c,
            ..
        } = self;
        let log_records = rho.len();
        let total_rounds = r_uh.len();
        let mut eq_uh_prefix_scale = Ext2::one();
        let eq_uh_t = eq_table_lsb(&r_uh[P::CELL_VARIABLES..]);
        let rho_t = &challenge.record_weights;

        let tile_recs = records.min(64);
        let mut challenges = Vec::with_capacity(total_rounds);

        // The entire nonlinear part of the first two messages is a polynomial
        // in the first two variables. Its remaining coordinates are Boolean and
        // its record and suffix weights are already known.
        let suffix = eq_table_lsb(&r_uh[2..P::CELL_VARIABLES]);
        let quartets = quartet_terms::<P>(witness, rho_t, &eq_uh_t, varsigma);
        let mut rounds = CellRounds {
            challenges: &mut challenges,
            running_claim: &mut running_claim,
            r_uh,
            alpha_uh,
            eq_uh_prefix_scale: &mut eq_uh_prefix_scale,
            linear: LinearTables {
                wz_ij: &mut wz_ij,
                z_agg: &mut z_agg,
                wy_ij: &mut wy_ij,
                y_agg: &mut y_agg,
            },
        };
        prove_quartet_rounds(channel, &mut rounds, &suffix, &quartets, send_quartet)?;

        // --- Rounds 2 through 5: raw-witness sparse evaluation (zero z/L reads, zero slab) ---
        let weights = quartet_weights(rounds.challenges[0], rounds.challenges[1]);
        let mut suffix_endpoints: Vec<_> = quartets
            .iter()
            .map(|term| [term.correction.eval(&weights), term.usehint.eval(&weights)])
            .collect();
        drop(quartets);
        let inputs = WitnessInputs {
            witness,
            rho_t,
            eq_uh_t: &eq_uh_t,
            varsigma,
        };
        prove_raw_rounds::<P>(channel, &mut rounds, &inputs, &mut suffix_endpoints)?;

        // Materialize round six in independently owned tiles. Later rounds bind
        // the previous challenge and evaluate the next polynomial in the same pass.
        let prefix = eq_table_lsb(rounds.challenges);
        let limbs = LimbWeights::<TILE_CELLS>::from_slice(&prefix);
        let luts = build_octet_luts(&prefix);
        let mut tiles: Vec<Vec<FoldedWitness<F>>> = (0..records.div_ceil(tile_recs))
            .map(|_| Vec::new())
            .collect();
        prove_tile_rounds::<P, F>(
            channel,
            &mut rounds,
            &inputs,
            &mut suffix_endpoints,
            TileBatch {
                records,
                tile_recs,
                limbs: &limbs,
                luts: &luts,
                tiles: &mut tiles,
            },
        )?;

        let eq_ij = eq_table_lsb(&challenges[..P::CELL_VARIABLES]);
        let last_r = challenges[P::CELL_VARIABLES - 1];
        let eq_scalar = alpha_uh * eq_uh_prefix_scale;

        let mut folded = build_rows(
            &eq_ij,
            &FoldedCells {
                tiles: &tiles,
                tile_recs,
                last_r,
                rho_t,
                eq_uh_t: &eq_uh_t,
                eq_scalar,
                wz: wz_ij[0],
                wy: wy_ij[0],
            },
        )?;
        drop(tiles);
        #[cfg(debug_assertions)]
        {
            let gamma2_fp = Fp::from_u64(P::GAMMA2);
            let alpha_fp = Fp::from_u64(2 * P::GAMMA2);
            let z_check: Ext2 = folded
                .iter()
                .zip(rho_t)
                .map(|(f, &er)| er * f.witness[0])
                .sum();
            debug_assert_eq!(z_check, z_agg[0]);
            let y_check: Ext2 = folded
                .iter()
                .zip(rho_t)
                .map(|(row, &er)| {
                    let f = &row.witness;
                    er * (f[5].mul_base(alpha_fp) + f[2].mul_base(gamma2_fp) + f[1])
                })
                .sum();
            debug_assert_eq!(y_check, y_agg[0]);
        }
        drop(eq_uh_t);

        prove_record_rounds::<P, R>(
            channel,
            &mut challenges,
            &mut running_claim,
            records,
            log_records,
            &mut folded,
            varsigma,
        )?;

        let r_i = challenges[..COEFF_BITS].to_vec();
        let r_j = challenges[COEFF_BITS..P::CELL_VARIABLES].to_vec();
        let r_t = challenges[P::CELL_VARIABLES..].to_vec();

        let eq_t = eq_table_lsb(&r_t);
        let (f1_leaves, f2_leaves) =
            folded[0].terminal_leaves_for::<P, C, H>(witness.high, &eq_ij, &eq_t, &r_j);

        Ok((
            ArithmeticStageOutput {
                rho,
                rho_r,
                tau_f7,
                s_c,
                r_i,
                r_j,
                r_t,
                f1_leaves,
                f2_leaves,
            },
            challenge,
        ))
    }
}

/// Two cells remain per record when the last cell challenge is drawn.
pub struct FoldedCells<'a, const F: usize> {
    tiles: &'a [Vec<FoldedWitness<F>>],
    tile_recs: usize,
    last_r: Ext2,
    rho_t: &'a [Ext2],
    eq_uh_t: &'a [Ext2],
    eq_scalar: Ext2,
    wz: Ext2,
    wy: Ext2,
}

impl<const F: usize> FoldedCells<'_, F> {
    pub fn pack<const R: usize>(&self, t: usize, z: Ext2, low: Ext2) -> RecordRow<R> {
        let tile = &self.tiles[t / self.tile_recs];
        let b = 2 * (t % self.tile_recs);
        let v = bind_witness_pair(tile[b], tile[b + 1], self.last_r);
        let weights = [
            self.rho_t[t] * self.wz,
            self.rho_t[t] * self.wy,
            self.eq_uh_t[t] * self.eq_scalar,
        ];
        RecordRow::pack(z, low, v, weights)
    }
}

fn reduction_claim(
    records: usize,
    v_quots: &[i64],
    v_res: &[i32],
    rho_r: &[Ext2; LIVE_ROWS],
    eq_rho: &[Ext2],
    q_ext: Ext2,
) -> Ext2 {
    // Unshifted tau_F7 = sum_t eq(rho,t) * sum_r rho_r[r] * ((v_{t,r} + 2^22) + q * (V_{t,r} + 2^34)).
    let tau_rec = |t: usize| -> Ext2 {
        let mut inner = Ext2::zero();
        for r in 0..LIVE_ROWS {
            let v_enc = (i64::from(v_res[t * LIVE_ROWS + r]) + V_RESIDUE_HALF_SHIFT) as u64;
            let q_enc = (v_quots[t * LIVE_ROWS + r] + V_HALF_SHIFT) as u64;
            let term = Ext2::lift_base(Fp::from_u64(v_enc)) + q_ext.mul_base(Fp::from_u64(q_enc));
            inner += rho_r[r] * term;
        }
        eq_rho[t] * inner
    };
    #[cfg(feature = "parallel")]
    {
        (0..records).into_par_iter().map(tau_rec).sum()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..records).map(tau_rec).sum()
    }
}

fn column_weights<P: ParamSet>(
    col_weights: &ColumnWeights,
    rho_r: &[Ext2; LIVE_ROWS],
) -> (Vec<Ext2>, Vec<Ext2>, [Ext2; RING_COEFFICIENTS]) {
    // Response and lifted weights span the padded cube. The challenge uses one polynomial.
    let mut wz_ij = vec![Ext2::zero(); P::CELLS_PER_RECORD];
    let mut wy_ij = vec![Ext2::zero(); P::CELLS_PER_RECORD];
    let mut wc_a = [Ext2::zero(); RING_COEFFICIENTS];
    for r in 0..LIVE_ROWS {
        let rr = rho_r[r];
        let resp = col_weights.response(r);
        let lift = col_weights.lifted(r);
        let samp = col_weights.sampled(r);
        for idx in 0..P::CELLS_PER_RECORD {
            wz_ij[idx] += rr.mul_base(Fp::from_i64(i64::from(resp[idx])));
            wy_ij[idx] += rr.mul_base(Fp::from_i64(i64::from(lift[idx])));
        }
        for idx in 0..RING_COEFFICIENTS {
            wc_a[idx] += rr.mul_base(Fp::from_i64(i64::from(samp[idx])));
        }
    }
    (wz_ij, wy_ij, wc_a)
}

// Each weight table and its aggregate must be folded with the same challenge.
struct LinearTables<'a> {
    wz_ij: &'a mut Vec<Ext2>,
    z_agg: &'a mut Vec<Ext2>,
    wy_ij: &'a mut Vec<Ext2>,
    y_agg: &'a mut Vec<Ext2>,
}

struct CellRounds<'a> {
    challenges: &'a mut Vec<Ext2>,
    running_claim: &'a mut Ext2,
    r_uh: &'a [Ext2],
    alpha_uh: Ext2,
    eq_uh_prefix_scale: &'a mut Ext2,
    linear: LinearTables<'a>,
}

struct WitnessInputs<'a> {
    witness: HintColumns<'a>,
    rho_t: &'a [Ext2],
    eq_uh_t: &'a [Ext2],
    varsigma: Ext2,
}

struct TileBatch<'a, const F: usize> {
    records: usize,
    tile_recs: usize,
    limbs: &'a LimbWeights<TILE_CELLS>,
    luts: &'a [[Ext2; 256]],
    tiles: &'a mut [Vec<FoldedWitness<F>>],
}

impl LinearTables<'_> {
    fn fold(&mut self, r: Ext2) {
        let Self {
            wz_ij,
            z_agg,
            wy_ij,
            y_agg,
        } = self;
        let new_ij = wy_ij.len() / 2;
        for i in 0..new_ij {
            let wz = wz_ij[2 * i];
            wz_ij[i] = wz + r * (wz_ij[2 * i + 1] - wz);
            let za = z_agg[2 * i];
            z_agg[i] = za + r * (z_agg[2 * i + 1] - za);
            let wy = wy_ij[2 * i];
            wy_ij[i] = wy + r * (wy_ij[2 * i + 1] - wy);
            let ya = y_agg[2 * i];
            y_agg[i] = ya + r * (y_agg[2 * i + 1] - ya);
        }
        wz_ij.truncate(new_ij);
        z_agg.truncate(new_ij);
        wy_ij.truncate(new_ij);
        y_agg.truncate(new_ij);
    }
}

fn prove_quartet_rounds(
    channel: &mut ProverSession,
    rounds: &mut CellRounds<'_>,
    suffix: &[Ext2],
    quartets: &[QuartetTerms],
    send_quartet: impl Fn(&mut ProverSession, usize, [Ext2; 4], &mut Ext2) -> Result<Ext2, AkitaError>,
) -> Result<(), AkitaError> {
    let mut weighted_y: [QuartetCubic; 4] = Default::default();
    let mut weighted_u = QuartetCubic::default();
    for (p, term) in quartets.iter().enumerate() {
        weighted_u.add_mapped(&term.usehint, |v| suffix[p] * v);
        for (moment, &w) in weighted_y
            .iter_mut()
            .zip(&rounds.linear.wy_ij[4 * p..4 * p + 4])
        {
            moment.add_mapped(&term.correction, |v| w * v);
        }
    }
    let early_terms = |x, y| {
        let weights = quartet_weights(x, y);
        let correction = weighted_y
            .iter()
            .zip(weights)
            .map(|(c, w)| w * c.eval(&weights))
            .sum::<Ext2>();
        (correction, weighted_u.eval(&weights))
    };
    let xs = [0, 2, 3, 4].map(Ext2::from_u64);
    for round in 0..2 {
        let ed = eq_round_factor_0234(*rounds.eq_uh_prefix_scale, rounds.r_uh[round]);
        let z_eval = eval_deg2_inner(rounds.linear.wz_ij, rounds.linear.z_agg);
        let y_lin_eval = eval_deg2_inner(rounds.linear.wy_ij, rounds.linear.y_agg);
        let evals_0234: [Ext2; 4] = core::array::from_fn(|k| {
            let (ycorr, uh) = if round == 0 {
                let (y0, u0) = early_terms(xs[k], Ext2::zero());
                let (y1, u1) = early_terms(xs[k], Ext2::one());
                (y0 + y1, u0 + rounds.r_uh[1] * (u1 - u0))
            } else {
                early_terms(rounds.challenges[0], xs[k])
            };
            z_eval[k] + y_lin_eval[k] - ycorr + rounds.alpha_uh * ed[k] * uh
        });
        let r = send_quartet(channel, round, evals_0234, rounds.running_claim)?;
        rounds.challenges.push(r);
        let tau = rounds.r_uh[round];
        *rounds.eq_uh_prefix_scale *= (Ext2::one() - tau) * (Ext2::one() - r) + tau * r;
        rounds.linear.fold(r);
    }
    Ok(())
}

fn prove_raw_rounds<P: ParamSet>(
    channel: &mut ProverSession,
    rounds: &mut CellRounds<'_>,
    inputs: &WitnessInputs<'_>,
    suffix_endpoints: &mut Vec<[Ext2; 2]>,
) -> Result<(), AkitaError> {
    for round in 2..SWITCH_ROUND {
        let eq_prefix = eq_table_lsb(rounds.challenges);
        let w_rest = eq_table_lsb(&rounds.r_uh[round + 1..P::CELL_VARIABLES]);
        let ed = eq_round_factor_0234(*rounds.eq_uh_prefix_scale, rounds.r_uh[round]);
        let ed_alpha: [Ext2; 4] = core::array::from_fn(|k| rounds.alpha_uh * ed[k]);

        let cubics = match round {
            2 => raw_round::<P, 4>(
                inputs.witness,
                &eq_prefix,
                w_rest.len(),
                inputs.rho_t,
                inputs.eq_uh_t,
                inputs.varsigma,
            ),
            3 => raw_round::<P, 8>(
                inputs.witness,
                &eq_prefix,
                w_rest.len(),
                inputs.rho_t,
                inputs.eq_uh_t,
                inputs.varsigma,
            ),
            4 => raw_round::<P, 16>(
                inputs.witness,
                &eq_prefix,
                w_rest.len(),
                inputs.rho_t,
                inputs.eq_uh_t,
                inputs.varsigma,
            ),
            5 => raw_round::<P, 32>(
                inputs.witness,
                &eq_prefix,
                w_rest.len(),
                inputs.rho_t,
                inputs.eq_uh_t,
                inputs.varsigma,
            ),
            _ => unreachable!("raw coefficient round"),
        };
        let mut evals_0234 =
            cubics.message(suffix_endpoints, rounds.linear.wy_ij, &w_rest, &ed_alpha);
        let z_eval = eval_deg2_inner(rounds.linear.wz_ij, rounds.linear.z_agg);
        let y_lin_eval = eval_deg2_inner(rounds.linear.wy_ij, rounds.linear.y_agg);
        for k in 0..4 {
            evals_0234[k] += z_eval[k] + y_lin_eval[k];
        }

        let r = send_arithmetic_round(channel, round, evals_0234, rounds.running_claim)?;
        rounds.challenges.push(r);
        *suffix_endpoints = cubics.bind(suffix_endpoints, r);

        let tau = rounds.r_uh[round];
        let one = Ext2::one();
        *rounds.eq_uh_prefix_scale *= (one - tau) * (one - r) + tau * r;
        rounds.linear.fold(r);
    }
    Ok(())
}

fn prove_tile_rounds<P: ParamSet, const F: usize>(
    channel: &mut ProverSession,
    rounds: &mut CellRounds<'_>,
    inputs: &WitnessInputs<'_>,
    suffix_endpoints: &mut Vec<[Ext2; 2]>,
    batch: TileBatch<'_, F>,
) -> Result<(), AkitaError> {
    let TileBatch {
        records,
        tile_recs,
        limbs,
        luts,
        tiles,
    } = batch;
    for round in SWITCH_ROUND..P::CELL_VARIABLES {
        let rest = eq_table_lsb(&rounds.r_uh[round + 1..P::CELL_VARIABLES]);
        let ed = eq_round_factor_0234(*rounds.eq_uh_prefix_scale, rounds.r_uh[round]);
        let ed_alpha = ed.map(|e| rounds.alpha_uh * e);
        let previous_r = rounds.challenges[round - 1];
        let fill = |(index, tile): (usize, &mut Vec<FoldedWitness<F>>)| {
            let first = index * tile_recs;
            let end = (first + tile_recs).min(records);
            let used = (end - first) * 2 * rest.len();
            let rho = &inputs.rho_t[first..end];
            let eta = &inputs.eq_uh_t[first..end];
            if round == SWITCH_ROUND {
                tile.reserve_exact(used);
                eval_slab_tile::<P, F>(rest.len(), rho, eta, inputs.varsigma, |local, p| {
                    let b = (first + local) * P::CELLS_PER_RECORD + 2 * TILE_CELLS * p;
                    let fold = |base| fold_raw_tile::<P, F>(inputs.witness, base, limbs, luts);
                    let left = fold(b);
                    let right = fold(b + TILE_CELLS);
                    tile.push(left);
                    tile.push(right);
                    (left, right)
                })
            } else {
                debug_assert_eq!(tile.len(), 2 * used);
                let sums =
                    eval_slab_tile::<P, F>(rest.len(), rho, eta, inputs.varsigma, |local, p| {
                        let src = 4 * (local * rest.len() + p);
                        let left = bind_witness_pair(tile[src], tile[src + 1], previous_r);
                        let right = bind_witness_pair(tile[src + 2], tile[src + 3], previous_r);
                        tile[src / 2] = left;
                        tile[src / 2 + 1] = right;
                        (left, right)
                    });
                tile.truncate(used);
                sums
            }
        };
        #[cfg(feature = "parallel")]
        let cubics = tiles
            .par_iter_mut()
            .enumerate()
            .map(fill)
            .reduce_with(SuffixCubics::merge)
            .expect("nonempty record cube");
        #[cfg(not(feature = "parallel"))]
        let cubics = tiles
            .iter_mut()
            .enumerate()
            .map(fill)
            .reduce(SuffixCubics::merge)
            .expect("nonempty record cube");
        let mut evals = cubics.message(suffix_endpoints, rounds.linear.wy_ij, &rest, &ed_alpha);
        let z = eval_deg2_inner(rounds.linear.wz_ij, rounds.linear.z_agg);
        let y = eval_deg2_inner(rounds.linear.wy_ij, rounds.linear.y_agg);
        for k in 0..4 {
            evals[k] += z[k] + y[k];
        }
        let r = send_arithmetic_round(channel, round, evals, rounds.running_claim)?;
        rounds.challenges.push(r);
        if round + 1 < P::CELL_VARIABLES {
            *suffix_endpoints = cubics.bind(suffix_endpoints, r);
        }
        let tau = rounds.r_uh[round];
        *rounds.eq_uh_prefix_scale *= (Ext2::one() - tau) * (Ext2::one() - r) + tau * r;
        rounds.linear.fold(r);
    }
    Ok(())
}

fn prove_record_rounds<P: ParamSet, const R: usize>(
    channel: &mut ProverSession,
    challenges: &mut Vec<Ext2>,
    running_claim: &mut Ext2,
    records: usize,
    log_records: usize,
    folded: &mut [RecordRow<R>],
    varsigma: Ext2,
) -> Result<(), AkitaError> {
    // The first row of each half owns that subtree. Bind its two children
    // using the previous challenge immediately before evaluating its parent.
    let mut previous_r = None;
    for bit in 0..log_records {
        let stride = 1 << bit;
        let round = P::CELL_VARIABLES + bit;
        let eval = |mut acc: [Ext2; 4], chunk: &mut [RecordRow<R>]| {
            let (left, right) = chunk.split_at_mut(stride);
            if let Some(r) = previous_r {
                let lo = left[stride / 2];
                let hi = right[stride / 2];
                left[0].bind(lo, r);
                right[0].bind(hi, r);
            }
            accum_pair_deg4_0234::<P, R>(&mut acc, &left[0], &right[0], varsigma);
            acc
        };
        #[cfg(feature = "parallel")]
        let evals_0234 = if records / (2 * stride) >= 256 {
            folded
                .par_chunks_exact_mut(2 * stride)
                .with_min_len(32)
                .fold(|| [Ext2::zero(); 4], eval)
                .reduce(
                    || [Ext2::zero(); 4],
                    |a, b| core::array::from_fn(|k| a[k] + b[k]),
                )
        } else {
            folded
                .chunks_exact_mut(2 * stride)
                .fold([Ext2::zero(); 4], eval)
        };
        #[cfg(not(feature = "parallel"))]
        let evals_0234 = folded
            .chunks_exact_mut(2 * stride)
            .fold([Ext2::zero(); 4], eval);

        let r = send_arithmetic_round(channel, round, evals_0234, running_claim)?;
        challenges.push(r);

        previous_r = Some(r);
    }
    if let Some(r) = previous_r {
        let right = folded[records / 2];
        folded[0].bind(right, r);
    }
    Ok(())
}
