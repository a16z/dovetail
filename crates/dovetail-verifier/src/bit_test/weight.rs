use dovetail_proof::{binary_to_prime_lift::Weight as BridgeWeight, field::Ext2};
use dovetail_protocol::claims::{
    eq_eval, eq_table_lsb, module_bases,
    projection::{
        eval_projected_weight, visit_f3_weights_for, visit_f4_weights_for, visit_f5_weights_for,
    },
    split_binding_point, LinearPoints, BRIDGE_LOW_RECORD_BITS, F1_OFFSET, F2_OFFSET,
};
use dovetail_types::{
    bit_table::layout::{
        TableLayout, COEFF_BITS, Q_MODULUS, RING_COEFFICIENTS, SAMPLER_COLUMNS, V_BITS_PER_ROW,
        V_RESIDUE_BITS,
    },
    ParamSet,
};
use jolt_field::{One, Ring, Zero};

fn multilinear_eval_lsb(table: &[Ext2], point: &[Ext2]) -> Result<Ext2, String> {
    if !table.len().is_power_of_two() || table.len().ilog2() as usize != point.len() {
        return Err("bridge table and point dimensions disagree".into());
    }
    let mut cur = table.to_vec();
    for &coord in point {
        let half = cur.len() / 2;
        for i in 0..half {
            let low = cur[2 * i];
            cur[i] = low + coord * (cur[2 * i + 1] - low);
        }
        cur.truncate(half);
    }
    Ok(cur[0])
}

/// Batched F1–F7 value and the F8 bridge at the same binding point.
pub struct LinearWeightParts {
    pub subtotal: Ext2,
    pub bridge: BridgeWeight,
    pub r_slice: Vec<Ext2>,
    pub r_t: Vec<Ext2>,
    pub r_i: Vec<Ext2>,
    eq_slice: Vec<Ext2>,
}

/// Evaluate F1–F7 and prepare the parity bridge before restricting its support.
#[allow(clippy::too_many_lines)]
pub fn linear_weight_parts<P: ParamSet>(
    layout: &TableLayout<P>,
    log_records: usize,
    points: &LinearPoints,
    beta: &P::Linear<Ext2>,
    binding_point: &[Ext2],
) -> Result<LinearWeightParts, String> {
    let beta = beta.as_ref();
    points.validate_padded_points::<P>(log_records)?;
    let (r_slice, r_t, r_i) = split_binding_point(layout, log_records, binding_point);
    let eq_slice = eq_table_lsb(&r_slice);
    let eq_i = eq_table_lsb(&r_i);
    let eq_j = eq_table_lsb(&points.r_j);
    let (columns, rows) = module_bases::<P>(&eq_j);
    let coefficient_weights = eq_table_lsb(&points.r_i);
    let eq_tau = eq_table_lsb(&points.r_s_tau);
    let eq_e = eq_table_lsb(&points.r_e);

    let mut total = Ext2::zero();

    // F1: z, L, s, h, e at (r_i, r_j, r_t).
    let eq_rt = eq_eval(&points.r_t, &r_t);
    let f1_shared = eq_rt * eq_eval(&points.r_i, &r_i);
    let (mut z_sel, mut l_sel, mut s_sel, mut h_sel, mut e_sel) = (
        Ext2::zero(),
        Ext2::zero(),
        Ext2::zero(),
        Ext2::zero(),
        Ext2::zero(),
    );
    for (j, &sel_j) in columns.iter().enumerate() {
        for (bit, &w) in P::Z_BIT_WEIGHTS.iter().enumerate() {
            z_sel += sel_j * Ext2::from_u64(w) * eq_slice[layout.z_slice(j, bit)];
        }
    }
    for (j, &sel_j) in rows.iter().enumerate() {
        for (bit, &w) in P::L_BIT_WEIGHTS.iter().enumerate() {
            l_sel += sel_j * Ext2::from_u64(w) * eq_slice[layout.l_slice(j, bit)];
        }
        s_sel += sel_j * eq_slice[layout.off_s() + j];
        h_sel += sel_j * eq_slice[layout.off_h() + j];
        e_sel += sel_j * eq_slice[layout.off_e() + j];
    }
    total += f1_shared
        * (beta[F1_OFFSET] * z_sel
            + beta[F1_OFFSET + 1] * l_sel
            + beta[F1_OFFSET + 2] * s_sel
            + beta[F1_OFFSET + 3] * h_sel
            + beta[F1_OFFSET + 4] * e_sel);

    // F2: packed high bits in H.
    let mut f2_inner = Ext2::zero();
    for (j, &sel_j) in rows.iter().enumerate() {
        for (ic, &eri) in coefficient_weights.iter().enumerate() {
            let cell_w = sel_j * eri;
            let base = P::HIGH_PLANES * (RING_COEFFICIENTS * j + ic);
            for h in 0..P::HIGH_PLANES {
                let coord = base + h;
                let s = coord / RING_COEFFICIENTS;
                let ip = coord % RING_COEFFICIENTS;
                f2_inner += beta[F2_OFFSET + h] * cell_w * eq_slice[s] * eq_i[ip];
            }
        }
    }
    total += eq_rt * f2_inner;

    let eq_rho = eq_eval(&points.rho, &r_t);
    let sampler_record_weight = eq_eval(&points.r_s_t, &r_t);

    if P::ROSTER.squeeze_blocks == 1 {
        let f3_shared =
            sampler_record_weight * eq_eval(&points.r_s_tau, &r_i[..P::SAMPLER_SLOT_BITS]);
        let half_0 = Ext2::one() - r_i[P::SAMPLER_SLOT_BITS];
        let half_1 = r_i[P::SAMPLER_SLOT_BITS];
        let mut f3_sel = Ext2::zero();
        for col in 0..SAMPLER_COLUMNS {
            let half = if col % 2 == 0 { half_0 } else { half_1 };
            f3_sel += beta[P::F3_OFFSET + col] * half * eq_slice[layout.off_sampler + col / 2];
        }
        total += f3_shared * f3_sel;

        // F4: draw-byte bits 0..8 scattered in H.
        let mut f4_inner = Ext2::zero();
        for (tau, &et) in eq_tau.iter().enumerate() {
            let base = P::DRAW_BYTES_OFFSET + 8 * tau;
            for h in 0..8 {
                let coord = base + h;
                let s = coord / RING_COEFFICIENTS;
                let ip = coord % RING_COEFFICIENTS;
                f4_inner += beta[P::F4_OFFSET + h] * et * eq_slice[s] * eq_i[ip];
            }
        }
        total += sampler_record_weight * f4_inner;

        // F5, F6, F7 share record point rho.

        // F5: sign read on H (slice 24, i = 0..39).
        let neg_two = -(Ext2::one() + Ext2::one());
        let mut f5_inner = Ext2::zero();
        for u in 0..P::TAU {
            let coord = P::SIGN_BITS_OFFSET + u;
            let s = coord / RING_COEFFICIENTS;
            let ip = coord % RING_COEFFICIENTS;
            f5_inner += neg_two * eq_e[P::TAU - 1 - u] * eq_slice[s] * eq_i[ip];
        }
        total += beta[P::F5_INDEX] * eq_rho * f5_inner;
    } else {
        total += eval_projected_weight(
            visit_f3_weights_for::<P>(&eq_tau),
            P::F3_OFFSET,
            beta,
            &eq_slice,
            &eq_i,
            sampler_record_weight,
        );
        total += eval_projected_weight(
            visit_f4_weights_for::<P>(&eq_tau),
            P::F4_OFFSET,
            beta,
            &eq_slice,
            &eq_i,
            sampler_record_weight,
        );
        total += eval_projected_weight(
            visit_f5_weights_for::<P>(&eq_e),
            P::F5_INDEX,
            beta,
            &eq_slice,
            &eq_i,
            eq_rho,
        );
    }

    // F6: hint weight.
    let mut f6_hints = Ext2::zero();
    for j in 0..P::K {
        f6_hints += eq_slice[layout.off_h() + j];
    }
    let mut f6_slack = Ext2::zero();
    for (bit, &w) in P::SLACK_BIT_WEIGHTS.iter().enumerate() {
        f6_slack += Ext2::from_u64(w) * eq_i[bit];
    }
    total += beta[P::F6_INDEX] * eq_rho * (f6_hints + eq_slice[layout.off_misc] * f6_slack);

    // F7: V functional (q * V_enc on v_slice, v_enc on v_res_slice).
    let q = Ext2::from_u64(Q_MODULUS);
    let mut f7_v = Ext2::zero();
    let mut f7_r = Ext2::zero();
    for (row, &rho_r) in points.rho_r.iter().enumerate() {
        let q_scale = q * rho_r;
        for bit in 0..V_BITS_PER_ROW {
            f7_v += q_scale * Ext2::from_u64(1_u64 << bit) * eq_i[row * V_BITS_PER_ROW + bit];
        }
        for bit in 0..V_RESIDUE_BITS {
            f7_r += rho_r * Ext2::from_u64(1_u64 << bit) * eq_i[row * V_RESIDUE_BITS + bit];
        }
    }
    total += beta[P::F7_INDEX]
        * eq_rho
        * (eq_slice[layout.v_slice] * f7_v + eq_slice[layout.v_res_slice()] * f7_r);

    // F8: parity bridge on the H-cube (built once; masked directly when requested).
    let shape = LinearPoints::bridge_shape(layout, log_records)?;
    let bridge = BridgeWeight::new(shape, &points.r_h, points.xi)
        .map_err(|e| format!("bridge weight error: {e}"))?;
    Ok(LinearWeightParts {
        subtotal: total,
        bridge,
        r_slice,
        r_t,
        r_i,
        eq_slice,
    })
}

/// Evaluate `Lambda_{F1..F8}(r*)` with F8 masked strictly to the live `H` slices
/// (`0..layout.h_slices`), matching `SliceSummaries::compute_h_masked`.
pub fn eval_linear_weight_at_point_h_masked<P: ParamSet>(
    layout: &TableLayout<P>,
    log_records: usize,
    points: &LinearPoints,
    beta: &P::Linear<Ext2>,
    binding_point: &[Ext2],
) -> Result<Ext2, String> {
    let LinearWeightParts {
        subtotal,
        bridge,
        r_t,
        r_i,
        eq_slice,
        ..
    } = linear_weight_parts(layout, log_records, points, beta, binding_point)?;
    let mut r_lo = Vec::with_capacity(COEFF_BITS + BRIDGE_LOW_RECORD_BITS);
    r_lo.extend_from_slice(&r_i);
    r_lo.extend_from_slice(&r_t[..BRIDGE_LOW_RECORD_BITS]);
    if r_i.len() + r_t.len() + layout.h_cube_slice_bits != bridge.shape().variables()
        || layout.h_slices > bridge.third().len()
        || layout.h_slices > eq_slice.len()
    {
        return Err("bridge extension dimensions disagree".into());
    }
    let v1 = multilinear_eval_lsb(bridge.first(), &r_lo)?;
    let v2 = multilinear_eval_lsb(bridge.second(), &r_t[BRIDGE_LOW_RECORD_BITS..])?;
    let v3: Ext2 = eq_slice[..layout.h_slices]
        .iter()
        .zip(bridge.third().iter().take(layout.h_slices))
        .map(|(&a, &b)| a * b)
        .sum();
    Ok(subtotal + beta.as_ref()[P::F8_INDEX] * (v1 * v2 * v3))
}
