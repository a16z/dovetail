use super::RECORD_GROUPS;
use dovetail_proof::field::Ext2;
use dovetail_protocol::claims::{
    eq_table_lsb, module_bases,
    projection::{visit_f3_weights_for, visit_f4_weights_for, visit_f5_weights_for},
    LinearPoints, F1_OFFSET, F2_OFFSET,
};
use dovetail_types::{
    bit_table::layout::{
        TableLayout, Q_MODULUS, RING_COEFFICIENTS, SAMPLER_COLUMNS, V_BITS_PER_ROW, V_RESIDUE_BITS,
    },
    ParamSet,
};
use jolt_field::{One, Ring, Zero};

/// Build the per-`(slice, i)` combined weights `W_0, W_1, W_2` for the three
/// record-point groups (`0: F1+F2`, `1: F3+F4`, `2: F5+F6+F7`).
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn build_group_slice_weights<P: ParamSet>(
    layout: &TableLayout<P>,
    points: &LinearPoints,
    beta: &[Ext2],
) -> [Vec<Ext2>; RECORD_GROUPS] {
    let total = layout.cube_slices * RING_COEFFICIENTS;
    let mut w0 = vec![Ext2::zero(); total];
    let mut w1 = vec![Ext2::zero(); total];
    let mut w2 = vec![Ext2::zero(); total];

    let eq_i = eq_table_lsb(&points.r_i);
    let eq_j = eq_table_lsb(&points.r_j);
    let (columns, rows) = module_bases::<P>(&eq_j);
    let eq_tau = eq_table_lsb(&points.r_s_tau);
    let eq_e = eq_table_lsb(&points.r_e);

    // F1: z, L, s, h, e at (r_i, r_j, r_t).
    for (j, &sel_j) in columns.iter().enumerate() {
        for (bit, &w) in P::Z_BIT_WEIGHTS.iter().enumerate() {
            let coeff = beta[F1_OFFSET] * sel_j * Ext2::from_u64(w);
            let dst = &mut w0[layout.z_slice(j, bit) * RING_COEFFICIENTS..][..RING_COEFFICIENTS];
            for (d, &ei) in dst.iter_mut().zip(&eq_i) {
                *d += coeff * ei;
            }
        }
    }
    for (j, &sel_j) in rows.iter().enumerate() {
        for (bit, &w) in P::L_BIT_WEIGHTS.iter().enumerate() {
            let coeff = beta[F1_OFFSET + 1] * sel_j * Ext2::from_u64(w);
            let dst = &mut w0[layout.l_slice(j, bit) * RING_COEFFICIENTS..][..RING_COEFFICIENTS];
            for (d, &ei) in dst.iter_mut().zip(&eq_i) {
                *d += coeff * ei;
            }
        }
        for (offset, claim_idx) in [
            (layout.off_s() + j, F1_OFFSET + 2),
            (layout.off_h() + j, F1_OFFSET + 3),
            (layout.off_e() + j, F1_OFFSET + 4),
        ] {
            let coeff = beta[claim_idx] * sel_j;
            let dst = &mut w0[offset * RING_COEFFICIENTS..][..RING_COEFFICIENTS];
            for (d, &ei) in dst.iter_mut().zip(&eq_i) {
                *d += coeff * ei;
            }
        }
    }

    // F2: high planes are consecutive within each live coefficient.
    for (j, &sel_j) in rows.iter().enumerate() {
        for (ic, &ei) in eq_i.iter().enumerate() {
            let cell_w = sel_j * ei;
            let base = P::HIGH_PLANES * (RING_COEFFICIENTS * j + ic);
            for h in 0..P::HIGH_PLANES {
                let coord = base + h;
                w0[coord] += beta[F2_OFFSET + h] * cell_w;
            }
        }
    }

    if P::ROSTER.squeeze_blocks == 1 {
        // F3: 23 sampler columns at (r_{S,tau}, r_{S,t}).
        for col in 0..SAMPLER_COLUMNS {
            let slice = layout.off_sampler + col / 2;
            let half_off = (col % 2) * P::LIVE_DRAWS;
            let coeff = beta[P::F3_OFFSET + col];
            let dst = &mut w1[slice * RING_COEFFICIENTS + half_off..][..P::LIVE_DRAWS];
            for (d, &et) in dst.iter_mut().zip(&eq_tau) {
                *d += coeff * et;
            }
        }

        // F4: draw-byte bits 0..8 scattered in H at P::DRAW_BYTES_OFFSET + 8 * tau + h.
        for (tau, &et) in eq_tau.iter().enumerate() {
            let base = P::DRAW_BYTES_OFFSET + 8 * tau;
            for h in 0..8 {
                w1[base + h] += beta[P::F4_OFFSET + h] * et;
            }
        }

        // F5: sign read on H at P::SIGN_BITS_OFFSET + u, u < P::TAU.
        let neg_two = -(Ext2::one() + Ext2::one());
        for u in 0..P::TAU {
            let coord = P::SIGN_BITS_OFFSET + u;
            w2[coord] += beta[P::F5_INDEX] * neg_two * eq_e[P::TAU - 1 - u];
        }
    } else {
        scatter_projected_weights(
            visit_f3_weights_for::<P>(&eq_tau),
            P::F3_OFFSET,
            beta,
            &mut w1,
        );
        scatter_projected_weights(
            visit_f4_weights_for::<P>(&eq_tau),
            P::F4_OFFSET,
            beta,
            &mut w1,
        );
        scatter_projected_weights(visit_f5_weights_for::<P>(&eq_e), P::F5_INDEX, beta, &mut w2);
    }

    // F6: hint weight (1 on h-slices, slack bit weights on misc slice).
    for j in 0..P::K {
        let slice = layout.off_h() + j;
        let dst = &mut w2[slice * RING_COEFFICIENTS..][..RING_COEFFICIENTS];
        for d in dst {
            *d += beta[P::F6_INDEX];
        }
    }
    let misc_dst = &mut w2[layout.off_misc * RING_COEFFICIENTS..][..RING_COEFFICIENTS];
    for (bit, &w) in P::SLACK_BIT_WEIGHTS.iter().enumerate() {
        misc_dst[bit] += beta[P::F6_INDEX] * Ext2::from_u64(w);
    }

    // F7: V functional at v_slice (q * V_enc) and v_res_slice (v_enc).
    let q = Ext2::from_u64(Q_MODULUS);
    let v_dst = &mut w2[layout.v_slice * RING_COEFFICIENTS..][..RING_COEFFICIENTS];
    for (row, &rho_r) in points.rho_r.iter().enumerate() {
        let row_scale = beta[P::F7_INDEX] * q * rho_r;
        for bit in 0..V_BITS_PER_ROW {
            v_dst[row * V_BITS_PER_ROW + bit] += row_scale * Ext2::from_u64(1_u64 << bit);
        }
    }
    let r_dst = &mut w2[layout.v_res_slice() * RING_COEFFICIENTS..][..RING_COEFFICIENTS];
    for (row, &rho_r) in points.rho_r.iter().enumerate() {
        let row_scale = beta[P::F7_INDEX] * rho_r;
        for bit in 0..V_RESIDUE_BITS {
            r_dst[row * V_RESIDUE_BITS + bit] += row_scale * Ext2::from_u64(1_u64 << bit);
        }
    }

    [w0, w1, w2]
}

pub fn scatter_projected_weights(
    entries: impl Iterator<Item = (usize, usize, Ext2)>,
    offset: usize,
    beta: &[Ext2],
    group: &mut [Ext2],
) {
    for (column, cell, weight) in entries {
        group[cell] += beta[offset + column] * weight;
    }
}
