//! Private-state checks shared with the facade's cross-role tests.

pub use super::weights::{build_group_slice_weights, scatter_projected_weights};
use super::{BridgeWeight, LinearProver, SliceSummaries, RECORD_GROUPS};
use dovetail_bit_test::simd_contract;
use dovetail_proof::field::Ext2;
use dovetail_protocol::claims::{
    eq_table_lsb, module_bases,
    projection::{visit_f3_weights_for, visit_f4_weights_for, visit_f5_weights_for},
    LinearPoints, F1_OFFSET, F2_OFFSET,
};
use dovetail_types::params::FIRST_DRAW_COUNT;
use dovetail_types::{
    bit_table::layout::{
        TableLayout, Q_MODULUS, RING_COEFFICIENTS, SAMPLER_COLUMNS, V_BITS_PER_ROW, V_RESIDUE_BITS,
    },
    ParamSet,
};
use jolt_field::{One, Ring, Zero};

impl LinearProver {
    /// Evaluate the initial dense weights for a single 64-record block.
    #[must_use]
    pub fn dense_weight(&self, slice: usize, t: usize, i: usize) -> Ext2 {
        let cell = slice * RING_COEFFICIENTS + i;
        let mut dense = self.bridge_slice_w[slice]
            * self.bridge_e1[t * RING_COEFFICIENTS + i]
            * self.bridge_e2[0];
        for g in 0..RECORD_GROUPS {
            dense += self.record_eqs[g][t] * self.slice_weights[g][cell];
        }
        dense
    }
}

impl<P: ParamSet> SliceSummaries<P> {
    pub fn unmasked(
        layout: &TableLayout<P>,
        records: usize,
        words: &[u64],
        points: &LinearPoints,
    ) -> Result<Self, String> {
        Self::compute(layout, records, words, points)
    }

    #[must_use]
    pub fn bridge_weight_at_record_zero(&self, slice: usize, i: usize) -> Ext2 {
        let e3 = self
            .bridge_e3
            .get(slice)
            .copied()
            .unwrap_or_else(Ext2::zero);
        self.bridge_e1[i] * self.bridge_e2[0] * e3
    }
}

pub fn check_summaries<P: ParamSet>(
    layout: &TableLayout<P>,
    records: usize,
    words: &[u64],
    points: &LinearPoints,
    beta: &P::Linear<Ext2>,
) {
    let log_records = records.ilog2() as usize;
    let summaries = SliceSummaries::compute(layout, records, words, points).unwrap();

    let live: Vec<usize> = (0..layout.live_slices).collect();
    let group_refs: [&[Ext2]; RECORD_GROUPS] = [
        &summaries.record_eqs[0],
        &summaries.record_eqs[1],
        &summaries.record_eqs[2],
    ];
    let exp_groups =
        simd_contract::contract_slices_groups_portable(words, records, &live, &group_refs).unwrap();
    let exp_bridge = simd_contract::contract_slices_bridge_portable(
        words,
        records,
        &live,
        &summaries.bridge_e1,
        &summaries.bridge_e2,
    )
    .unwrap();

    for (s, slice_groups) in exp_groups.iter().enumerate() {
        let off = s * RING_COEFFICIENTS;
        for (g, expected) in slice_groups.iter().enumerate() {
            assert_eq!(
                &summaries.contracted[g][off..off + RING_COEFFICIENTS],
                expected
            );
        }
    }
    assert_eq!(
        &summaries.bridge_slice_c[..layout.live_slices],
        exp_bridge.as_slice()
    );

    // Even when `bridge_e3[h_slices..]` is zeroed (as in `compute_h_masked`),
    // `bridge_slice_c[256..live_slices]` still enters round-0 quadratic
    // coefficients because the high half pairs with live weights in the low half.
    let mut masked_full = SliceSummaries::compute(layout, records, words, points).unwrap();
    for slot in masked_full.bridge_e3.iter_mut().skip(layout.h_slices) {
        *slot = Ext2::zero();
    }
    let mut masked_zeroed_tail = SliceSummaries {
        marker: core::marker::PhantomData,
        contracted: masked_full.contracted.clone(),
        bridge_slice_c: masked_full.bridge_slice_c.clone(),
        record_eqs: masked_full.record_eqs.clone(),
        bridge_e1: masked_full.bridge_e1.clone(),
        bridge_e2: masked_full.bridge_e2.clone(),
        bridge_e3: masked_full.bridge_e3.clone(),
    };
    for slot in &mut masked_zeroed_tail.bridge_slice_c[layout.h_slices..layout.live_slices] {
        *slot = Ext2::zero();
    }
    let p_full = LinearProver::from_summaries(layout, log_records, masked_full, points, beta);
    let p_zero =
        LinearProver::from_summaries(layout, log_records, masked_zeroed_tail, points, beta);
    let (c0_full, c2_full) = p_full.coefficients(None).unwrap();
    let (c0_zero, c2_zero) = p_zero.coefficients(None).unwrap();
    assert_eq!(c0_full, c0_zero);
    assert_ne!(
        c2_full, c2_zero,
        "bridge_slice_c[h_slices..live_slices] affects round-0 c2 and cannot be skipped"
    );
}

// Contract with the same cell map used for the prover and terminal weights.
pub fn add_projected_targets(
    entries: impl Iterator<Item = (usize, usize, Ext2)>,
    offset: usize,
    contracted: &[Ext2],
    targets: &mut [Ext2],
) {
    for (column, cell, weight) in entries {
        targets[offset + column] += weight * contracted[cell];
    }
}

/// Evaluate the linear claim targets `<Lambda_k, U>` on the packed bit table `words`
/// using sparse slice contraction (touching only slices where each family is nonzero).
pub fn compute_linear_targets<P: ParamSet>(
    layout: &TableLayout<P>,
    records: usize,
    words: &[u64],
    points: &LinearPoints,
) -> Result<P::Linear<Ext2>, String> {
    let summaries = SliceSummaries::compute_sparse_for_targets(layout, records, words, points)?;
    summaries.linear_targets(layout, points)
}

/// Return the sorted list of live slices where record group `g` has nonzero weight.
///
/// Standalone target computation only contracts these slices.
fn sparse_group_slices<P: ParamSet>(layout: &TableLayout<P>, group: usize) -> Vec<usize> {
    let mut slices = Vec::new();
    match group {
        0 => {
            // F2 packs one full slice per row and high plane.
            slices.extend(0..P::K * P::HIGH_PLANES);
            // F1: z, L, s, h, e slices.
            slices.extend(layout.off_z..layout.off_sampler);
        }
        1 => {
            // The two squeeze runs need not be adjacent in H.
            let first = P::DRAW_BYTES_OFFSET / RING_COEFFICIENTS;
            let last = (P::DRAW_BYTES_OFFSET + 8 * FIRST_DRAW_COUNT - 1) / RING_COEFFICIENTS;
            slices.extend(first..=last);
            if P::ROSTER.squeeze_blocks == 2 {
                let start = P::SECOND_DRAW_OFFSET;
                let end = start + 8 * (P::LIVE_DRAWS - FIRST_DRAW_COUNT);
                slices.extend(start / RING_COEFFICIENTS..end.div_ceil(RING_COEFFICIENTS));
            }
            // F3: all sampler slices.
            slices.extend(layout.off_sampler..layout.off_misc);
        }
        2 => {
            // F5: sign read slice.
            slices.push(P::SIGN_BITS_OFFSET / RING_COEFFICIENTS);
            // F6: hint slices and misc slack slice.
            slices.extend(layout.off_h()..layout.off_h() + P::K);
            slices.push(layout.off_misc);
            // F7: V quotient and residue slices.
            slices.push(layout.v_slice);
            slices.push(layout.v_res_slice());
        }
        _ => unreachable!("only 3 record groups"),
    }
    slices.sort_unstable();
    slices.dedup();
    slices
}

impl<P: ParamSet> SliceSummaries<P> {
    /// Contract only the slices where each weight family can be nonzero.
    ///
    /// For ML-DSA-44 the three groups read 176, 17 and 7 slices respectively.
    /// F8 reads the full hash cube (128 slices for ML-DSA-44).
    fn compute_sparse_for_targets(
        layout: &TableLayout<P>,
        records: usize,
        words: &[u64],
        points: &LinearPoints,
    ) -> Result<Self, String> {
        let log_records = records.ilog2() as usize;
        points.validate_padded_points::<P>(log_records)?;
        let record_eqs = [
            eq_table_lsb(&points.r_t),
            eq_table_lsb(&points.r_s_t),
            eq_table_lsb(&points.rho),
        ];
        let shape = LinearPoints::bridge_shape(layout, log_records)?;
        let bridge = BridgeWeight::new(shape, &points.r_h, points.xi)
            .map_err(|e| format!("bridge weight error: {e}"))?;
        let bridge_e1 = bridge.first().to_vec();
        let bridge_e2 = bridge.second().to_vec();
        let bridge_e3 = bridge.third().to_vec();

        let total = layout.cube_slices * RING_COEFFICIENTS;
        let mut contracted = [
            vec![Ext2::zero(); total],
            vec![Ext2::zero(); total],
            vec![Ext2::zero(); total],
        ];
        for g in 0..RECORD_GROUPS {
            let slices = sparse_group_slices(layout, g);
            let res =
                simd_contract::contract_slices_groups(words, records, &slices, &[&record_eqs[g]])?;
            for (&s, vals) in slices.iter().zip(res) {
                let off = s * RING_COEFFICIENTS;
                contracted[g][off..off + RING_COEFFICIENTS].copy_from_slice(&vals[0]);
            }
        }
        let h_cube = (1_usize << layout.h_cube_slice_bits).min(layout.live_slices);
        let h_slices: Vec<usize> = (0..h_cube).collect();
        let bridge_res = simd_contract::contract_slices_bridge(
            words, records, &h_slices, &bridge_e1, &bridge_e2,
        )?;
        let mut bridge_slice_c = vec![Ext2::zero(); layout.cube_slices];
        bridge_slice_c[..h_cube].copy_from_slice(&bridge_res);

        Ok(Self {
            marker: core::marker::PhantomData,
            contracted,
            bridge_slice_c,
            record_eqs,
            bridge_e1,
            bridge_e2,
            bridge_e3,
        })
    }

    /// Derive all linear claim targets `<Lambda_k, U>` directly from these summaries.
    #[allow(clippy::too_many_lines)]
    pub fn linear_targets(
        &self,
        layout: &TableLayout<P>,
        points: &LinearPoints,
    ) -> Result<P::Linear<Ext2>, String> {
        let eq_i = eq_table_lsb(&points.r_i);
        let eq_j = eq_table_lsb(&points.r_j);
        let (columns, rows) = module_bases::<P>(&eq_j);
        let eq_tau = eq_table_lsb(&points.r_s_tau);
        let eq_e = eq_table_lsb(&points.r_e);

        let slice_m = |g: usize, slice: usize| -> &[Ext2] {
            &self.contracted[g][slice * RING_COEFFICIENTS..(slice + 1) * RING_COEFFICIENTS]
        };
        let dot256 = |a: &[Ext2], b: &[Ext2]| -> Ext2 {
            a.iter()
                .zip(b)
                .fold(Ext2::zero(), |acc, (&x, &y)| acc + x * y)
        };

        let mut values = P::linear_array(Ext2::zero());
        let targets = values.as_mut();

        // F1: z, L, s, h, e at (r_i, r_j, r_t).
        for (j, &sel_j) in columns.iter().enumerate() {
            for (bit, &w) in P::Z_BIT_WEIGHTS.iter().enumerate() {
                targets[F1_OFFSET] +=
                    sel_j * Ext2::from_u64(w) * dot256(slice_m(0, layout.z_slice(j, bit)), &eq_i);
            }
        }
        for (j, &sel_j) in rows.iter().enumerate() {
            for (bit, &w) in P::L_BIT_WEIGHTS.iter().enumerate() {
                targets[F1_OFFSET + 1] +=
                    sel_j * Ext2::from_u64(w) * dot256(slice_m(0, layout.l_slice(j, bit)), &eq_i);
            }
            targets[F1_OFFSET + 2] += sel_j * dot256(slice_m(0, layout.off_s() + j), &eq_i);
            targets[F1_OFFSET + 3] += sel_j * dot256(slice_m(0, layout.off_h() + j), &eq_i);
            targets[F1_OFFSET + 4] += sel_j * dot256(slice_m(0, layout.off_e() + j), &eq_i);
        }

        // F2: packed high bits in H.
        for (j, &sel_j) in rows.iter().enumerate() {
            for (ic, &ei) in eq_i.iter().enumerate() {
                let cell_w = sel_j * ei;
                let base = P::HIGH_PLANES * (RING_COEFFICIENTS * j + ic);
                for h in 0..P::HIGH_PLANES {
                    let coord = base + h;
                    targets[F2_OFFSET + h] += cell_w * self.contracted[0][coord];
                }
            }
        }

        if P::ROSTER.squeeze_blocks == 1 {
            // F3: 23 sampler columns at (r_{S,tau}, r_{S,t}).
            for col in 0..SAMPLER_COLUMNS {
                let s = layout.off_sampler + col / 2;
                let half = (col % 2) * P::LIVE_DRAWS;
                let m = slice_m(1, s);
                targets[P::F3_OFFSET + col] = m[half..half + P::LIVE_DRAWS]
                    .iter()
                    .zip(&eq_tau)
                    .fold(Ext2::zero(), |acc, (&x, &y)| acc + x * y);
            }

            // F4: draw-byte bits 0..8 scattered in H.
            for (tau, &et) in eq_tau.iter().enumerate() {
                let base = P::DRAW_BYTES_OFFSET + 8 * tau;
                for h in 0..8 {
                    targets[P::F4_OFFSET + h] += et * self.contracted[1][base + h];
                }
            }

            // F5: sign read on H (slice P::SIGN_BITS_OFFSET / RING_COEFFICIENTS, i = 0..39).
            let sign_slice = P::SIGN_BITS_OFFSET / RING_COEFFICIENTS;
            let m_rho_sign = slice_m(2, sign_slice);
            let neg_two = -(Ext2::one() + Ext2::one());
            for u in 0..P::TAU {
                targets[P::F5_INDEX] += neg_two * eq_e[P::TAU - 1 - u] * m_rho_sign[u];
            }
        } else {
            let sampler = &self.contracted[1];
            add_projected_targets(
                visit_f3_weights_for::<P>(&eq_tau),
                P::F3_OFFSET,
                sampler,
                targets,
            );
            add_projected_targets(
                visit_f4_weights_for::<P>(&eq_tau),
                P::F4_OFFSET,
                sampler,
                targets,
            );
            let rho = &self.contracted[2];
            add_projected_targets(visit_f5_weights_for::<P>(&eq_e), P::F5_INDEX, rho, targets);
        }

        // F6: hint weight including slack.
        let mut hint_sum = Ext2::zero();
        for j in 0..P::K {
            for &v in slice_m(2, layout.off_h() + j) {
                hint_sum += v;
            }
        }
        let m_misc = slice_m(2, layout.off_misc);
        for (bit, &w) in P::SLACK_BIT_WEIGHTS.iter().enumerate() {
            hint_sum += Ext2::from_u64(w) * m_misc[bit];
        }
        if hint_sum != Ext2::from_u64(P::OMEGA) {
            return Err(format!(
                "witness table hint weight (F6) differs from public bound {}",
                P::OMEGA
            ));
        }
        targets[P::F6_INDEX] = Ext2::from_u64(P::OMEGA);

        // F7: V functional at v_slice (q * V_enc) and v_res_slice (v_enc).
        let m_v = slice_m(2, layout.v_slice);
        let m_r = slice_m(2, layout.v_res_slice());
        let q = Ext2::from_u64(Q_MODULUS);
        let mut v_sum = Ext2::zero();
        for (row, &rho_r) in points.rho_r.iter().enumerate() {
            let q_scale = q * rho_r;
            for bit in 0..V_BITS_PER_ROW {
                v_sum += q_scale * Ext2::from_u64(1_u64 << bit) * m_v[row * V_BITS_PER_ROW + bit];
            }
            for bit in 0..V_RESIDUE_BITS {
                v_sum += rho_r * Ext2::from_u64(1_u64 << bit) * m_r[row * V_RESIDUE_BITS + bit];
            }
        }
        targets[P::F7_INDEX] = v_sum;

        // F8: parity bridge over H-cube (first 2^s_H slices).
        let mut f8_sum = Ext2::zero();
        for (&e3, &c8) in self.bridge_e3.iter().zip(&self.bridge_slice_c) {
            f8_sum += e3 * c8;
        }
        targets[P::F8_INDEX] = f8_sum;

        Ok(values)
    }
}
