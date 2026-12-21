//! Linear claim families F1–F8 for the unified bit table.
//! Five arithmetic leaves, six or four high bits, 23 sampler columns,
//! eight draw bits, the sign, hint weight, late functional and parity bridge.

use super::layout::RING_COEFFICIENTS;
#[cfg(test)]
use super::layout::{
    TableLayout, COEFF_BITS, Q_MODULUS, SAMPLER_COLUMNS, V_BITS_PER_ROW, V_RESIDUE_BITS,
};
#[cfg(test)]
use crate::bit_table::layout::QUOTIENT_ROWS;
use crate::params::{ParamSet, Selected};
#[cfg(test)]
use dovetail_proof::field::Gf128;
#[cfg(test)]
pub use dovetail_protocol::claims::{BRIDGE_FIRST_BITS, SIGN_INDEX_BITS};

const _: () = {
    assert!(Selected::HIGH_PLANES == crate::SELECTED_HIGH_PLANES);
    assert!(Selected::K == crate::SELECTED_ROWS);
    assert!(
        Selected::K * RING_COEFFICIENTS * Selected::HIGH_PLANES == crate::SELECTED_W1_TOTAL_BITS
    );
    assert!(Selected::SIGN_BITS_OFFSET == crate::SELECTED_SIGN_BITS_OFFSET);
    assert!(Selected::OMEGA == crate::SELECTED_OMEGA);
    assert!(Selected::SLACK_BITS == crate::SELECTED_SLACK_BITS);
    const fn check_weights(a: &[u64], b: &[u64]) {
        assert!(a.len() == b.len());
        let mut i = 0;
        while i < a.len() {
            assert!(a[i] == b[i]);
            i += 1;
        }
    }
    check_weights(Selected::Z_BIT_WEIGHTS, &crate::SELECTED_Z_BIT_WEIGHTS);
    check_weights(Selected::L_BIT_WEIGHTS, &crate::SELECTED_L_BIT_WEIGHTS);
    check_weights(
        Selected::SLACK_BIT_WEIGHTS,
        &crate::SELECTED_SLACK_BIT_WEIGHTS,
    );
    {
        use super::layout::mldsa44 as layout;
        use crate::params::MlDsa44;
        assert!(MlDsa44::HIGH_PLANES == layout::W1_BITS_PER_COEFF);
        assert!(MlDsa44::K == layout::MODULE_K);
        assert!(MlDsa44::K * RING_COEFFICIENTS * MlDsa44::HIGH_PLANES == layout::W1_TOTAL_BITS);
        assert!(MlDsa44::SIGN_BITS_OFFSET == layout::SIGN_BITS_OFFSET);
        assert!(MlDsa44::OMEGA == layout::OMEGA);
        assert!(MlDsa44::SLACK_BITS == layout::SLACK_BITS);
        check_weights(MlDsa44::Z_BIT_WEIGHTS, &layout::Z_BIT_WEIGHTS);
        check_weights(MlDsa44::L_BIT_WEIGHTS, &layout::L_BIT_WEIGHTS);
        check_weights(MlDsa44::SLACK_BIT_WEIGHTS, &layout::SLACK_BIT_WEIGHTS);
    }
};

#[cfg(test)]
use dovetail_proof::{binary_to_prime_lift::Weight as BridgeWeight, field::Ext2};
#[cfg(test)]
pub use dovetail_prover::linear::test_support::{
    build_group_slice_weights, compute_linear_targets,
};
#[cfg(test)]
pub(crate) use dovetail_prover::linear::{LinearProver, SliceSummaries};
#[cfg(test)]
use jolt_field::{One, Ring, Zero};

#[cfg(test)]
pub use dovetail_protocol::claims::LinearPoints;
#[cfg(test)]
pub use dovetail_protocol::claims::{eq_at_index_lsb, split_binding_point};
#[cfg(test)]
pub use dovetail_protocol::claims::{eq_eval, eq_table_lsb};
#[cfg(test)]
pub use dovetail_protocol::claims::{BRIDGE_LOW_RECORD_BITS, F1_OFFSET, F2_OFFSET};

// Compatibility constants for callers without a parameter marker.
pub const F3_OFFSET: usize = Selected::F3_OFFSET;
pub const F4_OFFSET: usize = Selected::F4_OFFSET;
pub const F5_INDEX: usize = Selected::F5_INDEX;
pub const F6_INDEX: usize = Selected::F6_INDEX;
pub const F7_INDEX: usize = Selected::F7_INDEX;
pub const F8_INDEX: usize = Selected::F8_INDEX;
pub const LINEAR_CLAIMS: usize = Selected::LINEAR_CLAIMS;
const _: () = {
    assert!(F3_OFFSET == crate::SELECTED_F3_OFFSET);
    assert!(F4_OFFSET == crate::SELECTED_F4_OFFSET);
    assert!(F5_INDEX == crate::SELECTED_F5_INDEX);
    assert!(F6_INDEX == crate::SELECTED_F6_INDEX);
    assert!(F7_INDEX == crate::SELECTED_F7_INDEX);
    assert!(F8_INDEX == crate::SELECTED_F8_INDEX);
    assert!(LINEAR_CLAIMS == crate::SELECTED_LINEAR_CLAIMS);
    use crate::params::{MlDsa44, MlDsa65, MlDsa87};
    assert!(MlDsa44::LINEAR_CLAIMS == 46);
    assert!(MlDsa65::LINEAR_CLAIMS == 44);
    assert!(MlDsa87::LINEAR_CLAIMS == 44);
};

// The F8 weight masked to the hash slices `0..h_slices` has its support below
// the two slices of the late group, which start at `v_slice`: no cell of the
// late group carries F8 weight.
const _: () = assert!(
    crate::bit_table::layout::mldsa44::LAYOUT_ROUNDS_12.h_slices
        <= crate::bit_table::layout::mldsa44::LAYOUT_ROUNDS_12.v_slice
);

#[cfg(test)]
mod weight;
#[cfg(test)]
pub(crate) use dovetail_verifier::bit_test::eval_linear_weight_at_point_h_masked;
#[cfg(test)]
pub use weight::eval_linear_weight_at_point;

/// Evaluate each of the linear claim weights `Lambda_k(x)` at a single Boolean cell
/// `x = (i, t, slice)`. Used by rejection tests to compute exact perturbed targets.
#[cfg(test)]
#[allow(
    clippy::manual_range_contains,
    reason = "the two comparisons read as the bounds of the coordinate block"
)]
pub(crate) fn eval_individual_weights_at_cell<P: ParamSet>(
    layout: &TableLayout<P>,
    log_records: usize,
    points: &LinearPoints,
    slice: usize,
    t: usize,
    i: usize,
) -> Result<P::Linear<Ext2>, String> {
    let mut values = P::linear_array(Ext2::zero());
    let out = values.as_mut();
    let eq_rt_t = eq_at_index_lsb(&points.r_t, t);
    let eq_rst_t = eq_at_index_lsb(&points.r_s_t, t);
    let eq_rho_t = eq_at_index_lsb(&points.rho, t);
    let eq_i_i = eq_at_index_lsb(&points.r_i, i);
    let eq_j = eq_table_lsb(&points.r_j);

    match layout.roster[slice].source {
        super::layout::SliceSource::HashBits { .. } => {
            let coord = slice * RING_COEFFICIENTS + i;
            if coord < (P::K * RING_COEFFICIENTS * P::HIGH_PLANES) {
                let h = coord % P::HIGH_PLANES;
                let idx = coord / P::HIGH_PLANES;
                let j = idx / RING_COEFFICIENTS;
                let ic = idx % RING_COEFFICIENTS;
                out[F2_OFFSET + h] = eq_rt_t * eq_j[j] * eq_at_index_lsb(&points.r_i, ic);
            }
            if P::ROSTER.squeeze_blocks == 1 {
                if coord >= P::SIGN_BITS_OFFSET && coord < P::SIGN_BITS_OFFSET + P::TAU {
                    let u = coord - P::SIGN_BITS_OFFSET;
                    let neg_two = -(Ext2::one() + Ext2::one());
                    out[P::F5_INDEX] =
                        eq_rho_t * neg_two * eq_at_index_lsb(&points.r_e, P::TAU - 1 - u);
                } else if coord >= P::DRAW_BYTES_OFFSET
                    && coord < P::DRAW_BYTES_OFFSET + 8 * P::LIVE_DRAWS
                {
                    let rel = coord - P::DRAW_BYTES_OFFSET;
                    let tau = rel / 8;
                    let h = rel % 8;
                    out[P::F4_OFFSET + h] = eq_rst_t * eq_at_index_lsb(&points.r_s_tau, tau);
                }
            } else {
                let signs = P::SIGN_BITS_OFFSET;
                if (signs..signs + P::TAU).contains(&coord) {
                    let label = P::TAU - 1 - (coord - signs);
                    let sign = eq_at_index_lsb(&points.r_e, label);
                    out[P::F5_INDEX] = -eq_rho_t * (sign + sign);
                }
                for draw in 0..P::LIVE_DRAWS {
                    let start = super::draw_addresses::draw_byte_bit(P::SET, draw, 0);
                    if (start..start + 8).contains(&coord) {
                        let slot = eq_at_index_lsb(&points.r_s_tau, draw);
                        out[P::F4_OFFSET + coord - start] = eq_rst_t * slot;
                    }
                }
            }
        }
        super::layout::SliceSource::ResponseBit { module, bit } => {
            out[F1_OFFSET] =
                eq_rt_t * eq_i_i * eq_j[module] * Ext2::from_u64(P::Z_BIT_WEIGHTS[bit]);
        }
        super::layout::SliceSource::LowPartBit { module, bit } => {
            out[F1_OFFSET + 1] =
                eq_rt_t * eq_i_i * eq_j[module] * Ext2::from_u64(P::L_BIT_WEIGHTS[bit]);
        }
        super::layout::SliceSource::UseHintSign { module } => {
            out[F1_OFFSET + 2] = eq_rt_t * eq_i_i * eq_j[module];
        }
        super::layout::SliceSource::UseHintHint { module } => {
            out[F1_OFFSET + 3] = eq_rt_t * eq_i_i * eq_j[module];
            out[P::F6_INDEX] = eq_rho_t;
        }
        super::layout::SliceSource::UseHintWrap { module } => {
            out[F1_OFFSET + 4] = eq_rt_t * eq_i_i * eq_j[module];
        }
        super::layout::SliceSource::SamplerPrefix { .. } => {
            let col = slice - layout.off_sampler;
            out[P::F3_OFFSET + col] = eq_rst_t * eq_at_index_lsb(&points.r_s_tau, i);
        }
        super::layout::SliceSource::SamplerTail { draws_per_column } => {
            let col = i / draws_per_column;
            if col < SAMPLER_COLUMNS {
                let slot = RING_COEFFICIENTS + i % draws_per_column;
                out[P::F3_OFFSET + col] = eq_rst_t * eq_at_index_lsb(&points.r_s_tau, slot);
            }
        }
        super::layout::SliceSource::SamplerPair { .. } if P::ROSTER.squeeze_blocks == 2 => {
            return Err("paired sampler column in a two-block layout".into());
        }
        super::layout::SliceSource::SamplerPair { .. } => {
            let rel = slice - layout.off_sampler;
            let col = 2 * rel + (i / P::LIVE_DRAWS);
            if col < SAMPLER_COLUMNS {
                let tau = i % P::LIVE_DRAWS;
                out[P::F3_OFFSET + col] = eq_rst_t * eq_at_index_lsb(&points.r_s_tau, tau);
            }
        }
        super::layout::SliceSource::HintSlack => {
            if i < P::SLACK_BITS {
                out[P::F6_INDEX] = eq_rho_t * Ext2::from_u64(P::SLACK_BIT_WEIGHTS[i]);
            }
        }
        super::layout::SliceSource::QuotientBits => {
            if i < QUOTIENT_ROWS * V_BITS_PER_ROW {
                let row = i / V_BITS_PER_ROW;
                let bit = i % V_BITS_PER_ROW;
                out[P::F7_INDEX] = eq_rho_t
                    * Ext2::from_u64(Q_MODULUS)
                    * points.rho_r[row]
                    * Ext2::from_u64(1_u64 << bit);
            }
        }
        super::layout::SliceSource::ResidueBits => {
            if i < QUOTIENT_ROWS * V_RESIDUE_BITS {
                let row = i / V_RESIDUE_BITS;
                let bit = i % V_RESIDUE_BITS;
                out[P::F7_INDEX] = eq_rho_t * points.rho_r[row] * Ext2::from_u64(1_u64 << bit);
            }
        }
        super::layout::SliceSource::Alignment | super::layout::SliceSource::Absent => {}
    }

    let bridge_end = if P::ROSTER.squeeze_blocks == 1 {
        1_usize << layout.h_cube_slice_bits
    } else {
        layout.h_slices
    };
    if slice < bridge_end {
        let shape = LinearPoints::bridge_shape(layout, log_records)?;
        let bridge = BridgeWeight::new(shape, &points.r_h, points.xi)
            .map_err(|e| format!("bridge weight error: {e}"))?;
        let index = ((slice << log_records) | t) << COEFF_BITS | i;
        out[P::F8_INDEX] = bridge.at(index);
    }

    Ok(values)
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(super) use tests::scatter_for_support_test;

#[cfg(test)]
mod live_module_support_tests;

mod early_slice_bounds {
    use crate::bit_table::layout::{
        mldsa44::{
            DRAW_BYTES_OFFSET, LAYOUT_ROUNDS_12, L_BIT_WEIGHTS, MODULE_BITS, MODULE_K,
            SAMPLER_SLOTS, SAMPLER_SLOT_BITS, SIGN_BITS_OFFSET, SLACK_BIT_WEIGHTS, TAU_C,
            W1_BITS_PER_COEFF, Z_BIT_WEIGHTS,
        },
        COEFF_BITS, RING_COEFFICIENTS, SAMPLER_COLUMNS,
    };

    const _: () = {
        let last_j = (1_usize << MODULE_BITS) - 1;
        let last_i = (1_usize << COEFF_BITS) - 1;
        let slots = 1_usize << SAMPLER_SLOT_BITS;
        let layout = &LAYOUT_ROUNDS_12;
        let late = layout.v_slice;

        // F1 bounds apply to dense weights, target contractions and verifier evaluation.
        assert!(layout.z_slice(last_j, Z_BIT_WEIGHTS.len() - 1) < late); // z
        assert!(layout.l_slice(last_j, L_BIT_WEIGHTS.len() - 1) < late); // low part
        assert!(layout.off_s() + last_j < late); // sign
        assert!(layout.off_h() + last_j < late); // hint
        assert!(layout.off_e() + last_j < late); // tuple wrap

        // F2: last packed bit of the last coefficient on the module cube.
        let w1 = (RING_COEFFICIENTS * last_j + last_i) * W1_BITS_PER_COEFF;
        assert!((w1 + W1_BITS_PER_COEFF - 1) / RING_COEFFICIENTS < late);

        // F3: include the last slot of each half, even for an unpaired column.
        let mut col = 0;
        while col < SAMPLER_COLUMNS {
            let slice = layout.off_sampler + col / 2;
            let end = (col % 2) * SAMPLER_SLOTS + SAMPLER_SLOTS - 1;
            assert!(slice + end / RING_COEFFICIENTS < late);
            col += 1;
        }
        // F4: last of eight bits in the last draw byte.
        assert!((DRAW_BYTES_OFFSET + 8 * (slots - 1) + 7) / RING_COEFFICIENTS < late);
        // F5: last of TAU_C sign bits.
        assert!((SIGN_BITS_OFFSET + TAU_C - 1) / RING_COEFFICIENTS < late);
        // F6: last live hint module, then last slack bit.
        assert!(layout.off_h() + MODULE_K - 1 < late);
        assert!(layout.off_misc + (SLACK_BIT_WEIGHTS.len() - 1) / RING_COEFFICIENTS < late);
    };
}

#[cfg(test)]
mod linear_roster_tests;

#[cfg(test)]
pub(super) mod projection {
    pub(in crate::bit_table) use dovetail_protocol::claims::projection::*;
    #[cfg(test)]
    pub(in crate::bit_table) use dovetail_prover::linear::test_support::{
        add_projected_targets, scatter_projected_weights,
    };
}
#[cfg(test)]
mod projection_tests;

#[test]
fn last_sampler_draw_matches_in_all_layouts() {
    use super::HashSchedule;
    use crate::params::{MlDsa44, MlDsa65, MlDsa87};

    fn check<P: ParamSet>(claim: usize, draw: usize, slice: usize, bit: usize) {
        let layout = HashSchedule::Rounds12.layout_for::<P>();
        let log = BRIDGE_LOW_RECORD_BITS;
        let bits =
            |n: usize, width: usize| (0..width).map(move |i| Ext2::from_u64(((n >> i) & 1) as u64));
        let points = LinearPoints {
            r_i: vec![Ext2::zero(); COEFF_BITS],
            r_j: vec![Ext2::zero(); P::BLOCKS.ilog2() as usize],
            r_t: vec![Ext2::zero(); log],
            r_s_tau: bits(draw, P::SAMPLER_SLOT_BITS).collect(),
            r_s_t: vec![Ext2::zero(); log],
            rho: vec![Ext2::zero(); log],
            rho_r: [Ext2::zero(); QUOTIENT_ROWS],
            r_e: vec![Ext2::zero(); SIGN_INDEX_BITS],
            r_h: vec![Gf128::new(0, 0); COEFF_BITS + log + layout.h_cube_slice_bits],
            xi: Ext2::from_u64(3),
        };
        let mut beta = P::linear_array(Ext2::zero());
        beta.as_mut()[claim] = Ext2::one();
        let dense = build_group_slice_weights(layout, &points, beta.as_ref());
        assert_eq!(dense[1][slice * RING_COEFFICIENTS + bit], Ext2::one());
        let binding: Vec<_> = bits(bit, COEFF_BITS)
            .chain(bits(0, log))
            .chain(bits(slice, layout.slice_bits))
            .rev()
            .collect();
        let weight = eval_linear_weight_at_point_h_masked(layout, log, &points, &beta, &binding);
        assert_eq!(weight.unwrap(), Ext2::one());
    }

    // Column 22 occupies the low half of the last pair or the final eight tail bits.
    check::<MlDsa44>(33, 127, 280, 127);
    check::<MlDsa65>(31, 263, 379, 183);
    check::<MlDsa87>(31, 263, 495, 183);
}
