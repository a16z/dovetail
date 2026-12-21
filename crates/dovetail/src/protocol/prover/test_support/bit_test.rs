use super::super::{
    bit_test_stage::BitTestOpenings, BitTestFault, Ext2, ExtField, LinearPoints, NonBitCellShift,
    Ring, RING_COEFFICIENTS,
};
use super::ProverAttack;
use crate::params::ParamSet;

impl ProverAttack {
    pub(in super::super) fn alter_bit_table_words<P: ParamSet>(
        &self,
        records: usize,
        bit_table_words: &mut [u64],
    ) -> Option<(usize, i64)> {
        match *self {
            ProverAttack::NonZeroAboveLivePrefix => {
                let cell = P::LAYOUT.live_slices * records * RING_COEFFICIENTS;
                Some((cell, 1))
            }
            ProverAttack::FlipSamplerColumnBit => {
                let cell = P::LAYOUT.off_sampler * records * RING_COEFFICIENTS;
                let was_one = (bit_table_words[cell / 64] >> (cell % 64)) & 1 == 1;
                bit_table_words[cell / 64] ^= 1_u64 << (cell % 64);
                Some((cell, if was_one { -1 } else { 1 }))
            }
            ProverAttack::FlipDrawByteBit => {
                let draw = crate::bit_table::draw_addresses::draw_byte_bit(P::SET, 0, 0);
                let slice = draw / RING_COEFFICIENTS;
                let bit_in_slice = draw % RING_COEFFICIENTS;
                let cell = slice * records * RING_COEFFICIENTS + bit_in_slice;
                let was_one = (bit_table_words[cell / 64] >> (cell % 64)) & 1 == 1;
                bit_table_words[cell / 64] ^= 1_u64 << (cell % 64);
                Some((cell, if was_one { -1 } else { 1 }))
            }
            ProverAttack::FlipSamplerColumnBitAtSlot(slot) => {
                assert!(slot < P::LIVE_DRAWS, "sampler slot out of range");
                let (slice, bit) = P::ROSTER.sampler_cell(0, slot);
                let cell = slice * records * RING_COEFFICIENTS + bit;
                let was_one = (bit_table_words[cell / 64] >> (cell % 64)) & 1 == 1;
                bit_table_words[cell / 64] ^= 1_u64 << (cell % 64);
                Some((cell, if was_one { -1 } else { 1 }))
            }
            ProverAttack::FlipDrawByteBitAtSlot(slot) => {
                assert!(slot < P::LIVE_DRAWS, "sampler slot out of range");
                let draw = crate::bit_table::draw_addresses::draw_byte_bit(P::SET, slot, 0);
                let slice = draw / RING_COEFFICIENTS;
                let bit_in_slice = draw % RING_COEFFICIENTS;
                let cell = slice * records * RING_COEFFICIENTS + bit_in_slice;
                let was_one = (bit_table_words[cell / 64] >> (cell % 64)) & 1 == 1;
                bit_table_words[cell / 64] ^= 1_u64 << (cell % 64);
                Some((cell, if was_one { -1 } else { 1 }))
            }
            _ => None,
        }
    }

    pub(in super::super) fn alter_targets<P: ParamSet>(
        &self,
        points: &LinearPoints,
        targets: &mut P::Linear<Ext2>,
        hint_slack_delta: i64,
        v_range_delta: i64,
    ) {
        let targets = targets.as_mut();
        if hint_slack_delta != 0 {
            let eq_rho0 = crate::bit_table::claims::eq_at_index_lsb(&points.rho, 0);
            targets[P::F6_INDEX] +=
                Ext2::lift_base(dovetail_bit_test::field::from_i64(hint_slack_delta)) * eq_rho0;
        }
        if v_range_delta != 0 {
            let eq_rho0 = crate::bit_table::claims::eq_at_index_lsb(&points.rho, 0);
            let q = Ext2::lift_base(dovetail_proof::field::Fp::from_u64(
                crate::bit_table::layout::Q_MODULUS,
            ));
            targets[P::F7_INDEX] +=
                Ext2::lift_base(dovetail_bit_test::field::from_i64(v_range_delta))
                    * q
                    * points.rho_r[0]
                    * eq_rho0;
        }
        if let ProverAttack::PerturbLinearTarget(idx) = *self {
            targets[idx] += <Ext2 as jolt_field::One>::one();
        }
    }

    pub(in super::super) fn bit_test_fault<P: ParamSet>(
        &self,
        records: usize,
        #[cfg(feature = "test-hooks")] g_arc: &[u64],
    ) -> BitTestFault {
        let nonbit_shift = match *self {
            #[cfg(feature = "test-hooks")]
            ProverAttack::NonBitCellInG { idx, committed_val } => {
                let cur_b = ((g_arc[idx / 64] >> (idx % 64)) & 1) as i64;
                let target_b = -i64::from(committed_val);
                Some(NonBitCellShift {
                    cell_idx: idx,
                    delta_b: target_b - cur_b,
                })
            }
            ProverAttack::NonZeroAboveLivePrefix => Some(NonBitCellShift {
                cell_idx: P::LAYOUT.live_slices * records * RING_COEFFICIENTS,
                delta_b: 1,
            }),
            _ => None,
        };
        BitTestFault {
            nonbit: nonbit_shift,
            perturb_target_idx: match *self {
                ProverAttack::PerturbLinearTarget(idx) => Some(idx),
                _ => None,
            },
            cap_overflow: match *self {
                ProverAttack::CapOverflow(mode) => Some(mode),
                _ => None,
            },
            allow_extra_live_slice: matches!(*self, ProverAttack::NonZeroAboveLivePrefix),
            other_header_row: matches!(*self, ProverAttack::OtherBitTestHeaderRow),
            seed_out_of_bound_work_passing: matches!(
                *self,
                ProverAttack::ProjectionSeedOutOfBoundWorkPassing
            ),
        }
    }
}

// `NonBitCellInG` uses NO opening-value shift: `g_commitment` holds the non-bit cell
// and `-openings.g_value` is its exact true multilinear evaluation.
pub(in super::super) fn opening_values(
    openings: &BitTestOpenings,
    g_comm_delta_cell: Option<(usize, i64)>,
    bit_table_post_commit_flip: Option<(usize, i64)>,
    v_comm_delta_cell: Option<(usize, i64)>,
) -> (Ext2, Ext2) {
    let mut gv = -openings.g_value;
    if let Some((idx, delta_c)) = g_comm_delta_cell {
        let eq = crate::bit_table::claims::eq_at_index_lsb(&openings.g_point, idx);
        gv += Ext2::lift_base(dovetail_bit_test::field::from_i64(delta_c)) * eq;
    }
    if let Some((idx, delta_b)) = bit_table_post_commit_flip {
        let eq = crate::bit_table::claims::eq_at_index_lsb(&openings.g_point, idx);
        gv += Ext2::lift_base(dovetail_bit_test::field::from_i64(delta_b)) * eq;
    }
    let mut vv = -openings.v_value;
    if let Some((idx, delta_c)) = v_comm_delta_cell {
        let eq = crate::bit_table::claims::eq_at_index_lsb(&openings.v_point, idx);
        vv += Ext2::lift_base(dovetail_bit_test::field::from_i64(delta_c)) * eq;
    }
    (gv, vv)
}
