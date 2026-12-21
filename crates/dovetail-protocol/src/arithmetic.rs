//! Arithmetic challenge schedule, column checks and leaf offsets.

use crate::claims::eq_table_lsb;
use akita_error::AkitaError;
use akita_transcript::{ProofChannel, ProtocolSiteId};
use dovetail_mldsa_arith::quotient_bridge::ColumnWeights;
use dovetail_proof::{
    field::{Ext2, Fp},
    transcript::{bind_draw_list, challenge_extension_prebound, WorkChannel, DRAW_KIND_EXTENSION},
    work::WorkClass,
};
use dovetail_types::bit_table::layout::{
    QUOTIENT_ROWS as LIVE_ROWS, Q_MODULUS, V_HALF_SHIFT, V_RESIDUE_HALF_SHIFT,
};
use dovetail_types::ParamSet;
use jolt_field::{ExtField, Ring};

#[must_use]
pub fn arithmetic_site(stage: u32, round: u32) -> ProtocolSiteId {
    ProtocolSiteId {
        family: 0x434C_494E, // "CLIN"
        stage,
        round,
        ..ProtocolSiteId::default()
    }
}

pub fn draw_ext2_vec_worked<C: ProofChannel + WorkChannel + ?Sized>(
    channel: &mut C,
    stage: u32,
    len: usize,
    class: WorkClass,
) -> Result<Vec<Ext2>, AkitaError> {
    crate::draw_coordinates(channel, len, class, |round| arithmetic_site(stage, round))
}

/// Public constant `kappa = (1 - gamma2) * sum_{r<6} rho_r[r] * sum_m w_y^{(r)}[m]`.
#[must_use]
pub fn compute_kappa_for<P: ParamSet>(
    col_weights: &ColumnWeights,
    rho_r: &[Ext2; LIVE_ROWS],
) -> Ext2 {
    let sums: Ext2 = rho_r
        .iter()
        .enumerate()
        .map(|(row, &w)| {
            let row_sum: i64 = col_weights.lifted(row).iter().map(|&v| i64::from(v)).sum();
            w * Ext2::lift_base(Fp::from_i64(row_sum))
        })
        .sum();
    Ext2::lift_base(Fp::from_i64(1 - i64::from(P::GAMMA2_I32))) * sums
}

/// Shift between the unshifted `F7` bit-sum `tau_F7` on `{v_slice, v_res_slice}`
/// and `J(rho, rho_r) = sum_{t,r} eq(rho,t) rho_r[r] (v_{t,r} + q V_{t,r})`:
/// `J(rho, rho_r) = tau_F7 - (2^22 + q * 2^34) * sum_{r<6} rho_r[r]`.
#[must_use]
pub fn quotient_and_residue_offset(rho_r: &[Ext2; LIVE_ROWS]) -> Ext2 {
    let row_sum: Ext2 = rho_r.iter().copied().sum();
    let shift = Ext2::lift_base(Fp::from_i64(V_RESIDUE_HALF_SHIFT))
        + Ext2::lift_base(Fp::from_u64(Q_MODULUS)) * Ext2::lift_base(Fp::from_i64(V_HALF_SHIFT));
    shift * row_sum
}

pub fn validate_columns<P: ParamSet>(
    records: usize,
    weights: &ColumnWeights,
) -> Result<(), AkitaError> {
    if !records.is_power_of_two()
        || records > dovetail_types::MAX_RECORDS
        || weights.cells() != P::CELLS_PER_RECORD
    {
        return Err(AkitaError::InvalidProof);
    }
    let columns = P::L * dovetail_mldsa::params::RING_DEGREE;
    for u in 0..LIVE_ROWS {
        if weights.response(u)[columns..].iter().any(|&x| x != 0)
            || weights.lifted(u)[P::LIVE_ROW_CELLS..]
                .iter()
                .any(|&x| x != 0)
        {
            return Err(AkitaError::InvalidProof);
        }
    }
    Ok(())
}

/// Shared outputs of the arithmetic stage handed to the sampler and bit test.
pub struct ArithmeticStageOutput<const H: usize> {
    /// Shared record batching point `rho` (length `log_records`, LSB-first) for F5, F6, F7.
    pub rho: Vec<Ext2>,
    /// Six row weights `rho_r` for F7.
    pub rho_r: [Ext2; LIVE_ROWS],
    /// Unshifted F7 target `tau_F7` on `{v_slice, v_res_slice}`.
    pub tau_f7: Ext2,
    /// Challenge functional value `S_c = sum_{a,t} W_c(a,t) c(a,t)` discharged by Sampler Stage 1c.
    pub s_c: Ext2,
    /// Terminal point in coefficient, padded module and record order (LSB-first).
    pub r_i: Vec<Ext2>,
    pub r_j: Vec<Ext2>,
    pub r_t: Vec<Ext2>,
    /// F1 leaves: shifted response, low part, sign, hint and wrap.
    pub f1_leaves: [Ext2; 5],
    /// F2 leaves in ascending high-bit order.
    pub f2_leaves: [Ext2; H],
}

/// Section 5, Stage 5 step 3. The three work bits follow the draw label.
pub fn draw_quartic<C: ProofChannel + WorkChannel + ?Sized>(
    channel: &mut C,
    round: usize,
) -> Result<Ext2, AkitaError> {
    let site = arithmetic_site(5, round as u32);
    bind_draw_list(channel, [(site, DRAW_KIND_EXTENSION)])?;
    channel.work(WorkClass::ArithmeticAndBitTestRound.bits())?;
    challenge_extension_prebound(channel, site)
}

#[must_use]
pub fn response_shift<P: ParamSet>(block_point: &[Ext2]) -> Ext2 {
    let weights = eq_table_lsb(block_point);
    let mass: Ext2 = weights[..P::L].iter().copied().sum();
    mass * Ext2::lift_base(Fp::from_i64(P::Z_SHIFT))
}
