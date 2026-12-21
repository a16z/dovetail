//! `SampleInBall` sum-check replay and deferred read equation.

mod replay;
pub use replay::{
    bind_mixers, draw_read_points, verify_sampler_for, ReadBatch, ReadPoints, SlotInput, ZeroPoints,
};

use crate::arithmetic::receive_ext2;
use akita_error::AkitaError;
use dovetail_proof::{
    claims::EvaluationClaim,
    field::{Ext2, Fp},
    sumcheck::{replay_product, BorrowedExt2VerifierChannel16, SumcheckShape, WorkedRounds},
    transcript::{
        absorb_event, challenge_extension_prebound, invalidate, VerifierSession, WorkChannel,
    },
    work::WorkClass,
};
use dovetail_protocol::{
    claims::eq_table_lsb,
    sampler::{
        draw_point, draw_site, read_check_id, slot_check_id, split_slot_leaves, SamplerStageOutput,
        COUNTER_BITS, NUM_PRODUCTS, STAGE2_DEGREE, TOTAL_STAGE2_COLS,
    },
};
use dovetail_types::{labels::sampler_slot_label, ParamSet};
use jolt_field::Zero;

/// The verifier defers the read terminal equation until it knows `W_c~(r_a, r_t)`
/// from the public arithmetic-stage weights.
pub struct PendingSamplerCheck {
    pub output: SamplerStageOutput,
    s1_final_claim: Ext2,
    eq_tau_factor: Ext2,
    eq_rec_factor: Ext2,
    read: ReadEvaluations,
}

/// The batching scalar and the three evaluations shared by the two reductions.
pub struct ReadEvaluations {
    pub beta_b: Ext2,
    pub ra_eval: Ext2,
    pub val_eval: Ext2,
    pub c_eval: Ext2,
}

impl PendingSamplerCheck {
    #[must_use]
    pub fn read_evaluations(&self) -> &ReadEvaluations {
        &self.read
    }

    /// Check the batched read terminal equation once `w_c_eval = W_c~(r_a, r_t)`
    /// has been evaluated at the sampler's address and record point.
    pub fn finish(self, w_c_eval: Ext2) -> Result<SamplerStageOutput, AkitaError> {
        let read = self.read_evaluations();
        let expected = self.eq_tau_factor
            * (self.eq_rec_factor * read.ra_eval * read.val_eval
                + read.beta_b * w_c_eval * read.c_eval);
        if expected != self.s1_final_claim {
            return Err(AkitaError::InvalidProof);
        }
        Ok(self.output)
    }
}

/// Replay the read reduction after the read claim and batching scalar.
pub fn replay_read_rounds(
    channel: &mut VerifierSession<'_>,
    s1_shape: SumcheckShape,
    s1_input: Ext2,
) -> Result<EvaluationClaim<Ext2>, AkitaError> {
    let mut sc_chan = BorrowedExt2VerifierChannel16::new(channel, draw_site(1, 3, 0));
    let mut worked = WorkedRounds::new(&mut sc_chan, WorkClass::SamplerReduceRound);
    replay_product::<Fp, Ext2, _>(&mut worked, 0, s1_shape, read_check_id(), s1_input)
}

/// The sign point has exactly `COUNTER_BITS` coordinates. Keep it paired with
/// its claim so the slot target and the final mask use the same draw.
struct SignClaim {
    point: Vec<Ext2>,
    value: Ext2,
}

impl SignClaim {
    fn receive<P: ParamSet>(channel: &mut VerifierSession<'_>) -> Result<Self, AkitaError> {
        absorb_event(channel, sampler_slot_label(P::SET), &[])?;
        let point = draw_point(channel, 2, 1, COUNTER_BITS, WorkClass::SamplerPoint)?;
        let value = receive_ext2(channel)?;
        Ok(Self { point, value })
    }
}

/// The slot reduction's evaluations and weights for the fixed memory layout.
/// Keep the running claim private until the terminal comparison succeeds.
struct SlotClaim {
    sign: SignClaim,
    value: Ext2,
    alpha_addr: Ext2,
    alpha_c1: Ext2,
    alpha_c2: Ext2,
    alpha_sign: Ext2,
    alpha_read: Ext2,
    beta_val: Ext2,
    beta_final: Ext2,
    gamma_prod: [Ext2; NUM_PRODUCTS],
    leaves: [Ext2; TOTAL_STAGE2_COLS],
    r_s_tau: Vec<Ext2>,
    r_s_t: Vec<Ext2>,
}

/// Replay the slot sum-check once the seven mixer sites have been bound.
fn replay_slot<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    r_t: &[Ext2],
    read: &ReadEvaluations,
    sign: SignClaim,
    v_r: Ext2,
) -> Result<SlotClaim, AkitaError> {
    channel.work(WorkClass::SamplerGamma.bits())?;
    let alpha_addr = challenge_extension_prebound(channel, draw_site(2, 4, 0))?;
    let alpha_c1 = challenge_extension_prebound(channel, draw_site(2, 4, 1))?;
    let alpha_c2 = challenge_extension_prebound(channel, draw_site(2, 4, 2))?;
    let alpha_sign = challenge_extension_prebound(channel, draw_site(2, 4, 3))?;
    let alpha_read = challenge_extension_prebound(channel, draw_site(2, 4, 4))?;
    let beta_val = challenge_extension_prebound(channel, draw_site(2, 4, 5))?;
    let beta_final = challenge_extension_prebound(channel, draw_site(2, 4, 6))?;
    let gamma_vec = draw_point(channel, 2, 5, NUM_PRODUCTS, WorkClass::SamplerGamma)?;
    let gamma_prod: [Ext2; NUM_PRODUCTS] = gamma_vec.try_into().expect("7 product weights");

    let s2_target = alpha_addr * read.ra_eval
        + beta_val * read.val_eval
        + beta_final * read.c_eval
        + alpha_sign * sign.value
        + alpha_read * v_r;
    let s2_shape = SumcheckShape::new(P::SAMPLER_SLOT_BITS + r_t.len(), STAGE2_DEGREE)?;
    let s2_claim = {
        let mut sc_chan = BorrowedExt2VerifierChannel16::new(channel, draw_site(2, 6, 0));
        let mut worked = WorkedRounds::new(&mut sc_chan, WorkClass::SamplerZeroCheckRound);
        replay_product::<Fp, Ext2, _>(&mut worked, 1, s2_shape, slot_check_id(), s2_target)?
    };

    let mut leaves = [Ext2::zero(); TOTAL_STAGE2_COLS];
    for slot in &mut leaves {
        *slot = receive_ext2(channel)?;
    }

    let r_s_tau = s2_claim.point()[..P::SAMPLER_SLOT_BITS].to_vec();
    let r_s_t = s2_claim.point()[P::SAMPLER_SLOT_BITS..].to_vec();
    Ok(SlotClaim {
        sign,
        value: *s2_claim.value(),
        alpha_addr,
        alpha_c1,
        alpha_c2,
        alpha_sign,
        alpha_read,
        beta_val,
        beta_final,
        gamma_prod,
        leaves,
        r_s_tau,
        r_s_t,
    })
}

impl SlotClaim {
    #[must_use]
    fn sign_point(&self) -> &[Ext2] {
        &self.sign.point
    }

    /// Only a matching slot terminal can supply the bit test's opening claims.
    fn check<P: ParamSet>(
        self,
        channel: &mut VerifierSession<'_>,
        expected_s2: Ext2,
        r_a: Vec<Ext2>,
        r_t: Vec<Ext2>,
    ) -> Result<SamplerStageOutput, AkitaError> {
        if self.value != expected_s2 {
            invalidate(channel);
            return Err(AkitaError::InvalidProof);
        }

        let (f3_leaves, f4_leaves) = split_slot_leaves(&self.leaves);

        let SignClaim {
            point: r_e,
            value: s_prime,
        } = self.sign;
        let eq_e = eq_table_lsb(&r_e);
        let mask_e = eq_e
            .iter()
            .take(P::TAU)
            .fold(Ext2::zero(), |acc, &w| acc + w);
        let f5_target = s_prime - mask_e;

        Ok(SamplerStageOutput {
            r_a,
            r_t,
            r_s_tau: self.r_s_tau,
            r_s_t: self.r_s_t,
            r_e,
            f3_leaves,
            f4_leaves,
            f5_target,
        })
    }
}
