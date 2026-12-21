use super::{replay_read_rounds, replay_slot, PendingSamplerCheck, ReadEvaluations, SignClaim};
use crate::arithmetic::receive_ext2;
use akita_error::AkitaError;
use dovetail_proof::{
    claims::EvaluationClaim,
    field::Ext2,
    sumcheck::SumcheckShape,
    transcript::{
        absorb_event, bind_draw_list, challenge_extension_prebound, VerifierSession, WorkChannel,
        DRAW_KIND_EXTENSION,
    },
    work::WorkClass,
};
use dovetail_protocol::sampler::{
    draw_point, draw_site, field_ops::eq_point, fixed_slot_terminal, split_read_point,
    ADDRESS_VARIABLES, STAGE1_DEGREE,
};
use dovetail_types::{labels::sampler_read_label, ParamSet, MAX_RECORDS};

// Keep existing stage filters working after replay moved to dovetail-verifier.
const TRACE_TARGET: &str = "dovetail::protocol::sampler_stage";

/// Replay both sampler checks. Verify the slot check immediately and return
/// `PendingSamplerCheck` to verify the read equation once `W_c~(r_a, r_t)` is known.
///
/// Use the nonzero power-of-two record count admitted by the profile for `P`
/// and the arithmetic point `rho` of length `log2(records)`.
pub fn verify_sampler_for<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    records: usize,
    rho: &[Ext2],
    s_c: Ext2,
) -> Result<PendingSamplerCheck, AkitaError> {
    let _span = tracing::info_span!(target: TRACE_TARGET, "dovetail.stage6_sampler").entered();
    let points = draw_read_points::<P>(channel, records, rho)?;
    let v_r = receive_ext2(channel)?;
    let batch = points.batch::<P>(channel, v_r, s_c)?;
    let claim = replay_read_rounds(channel, batch.shape, batch.input)?;
    let slot = batch.receive_slot_input::<P>(channel, &claim)?;
    let zero = slot.draw_zero_points::<P>(channel)?;
    bind_mixers(channel)?;
    slot.verify::<P>(channel, rho, &zero)
}

/// Bind all seven slot mixers before their shared work step.
pub fn bind_mixers(channel: &mut VerifierSession<'_>) -> Result<(), AkitaError> {
    bind_draw_list(
        channel,
        (0..7_u32).map(|round| (draw_site(2, 4, round), DRAW_KIND_EXTENSION)),
    )
}

/// Slot and record points used to batch the read reduction.
pub struct ReadPoints {
    r_read_slot: Vec<Ext2>,
    r_read_record: Vec<Ext2>,
}

/// Draw the slot and record points for the read reduction.
///
/// Use the nonzero power-of-two record count admitted by the profile for `P`
/// and the arithmetic point `rho` of length `log2(records)`.
pub fn draw_read_points<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    records: usize,
    rho: &[Ext2],
) -> Result<ReadPoints, AkitaError> {
    if !records.is_power_of_two() || records > MAX_RECORDS {
        return Err(AkitaError::InvalidProof);
    }
    let n = records.ilog2() as usize;
    if rho.len() != n {
        return Err(AkitaError::InvalidProof);
    }

    // Batch the read check with S_c.
    absorb_event(channel, sampler_read_label(P::SET), &[])?;
    let r_read_slot = draw_point(channel, 1, 0, P::SAMPLER_SLOT_BITS, WorkClass::SamplerPoint)?;
    let r_read_record = draw_point(channel, 1, 1, n, WorkClass::SamplerPoint)?;
    Ok(ReadPoints {
        r_read_slot,
        r_read_record,
    })
}

pub struct ReadBatch {
    points: ReadPoints,
    v_r: Ext2,
    beta_b: Ext2,
    shape: SumcheckShape,
    input: Ext2,
}

impl ReadPoints {
    /// Draw the batching scalar only after receiving the read claim.
    pub fn batch<P: ParamSet>(
        self,
        channel: &mut VerifierSession<'_>,
        v_r: Ext2,
        s_c: Ext2,
    ) -> Result<ReadBatch, AkitaError> {
        let beta_site = draw_site(1, 2, 0);
        bind_draw_list(channel, [(beta_site, DRAW_KIND_EXTENSION)])?;
        channel.work(WorkClass::SamplerGamma.bits())?;
        let beta_b = challenge_extension_prebound(channel, beta_site)?;

        let n = self.r_read_record.len();
        let s1_shape =
            SumcheckShape::new(P::SAMPLER_SLOT_BITS + ADDRESS_VARIABLES + n, STAGE1_DEGREE)?;
        let s1_input = v_r + beta_b * s_c;
        Ok(ReadBatch {
            points: self,
            v_r,
            beta_b,
            shape: s1_shape,
            input: s1_input,
        })
    }
}

/// The read reduction determines the address and record points for the slot check.
pub struct SlotInput {
    points: ReadPoints,
    v_r: Ext2,
    read: ReadEvaluations,
    s1_final_claim: Ext2,
    eq_tau_factor: Ext2,
    eq_rec_factor: Ext2,
    r_prime_slot: Vec<Ext2>,
    r_a: Vec<Ext2>,
    r_t: Vec<Ext2>,
    sign: SignClaim,
}

impl ReadBatch {
    /// The shape and initial claim must come from the same read batch.
    #[must_use]
    pub fn round_inputs(&self) -> (SumcheckShape, Ext2) {
        (self.shape, self.input)
    }

    /// Receive the three read leaves and the sign claim for the next reduction.
    /// Use the evaluation returned by replaying this batch with the same `P`.
    pub fn receive_slot_input<P: ParamSet>(
        self,
        channel: &mut VerifierSession<'_>,
        s1_claim: &EvaluationClaim<Ext2>,
    ) -> Result<SlotInput, AkitaError> {
        let ra_eval = receive_ext2(channel)?;
        let val_eval = receive_ext2(channel)?;
        let c_eval = receive_ext2(channel)?;

        let (r_prime_slot, r_a, r_t) = split_read_point::<P>(s1_claim.point());

        let eq_tau_factor = eq_point(&self.points.r_read_slot, &r_prime_slot);
        let eq_rec_factor = eq_point(&self.points.r_read_record, &r_t);

        // The slot sum-check and product-bit zero-checks share `rho`.
        let sign = SignClaim::receive::<P>(channel)?;
        Ok(SlotInput {
            points: self.points,
            v_r: self.v_r,
            read: ReadEvaluations {
                beta_b: self.beta_b,
                ra_eval,
                val_eval,
                c_eval,
            },
            s1_final_claim: *s1_claim.value(),
            eq_tau_factor,
            eq_rec_factor,
            r_prime_slot,
            r_a,
            r_t,
            sign,
        })
    }
}

pub struct ZeroPoints {
    r_c_slot: Vec<Ext2>,
    r_c_record: Vec<Ext2>,
}

impl SlotInput {
    pub fn draw_zero_points<P: ParamSet>(
        &self,
        channel: &mut VerifierSession<'_>,
    ) -> Result<ZeroPoints, AkitaError> {
        let n = self.points.r_read_record.len();
        let r_c_slot = draw_point(channel, 2, 2, P::SAMPLER_SLOT_BITS, WorkClass::SamplerPoint)?;
        let r_c_record = draw_point(channel, 2, 3, n, WorkClass::SamplerPoint)?;

        Ok(ZeroPoints {
            r_c_slot,
            r_c_record,
        })
    }

    /// Replay and check the slot reduction after binding the seven mixer sites.
    pub fn verify<P: ParamSet>(
        self,
        channel: &mut VerifierSession<'_>,
        rho: &[Ext2],
        zero: &ZeroPoints,
    ) -> Result<PendingSamplerCheck, AkitaError> {
        let slot = replay_slot::<P>(channel, &self.r_t, &self.read, self.sign, self.v_r)?;
        let expected_s2 = fixed_slot_terminal::<P>(
            &slot.leaves,
            &self.r_a,
            &self.r_prime_slot,
            &self.r_t,
            &self.points.r_read_slot,
            &self.points.r_read_record,
            rho,
            slot.sign_point(),
            &zero.r_c_slot,
            &zero.r_c_record,
            slot.alpha_addr,
            slot.alpha_c1,
            slot.alpha_c2,
            slot.alpha_sign,
            slot.alpha_read,
            slot.beta_val,
            slot.beta_final,
            &slot.gamma_prod,
            &slot.r_s_tau,
            &slot.r_s_t,
        );
        let output = slot.check::<P>(channel, expected_s2, self.r_a, self.r_t)?;

        Ok(PendingSamplerCheck {
            output,
            s1_final_claim: self.s1_final_claim,
            eq_tau_factor: self.eq_tau_factor,
            eq_rec_factor: self.eq_rec_factor,
            read: self.read,
        })
    }
}
