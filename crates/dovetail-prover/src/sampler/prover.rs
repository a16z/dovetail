use super::{layout::PieceLayout, read, SamplerHooks, Stage2Challenges};
use crate::arithmetic::{send_ext2, ChallengeProduct};
use crate::sampler_memory::{
    slot_check::SlotCheckKernelFor, validate_shape, PackedWitness, ReadCheckKernelFor,
};
use akita_error::AkitaError;
use dovetail_proof::{
    claims::EvaluationClaim,
    field::Ext2,
    sumcheck::{BorrowedExt2ProverChannel16, SumcheckKernel, SumcheckShape, WorkedRounds},
    transcript::{
        absorb_event, bind_draw_list, challenge_extension_prebound, ProverSession, WorkChannel,
        DRAW_KIND_EXTENSION,
    },
    work::WorkClass,
};
use dovetail_protocol::sampler::{
    draw_point, draw_site,
    layout::{has_padding, COEFFICIENTS},
    slot_check_id, split_read_point, split_slot_leaves, SamplerStageOutput, ADDRESS_VARIABLES,
    COUNTER_BITS, STAGE1_DEGREE, STAGE2_DEGREE, TOTAL_STAGE2_COLS,
};
use dovetail_types::{labels::sampler_read_label, ParamSet};

// Keep prover spans under the same target as the facade verifier.
const TRACE_TARGET: &str = "dovetail::protocol::sampler_stage";

pub type BatchedReadCheckKernel<'a, P> =
    read::BatchedReadCheckKernel<'a, ReadCheckKernelFor<P>, ChallengeProduct>;

/// Standalone callers have no arithmetic admission for the supplied coefficients.
/// The wide arithmetic boundary test also calls this without test hooks.
#[cfg(feature = "test-support")]
pub fn prove_sampler<P: ParamSet>(
    channel: &mut ProverSession,
    witness: PackedWitness<P>,
    rho: &[Ext2],
    challenge: ChallengeProduct,
    c_raw: &[i8],
    s_c: Ext2,
    hooks: impl SamplerHooks,
) -> Result<SamplerStageOutput, AkitaError> {
    prove_sampler_for::<P, true>(channel, witness, rho, challenge, c_raw, s_c, hooks)
}

/// Run the sampler read check (with batched `S_c`) and slot check
/// (`2+2+2+2/2+2+2`), sharing `rho` with F6 and F7.
/// The batch must supply the same challenge that passed arithmetic admission.
pub fn prove_sampler_after_arithmetic<P: ParamSet>(
    channel: &mut ProverSession,
    witness: PackedWitness<P>,
    rho: &[Ext2],
    challenge: ChallengeProduct,
    c_raw: &[i8],
    s_c: Ext2,
    hooks: impl SamplerHooks,
) -> Result<SamplerStageOutput, AkitaError> {
    prove_sampler_for::<P, false>(channel, witness, rho, challenge, c_raw, s_c, hooks)
}

fn sampler_log_records<P: ParamSet, const CHECK_TERNARY: bool>(
    witness: &PackedWitness<P>,
    rho: &[Ext2],
    challenge: &ChallengeProduct,
    c_raw: &[i8],
) -> Result<usize, AkitaError> {
    // Standalone calls check the supplied coefficients. Arithmetic already
    // admitted them in the pipeline, where only compact rows need shape checks.
    let n = if CHECK_TERNARY || has_padding::<P>() {
        let records = validate_shape::<P>(
            &witness.slots,
            &witness.masks,
            challenge.record_weights.len(),
        )?;
        // validate_shape already checked the record count and its bound.
        let n = records.ilog2() as usize;
        if rho.len() != n
            || records.checked_mul(COEFFICIENTS) != Some(c_raw.len())
            || (CHECK_TERNARY && !c_raw.iter().all(|v| (-1..=1).contains(v)))
            || !witness.valid_signs(records)
            || challenge.weights.len() != COEFFICIENTS
            || challenge.values.len() != COEFFICIENTS
            || !challenge.address_point.is_empty()
        {
            return Err(AkitaError::InvalidProof);
        }
        n
    } else {
        (witness.slots.len() >> P::SAMPLER_SLOT_BITS).ilog2() as usize
    };
    Ok(n)
}

struct ReadOutput {
    r_read_slot: Vec<Ext2>,
    r_read_record: Vec<Ext2>,
    v_r: Ext2,
    s1_claim: EvaluationClaim<Ext2>,
    r_prime_slot: Vec<Ext2>,
    r_a: Vec<Ext2>,
    r_t: Vec<Ext2>,
    ra_eval: Ext2,
    val_eval: Ext2,
    c_eval: Ext2,
}

fn prove_read<P: ParamSet>(
    channel: &mut ProverSession,
    witness: &PackedWitness<P>,
    n: usize,
    challenge: ChallengeProduct,
    c_raw: &[i8],
    s_c: Ext2,
    hooks: impl SamplerHooks,
) -> Result<ReadOutput, AkitaError> {
    // Batch the read check with S_c.
    let s1_span =
        tracing::info_span!(target: TRACE_TARGET, "dovetail.stage6_sampler.read_write_sumcheck")
            .entered();
    absorb_event(channel, sampler_read_label(P::SET), &[])?;
    let r_read_slot = draw_point(channel, 1, 0, P::SAMPLER_SLOT_BITS, WorkClass::SamplerPoint)?;
    let r_read_record = draw_point(channel, 1, 1, n, WorkClass::SamplerPoint)?;

    let read_kernel = ReadCheckKernelFor::<P>::from_packed(
        &witness.slots,
        &witness.masks,
        &r_read_slot,
        &r_read_record,
    );
    let v_r = read_kernel.input_claim();
    let v_r_wire = hooks.read_claim(v_r);
    send_ext2(channel, v_r_wire)?;
    #[cfg(feature = "test-support")]
    {
        hooks.event("prover:sampler-read-claim");
        hooks.event("prover:sampler-read-scalar");
    }
    let beta_site = draw_site(1, 2, 0);
    bind_draw_list(channel, [(beta_site, DRAW_KIND_EXTENSION)])?;
    channel.work(WorkClass::SamplerGamma.bits())?;
    let beta_b = challenge_extension_prebound(channel, beta_site)?;

    let s1_shape = SumcheckShape::new(P::SAMPLER_SLOT_BITS + ADDRESS_VARIABLES + n, STAGE1_DEGREE)?;
    let mut batched =
        BatchedReadCheckKernel::new(read_kernel, v_r, r_read_slot, beta_b, s_c, challenge, c_raw);
    let s1_claim = hooks.prove_read_rounds(channel, &mut batched, s1_shape)?;
    let [ra_eval, val_eval] = batched
        .read
        .leaves()
        .ok_or_else(|| AkitaError::Internal("read-check kernel returned no leaves".into()))?;
    let (r_prime_slot, r_a, r_t) = split_read_point::<P>(s1_claim.point());
    debug_assert_eq!(batched.challenge.values.len(), 1);
    let c_eval = batched.challenge.values[0];
    hooks.check_final_memory(c_eval, &batched, &r_a, &r_t);
    let r_read_slot = batched.into_read_slot();

    let (ra_wire, val_wire, c_wire) = hooks.read_leaves(ra_eval, val_eval, c_eval);
    send_ext2(channel, ra_wire)?;
    send_ext2(channel, val_wire)?;
    send_ext2(channel, c_wire)?;
    drop(s1_span);
    Ok(ReadOutput {
        r_read_slot,
        r_read_record,
        v_r,
        s1_claim,
        r_prime_slot,
        r_a,
        r_t,
        ra_eval,
        val_eval,
        c_eval,
    })
}

fn send_slot_leaves<P: ParamSet>(
    channel: &mut ProverSession,
    slot_kernel: &SlotCheckKernelFor<P>,
    hooks: impl SamplerHooks,
) -> Result<Vec<Ext2>, AkitaError> {
    let leaves = slot_kernel
        .leaves()
        .ok_or_else(|| AkitaError::Internal("slot-check kernel returned no leaves".into()))?;
    if leaves.len() != TOTAL_STAGE2_COLS {
        return Err(AkitaError::InvalidProof);
    }
    for (idx, &leaf) in leaves.iter().enumerate() {
        let wire = hooks.stage2_leaf(idx, leaf);
        send_ext2(channel, wire)?;
    }
    Ok(leaves)
}

fn prove_sampler_for<P: ParamSet, const CHECK_TERNARY: bool>(
    channel: &mut ProverSession,
    witness: PackedWitness<P>,
    rho: &[Ext2],
    challenge: ChallengeProduct,
    c_raw: &[i8],
    s_c: Ext2,
    hooks: impl SamplerHooks,
) -> Result<SamplerStageOutput, AkitaError> {
    let _span = tracing::info_span!(target: TRACE_TARGET, "dovetail.stage6_sampler").entered();
    let n = sampler_log_records::<P, CHECK_TERNARY>(&witness, rho, &challenge, c_raw)?;
    let ReadOutput {
        r_read_slot,
        r_read_record,
        v_r,
        // Keep the read claim alive through the slot check.
        s1_claim: _s1_claim,
        r_prime_slot,
        r_a,
        r_t,
        ra_eval,
        val_eval,
        c_eval,
    } = prove_read(channel, &witness, n, challenge, c_raw, s_c, hooks)?;

    // The slot sum-check and product-bit zero-checks share `rho`.
    let _s2_span =
        tracing::info_span!(target: TRACE_TARGET, "dovetail.stage6_sampler.slot_sumcheck")
            .entered();
    absorb_event(channel, hooks.slot_label(P::SET), &[])?;
    let r_e = draw_point(channel, 2, 1, COUNTER_BITS, WorkClass::SamplerPoint)?;

    let (s_prime, mask_e) = witness.sign_target(rho, &r_e);
    let s_prime_wire = hooks.sign_claim(s_prime);
    send_ext2(channel, s_prime_wire)?;
    #[cfg(feature = "test-support")]
    {
        hooks.event("prover:sampler-sign-claim");
        hooks.event("prover:sampler-zero-check-points");
    }
    let ch = Stage2Challenges::draw(
        channel,
        r_a,
        r_prime_slot,
        r_t,
        r_read_slot,
        r_read_record,
        rho,
        r_e,
        hooks.mixer_sites(),
    )?;
    let s2_target = ch.target(ra_eval, val_eval, c_eval, s_prime, v_r);
    let s2_shape = SumcheckShape::new(P::SAMPLER_SLOT_BITS + n, STAGE2_DEGREE)?;
    let mut slot_kernel = SlotCheckKernelFor::<P>::from_packed(
        witness.slots,
        witness.masks,
        PieceLayout::two_bit(),
        &ch,
        s2_target,
    );
    let s2_claim = {
        let mut sc_chan = BorrowedExt2ProverChannel16::new(channel, draw_site(2, 6, 0));
        let mut worked = WorkedRounds::new(&mut sc_chan, WorkClass::SamplerZeroCheckRound);
        hooks.run_rounds(&mut slot_kernel, &mut worked, 1, s2_shape, slot_check_id())?
    };
    let leaves = send_slot_leaves(channel, &slot_kernel, hooks)?;

    let r_s_tau = s2_claim.point()[..P::SAMPLER_SLOT_BITS].to_vec();
    let r_s_t = s2_claim.point()[P::SAMPLER_SLOT_BITS..].to_vec();

    hooks.check_slot::<P>(&leaves, &ch, &r_s_tau, &r_s_t);

    let (f3_leaves, f4_leaves) = split_slot_leaves(&leaves);

    // F5 subtracts the mask for the selected number of accepted signs.
    let f5_target = s_prime - mask_e;

    Ok(SamplerStageOutput {
        r_a: ch.r_a,
        r_t: ch.r_t,
        r_s_tau,
        r_s_t,
        r_e: ch.r_e,
        f3_leaves,
        f4_leaves,
        f5_target,
    })
}
