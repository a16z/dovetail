use super::folding::try_build_record_rows;
use super::rounds::{send_ext2, Reduction};
use super::witness::{aggregate, ArithmeticWitness};
use super::{ArithmeticHooks, ChallengeProduct};
use akita_error::AkitaError;
use dovetail_mldsa_arith::quotient_bridge::ColumnWeights;
use dovetail_proof::{
    field::Ext2,
    transcript::{
        absorb_event, bind_draw_list, challenge_extension_prebound, ProverSession, WorkChannel,
        DRAW_KIND_EXTENSION,
    },
    work::WorkClass,
};
use dovetail_protocol::arithmetic::{
    arithmetic_site, compute_kappa_for, draw_ext2_vec_worked, quotient_and_residue_offset,
    ArithmeticStageOutput,
};
use dovetail_types::{
    bit_table::layout::QUOTIENT_ROWS as LIVE_ROWS,
    labels::{arithmetic_leaves_label, arithmetic_start_label},
    ParamSet,
};

/// Prover outputs with the challenge weight representation carried into the sampler.
pub struct ArithmeticProverOutput<W, const H: usize> {
    pub shared: ArithmeticStageOutput<H>,
    pub w_c: W,
}

/// Prover: run the protocol arithmetic stage with key-independent factored
/// weights `(wz_ij, wy_ij, wc_a)` derived from `col_weights` and `rho_r`,
/// factored linear and equality weights, joint first-two-round high-bit moments,
/// and compact witness tiles from round six through the last block round.
pub fn prove_arithmetic_for<
    'a,
    P: ParamSet,
    const C: usize,
    const F: usize,
    const R: usize,
    const H: usize,
>(
    channel: &mut ProverSession,
    records: usize,
    col_weights: &ColumnWeights,
    witness: impl Into<ArithmeticWitness<'a>>,
    v_quots: &[i64],
    v_res: &[i32],
    hooks: impl ArithmeticHooks,
) -> Result<ArithmeticProverOutput<ChallengeProduct, H>, AkitaError> {
    const {
        assert!(H == P::HIGH_PLANES);
    }
    let witness = witness.into();
    if P::L < P::BLOCKS {
        hooks.validate::<P>(records, col_weights, &witness, v_quots, v_res)?;
    }
    let log_records = records.ilog2() as usize;
    let total_rounds = P::CELL_VARIABLES + log_records;

    absorb_event(
        channel,
        arithmetic_start_label(P::SET),
        &(records as u64).to_le_bytes(),
    )?;
    let rho = draw_ext2_vec_worked(channel, 1, log_records, WorkClass::ArithmeticPoint)?;
    hooks.event("prover:record-point");
    let rho_r_vec = draw_ext2_vec_worked(channel, 2, LIVE_ROWS, WorkClass::ArithmeticPoint)?;
    let rho_r: [Ext2; LIVE_ROWS] = rho_r_vec.try_into().expect("6 row weights");

    let reduction = Reduction::<P>::new(
        records,
        col_weights,
        witness.challenge,
        v_quots,
        v_res,
        rho,
        rho_r,
    );
    let (tau_f7, s_c) = (reduction.tau_f7, reduction.s_c);
    let (tau_f7_wire, s_c_wire) = hooks.wire_claims(tau_f7, s_c);
    send_ext2(channel, tau_f7_wire)?;
    hooks.event("prover:linear-reduction-claim");
    send_ext2(channel, s_c_wire)?;
    hooks.event("prover:linear-challenge-claim");

    // Both claims are functions of `rho`, `rho_r` and the witness alone; the
    // UseHint point and the two scalars combined with them are drawn only now.
    hooks.event("prover:usehint-point");
    let r_uh = draw_ext2_vec_worked(channel, 3, total_rounds, WorkClass::UseHintPoint)?;
    bind_draw_list(channel, [(arithmetic_site(4, 0), DRAW_KIND_EXTENSION)])?;
    channel.work(WorkClass::UseHintScalar.bits())?;
    let varsigma = hooks.draw_varsigma(channel)?;
    bind_draw_list(channel, [(arithmetic_site(4, 1), DRAW_KIND_EXTENSION)])?;
    channel.work(WorkClass::UseHintScalar.bits())?;
    let alpha_uh = challenge_extension_prebound(channel, arithmetic_site(4, 1))?;

    let kappa = compute_kappa_for::<P>(col_weights, &rho_r);
    let j_rho = tau_f7 - quotient_and_residue_offset(&rho_r);
    let running_claim = j_rho - kappa - s_c;

    let aggregates = aggregate::<P, C>(records, reduction.record_weights(), witness, hooks)?;
    let (shared, w_c) = reduction.finish::<C, F, R, H>(
        channel,
        witness.hints,
        &r_uh,
        alpha_uh,
        varsigma,
        running_claim,
        aggregates,
        |channel, round, values, claim| hooks.send_round(channel, round, values, claim),
        |eq_ij, cells| {
            try_build_record_rows::<P, C, R>(
                records,
                eq_ij,
                witness.z,
                witness.low,
                #[cfg(feature = "test-support")]
                hooks,
                |t, z, low| cells.pack(t, z, low),
            )
        },
    )?;
    absorb_event(channel, arithmetic_leaves_label(P::SET), &[])?;
    for (idx, &leaf) in shared.f1_leaves.iter().chain(&shared.f2_leaves).enumerate() {
        let wire = hooks.wire_leaf(idx, leaf);
        send_ext2(channel, wire)?;
    }
    Ok(ArithmeticProverOutput { shared, w_c })
}
