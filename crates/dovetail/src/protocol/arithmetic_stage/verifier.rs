use super::{
    test_support, AkitaError, ArithmeticStageOutput, ColumnWeights, Ext2, ParamSet, LIVE_ROWS,
};
#[cfg(feature = "prover")]
use crate::protocol::note_transcript_event;
#[cfg(feature = "prover")]
use dovetail_proof::transcript::VerifierSession;
use dovetail_verifier::arithmetic::{self, PACKED_BLOCK};
#[cfg(feature = "prover")]
use dovetail_verifier::arithmetic::{
    draw_record_point, draw_usehint_point, receive_ext2, receive_row_claim, QuarticRounds,
};
#[cfg(feature = "prover")]
use test_support::draw_quartic_verify as draw_quartic;

// Wide reference tests supply an independently computed claim and point.
pub(in crate::protocol) struct PendingArithmeticCheck<const H: usize> {
    pub(in crate::protocol) output: ArithmeticStageOutput<H>,
    pub(super) terminal: arithmetic::ArithmeticTerminal,
}

/// Replay the combined first-reduction + `UseHint` sum-check on the verifier.
#[cfg(feature = "prover")]
pub(in crate::protocol) fn verify_arithmetic_rounds_for<P: ParamSet, const H: usize>(
    channel: &mut VerifierSession<'_>,
    records: usize,
    col_weights: &ColumnWeights,
) -> Result<PendingArithmeticCheck<H>, AkitaError> {
    const {
        assert!(H == P::HIGH_PLANES);
    }
    let _span =
        tracing::info_span!(target: super::TRACE_TARGET, "dovetail.stage5_usehint").entered();
    test_support::reset_arithmetic_substage();
    let (rho, total_rounds) = draw_record_point::<P>(channel, records, col_weights)?;
    note_transcript_event("verifier:record-point");
    let (rho_r, tau_f7) = receive_row_claim(channel)?;
    note_transcript_event("verifier:linear-reduction-claim");
    let s_c = receive_ext2(channel)?;
    note_transcript_event("verifier:linear-challenge-claim");
    let mutations = test_support::arithmetic_verify_mutations();
    note_transcript_event("verifier:usehint-point");
    let r_uh = draw_usehint_point(channel, total_rounds)?;
    let varsigma = test_support::draw_varsigma_verify(channel, mutations)?;
    let mut rounds = QuarticRounds::start::<P>(channel, col_weights, rho, rho_r, tau_f7, s_c)?;
    for round in 0..total_rounds {
        let polynomial = rounds.receive(channel)?;
        let r = draw_quartic(channel, round)?;
        rounds.bind(&polynomial, r);
    }
    let (output, terminal) = rounds.receive_leaves::<P, H>(channel, r_uh, varsigma)?;
    Ok(PendingArithmeticCheck { output, terminal })
}

// Direct dot-product tests and both stage entry points each construct one
// packed table. Keep the independent bound oracle at all three boundaries.
pub(super) struct PackedWeights(arithmetic::PackedWeights);

impl PackedWeights {
    pub(super) fn new(weights: &[Ext2]) -> Self {
        crate::integer_bounds::check_packed_block(PACKED_BLOCK);
        Self(arithmetic::PackedWeights::new(weights))
    }

    pub(super) fn dot(&self, values: &[i32]) -> Ext2 {
        self.0.dot(values)
    }
}

#[must_use]
pub fn eval_sampler_w_c(
    col_weights: &ColumnWeights,
    rho: &[Ext2],
    rho_r: &[Ext2; LIVE_ROWS],
    r_a: &[Ext2],
    r_sam_t: &[Ext2],
) -> Ext2 {
    crate::integer_bounds::check_packed_block(PACKED_BLOCK);
    arithmetic::eval_sampler_w_c(col_weights, rho, rho_r, r_a, r_sam_t)
}

pub(in crate::protocol) fn finish_verify_arithmetic_for<P: ParamSet, const H: usize>(
    pending: &PendingArithmeticCheck<H>,
    col_weights: &ColumnWeights,
) -> Result<(), AkitaError> {
    crate::integer_bounds::check_packed_block(PACKED_BLOCK);
    let result = pending.terminal.check::<P, H>(&pending.output, col_weights);
    // The terminal comparison is the only fallible step. Fault tests still
    // evaluate the full claim before ignoring that comparison.
    if test_support::skip_arithmetic_terminal() {
        return Ok(());
    }
    result
}
