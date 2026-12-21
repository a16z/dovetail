//! Native wide and quadratic round replay on the verifier session.

use akita_error::AkitaError;
use core::ops::ControlFlow;
use dovetail_mldsa_arith::extension::{Ext6, ELEMENT_BYTES};
use dovetail_proof::{
    transcript::{
        absorb_event, bind_draw_list, challenge_block_prebound, exchange_bytes, invalidate,
        VerifierSession, WorkChannel, DRAW_KIND_BLOCK,
    },
    work::WorkClass,
};
use dovetail_protocol::native::{
    batched_target, draw_native_for, draw_pair_for, eval_wide_round, native_site,
    wide_record_weights, NativeDraws, NativeRoundOutput, SINGLE_ELEMENT_BYTES, WIDE_EVALS,
};
use dovetail_types::{labels::native_terminal_label, ParamSet};

/// Verifier: replay the native draw, the wide univariate outer round (imposing
/// `g_top(0) = ... = g_top(M - 1) = 0`), the tail, block and slot
/// degree-2 multilinear rounds over `E`, terminal `[Z, Y, C]`, and pair
/// `(alpha, alpha')`. The per-key dot pass and terminal equation check run
/// later via [`super::verify_native_terminal_with_keys_for`].
pub fn verify_native_rounds_for<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    records: usize,
) -> Result<NativeRoundOutput, AkitaError> {
    let _span = tracing::info_span!(target: super::TRACE_TARGET, "dovetail.stage4_module_congruence.sumcheck").entered();
    let draws = draw_native_for::<P, _>(records, channel, |_| {})?;
    // Round 0: wide univariate round of degree 2M - 2, imposing zeros on D_M.
    let mut wide_evals = [Ext6::ZERO; WIDE_EVALS];
    for slot in &mut wide_evals {
        *slot = receive_ext6(channel)?;
    }
    let bound = BoundWide::bind(channel, draws, wide_evals)?;
    let mut rounds = NativeRounds::<P>::wide(bound)?;
    let replay = loop {
        let c0 = receive_ext6(channel)?;
        let c2 = receive_ext6(channel)?;
        rounds = match rounds.quadratic(channel, c0, c2)? {
            ControlFlow::Break(replay) => break replay,
            ControlFlow::Continue(next) => next,
        };
    };

    let terminal = [
        receive_ext6(channel)?,
        receive_ext6(channel)?,
        receive_ext6(channel)?,
    ];
    let pair = draw_pair_for::<P, _>(channel, |_, _| {})?;
    Ok(replay.finish(terminal, pair, ()))
}

fn receive_ext6(channel: &mut VerifierSession<'_>) -> Result<Ext6, AkitaError> {
    let bytes = receive_ext6_bytes(channel)?;
    decode_ext6(channel, &bytes)
}

/// Read one fixed-width atom. Its encoding is admitted by [`decode_ext6`].
pub fn receive_ext6_bytes(
    channel: &mut VerifierSession<'_>,
) -> Result<[u8; ELEMENT_BYTES], AkitaError> {
    let mut bytes = [0_u8; ELEMENT_BYTES];
    exchange_bytes(channel, &mut bytes)?;
    Ok(bytes)
}

/// Decode a canonical field element and invalidate the session on failure.
pub fn decode_ext6(
    channel: &mut VerifierSession<'_>,
    bytes: &[u8; ELEMENT_BYTES],
) -> Result<Ext6, AkitaError> {
    Ext6::from_bytes(bytes).ok_or_else(|| {
        invalidate(channel);
        AkitaError::InvalidProof
    })
}

/// The work step must guard the already bound draw, including at round zero.
fn round_block(
    channel: &mut VerifierSession<'_>,
    round: u32,
) -> Result<[u8; SINGLE_ELEMENT_BYTES], AkitaError> {
    bind_draw_list(channel, [(native_site(1, round), DRAW_KIND_BLOCK)])?;
    channel.work(WorkClass::NativeRound.bits())?;
    challenge_block_prebound(channel, native_site(1, round))
}

/// A single wide draw, bound to the evaluations received before the work step.
/// Only the verifier session can supply its candidate bytes.
pub struct BoundWide {
    draws: NativeDraws,
    evals: [Ext6; WIDE_EVALS],
    block: [u8; SINGLE_ELEMENT_BYTES],
}

impl BoundWide {
    /// Bind round zero, check its work and squeeze the challenge in that order.
    pub fn bind(
        channel: &mut VerifierSession<'_>,
        draws: NativeDraws,
        evals: [Ext6; WIDE_EVALS],
    ) -> Result<Self, AkitaError> {
        Ok(Self {
            draws,
            evals,
            block: round_block(channel, 0)?,
        })
    }
}

/// Sample one round challenge. Exhausting the candidates rejects the proof.
pub fn sample_round(block: &[u8; SINGLE_ELEMENT_BYTES]) -> Result<Ext6, AkitaError> {
    Ext6::sample(block).ok_or(AkitaError::InvalidProof)
}

/// The wide round imposes zeros on the grid. Each subsequent quadratic is
/// determined by two received coefficients and the preceding claim.
pub struct NativeRounds<P> {
    marker: core::marker::PhantomData<P>,
    draws: NativeDraws,
    r_top: Ext6,
    running_claim: Ext6,
    challenges: Vec<Ext6>,
}

/// Only the completed quadratic replay can bind the terminal values.
pub struct NativeTerminal<P>(NativeRounds<P>);

impl<P: ParamSet> NativeRounds<P> {
    /// Consume the bound draw exactly once to start quadratic replay.
    pub fn wide(bound: BoundWide) -> Result<Self, AkitaError> {
        const { assert!(P::CELL_VARIABLES > 0) }
        let r_top = sample_round(&bound.block)?;
        let running_claim = eval_wide_round(&bound.evals, r_top);
        let draws = bound.draws;
        let multilinear_rounds = draws.rho_tail.len() + P::CELL_VARIABLES;
        Ok(Self {
            marker: core::marker::PhantomData,
            draws,
            r_top,
            running_claim,
            challenges: Vec::with_capacity(multilinear_rounds),
        })
    }

    /// Every parameter set has at least one slot variable. The last
    /// quadratic binds the terminal event before the first terminal read.
    pub fn quadratic(
        mut self,
        channel: &mut VerifierSession<'_>,
        c0: Ext6,
        c2: Ext6,
    ) -> Result<ControlFlow<NativeTerminal<P>, Self>, AkitaError> {
        let c1 = self.running_claim - c0 - c0 - c2;
        let round = 1 + self.challenges.len();
        let block = round_block(channel, round as u32)?;
        let r = sample_round(&block)?;
        self.running_claim = c0 + r * (c1 + r * c2);
        self.challenges.push(r);
        if round == self.draws.rho_tail.len() + P::CELL_VARIABLES {
            absorb_event(channel, native_terminal_label(P::SET), &[])?;
            return Ok(ControlFlow::Break(NativeTerminal(self)));
        }
        Ok(ControlFlow::Continue(self))
    }
}

impl<P> NativeTerminal<P> {
    /// The replay has one challenge per tail coordinate followed by the low point.
    #[must_use]
    pub fn finish<D>(
        self,
        terminal: [Ext6; 3],
        pair: [Ext6; 2],
        diagnostics: D,
    ) -> NativeRoundOutput<D> {
        let mut replay = self.0;
        let target = batched_target(terminal, pair);
        let r_low = replay.challenges.split_off(replay.draws.rho_tail.len());
        let r_tail = replay.challenges;
        let record_weights = wide_record_weights(replay.r_top, &r_tail);
        NativeRoundOutput {
            draws: replay.draws,
            r_top: replay.r_top,
            r_tail,
            r_low,
            record_weights,
            terminal,
            pair,
            target,
            last_claim: replay.running_claim,
            diagnostics,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dovetail_types::MlDsa44;

    #[test]
    fn wide_rejects_exhausted_candidates_before_quadratic_replay() {
        let bound = BoundWide {
            draws: NativeDraws {
                rho_tail: Vec::new(),
                lambda: vec![Ext6::ZERO; MlDsa44::LIVE_ROW_CELLS],
            },
            evals: [Ext6::ZERO; WIDE_EVALS],
            block: [0xff; SINGLE_ELEMENT_BYTES],
        };
        assert!(matches!(
            NativeRounds::<MlDsa44>::wide(bound),
            Err(AkitaError::InvalidProof)
        ));
    }
}
