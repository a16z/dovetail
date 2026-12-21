#[cfg(feature = "prover")]
use super::SamplerVerifyMutations;
use super::{ParamSet, PendingSamplerCheck};
use crate::protocol::note_transcript_event;
use akita_error::AkitaError;
use dovetail_proof::{field::Ext2, transcript::VerifierSession};
#[cfg(not(feature = "prover"))]
use dovetail_verifier::sampler::{bind_mixers, replay_read_rounds};
use dovetail_verifier::{arithmetic::receive_ext2, sampler::draw_read_points};

/// Replay both sampler checks. Verify the slot check immediately and return
/// `PendingSamplerCheck` to verify the read equation once `W_c~(r_a, r_t)` is known.
pub(in crate::protocol) fn verify_sampler_for<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    records: usize,
    rho: &[Ext2],
    s_c: Ext2,
) -> Result<PendingSamplerCheck, AkitaError> {
    let _span =
        tracing::info_span!(target: super::TRACE_TARGET, "dovetail.stage6_sampler").entered();
    let points = draw_read_points::<P>(channel, records, rho)?;
    #[cfg(feature = "prover")]
    let mutations = SamplerVerifyMutations::current();
    let v_r = receive_ext2(channel)?;
    note_transcript_event("verifier:sampler-read-claim");
    note_transcript_event("verifier:sampler-read-scalar");
    let batch = points.batch::<P>(channel, v_r, s_c)?;
    let (shape, input) = batch.round_inputs();
    #[cfg(feature = "prover")]
    let claim = mutations.replay_read_rounds(channel, shape, input)?;
    #[cfg(not(feature = "prover"))]
    let claim = replay_read_rounds(channel, shape, input)?;
    let slot = batch.receive_slot_input::<P>(channel, &claim)?;
    note_transcript_event("verifier:sampler-sign-claim");
    note_transcript_event("verifier:sampler-zero-check-points");
    let zero = slot.draw_zero_points::<P>(channel)?;
    #[cfg(feature = "prover")]
    mutations.bind_mixers(channel)?;
    #[cfg(not(feature = "prover"))]
    bind_mixers(channel)?;
    slot.verify::<P>(channel, rho, &zero)
}
