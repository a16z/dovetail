//! Frame the binary batch and bridge messages in the aggregate session.

use super::{
    bridge::{prove_batch, prove_lift, TRACE_TARGET},
    HashHooks, HashSession,
};
use akita_error::AkitaError;
use dovetail_keccak_gkr::F as Gf128;
use dovetail_proof::work::LIFT_POINT_BITS;
use dovetail_proof::{
    binary_to_prime_lift::MESSAGE_BYTES,
    transcript::{
        absorb_event, bind_draw_list, challenge_binary, challenge_extension_prebound,
        exchange_bytes, ProverSession, WorkChannel, DRAW_KIND_EXTENSION,
    },
};
use dovetail_protocol::hash::{
    absorb_binary_claims, batch_site, bridge_widths_payload, bridge_xi_site, BridgeResult,
    ExtractedBinaryClaims, LIFT_WIDTHS_LABEL,
};
use dovetail_types::ParamSet;

pub(super) fn prove_bridge<P: ParamSet, S: HashSession>(
    channel: &mut ProverSession,
    (shared, items): ExtractedBinaryClaims,
    words: Vec<Gf128>,
    table_words: &[u64],
    log_records: usize,
    hooks: impl HashHooks,
) -> Result<BridgeResult, AkitaError> {
    // 2. Batch over the word and record variables.
    let (r_h_table, v_h) = {
        let _bb_span =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.stage2_binary_batch").entered();
        absorb_binary_claims(channel, &shared, &items)?;

        let mut scalars = Vec::with_capacity(items.len());
        for idx in 0..items.len() {
            scalars.push(challenge_binary(channel, batch_site(0, idx as u32))?);
        }

        #[cfg(feature = "test-support")]
        S::event("prover:hash-batch-scalars");
        prove_batch::<P>(
            channel,
            (shared, items),
            words,
            log_records,
            &scalars,
            |channel, round, msg| {
                hooks.batch_message(round, msg);
                exchange_bytes(channel, msg)
            },
        )?
    };

    prove_lift::<P>(r_h_table, table_words, log_records, |shape, coeffs| {
        let bridge_vec = hooks.encode_bridge(coeffs);
        if bridge_vec.len() != MESSAGE_BYTES {
            return Err(AkitaError::InvalidProof);
        }
        let mut bridge_bytes: [u8; MESSAGE_BYTES] = bridge_vec
            .try_into()
            .map_err(|_| AkitaError::InvalidProof)?;
        let widths = hooks.widths(bridge_widths_payload(shape));
        absorb_event(channel, LIFT_WIDTHS_LABEL, &widths)?;
        exchange_bytes(channel, &mut bridge_bytes)?;
        hooks.check_bridge(&bridge_bytes, v_h)?;

        let xi_site = bridge_xi_site();
        bind_draw_list(channel, [(xi_site, DRAW_KIND_EXTENSION)])?;
        channel.work(LIFT_POINT_BITS)?;
        let xi = challenge_extension_prebound(channel, xi_site)?;
        #[cfg(feature = "test-support")]
        S::event("prover:bridge-point");
        Ok(xi)
    })
}
