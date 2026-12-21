//! Replay the bound hash relation, binary batch and parity bridge.

use super::{BinaryBatch, HashVerifier, TRACE_TARGET};
use akita_error::AkitaError;
use dovetail_proof::{
    binary_to_prime_lift::{self, MESSAGE_BYTES},
    transcript::{
        absorb_event, bind_draw_list, challenge_extension_prebound, exchange_bytes, invalidate,
        VerifierSession, WorkChannel, DRAW_KIND_EXTENSION,
    },
    work::LIFT_POINT_BITS,
};
use dovetail_protocol::hash::{
    bridge_shape_for, bridge_widths_payload, bridge_xi_site, channel::ChannelChallenger,
    BridgeResult, LIFT_WIDTHS_LABEL,
};

/// Verifier: replay 12-round Keccak GKR, binary claim batching,
/// and the single-point parity bridge (with 9-bit work step).
///
/// The hash relation absorbs neither `g_commitment_bytes` nor `mus` in front
/// of its first challenge, because the session has fixed both before this
/// call: it received the commitment `G`, whose bytes it absorbed, and it was
/// opened on a digest binding every raw key and message. Shifted request
/// targets later absorb public contributions derived from `mus`. These values
/// must be the representatives the caller computed from its own statement:
/// the relation computes the public term of its queries from them, and a
/// proof made for other representatives fails the final check of the dense
/// reduction.
pub fn verify_hash_and_bridge_for<P: HashVerifier>(
    channel: &mut VerifierSession<'_>,
    hash_proof: &P::HashProof,
    mus: &[[u8; 64]],
    g_commitment_bytes: Vec<u8>,
    records: usize,
) -> Result<BridgeResult, AkitaError> {
    let (hash_profile, owner) =
        P::bind(records, g_commitment_bytes).map_err(|_| AkitaError::InvalidProof)?;

    let claims = {
        let _hash_span =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.stage2_keccak_gkr").entered();
        let mut ch = match ChannelChallenger::new::<P>(channel, hash_profile) {
            Ok(ch) => ch,
            Err(err) => {
                invalidate(channel);
                return Err(err);
            }
        };
        let result = P::verify_hash(&hash_profile, &owner, mus, hash_proof, &mut ch);
        ch.finish(result.is_ok())
            .inspect_err(|_| invalidate(channel))?;
        result.map_err(|_| {
            invalidate(channel);
            AkitaError::InvalidProof
        })?
    };

    let (r_h_table, v_h) = BinaryBatch::<P>::bind(channel, &claims, hash_profile)?.verify()?;
    let _lift_span = tracing::info_span!(target: TRACE_TARGET, "dovetail.stage3_lift").entered();
    let mut bridge_bytes = [0_u8; MESSAGE_BYTES];
    absorb_event(
        channel,
        LIFT_WIDTHS_LABEL,
        &bridge_widths_payload(bridge_shape_for::<P>(P::log_records(hash_profile))?),
    )?;
    exchange_bytes(channel, &mut bridge_bytes)?;
    let checked = binary_to_prime_lift::check_message(&bridge_bytes, v_h).map_err(|_| {
        invalidate(channel);
        AkitaError::InvalidProof
    })?;
    let xi_site = bridge_xi_site();
    bind_draw_list(channel, [(xi_site, DRAW_KIND_EXTENSION)])?;
    channel.work(LIFT_POINT_BITS)?;
    let xi = challenge_extension_prebound(channel, xi_site)?;
    Ok(BridgeResult {
        r_h_table,
        xi,
        f8_target: checked.evaluate(xi),
    })
}
