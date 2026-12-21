//! Facade tests count relation draws and can isolate individual lift checks.
//! Keep the stage order and invalidation paths in sync with
//! `dovetail_verifier::hash::verify_hash_and_bridge_for`. The collapse test
//! replays the same accepted and refused inputs through both entry points.

use super::test_support;
use super::{AkitaError, BridgeResult, ChannelChallenger, HashVerifier};
use crate::protocol::note_transcript_event;
use dovetail_proof::binary_to_prime_lift::MESSAGE_BYTES;
use dovetail_proof::field::Ext2;
use dovetail_proof::transcript::{
    absorb_event, bind_draw_list, challenge_extension_prebound, exchange_bytes, invalidate,
    VerifierSession, WorkChannel, DRAW_KIND_EXTENSION,
};
use dovetail_proof::work::LIFT_POINT_BITS;
use dovetail_protocol::hash::{
    bridge_shape_for, bridge_widths_payload, bridge_xi_site, LIFT_WIDTHS_LABEL,
};
use dovetail_verifier::hash::BatchError;
use dovetail_verifier::hash::BinaryBatch;

const TRACE_TARGET: &str = "dovetail::protocol::hash_stage";

pub(in crate::protocol) fn verify_hash_and_bridge_for<P: HashVerifier>(
    channel: &mut VerifierSession<'_>,
    hash_proof: &P::HashProof,
    mus: &[[u8; 64]],
    g_commitment_bytes: Vec<u8>,
    records: usize,
) -> Result<BridgeResult, AkitaError> {
    test_support::set_hash_substage("");
    let (hash_profile, owner) =
        P::bind(records, g_commitment_bytes).map_err(|_| AkitaError::InvalidProof)?;

    // 1. 12-round Keccak GKR + dense reduction.
    note_transcript_event("verifier:hash-relation");
    let claims = {
        let _hash_span =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.stage2_keccak_gkr").entered();
        let challenger = match ChannelChallenger::new::<P>(channel, hash_profile) {
            Ok(ch) => ch,
            Err(err) => {
                invalidate(channel);
                return Err(err);
            }
        };
        let challenger = test_support::CountedChallenger::new(challenger);
        let mut ch = challenger;
        let result = P::verify_hash(&hash_profile, &owner, mus, hash_proof, &mut ch);
        let refusal = ch.refusal_substage(&result);
        ch.finish(result.is_ok()).inspect_err(|_| {
            test_support::set_hash_substage("hash_gkr_work");
            invalidate(channel);
        })?;
        result.map_err(|_| {
            test_support::set_hash_substage(refusal);
            invalidate(channel);
            AkitaError::InvalidProof
        })?
    };

    let batch = BinaryBatch::<P>::bind(channel, &claims, hash_profile)?;
    note_transcript_event("verifier:hash-batch-scalars");
    let batch = batch.verify();
    let batch = batch.inspect_err(|err| match err {
        BatchError::Transcript(_) => (),
        BatchError::Work(_) => test_support::set_hash_substage("hash_batch_work"),
        BatchError::Terminal => test_support::set_hash_substage("hash_batch_terminal"),
    });
    let (r_h_table, v_h) = batch?;
    let _lift_span = tracing::info_span!(target: TRACE_TARGET, "dovetail.stage3_lift").entered();
    let mut bridge_bytes = [0_u8; MESSAGE_BYTES];
    absorb_event(
        channel,
        LIFT_WIDTHS_LABEL,
        &bridge_widths_payload(bridge_shape_for::<P>(P::log_records(hash_profile))?),
    )?;
    exchange_bytes(channel, &mut bridge_bytes)?;
    let checked_opt = test_support::check_bridge_message(channel, &bridge_bytes, v_h)?;

    let xi_site = bridge_xi_site();
    bind_draw_list(channel, [(xi_site, DRAW_KIND_EXTENSION)])?;
    test_support::set_hash_substage("hash_bridge_xi_work");
    channel.work(LIFT_POINT_BITS)?;
    test_support::set_hash_substage("");
    let xi = challenge_extension_prebound(channel, xi_site)?;
    note_transcript_event("verifier:bridge-point");

    let f8_target = match checked_opt {
        Some(checked) => checked.evaluate(xi),
        None => {
            let mut acc = <Ext2 as jolt_field::Zero>::zero();
            for chunk in bridge_bytes.as_chunks::<8>().0.iter().rev() {
                let c = u64::from_le_bytes(*chunk);
                acc = acc * xi
                    + <Ext2 as jolt_field::ExtField<dovetail_proof::field::Fp>>::lift_base(
                        <dovetail_proof::field::Fp as jolt_field::Ring>::from_u64(c),
                    );
            }
            acc
        }
    };

    Ok(BridgeResult {
        r_h_table,
        xi,
        f8_target,
    })
}
