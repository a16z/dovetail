//! Run the hash relation with the session challenger shared by both roles.

use super::{prover_bridge, AkitaError, HashAdapter, HashHooks, HashProver, HashSession};
use dovetail_proof::transcript::ProverSession;
use dovetail_protocol::hash::{channel::HashChannel, BridgeResult};

const TRACE_TARGET: &str = "dovetail::protocol::hash_stage";

/// Prover: run 12-round Keccak GKR, binary claim batching, and the
/// single-point parity bridge onto the live `H` slices of `table_words`.
///
/// The relation runs in the bound session shared with the verifier and
/// absorbs neither the commitment nor a message representative.
pub fn prove_hash_and_bridge_for<P: HashProver, S: HashSession>(
    channel: &mut ProverSession,
    prepared: P::Source,
    g_commitment_bytes: Vec<u8>,
    table_words: &[u64],
    records: usize,
    hooks: impl HashHooks,
) -> Result<(P::HashProof, BridgeResult), AkitaError> {
    let (hash_profile, owner) = P::bind_source(&prepared, records, g_commitment_bytes)?;
    let log_records = P::log_records(hash_profile);

    let (hash_proof, claims) = prove_relation::<P, S>(channel, &prepared, hash_profile, &owner)?;
    let claims = P::extract(&claims, hash_profile)?;
    let bridge = prover_bridge::prove_bridge::<P, S>(
        channel,
        claims,
        P::into_words(prepared),
        table_words,
        log_records,
        hooks,
    )?;
    if P::SET != dovetail_mldsa::ParameterSet::MlDsa44
        && bridge.r_h_table.len() != P::HASH_RECORD_VARIABLES + log_records
    {
        return Err(AkitaError::InvalidProof);
    }
    Ok((hash_proof, bridge))
}

fn prove_relation<P: HashProver, S: HashSession>(
    channel: &mut ProverSession,
    prepared: &P::Source,
    hash_profile: <P as HashAdapter>::Profile,
    owner: &P::Owner,
) -> Result<(P::HashProof, P::Claims), AkitaError> {
    // 1. 12-round Keccak GKR + dense reduction.
    #[cfg(feature = "test-support")]
    S::event("prover:hash-relation");
    let _hash_span =
        tracing::info_span!(target: TRACE_TARGET, "dovetail.stage2_keccak_gkr").entered();
    let mut ch = S::challenger(HashChannel::new::<P>(channel, hash_profile)?);
    let result = P::prove_hash(prepared, owner, &mut ch);
    S::finish(ch, result.is_ok())?;
    result.map_err(|_| AkitaError::InvalidProof)
}
