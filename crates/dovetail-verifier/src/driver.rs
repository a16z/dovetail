//! Protocol aggregate verifier for the selected ML-DSA set.
//!
//! Compiles WITHOUT `prover`, keeps ZERO expanded public keys in memory,
//! and runs on the verifier pool whatever the transcript does not order: the
//! opening's setup (`OpeningMatrixJob::prepare`, then
//! `OpeningVerifierSetupJob::run`, then `prepare_opening`) beside every
//! step from key admission to the sampler's rounds (the hash stage among
//! them, just after the first commitment); the message representatives beside the
//! statement digest; the per-key pass beside the bit test and the opening and,
//! on a pool of several workers, beside every step of the front after the
//! native sum-check replay. Every channel step stays on the calling thread
//! in the proof's order.
//!
//! The session binds a 32-byte digest of the statement header and ordered
//! rows. For each row the digest uses the hash of the full public key, the
//! little-endian message length and the message. Admission computes the hashes once
//! for both the digest and the message representatives.
//!
//! The build fixes one installed profile per record count for the selected
//! parameter set. `verify` loads and validates the profile on each call.
//! `verify_with_setup` borrows the validated profile and prepared opening
//! from [`PreparedSetup`]. Both paths check the proof header and envelope.
//! The session binds the parameter set, record count, exact manifest digest
//! and statement digest.
//!
//! Profile loading authenticates the installed catalog and prefix files.
//! Every proof undergoes the algebraic, hash, sampler, bit test and opening
//! checks. The verifier also checks zero padding in live slices, the lengths
//! and kinds of both commitments and the hash stage's draw reservations.
//! `UNCHECKED` reports outstanding analysis items for the selected set.

use crate::{
    arithmetic::{eval_sampler_w_c, finish_verify_arithmetic_for, verify_arithmetic_rounds_for},
    bit_test::verify_bit_test_for,
    hash::{verify_hash_and_bridge_for, HashVerifier},
    native::{
        admit_clear, receive_clear_words, verify_native_rounds_for,
        verify_native_terminal_with_keys_for, KeyPass,
    },
    sampler::verify_sampler_for,
    Group, OpeningInput, OpeningJobResult, OpeningVerifier, PreparedSetup, Refusal, TRACE_TARGET,
};
use akita_error::AkitaError;
use akita_serialization::AkitaSerialize;
use akita_types::CommittedGroup;
use dovetail_mldsa::ParameterSet;
use dovetail_mldsa_arith::quotient_bridge::ColumnWeights;
use dovetail_proof::{
    field::{Ext2, PcsPrime},
    transcript::{new_verifier_channel, VerifierChannel, VerifierSession},
};
use dovetail_protocol::{
    arithmetic::ArithmeticStageOutput,
    bit_test::{linear_claims_for, BitTestOpenings, ResidueTieInput},
    hash::BridgeResult,
    native::{ClearQuotients, NativeRoundOutput},
    sampler::SamplerStageOutput,
};
use dovetail_tables::profile::LaneProfile;
use dovetail_tables::public::RecordKeys;
use dovetail_types::{
    binding::session_statement,
    bit_table::layout::{RING_COEFFICIENTS, V_SLICES},
    statement::digest_from_key_hashes,
    wire::{proof_domain, ProofBodyFor, ProofEnvelope, ProofSet},
    Error, ParamSet, StatementViewFor,
};
use std::sync::OnceLock;

/// Outstanding items from the three arguments in section 7 of
/// `specs/linear-weights.md`. See `DOVETAIL_NOTICE` for
/// the scope of the full theorem.
pub const UNCHECKED: &[&str] = &[];

pub(crate) const fn notice_for(set: ParameterSet) -> &'static str {
    match set {
    ParameterSet::MlDsa44 => "Dovetail ML-DSA-44 knowledge soundness in the classical random-oracle model under the stated Akita and Module-SIS assumptions. Research implementation.",
    ParameterSet::MlDsa65 => "Dovetail ML-DSA-65 research implementation. Section 7 extends the knowledge-soundness argument under the paper's assumptions. The paper's theorem covers ML-DSA-44 only.",
    ParameterSet::MlDsa87 => "Dovetail ML-DSA-87 research implementation. Section 7 extends the knowledge-soundness argument under the paper's assumptions. The paper's theorem covers ML-DSA-44 only.",
    }
}

/// Report emitted on successful verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerificationReport {
    set: ParameterSet,
    records: usize,
}

impl VerificationReport {
    #[must_use]
    pub const fn records(&self) -> usize {
        self.records
    }

    #[must_use]
    pub const fn warning(&self) -> &'static str {
        notice_for(self.set)
    }
}

#[must_use]
pub fn map_akita_stage(stage: &'static str, err: AkitaError) -> Error {
    match (stage, err) {
        ("receive_g" | "receive_v", AkitaError::InvalidSize { expected, actual }) => {
            if actual > expected {
                Error::TrailingBytes
            } else {
                Error::Truncated
            }
        }
        (_, AkitaError::InvalidSetup(_)) => Error::ManifestUnavailable,
        _ => Error::InvalidProof,
    }
}

fn map_akita(err: AkitaError) -> Error {
    map_akita_stage("setup", err)
}

/// The result of a step that ends the verification, with the stage that
/// refused.
type StageResult = Result<(), (&'static str, Refusal)>;

/// The message representative of every record, in record order, from the
/// record's message and the hash of its key. A function of the public
/// statement alone: no transcript state enters it.
pub fn message_representatives(
    messages: &[&[u8]],
    key_hashes: &[[u8; 64]],
) -> Result<Vec<[u8; 64]>, Error> {
    if key_hashes.len() != messages.len() {
        return Err(Error::InvalidProof);
    }
    let mut representatives = vec![[0_u8; 64]; messages.len()];
    dovetail_mldsa::public::empty_context_representatives_into(
        key_hashes,
        |i| messages[i],
        &mut representatives,
    )
    .map_err(|_| Error::InvalidProof)?;
    Ok(representatives)
}

// The facade instruments its own stage calls in unit tests. Share the scoped
// join and cancellation order without passing a stage implementation to verify.
#[doc(hidden)]
#[macro_export]
macro_rules! check_transcript {
    (@setup $front:ident) => {
        (None, $front())
    };
    (@setup $front:ident, $profile:ident, $kept_setup:ident, $setup:ident, $verify_parent:ident) => {{
        /// Join setup before handling any replay refusal, but report its
        /// result only when the opening needs it. A kept setup skips the job.
        fn replay_with_setup<P: OpeningVerifier, T>(
            profile: &P::Catalog,
            kept_setup: Option<&PreparedSetup<P>>,
            setup: &tracing::Span,
            verify_parent: &tracing::Span,
            front: impl FnOnce() -> T,
        ) -> (Option<OpeningJobResult<P::Prepared>>, T) {
            if kept_setup.is_some() {
                return (None, front());
            }
            let matrix_job = P::matrix_job(profile);
            let (setup_out, front_res) = dovetail_proof::parallel::prepare_verifier_while(
                || {
                    $crate::prepare_setup::<P>(
                        rayon::current_num_threads() <= 1,
                        matrix_job,
                        profile,
                        setup,
                        verify_parent,
                    )
                },
                front,
            );
            (Some(setup_out), front_res)
        }

        replay_with_setup::<P, _>($profile, $kept_setup, &$setup, &$verify_parent, $front)
    }};
    (@early) => { false };
    (@early $scope:ident) => { rayon::current_num_threads() > 1 };
    (@run $front:ident) => { $front() };
    (@run $front:ident, $scope:ident) => { rayon::in_place_scope($front) };
    // The caller selects the schedule that its KeyPass implements. Feature
    // unification can enable parallelism here but leave facade tests serial.
    ($profile:ident, $kept_setup:ident, $records:ident, $session:ident $(, $scope:ident, $setup:ident, $verify_parent:ident)?) => {{
        // The scoped pass borrows both results while the caller continues on the
        // channel. Publish each once and start the pass only after native replay.
        let keys_cell = OnceLock::new();
        let native_cell = OnceLock::new();
        // With multiple workers the table job and its per-key tasks run in the
        // outer scope alongside the remaining transcript. On one worker a job
        // runs only at a wait, so defer the pass to the join of the bit test and opening.
        let key_pass = KeyPass::<P>::new();
        let early_key_pass = $crate::check_transcript!(@early $($scope)?);

        let front_to_eof = |$($scope: &_)?| -> Result<_, Refusal> {
            let start_key_pass = || {
                $(
                    if early_key_pass {
                        // Both are in place when the front calls this. A pass that
                        // is not started does not accept.
                        if let (Some(native_out), Some(keys)) = (native_cell.get(), keys_cell.get()) {
                            key_pass.spawn($scope, &$verify_parent, native_out, keys);
                        }
                    }
                )?
            };
            let front = || -> Result<_, Refusal> {
                let (keys, mus, body, mut channel) = $session()?;
                let keys: &RecordKeys<'_> = keys_cell.get_or_init(|| keys);

                let rounds = replay::<P, H>(
                    &mut channel,
                    &body,
                    mus,
                    $profile,
                    &native_cell,
                    start_key_pass,
                )?;
                Ok((keys, channel, rounds))
            };

            let (opening_res, front_res) = $crate::check_transcript!(
                @setup front $(, $profile, $kept_setup, $setup, $verify_parent)?
            );
            let front_out = match front_res {
                Ok(front_out) => front_out,
                Err(refusal) => {
                    // The front's refusal is the verifier's answer whatever the
                    // per-key pass would find, and the pass is not read: its tasks
                    // that have not begun return without work.
                    key_pass.cancel();
                    return Err(refusal);
                }
            };

            Ok(finish_checks::<P, H, N>(
                front_out,
                $records,
                $profile,
                $kept_setup,
                opening_res,
                early_key_pass,
            ))
        };
        let outcome = $crate::check_transcript!(@run front_to_eof $(, $scope)?);
        let (native_key_res, bit_test_opening_res) = outcome?;
        let native_key_res =
            native_key_res.unwrap_or_else(|| key_pass.finish().map_err(key_refusal));

        // Both jobs have joined. Report the native result before the bit test result.
        native_key_res.and(bit_test_opening_res)
    }};
}

// The local stage imports fix each replay at compile time. Neither the
// replay nor its intermediate outputs can issue a verification report.
#[doc(hidden)]
#[macro_export]
macro_rules! verifier_rounds {
    ($($events:ident)?) => {
        /// Outputs needed after the opening setup job joins. The scoped key pass
        /// shares the native rounds with the residue check.
        struct Rounds<'a, const H: usize> {
            native: &'a NativeRoundOutput,
            g: Group,
            v: Group,
            clear: ClearQuotients,
            bridge: BridgeResult,
            arithmetic: ArithmeticStageOutput<H>,
            sampler: SamplerStageOutput,
        }

        fn replay<'a, P: HashVerifier + OpeningVerifier, const H: usize>(
            channel: &mut VerifierSession<'_>,
            body: &ProofBodyFor<'_, P>,
            mus: Vec<[u8; 64]>,
            profile: &P::Catalog,
            native_cell: &'a OnceLock<NativeRoundOutput>,
            start_key_pass: impl FnOnce(),
        ) -> Result<Rounds<'a, H>, Refusal> {
            let records = P::records(profile);
            let expected_g_cells = P::QUOTIENT_SLICE * RING_COEFFICIENTS * records;
            let expected_v_cells = V_SLICES * RING_COEFFICIENTS * records;

            let (g_commitment, g_commitment_bytes) = receive_g::<P>(channel, profile, expected_g_cells)?;

            let bridge =
                verify_hash_and_bridge_for::<P>(channel, &body.hash, &mus, g_commitment_bytes, records)
                    .map_err(|e| map_akita_stage("hash_and_bridge", e))?;
            drop(mus);

            // Publish the checked rounds before deriving weights or receiving V.
            // The key pass reads no subsequent transcript data.
            let module_congruence = tracing::info_span!(target: "dovetail::protocol::verifier", "dovetail.stage4_module_congruence").entered();
            $($events::note_transcript_event("verifier:native-start");)?
            let native_out = verify_native_rounds_for::<P>(channel, records)
                .map_err(|e| map_akita_stage("verify_native_rounds", e))?;
            check_native_shape::<P>(&native_out, records)?;
            let native_out = native_cell.get_or_init(|| native_out);
            start_key_pass();
            let col_weights = native_out.column_weights_for::<P>();
            let v_commitment = P::receive_v(profile, channel, expected_v_cells)
                .map_err(|e| map_akita_stage("receive_v", e))?;
            $($events::note_transcript_event("verifier:commit-v");)?
            let clear = receive_clear_for::<P>(channel, records.ilog2())
                .map_err(|e| map_akita_stage("receive_clear_quotients", e))?;
            $($events::note_transcript_event("verifier:clear-quotients");)?
            drop(module_congruence);

            let (arithmetic, sampler) = verify_reductions::<P, H>(channel, records, &col_weights)?;
            Ok(Rounds {
                native: native_out,
                g: (g_commitment, expected_g_cells),
                v: (v_commitment, expected_v_cells),
                clear,
                bridge,
                arithmetic,
                sampler,
            })
        }

        fn check_native_shape<P: ParamSet>(
            native_out: &NativeRoundOutput,
            records: usize,
        ) -> Result<(), Error> {
            if native_out.r_low.len() != P::CELL_VARIABLES
                || native_out.draws.lambda.len() != P::LIVE_ROW_CELLS
                || native_out.record_weights.len() != records
            {
                return Err(Error::InvalidProof);
            }
            Ok(())
        }

        fn receive_g<P: OpeningVerifier>(
            channel: &mut VerifierSession<'_>,
            profile: &P::Catalog,
            expected_g_cells: usize,
        ) -> Result<(CommittedGroup<PcsPrime>, Vec<u8>), Error> {
            let _receive_g = tracing::info_span!(target: "dovetail::protocol::verifier", "dovetail.stage1_receive_g").entered();
            let g_commitment = P::receive_g(profile, channel, expected_g_cells)
                .map_err(|e| map_akita_stage("receive_g", e))?;
            $($events::note_transcript_event("verifier:commit-g");)?
            let mut g_commitment_bytes = Vec::new();
            g_commitment
                .serialize_compressed(&mut g_commitment_bytes)
                .map_err(|_| Error::InvalidProof)?;
            Ok((g_commitment, g_commitment_bytes))
        }

        /// Finish each key-independent terminal equation before advancing.
        fn verify_reductions<P: ParamSet, const H: usize>(
            channel: &mut VerifierSession<'_>,
            records: usize,
            col_weights: &ColumnWeights,
        ) -> Result<(ArithmeticStageOutput<H>, SamplerStageOutput), Error> {
            let pending_arithmetic = verify_arithmetic_rounds_for::<P, H>(channel, records, col_weights)
                .map_err(|e| map_akita_stage("verify_arithmetic_rounds", e))?;
            if pending_arithmetic.output.r_i.len() != 8
                || pending_arithmetic.output.r_j.len() != P::BLOCK_VARIABLES
                || pending_arithmetic.output.r_t.len() != records.ilog2() as usize
                || pending_arithmetic.output.f2_leaves.len() != P::HIGH_PLANES
                || pending_arithmetic.output.rho.len() != records.ilog2() as usize
            {
                return Err(Error::InvalidProof);
            }
            finish_verify_arithmetic_for::<P, H>(&pending_arithmetic, col_weights)
                .map_err(|e| map_akita_stage("finish_verify_arithmetic", e))?;
            let pending_sampler = verify_sampler_for::<P>(
                channel,
                records,
                &pending_arithmetic.output.rho,
                pending_arithmetic.output.s_c,
            )
            .map_err(|e| map_akita_stage("verify_sampler", e))?;
            if pending_sampler.output.r_s_tau.len() != P::SAMPLER_SLOT_BITS
                || pending_sampler.output.r_s_t.len() != records.ilog2() as usize
                || pending_sampler.output.r_e.len() != 6
                || pending_sampler.output.r_a.len() != 8
                || pending_sampler.output.r_t.len() != records.ilog2() as usize
            {
                return Err(Error::InvalidProof);
            }
            let w_c_eval = eval_sampler_w_c(
                col_weights,
                &pending_arithmetic.output.rho,
                &pending_arithmetic.output.rho_r,
                &pending_sampler.output.r_a,
                &pending_sampler.output.r_t,
            );
            let sam_out = pending_sampler
                .finish(w_c_eval)
                .map_err(|e| map_akita_stage("finish_verify_sampler", e))?;
            Ok((pending_arithmetic.output, sam_out))
        }
    };
}

verifier_rounds!();

pub(super) fn verify_for<P: HashVerifier + OpeningVerifier, const H: usize, const N: usize>(
    statement: StatementViewFor<'_, P>,
    proof: &[u8],
    kept_setup: Option<&PreparedSetup<P>>,
) -> Result<VerificationReport, Refusal>
where
    P::Linear<Ext2>: Sync,
{
    let _verify_span = tracing::info_span!(target: TRACE_TARGET, "dovetail.verify").entered();
    #[cfg(feature = "parallel-verifier")]
    let verify_parent = tracing::Span::current();
    // Reject malformed framing and unsupported counts before setup.
    let envelope = ProofEnvelope::decode_for::<P>(proof)?;
    let records = statement.record_count();
    if !P::sizes().contains(&records) {
        return Err(Error::RecordCount.into());
    }

    let setup = tracing::info_span!(target: TRACE_TARGET, "dovetail.setup");
    let fresh_profile;
    let (profile, lane) = {
        let _setup = setup.enter();
        let profile = if let Some(kept) = kept_setup {
            kept.profile_for(records)?
        } else {
            fresh_profile = P::load(records).map_err(map_akita)?;
            &fresh_profile
        };
        let lane = LaneProfile::new(P::SET, records).map_err(|_| Error::RecordCount)?;
        (profile, lane)
    };
    let session = || -> Result<_, Refusal> {
        let _setup = setup.enter();
        let (keys, mus, root) = admit(statement, lane, &setup)?;
        let (body, channel) = open_session::<P>(&envelope, records, &root, P::manifest(profile))
            .map_err(|(_, error)| error)?;
        Ok((keys, mus?, body, channel))
    };

    #[cfg(feature = "parallel-verifier")]
    let checks = check_transcript!(
        profile,
        kept_setup,
        records,
        session,
        scope,
        setup,
        verify_parent
    );
    #[cfg(not(feature = "parallel-verifier"))]
    let checks = check_transcript!(profile, kept_setup, records, session);
    checks.map_err(|(_, refusal)| refusal)?;

    Ok(VerificationReport {
        set: P::SET,
        records,
    })
}

#[must_use]
pub fn key_refusal(is_key: bool) -> (&'static str, Refusal) {
    if is_key {
        ("verify_native_keys", Refusal::Key)
    } else {
        (
            "verify_native_terminal",
            Refusal::Other(Error::InvalidProof),
        )
    }
}

type RepresentativeResult = Result<Vec<[u8; 64]>, Error>;

/// Admit the full public keys in record order before checking the binding.
pub fn admit_keys<'a>(
    lane: LaneProfile,
    key_slices: &[&'a [u8]],
    setup: &tracing::Span,
) -> Result<RecordKeys<'a>, Refusal> {
    let _k =
        tracing::info_span!(target: TRACE_TARGET, parent: setup, "dovetail.setup.keys").entered();
    RecordKeys::for_verifier(lane, key_slices).map_err(|_| Refusal::Key)
}

/// Key admission takes precedence over binding. Keep the representative
/// result pending until binding, body decoding and channel creation succeed.
pub fn admit<'a, P: ParamSet>(
    statement: StatementViewFor<'a, P>,
    lane: LaneProfile,
    setup: &tracing::Span,
) -> Result<(RecordKeys<'a>, RepresentativeResult, [u8; 32]), Refusal> {
    let (key_slices, messages) = statement.row_slices();
    let keys = admit_keys(lane, &key_slices, setup)?;
    let hashes = keys.tables().key_hashes().ok_or(Error::InvalidProof)?;
    if hashes.len() != statement.record_count()
        || hashes.len() != messages.len()
        || lane.descriptor().parameter_set() != P::SET
    {
        return Err(Error::InvalidProof.into());
    }
    let (mus, root) = dovetail_proof::parallel::prepare_verifier_while(
        || {
            let _rep = tracing::info_span!(target: TRACE_TARGET, parent: setup, "dovetail.verify.representatives").entered();
            message_representatives(&messages, hashes)
        },
        || {
            let _r = tracing::info_span!(target: TRACE_TARGET, parent: setup, "dovetail.setup.statement.root").entered();
            digest_from_key_hashes::<P>(hashes, &messages)
        },
    );
    Ok((keys, mus, root))
}

pub fn open_session<'a, P: ProofSet>(
    envelope: &ProofEnvelope<'a>,
    records: usize,
    bound_root: &[u8; 32],
    manifest: &[u8; 32],
) -> Result<(ProofBodyFor<'a, P>, VerifierChannel<'a>), (&'static str, Error)> {
    envelope
        .check_binding(records, bound_root, manifest)
        .map_err(|e| ("envelope_bind", e))?;
    let body = envelope.decode_body_unbound::<P>().map_err(|e| ("", e))?;
    let channel = new_verifier_channel(
        proof_domain(P::SET),
        &session_statement(P::SET, records, manifest, bound_root),
        body.native,
    )
    .map_err(|e| ("setup", map_akita(e)))?;
    Ok((body, channel))
}

fn receive_clear_for<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    log_records: u32,
) -> Result<ClearQuotients, AkitaError> {
    let words = receive_clear_words::<P>(channel, log_records)?;
    admit_clear(channel, log_records, &words)
}

pub fn finish_opening<P: OpeningVerifier>(
    mut channel: VerifierChannel<'_>,
    profile: &P::Catalog,
    kept_setup: Option<&PreparedSetup<P>>,
    opening_res: Option<OpeningJobResult<P::Prepared>>,
    g: &Group,
    v: &Group,
    claims: BitTestOpenings,
) -> StageResult {
    let map_ref = |e: AkitaError| Refusal::Other(map_akita(e));
    let input = OpeningInput {
        g,
        v,
        claims,
        channel: &mut channel,
    };
    crate::verify_opening::<P>(profile, kept_setup, opening_res, input)
        .map_err(|(stage, e)| (stage, map_ref(e)))?;
    channel.check_eof().map_err(|e| ("check_eof", map_ref(e)))?;
    Ok(())
}

/// An early key pass joins in the outer scope. Otherwise run it
/// alongside the bit test and opening and return both results.
fn finish_checks<P: OpeningVerifier, const H: usize, const N: usize>(
    front_out: (&RecordKeys<'_>, VerifierChannel<'_>, Rounds<'_, H>),
    records: usize,
    profile: &P::Catalog,
    kept_setup: Option<&PreparedSetup<P>>,
    opening_res: Option<OpeningJobResult<P::Prepared>>,
    early_key_pass: bool,
) -> (Option<StageResult>, StageResult)
where
    P::Linear<Ext2>: Sync,
{
    let (keys, mut channel, rounds) = front_out;
    let native_out = rounds.native;
    let (points, targets) =
        linear_claims_for::<P, H>(rounds.arithmetic, rounds.sampler, rounds.bridge);
    let residue_tie = ResidueTieInput {
        record_weights: &native_out.record_weights,
        target: native_out.target,
        clear: rounds.clear,
    };

    let parent_span = tracing::Span::current();
    let bit_test_and_opening = || -> StageResult {
        let openings =
            verify_bit_test_for::<P, N>(&mut channel, records, &points, &targets, &residue_tie)
                .map_err(|e| ("verify_bit_test", Refusal::Other(map_akita(e))))?;

        finish_opening::<P>(
            channel,
            profile,
            kept_setup,
            opening_res,
            &rounds.g,
            &rounds.v,
            openings,
        )
    };

    if early_key_pass {
        return (None, bit_test_and_opening());
    }
    let (native_key_res, bit_test_opening_res) = dovetail_proof::parallel::prepare_verifier_while(
        || -> StageResult {
            let _key_pass = tracing::info_span!(
                target: TRACE_TARGET,
                parent: &parent_span,
                "dovetail.stage4_key_pass"
            )
            .entered();
            verify_native_terminal_with_keys_for::<P>(native_out, keys).map_err(key_refusal)
        },
        bit_test_and_opening,
    );
    (Some(native_key_res), bit_test_opening_res)
}
