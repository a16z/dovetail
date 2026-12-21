use super::super::arithmetic_stage::{
    eval_sampler_w_c, finish_verify_arithmetic_for, verify_arithmetic_rounds_for,
    ArithmeticStageOutput,
};
use super::super::bit_test_stage::{linear_claims_for, verify_bit_test_for, ResidueTieInput};
use super::super::hash_stage::{verify_hash_and_bridge_for, BridgeResult, HashVerifier};
use super::super::native_sumcheck::{
    verify_native_rounds_for, verify_native_terminal_with_keys_for, ClearQuotients, KeyPass,
    NativeRoundOutput,
};
use super::super::sampler_stage::{verify_sampler_for, SamplerStageOutput};
use super::super::wire::{ProofBodyFor, ProofEnvelope, ProofSet};
use super::test_support;
use crate::bit_table::layout::{RING_COEFFICIENTS, V_SLICES};
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
use crate::protocol::{self, native_sumcheck::receive_clear_for};
use crate::statement::StatementViewFor;
use crate::Error;
use akita_error::AkitaError;
use akita_serialization::AkitaSerialize;
use akita_types::CommittedGroup;
use dovetail_mldsa_arith::quotient_bridge::ColumnWeights;
use dovetail_proof::{
    field::{Ext2, PcsPrime},
    transcript::{VerifierChannel, VerifierSession},
};
use dovetail_tables::profile::LaneProfile;
use dovetail_tables::public::RecordKeys;
#[cfg(feature = "test-hooks")]
use dovetail_verifier::OpeningInput;
use dovetail_verifier::Refusal;
use dovetail_verifier::{admit, check_transcript, key_refusal, open_session};
use dovetail_verifier::{Group, OpeningJobResult, OpeningVerifier, PreparedSetup, SetupTypes};
use std::sync::OnceLock;

// Unit tests record backend failures in the same thread-local slot as replay.
pub struct VerifierSetupFor<P: SetupTypes>(PreparedSetup<P>);

impl<P: OpeningVerifier + ProofSet> VerifierSetupFor<P> {
    pub fn new(records: usize) -> Result<Self, Error> {
        dovetail_verifier::new_setup(records, map_akita).map(Self)
    }
}

impl<P: SetupTypes> std::ops::Deref for VerifierSetupFor<P> {
    type Target = PreparedSetup<P>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Verify a typed statement with an optional setup for the same parameter set.
pub(crate) trait Verify: SetupTypes {
    const NOTICE: &'static str;
    fn verify_admitting(
        statement: StatementViewFor<'_, Self>,
        proof: &[u8],
        setup: Option<&VerifierSetupFor<Self>>,
    ) -> Result<VerificationReport, Refusal> {
        Self::verify_inner(
            statement,
            proof,
            setup,
            test_support::AdmissionOverrides::default(),
        )
    }

    #[cfg(feature = "test-hooks")]
    fn independent(
        profile: &Self::Catalog,
        kept: Option<&Self::Prepared>,
        input: OpeningInput<'_, '_>,
    ) -> Result<(), (&'static str, AkitaError)>;

    fn verify_inner(
        statement: StatementViewFor<'_, Self>,
        proof: &[u8],
        setup: Option<&VerifierSetupFor<Self>>,
        overrides: test_support::AdmissionOverrides,
    ) -> Result<VerificationReport, Refusal>;

    fn setup_slot() -> &'static std::thread::LocalKey<test_support::SetupSlot<Self>>;
}

// Concrete markers fix the const generic widths for each parameter set.
macro_rules! verifier_api {
    ($marker:ident, $module:ident) => {
        impl Verify for $marker {
            const NOTICE: &'static str = dovetail_verifier::$module::DOVETAIL_NOTICE;
            fn setup_slot() -> &'static std::thread::LocalKey<test_support::SetupSlot<Self>> {
                std::thread_local! {
                    static SLOT: test_support::SetupSlot<$marker> =
                        const { test_support::SetupSlot::new() };
                }
                &SLOT
            }

            #[cfg(feature = "test-hooks")]
            fn independent(
                profile: &Self::Catalog,
                kept: Option<&Self::Prepared>,
                input: OpeningInput<'_, '_>,
            ) -> Result<(), (&'static str, AkitaError)> {
                use dovetail_proof::$module::opening;
                let setup = match kept {
                    Some(opening) => opening.cloned_setup(),
                    None => <Self as OpeningVerifier>::setup(profile)
                        .map_err(|e| ("verifier_setup", e))?,
                };
                opening::prepare_opening_independent_root_row(profile, setup)
                    .and_then(|opening| {
                        dovetail_verifier::check_opening!(
                            opening::verify_opening_independent_root_row,
                            profile,
                            &opening,
                            input
                        )
                    })
                    .map_err(|e| ("verify_opening", e))
            }

            fn verify_inner(
                statement: StatementViewFor<'_, Self>,
                proof: &[u8],
                setup: Option<&VerifierSetupFor<Self>>,
                overrides: test_support::AdmissionOverrides,
            ) -> Result<VerificationReport, Refusal> {
                let local = if setup.is_none() {
                    Self::setup_slot().with(test_support::SetupSlot::get)
                } else {
                    None
                };
                let setup = setup.or(local.as_deref()).map(std::ops::Deref::deref);
                verify_for::<$marker, { $marker::HIGH_PLANES }, { $marker::FILLER_SLICES }>(
                    statement, proof, setup, overrides,
                )
            }
        }
    };
}

verifier_api!(MlDsa44, mldsa44);
verifier_api!(MlDsa65, mldsa65);
verifier_api!(MlDsa87, mldsa87);

/// Report emitted on successful verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerificationReport {
    notice: &'static str,
    records: usize,
}

impl VerificationReport {
    #[must_use]
    pub const fn records(&self) -> usize {
        self.records
    }

    #[must_use]
    pub const fn warning(&self) -> &'static str {
        self.notice
    }
}

fn map_akita_stage(stage: &'static str, err: AkitaError) -> Error {
    test_support::set_fail_stage(stage);
    dovetail_verifier::map_akita_stage(stage, err)
}

fn map_akita(err: AkitaError) -> Error {
    map_akita_stage("setup", err)
}

/// The result of a step that ends the verification, with the stage that
/// refused.
type StageResult = Result<(), (&'static str, Refusal)>;

dovetail_verifier::verifier_rounds!(protocol);

fn verify_for<P: HashVerifier + OpeningVerifier + Verify, const H: usize, const N: usize>(
    statement: StatementViewFor<'_, P>,
    proof: &[u8],
    kept_setup: Option<&PreparedSetup<P>>,
    overrides: test_support::AdmissionOverrides,
) -> Result<VerificationReport, Refusal>
where
    P::Linear<Ext2>: Sync,
{
    let _verify_span =
        tracing::info_span!(target: "dovetail::protocol::verifier", "dovetail.verify").entered();
    test_support::set_fail_stage("");
    #[cfg(feature = "parallel-verifier")]
    let verify_parent = tracing::Span::current();
    // Reject malformed framing and unsupported counts before setup.
    let envelope = ProofEnvelope::decode_for::<P>(proof).inspect_err(|_| {
        test_support::set_fail_stage("envelope_decode");
    })?;
    let records = statement.record_count();
    if !P::sizes().contains(&records) {
        return Err(Error::RecordCount.into());
    }

    let setup = tracing::info_span!(target: "dovetail::protocol::verifier", "dovetail.setup");
    let fresh_profile;
    let (profile, lane) = {
        let _setup = setup.enter();
        let profile = if let Some(kept) = kept_setup {
            retained_profile(kept, records)?
        } else {
            fresh_profile = P::load(records).map_err(map_akita)?;
            &fresh_profile
        };
        let lane = LaneProfile::new(P::SET, records).map_err(|_| Error::RecordCount)?;
        (profile, lane)
    };
    let session = || -> Result<_, Refusal> {
        let _setup = setup.enter();
        if let Some(at) = overrides.bad_key_at {
            // A validated statement cannot contain a short key. Exercise
            // the same key admission step before any binding checks.
            let mut keys = statement.keys();
            keys[at] = &[0; 10];
            dovetail_verifier::admit_keys(lane, &keys, &setup)?;
            panic!("admitted a malformed public key");
        }
        let (keys, mus_res, own_root) = admit(statement, lane, &setup)?;
        #[cfg(feature = "test-hooks")]
        let (bound_root, forced_mus) = overrides.binding(own_root);
        #[cfg(not(feature = "test-hooks"))]
        let bound_root = own_root;
        let (body, channel) =
            open_session::<P>(&envelope, records, &bound_root, P::manifest(profile)).map_err(
                |(stage, e)| {
                    test_support::set_fail_stage(stage);
                    e
                },
            )?;
        #[cfg(feature = "test-hooks")]
        let mus = test_support::representatives(forced_mus, mus_res)?;
        #[cfg(not(feature = "test-hooks"))]
        let mus = mus_res?;
        Ok((keys, mus, body, channel))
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
    checks.map_err(|(stage, refusal)| {
        test_support::set_fail_stage(stage);

        refusal
    })?;

    Ok(VerificationReport {
        notice: P::NOTICE,
        records,
    })
}

fn retained_profile<P: OpeningVerifier + Verify>(
    kept: &PreparedSetup<P>,
    records: usize,
) -> Result<&P::Catalog, Refusal> {
    P::setup_slot().with(test_support::SetupSlot::count_use);
    kept.profile_for(records)
        .inspect_err(|_| {
            test_support::set_fail_stage("setup_manifest");
        })
        .map_err(Into::into)
}

/// An early key pass joins in the outer scope. Otherwise run it
/// alongside the bit test and opening and return both results.
fn finish_checks<P: OpeningVerifier + Verify, const H: usize, const N: usize>(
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
    let native_mutations = protocol::native_sumcheck::snapshot_native_mutations();

    let bit_test_and_opening = || -> StageResult {
        let openings =
            verify_bit_test_for::<P, N>(&mut channel, records, &points, &targets, &residue_tie)
                .map_err(|e| {
                    (
                        test_support::bit_test_fail_stage(),
                        Refusal::Other(map_akita(e)),
                    )
                })?;

        #[cfg(feature = "test-hooks")]
        if test_support::independent_opening() {
            let input = OpeningInput {
                g: &rounds.g,
                v: &rounds.v,
                claims: openings,
                channel: &mut channel,
            };
            P::independent(profile, kept_setup.map(PreparedSetup::opening), input)
                .map_err(|(stage, e)| (stage, Refusal::Other(map_akita(e))))?;
            return channel
                .check_eof()
                .map_err(|e| ("check_eof", Refusal::Other(map_akita(e))));
        }

        dovetail_verifier::finish_opening::<P>(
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
            let run_checks = || {
                let _key_pass =
                    tracing::info_span!(target: "dovetail::protocol::verifier", parent: &parent_span, "dovetail.stage4_key_pass").entered();
                verify_native_terminal_with_keys_for::<P>(native_out, keys).map_err(key_refusal)
            };
            protocol::native_sumcheck::with_native_mutations(native_mutations, run_checks)
        },
        bit_test_and_opening,
    );
    (Some(native_key_res), bit_test_opening_res)
}
