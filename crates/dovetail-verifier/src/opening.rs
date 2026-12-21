//! Keep each catalog, its matrix job and its opening verifier on the same marker.

use akita_error::AkitaError;
use akita_types::{AkitaVerifierSetup, CommittedGroup};
use dovetail_proof::{field::PcsPrime, transcript::VerifierSession};
use dovetail_protocol::bit_test::BitTestOpenings;
use dovetail_types::ParamSet;

/// A commitment travels with the live length checked at receipt and opening.
pub type Group = (CommittedGroup<PcsPrime>, usize);

type Admitted = AkitaVerifierSetup<PcsPrime>;

pub struct OpeningInput<'a, 'proof> {
    pub g: &'a Group,
    pub v: &'a Group,
    pub claims: BitTestOpenings,
    pub channel: &'a mut VerifierSession<'proof>,
}

/// Stored profile and prepared opening for a single parameter set.
pub trait SetupTypes: ParamSet {
    type Catalog: Sync;
    type Prepared: Send + Sync;
}

pub trait OpeningVerifier: SetupTypes {
    type Job: Send;
    type Matrix;

    fn load(records: usize) -> Result<Self::Catalog, AkitaError>;
    fn records(profile: &Self::Catalog) -> usize;
    fn manifest(profile: &Self::Catalog) -> &[u8; 32];
    fn matrix_job(profile: &Self::Catalog) -> Self::Job;
    fn prepare_matrix(job: Self::Job, streaming: bool) -> Self::Matrix;
    fn admit(
        profile: &Self::Catalog,
        matrix: Self::Matrix,
    ) -> Result<Admitted, (&'static str, AkitaError)>;
    fn setup(profile: &Self::Catalog) -> Result<Admitted, AkitaError>;
    fn prepare(profile: &Self::Catalog, setup: Admitted) -> Result<Self::Prepared, AkitaError>;

    fn receive_g(
        profile: &Self::Catalog,
        channel: &mut VerifierSession<'_>,
        cells: usize,
    ) -> Result<CommittedGroup<PcsPrime>, AkitaError>;
    fn receive_v(
        profile: &Self::Catalog,
        channel: &mut VerifierSession<'_>,
        cells: usize,
    ) -> Result<CommittedGroup<PcsPrime>, AkitaError>;
    fn fresh(
        profile: &Self::Catalog,
        opening: Result<Self::Prepared, AkitaError>,
        input: OpeningInput<'_, '_>,
    ) -> Result<(), AkitaError>;
    fn retained(
        profile: &Self::Catalog,
        opening: &Self::Prepared,
        input: OpeningInput<'_, '_>,
    ) -> Result<(), AkitaError>;
}

/// Both groups commit to negated bits. Keep the claim order and sign identical
/// for the consuming, borrowing and independent-root opening APIs.
#[doc(hidden)]
#[macro_export]
macro_rules! check_opening {
    ($verify:path, $profile:expr, $opening:expr, $input:ident) => {
        $verify(
            $profile,
            $opening,
            &$input.g.0,
            $input.g.1,
            $input.claims.g_point,
            -$input.claims.g_value,
            &$input.v.0,
            $input.v.1,
            $input.claims.v_point,
            -$input.claims.v_value,
            $input.channel,
        )
    };
}

macro_rules! opening_verifier {
    ($marker:ident, $module:ident) => {
        const _: () = {
            use dovetail_commitment::mldsa::$module::protocol;
            use dovetail_proof::$module::opening;
            use dovetail_types::labels::{commit_g_label, commit_v_label};
            use dovetail_types::$marker;

            impl SetupTypes for $marker {
                type Catalog = protocol::ProofProfile;
                type Prepared = opening::PreparedOpening;
            }

            impl OpeningVerifier for $marker {
                type Job = protocol::OpeningMatrixJob;
                type Matrix = protocol::PreparedOpeningMatrix;

                fn load(records: usize) -> Result<Self::Catalog, AkitaError> {
                    Self::Catalog::load(records)
                }

                fn records(profile: &Self::Catalog) -> usize {
                    profile.records()
                }

                fn manifest(profile: &Self::Catalog) -> &[u8; 32] {
                    profile.manifest_digest()
                }

                fn matrix_job(profile: &Self::Catalog) -> Self::Job {
                    profile.verifier_matrix_job()
                }

                fn prepare_matrix(job: Self::Job, streaming: bool) -> Self::Matrix {
                    if streaming {
                        job.prepare_streaming()
                    } else {
                        job.prepare()
                    }
                }

                fn admit(
                    profile: &Self::Catalog,
                    matrix: Self::Matrix,
                ) -> Result<Admitted, (&'static str, AkitaError)> {
                    let ready = matrix
                        .setup_job(profile)
                        .run()
                        .map_err(|e| ("setup_job", e))?;
                    ready.admit(profile).map_err(|e| ("setup_admit", e))
                }

                fn setup(profile: &Self::Catalog) -> Result<Admitted, AkitaError> {
                    profile.verifier_setup()
                }

                fn prepare(
                    profile: &Self::Catalog,
                    setup: Admitted,
                ) -> Result<Self::Prepared, AkitaError> {
                    opening::prepare_opening(profile, setup)
                }

                fn receive_g(
                    profile: &Self::Catalog,
                    channel: &mut VerifierSession<'_>,
                    cells: usize,
                ) -> Result<CommittedGroup<PcsPrime>, AkitaError> {
                    opening::receive_commitment(
                        channel,
                        commit_g_label(Self::SET),
                        &profile.g_profile(),
                        cells,
                    )
                }

                fn receive_v(
                    profile: &Self::Catalog,
                    channel: &mut VerifierSession<'_>,
                    cells: usize,
                ) -> Result<CommittedGroup<PcsPrime>, AkitaError> {
                    opening::receive_commitment(
                        channel,
                        commit_v_label(Self::SET),
                        &profile.v_profile(),
                        cells,
                    )
                }

                fn fresh(
                    profile: &Self::Catalog,
                    opening: Result<Self::Prepared, AkitaError>,
                    input: OpeningInput<'_, '_>,
                ) -> Result<(), AkitaError> {
                    check_opening!(opening::verify_opening, profile, opening, input)
                }

                fn retained(
                    profile: &Self::Catalog,
                    opening: &Self::Prepared,
                    input: OpeningInput<'_, '_>,
                ) -> Result<(), AkitaError> {
                    check_opening!(opening::verify_opening_prepared, profile, opening, input)
                }
            }

            assert!(
                dovetail_types::codec::parameter_set_byte($marker::SET)
                    == protocol::MANIFEST_SET_TAG
            );
        };
    };
}

opening_verifier!(MlDsa44, mldsa44);
opening_verifier!(MlDsa65, mldsa65);
opening_verifier!(MlDsa87, mldsa87);
