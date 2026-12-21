//! Aggregate verification and retained setup for Dovetail v1.
#![forbid(unsafe_code)]

// The facade's instrumented tests replay individual stages. Applications
// should use the per-set verification entry points.
#[doc(hidden)]
pub mod arithmetic;
pub mod bit_test;
mod driver;
pub mod hash;
pub mod native;
mod opening;
#[doc(hidden)]
pub mod sampler;

use akita_error::AkitaError;
use dovetail_types::{wire::ProofSet, Error, MlDsa44, MlDsa65, MlDsa87};
pub use driver::{
    admit, admit_keys, finish_opening, key_refusal, map_akita_stage, message_representatives,
    open_session, VerificationReport, UNCHECKED,
};
pub use opening::{Group, OpeningInput, OpeningVerifier, SetupTypes};

// Preserve the original module target for existing tracing filters.
const TRACE_TARGET: &str = "dovetail::protocol::verifier";

/// Refusal distinguishing a public-key admission/expansion failure (`Refusal::Key`)
/// from every other verification error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    Key,
    Other(Error),
}

impl From<Error> for Refusal {
    fn from(error: Error) -> Self {
        Self::Other(error)
    }
}

impl From<Refusal> for Error {
    fn from(refusal: Refusal) -> Self {
        match refusal {
            Refusal::Key => Self::InvalidProof,
            Refusal::Other(error) => error,
        }
    }
}

/// A validated profile and its prepared opening for one record count.
/// The caller chooses the count from the public statement. Setup uses only
/// public profile data and can be shared across concurrent verifications.
pub struct PreparedSetup<P: SetupTypes> {
    profile: P::Catalog,
    opening: P::Prepared,
}

/// Build a retained setup. The caller maps backend errors so it can record
/// setup failures at the same point as failures during transcript replay.
pub fn new_setup<P: OpeningVerifier + ProofSet>(
    records: usize,
    map_akita: fn(AkitaError) -> Error,
) -> Result<PreparedSetup<P>, Error> {
    if !P::supports_records(records) {
        return Err(Error::RecordCount);
    }
    let profile = P::load(records).map_err(map_akita)?;
    let matrix = {
        let _m =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.setup.opening_matrix").entered();
        P::prepare_matrix(P::matrix_job(&profile), false)
    };
    let admitted = {
        let _s = tracing::info_span!(target: TRACE_TARGET, "dovetail.setup.opening").entered();
        P::admit(&profile, matrix).map_err(|(_, e)| map_akita(e))?
    };
    let opening = P::prepare(&profile, admitted).map_err(map_akita)?;
    Ok(PreparedSetup { profile, opening })
}

impl<P: OpeningVerifier + ProofSet> PreparedSetup<P> {
    /// Validate the installed profile for `records` and prepare its opening.
    pub fn new(records: usize) -> Result<Self, Error> {
        new_setup(records, |err| match err {
            AkitaError::InvalidSetup(_) => Error::ManifestUnavailable,
            _ => Error::InvalidProof,
        })
    }
}

impl<P: OpeningVerifier> PreparedSetup<P> {
    // Only new_setup installs a profile. The count uniquely selects it for
    // this set. The session checks its digest against the proof.
    pub fn profile_for(&self, records: usize) -> Result<&P::Catalog, Error> {
        if P::records(&self.profile) != records {
            return Err(Error::ManifestUnavailable);
        }
        Ok(&self.profile)
    }
}

impl<P: SetupTypes> PreparedSetup<P> {
    #[must_use]
    pub const fn profile(&self) -> &P::Catalog {
        &self.profile
    }

    #[must_use]
    pub fn opening(&self) -> &P::Prepared {
        &self.opening
    }
}

// Concrete markers keep the catalog accessors const and preserve each
// opening engine's byte accounting type.
macro_rules! verifier_api {
    ($marker:ident, $module:ident) => {
        pub mod $module {
            use super::{$marker, Error};
            pub use super::{Refusal, VerificationReport, UNCHECKED};
            use dovetail_types::{ParamSet, StatementFor, StatementViewFor};

            pub type VerifierSetup = super::PreparedSetup<$marker>;
            pub const DOVETAIL_NOTICE: &str = super::driver::notice_for($marker::SET);

            pub fn verify(
                statement: &StatementFor<$marker>,
                proof: &[u8],
            ) -> Result<VerificationReport, Error> {
                verify_admitting(statement, proof).map_err(Error::from)
            }

            pub fn verify_admitting<'a>(
                statement: impl Into<StatementViewFor<'a, $marker>>,
                proof: &[u8],
            ) -> Result<VerificationReport, Refusal> {
                super::driver::verify_for::<
                    $marker,
                    { $marker::HIGH_PLANES },
                    { $marker::FILLER_SLICES },
                >(statement.into(), proof, None)
            }

            pub fn verify_with_setup(
                setup: &VerifierSetup,
                statement: &StatementFor<$marker>,
                proof: &[u8],
            ) -> Result<VerificationReport, Error> {
                verify_admitting_with_setup(setup, statement, proof).map_err(Error::from)
            }

            pub fn verify_admitting_with_setup<'a>(
                setup: &VerifierSetup,
                statement: impl Into<StatementViewFor<'a, $marker>>,
                proof: &[u8],
            ) -> Result<VerificationReport, Refusal> {
                super::driver::verify_for::<
                    $marker,
                    { $marker::HIGH_PLANES },
                    { $marker::FILLER_SLICES },
                >(statement.into(), proof, Some(setup))
            }
        }

        impl PreparedSetup<$marker> {
            /// The record count of the validated profile.
            #[must_use]
            pub const fn records(&self) -> usize {
                self.profile.records()
            }

            /// The manifest digest of the profile this setup was built for.
            #[must_use]
            pub const fn manifest_digest(&self) -> &[u8; 32] {
                self.profile.manifest_digest()
            }

            /// The matrix entries this setup holds in memory, in bytes.
            #[must_use]
            pub fn held_matrix_bytes(&self) -> dovetail_proof::$module::opening::HeldMatrixBytes {
                self.opening.held_matrix_bytes()
            }
        }
    };
}

verifier_api!(MlDsa44, mldsa44);
verifier_api!(MlDsa65, mldsa65);
verifier_api!(MlDsa87, mldsa87);

/// What the pool job of the opening's setup hands to the opening: the
/// prepared opening verifier or its refusal, or the stage and the refusal of
/// the setup step that failed before it.
pub type OpeningJobResult<T> = Result<Result<T, AkitaError>, (&'static str, AkitaError)>;

/// Run the matrix job alongside replay. Only the worker knows whether it
/// needs streaming preparation for a single-thread pool.
pub fn prepare_setup<P: OpeningVerifier>(
    streaming: bool,
    matrix_job: P::Job,
    profile: &P::Catalog,
    setup: &tracing::Span,
    parent: &tracing::Span,
) -> OpeningJobResult<P::Prepared> {
    let prepared = {
        let _m = tracing::info_span!(
            target: TRACE_TARGET,
            parent: setup,
            "dovetail.setup.opening_matrix"
        )
        .entered();
        P::prepare_matrix(matrix_job, streaming)
    };
    let admitted = {
        let _s = tracing::info_span!(
            target: TRACE_TARGET,
            parent: parent,
            "dovetail.setup.opening"
        )
        .entered();
        P::admit(profile, prepared)
    };
    admitted.map(|verifier_setup| {
        let _prepare = tracing::info_span!(
            target: TRACE_TARGET,
            parent: parent,
            "dovetail.setup.prepare_opening"
        )
        .entered();
        P::prepare(profile, verifier_setup)
    })
}

/// Check both commitments on the live session. The caller checks EOF after
/// this succeeds and reports the first failing stage.
pub fn verify_opening<P: OpeningVerifier>(
    profile: &P::Catalog,
    kept_setup: Option<&PreparedSetup<P>>,
    opening_res: Option<OpeningJobResult<P::Prepared>>,
    input: OpeningInput<'_, '_>,
) -> Result<(), (&'static str, AkitaError)> {
    if let Some(kept) = kept_setup {
        let _opening =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.stage8_opening").entered();
        P::retained(profile, &kept.opening, input)
    } else {
        // A preparation error is consumed by verify_opening only after it
        // checks both live prefixes. Job and admission errors precede those checks.
        let opening = if let Some(res) = opening_res {
            res?
        } else {
            let verifier_setup = {
                let _s =
                    tracing::info_span!(target: TRACE_TARGET, "dovetail.setup.opening").entered();
                P::setup(profile).map_err(|e| ("verifier_setup", e))?
            };
            P::prepare(profile, verifier_setup)
        };
        let _opening =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.stage8_opening").entered();
        P::fresh(profile, opening, input)
    }
    .map_err(|e| ("verify_opening", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpadded_stages_reject_bad_dimensions_before_touching_the_transcript() {
        use dovetail_mldsa_arith::{extension::Ext6, quotient_bridge::ColumnWeights};
        use dovetail_proof::transcript::{new_verifier_channel, FieldChannel};
        use dovetail_types::{ParamSet, MAX_RECORDS};
        use jolt_field::Zero;

        let channel = || new_verifier_channel(b"stage-dimensions", &[], &[]).unwrap();
        let mut verifier = channel();
        let weights =
            ColumnWeights::new(&vec![Ext6::ONE; MlDsa44::CELLS_PER_RECORD], [Ext6::ONE; 2]);
        let short = ColumnWeights::new(&[Ext6::ONE; 256], [Ext6::ONE; 2]);
        let oversized = MAX_RECORDS * 2;
        for (records, columns) in [
            (0, &weights),
            (3, &weights),
            (oversized, &weights),
            (256, &short),
        ] {
            assert!(matches!(
                arithmetic::draw_record_point::<MlDsa44>(&mut verifier, records, columns),
                Err(AkitaError::InvalidProof)
            ));
        }
        // Use a matching point length for invalid nonzero counts so the
        // length check alone cannot mask a missing count check.
        for (records, len) in [
            (0, 0),
            (3, 1),
            (oversized, oversized.ilog2() as usize),
            (256, 0),
        ] {
            let rho = vec![dovetail_proof::field::Ext2::zero(); len];
            assert!(matches!(
                sampler::draw_read_points::<MlDsa44>(&mut verifier, records, &rho),
                Err(AkitaError::InvalidProof)
            ));
        }
        assert_eq!(
            verifier.challenge_bytes::<16>().unwrap(),
            channel().challenge_bytes::<16>().unwrap()
        );
    }

    #[test]
    fn retained_profile_is_bound_to_its_installed_count() {
        let setup = new_setup::<MlDsa44>(256, |_| Error::ManifestUnavailable).unwrap();
        assert_eq!(setup.profile_for(256).unwrap().records(), 256);
        assert_eq!(
            setup.profile_for(1024).err(),
            Some(Error::ManifestUnavailable)
        );
    }
}
