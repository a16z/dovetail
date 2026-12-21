//! Public entry points for each ML-DSA parameter set.

// Bind the statement, setup and protocol calls to the same concrete marker.
macro_rules! parameter_set_api {
    ($module:ident, $marker:ident) => {
        pub mod $module {
            use crate::params::{$marker, ParamSet};
            pub use crate::{
                decode_header_expecting, encode_header_for, live_draws, parameter_set_byte,
                parameter_set_from_byte, profile, public_key_bytes, signature_bytes, Error,
                FORMAT_VERSION, HEADER_BYTES, MAX_ENVELOPE_BYTES, MAX_MESSAGE_BYTES,
                MAX_PROOF_BODY_BYTES, MAX_RECORDS, MAX_TOTAL_MESSAGE_BYTES, PARAMETER_SET_BYTE_44,
                PARAMETER_SET_BYTE_65, PARAMETER_SET_BYTE_87, PARAMETER_SET_OFFSET,
                STATEMENT_MAGIC, TRANSCRIPT_VERSION,
            };

            pub const SELECTED_SET: dovetail_mldsa::ParameterSet = $marker::SET;
            pub const SELECTED: crate::bit_table::set_roster::SetRoster = $marker::ROSTER;
            pub const SELECTED_ROWS: usize = $marker::K;

            pub mod statement {
                use super::{$marker, SELECTED_SET};
                pub use crate::statement::{
                    digest_domain, max_signed_input_bytes, max_statement_bytes, record_encoded_len,
                    signed_frame, statement_encoded_len, BinaryStatementFor, PublicRecordFor,
                    StatementFor, StatementViewFor, DIGEST_DOMAIN_44, DIGEST_DOMAIN_65,
                    DIGEST_DOMAIN_87, INPUT_COUNT_BYTES, INPUT_HEADER_BYTES, INPUT_MAGIC,
                    INPUT_VERSION_AND_RESERVED, RECORD_LENGTH_PREFIX_BYTES, STATEMENT_DIGEST_BYTES,
                };

                pub type PublicRecord = PublicRecordFor<$marker>;
                pub type Statement = StatementFor<$marker>;
                pub type BinaryStatement<'a> = BinaryStatementFor<'a, $marker>;
                pub type StatementView<'a> = StatementViewFor<'a, $marker>;

                pub const PUBLIC_KEY_BYTES: usize = crate::public_key_bytes(SELECTED_SET);
                pub const MAX_STATEMENT_BYTES: usize = max_statement_bytes(SELECTED_SET);
                pub const MAX_SIGNED_INPUT_BYTES: usize = max_signed_input_bytes(SELECTED_SET);
                pub const DIGEST_DOMAIN: &[u8] = digest_domain(SELECTED_SET);
            }

            pub use statement::{
                max_statement_bytes, PublicRecord, Statement, MAX_STATEMENT_BYTES, PUBLIC_KEY_BYTES,
            };

            #[cfg(feature = "prover")]
            pub mod stored_keys {
                use super::statement::StatementView;
                use super::$marker;
                pub use crate::stored_keys::{StoredKeys, StoredKeysError};

                pub fn write<'a>(
                    statement: impl Into<StatementView<'a>>,
                    out: &mut impl std::io::Write,
                ) -> Result<usize, StoredKeysError> {
                    crate::stored_keys::write_for::<$marker>(statement.into(), out)
                }
            }

            pub mod protocol {
                pub use dovetail_types::wire::$module as wire;
                pub use wire::{PROOF_DOMAIN, PROOF_MAGIC};

                #[cfg(feature = "prover")]
                pub mod prover {
                    use super::super::{
                        statement::StatementView, stored_keys::StoredKeys, $marker, Error,
                        Statement,
                    };
                    #[cfg(test)]
                    use crate::protocol::prover::TestProve;
                    #[cfg(not(test))]
                    use dovetail_prover::Prove;
                    pub use dovetail_prover::ProverOutput;

                    pub fn prove(
                        statement: &Statement,
                        signatures: &[&[u8]],
                    ) -> Result<Vec<u8>, Error> {
                        Ok(prove_with_stored_keys(statement, signatures, None)?.proof)
                    }

                    pub fn prove_with_stored_keys<'a>(
                        statement: impl Into<StatementView<'a>>,
                        signatures: &[&[u8]],
                        stored: Option<StoredKeys<'_>>,
                    ) -> Result<ProverOutput, Error> {
                        $marker::prove_with_stored_keys(statement.into(), signatures, stored)
                    }
                }

                #[cfg(not(all(test, feature = "prover")))]
                pub use dovetail_verifier::$module as verifier;

                #[cfg(all(test, feature = "prover"))]
                pub mod verifier {
                    use super::super::{statement::StatementView, $marker, Error, Statement};
                    pub use crate::protocol::verifier::VerificationReport;
                    use crate::protocol::verifier::Verify;
                    pub use dovetail_verifier::$module::{Refusal, DOVETAIL_NOTICE, UNCHECKED};

                    pub type VerifierSetup = crate::protocol::verifier::VerifierSetupFor<$marker>;

                    pub fn verify(
                        statement: &Statement,
                        proof: &[u8],
                    ) -> Result<VerificationReport, Error> {
                        verify_admitting(statement, proof).map_err(Error::from)
                    }

                    pub fn verify_admitting<'a>(
                        statement: impl Into<StatementView<'a>>,
                        proof: &[u8],
                    ) -> Result<VerificationReport, Refusal> {
                        $marker::verify_admitting(statement.into(), proof, None)
                    }

                    pub fn verify_with_setup(
                        setup: &VerifierSetup,
                        statement: &Statement,
                        proof: &[u8],
                    ) -> Result<VerificationReport, Error> {
                        verify_admitting_with_setup(setup, statement, proof).map_err(Error::from)
                    }

                    pub fn verify_admitting_with_setup<'a>(
                        setup: &VerifierSetup,
                        statement: impl Into<StatementView<'a>>,
                        proof: &[u8],
                    ) -> Result<VerificationReport, Refusal> {
                        $marker::verify_admitting(statement.into(), proof, Some(setup))
                    }
                }

                #[cfg(feature = "prover")]
                pub use prover::{prove, prove_with_stored_keys, ProverOutput};
                pub use verifier::{
                    verify, verify_admitting, verify_admitting_with_setup, verify_with_setup,
                    Refusal, VerificationReport, VerifierSetup, UNCHECKED,
                };
            }

            #[cfg(feature = "prover")]
            pub use protocol::{prove, prove_with_stored_keys, ProverOutput};
            pub use protocol::{verify, verify_with_setup, VerificationReport, VerifierSetup};
        }
    };
}

parameter_set_api!(mldsa44, MlDsa44);
parameter_set_api!(mldsa65, MlDsa65);
parameter_set_api!(mldsa87, MlDsa87);
