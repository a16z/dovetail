//! The same command implementations operate on each engine's concrete types.
use super::{verifier, wire, Set};
use dovetail_types::ParamSet;

const SELECTED_SET: dovetail_types::ParameterSet = Set::SET;
const PUBLIC_KEY_BYTES: usize = dovetail_types::public_key_bytes(SELECTED_SET);
const MAX_STATEMENT_BYTES: usize = dovetail_types::statement::max_statement_bytes(SELECTED_SET);

type PublicRecord = dovetail_types::PublicRecordFor<Set>;
type Statement = dovetail_types::StatementFor<Set>;
type BinaryStatement<'a> = dovetail_types::BinaryStatementFor<'a, Set>;
type StatementView<'a> = dovetail_types::StatementViewFor<'a, Set>;

#[cfg(all(test, feature = "prover"))]
mod figures;
#[cfg(feature = "prover")]
pub mod input;
#[cfg(feature = "prover")]
pub mod key_file;
#[cfg(feature = "prover")]
pub mod prove;
pub mod public;
pub mod verify;
