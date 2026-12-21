use super::{session_statement_of, ParameterSet, STATEMENT_ROOT_BYTES};
use crate::{FORMAT_VERSION, TRANSCRIPT_VERSION};

/// A constant of the build that a test changes in the session statement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionConstant {
    /// None: the session statement of the build, the control.
    Unchanged,
    /// The format version with its low bit flipped.
    FormatVersion,
    /// The transcript version with its low bit flipped.
    TranscriptVersion,
    /// The work schedule with one bit of its second byte flipped.
    WorkSchedule,
}

/// The session statement of a build in which one constant has another value.
#[must_use]
pub fn session_statement_with(
    changed: SessionConstant,
    set: ParameterSet,
    records: usize,
    manifest_digest: &[u8; 32],
    statement_root: &[u8; STATEMENT_ROOT_BYTES],
) -> Vec<u8> {
    let mut format_version = FORMAT_VERSION;
    let mut transcript_version = TRANSCRIPT_VERSION;
    let mut schedule = dovetail_proof::work::schedule();
    match changed {
        SessionConstant::Unchanged => {}
        SessionConstant::FormatVersion => format_version ^= 1,
        SessionConstant::TranscriptVersion => transcript_version ^= 1,
        SessionConstant::WorkSchedule => schedule[1] ^= 1,
    }
    session_statement_of(
        set,
        format_version,
        transcript_version,
        records,
        manifest_digest,
        statement_root,
        &schedule,
    )
}
