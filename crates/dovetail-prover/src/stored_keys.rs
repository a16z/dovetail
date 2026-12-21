//! Stored expansions of a statement's keys, for the prover alone.
//!
//! [`write_for`] expands the statement's keys into a file.
//! The protocol prover reads [`StoredKeys`] and reuses an
//! expansion only when the entry matches the key bytes exactly. Otherwise
//! it expands the supplied key. The verifier derives every key from the
//! statement.

use dovetail_tables::{profile::LaneProfile, public::PublicError};
use dovetail_types::{statement::StatementViewFor, ParamSet};

pub use dovetail_tables::public::{StoredKeys, StoredKeysError};

/// Write the file of stored keys of `statement` to `out` and return the
/// number of its entries: one per distinct key, in the order of first
/// occurrence. The key bytes of the records are read and nothing else. A
/// refused key is the error, and `out` then holds an unfinished file.
pub fn write_for<P: ParamSet>(
    statement: StatementViewFor<'_, P>,
    out: &mut impl std::io::Write,
) -> Result<usize, StoredKeysError> {
    let keys = statement.keys();
    let profile = LaneProfile::new(P::SET, keys.len())
        .map_err(|_| StoredKeysError::Key(PublicError::Shape))?;
    StoredKeys::write(profile, &keys, out)
}
