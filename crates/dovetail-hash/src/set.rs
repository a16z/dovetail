//! This file is loaded once per parameter set. Each instance has its own
//! profile and proof types, with fixed array bounds and transcript labels.

use crate::error;

pub mod claims;

/// Dense source geometry. The free maps describe ML-DSA-44 for compatibility.
/// Use [`layout::SELECTED`] for this relation.
pub mod layout {
    pub use crate::layout::*;

    /// Trusted record layout for this parameter set.
    pub const SELECTED: SourceLayout = super::super::LAYOUT;
}

pub mod profile;
pub mod query;
mod reduce;
mod relation;
#[cfg(feature = "prover")]
mod source;

#[cfg(any(test, feature = "test-hooks"))]
pub use crate::fixture;
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
mod testing;

// Only the two wide relations bind the piece slot count and draw the tail check.
const WIDE: bool = layout::SELECTED.k() != 4;

/// The source size alone cannot distinguish layouts or chain schedules.
/// Before the first draw, the hash relation binds this set-specific profile
/// label together with the layout and chain dimensions.
pub const PROFILE_ID: &[u8] = hash_label!("dense-binary-source");

pub use error::{Error, Result};
pub use profile::Profile;
pub use relation::{verify, verify_in_bound_session, Challenger, HashProof};

#[cfg(feature = "prover")]
pub use relation::{prove, prove_in_bound_session};
#[cfg(feature = "prover")]
pub use source::{record_from_prepared, PreparedSource, RecordInput, W1_BYTES};
