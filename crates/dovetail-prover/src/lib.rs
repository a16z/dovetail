//! Dovetail aggregate proving for ML-DSA-44, ML-DSA-65 and ML-DSA-87.
//!
//! Call [`Prove::prove_with_stored_keys`] on the statement's parameter marker.
//! The driver prepares records and witnesses, proves each stage, opens the
//! commitments and encodes the proof envelope.
#![forbid(unsafe_code)]

pub mod arithmetic;
pub mod bit_test;
pub mod diagnostics;
pub mod hash;
mod hooks;
pub use hooks::NoHooks;

#[cfg(feature = "test-support")]
pub mod test_support {
    pub use super::hooks::PROJECTION_SEED_MAX_CANDIDATES;
}

pub mod input;
pub mod linear;
pub mod native;
pub mod opening;
pub mod pipeline;
pub use pipeline::{Prove, ProverOutput};
pub mod preparation;
pub mod sampler;
pub mod sampler_memory;
pub mod stored_keys;
