//! `SampleInBall` layouts and bounded witness construction.
#[cfg(all(test, feature = "prover"))]
mod batch_tests;
pub mod layout;
#[cfg(feature = "prover")]
pub mod prover;
#[cfg(all(test, feature = "prover"))]
mod shared_research_tests;
#[cfg(feature = "prover")]
pub mod trace;

fn invalid(message: &str) -> akita_error::AkitaError {
    akita_error::AkitaError::InvalidInput(message.into())
}
