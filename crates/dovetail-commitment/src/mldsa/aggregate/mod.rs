//! Candidate source geometry for the lane. Only the protocol loader
//! admits installed opening profiles.

mod config;
pub mod digits;
pub mod range_bits;
mod sizes;

pub(crate) use config::{validate_digit_source_profile, validate_small_prime_at_degree};
pub use config::{validate_one_digit_source_profile, PcsChallenge, PcsPrime, HASH_BITS_FAMILY};
pub use sizes::AggregateSize;

/// Failures before any witness allocation or aggregate setup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    /// Only the named candidate counts have geometry.
    UnsupportedCount,
    /// Checked geometry or byte arithmetic overflowed.
    Overflow,
    /// An internal candidate dimension is inconsistent.
    InvalidGeometry,
}

impl std::fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::UnsupportedCount => "unsupported ML-DSA aggregate candidate count",
            Self::Overflow => "ML-DSA candidate geometry or byte count overflows",
            Self::InvalidGeometry => "inconsistent ML-DSA candidate geometry",
        };
        f.write_str(message)
    }
}

impl std::error::Error for AdmissionError {}

#[cfg(test)]
mod tests;
