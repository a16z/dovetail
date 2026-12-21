//! Typed errors. Untrusted bytes never panic; they produce these.

use core::fmt;

/// Crate result type.
pub type Result<T> = core::result::Result<T, Error>;

/// Errors surfaced by decoding and verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Input length does not match the parameter set's fixed size.
    InvalidLength {
        /// What was being decoded.
        what: &'static str,
        /// Expected byte length.
        expected: usize,
        /// Provided byte length.
        got: usize,
    },
    /// Bytes decode to a non-canonical encoding (range violation,
    /// non-monotone hint indices, nonzero padding, ...).
    NonCanonical(&'static str),
    /// Context string exceeds 255 bytes (FIPS 204 limit).
    ContextTooLong,
    /// The signature is well-formed but fails the verification
    /// predicate (range check or challenge-hash mismatch).
    VerificationFailed,
    /// Fixture signing exhausted the mask nonce space.
    SigningExhausted,
    /// Public matrix exceeds the shared continuation budget.
    MatrixCapacity,
    /// Challenge sampling exceeds its block budget.
    ChallengeCapacity,
    /// Batch length is outside 1..=65536.
    BatchCapacity,
    /// A record uses a parameter set different from the batch profile.
    BatchParameterMismatch,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidLength {
                what,
                expected,
                got,
            } => write!(f, "{what}: expected {expected} bytes, got {got}"),
            Error::NonCanonical(what) => write!(f, "non-canonical encoding: {what}"),
            Error::ContextTooLong => write!(f, "context exceeds 255 bytes"),
            Error::VerificationFailed => write!(f, "signature verification failed"),
            Error::SigningExhausted => f.write_str("mask nonce exhausted"),
            Error::MatrixCapacity => f.write_str("matrix capacity exceeded"),
            Error::ChallengeCapacity => f.write_str("challenge capacity exceeded"),
            Error::BatchCapacity => f.write_str("batch must contain 1..=65536 records"),
            Error::BatchParameterMismatch => f.write_str("batch parameter set mismatch"),
        }
    }
}

impl std::error::Error for Error {}
