//! Typed admission, proving, and verification failures.
use core::fmt;

/// An unsupported protocol shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ShapeError {
    /// The record count of a chain shape is outside its range.
    ChainRecords,
    /// The schedule differs from all three admitted ML-DSA parameter triples.
    ChainParams,
}
impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ChainParams => f.write_str("unsupported ML-DSA chain schedule"),
            Self::ChainRecords => write!(
                f,
                "log_records must be in {}..={}",
                crate::chain::ChainShape::MIN_LOG_RECORDS,
                crate::chain::ChainShape::MAX_LOG_RECORDS
            ),
        }
    }
}
impl std::error::Error for ShapeError {}

/// Failure to construct a witness or complete a proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProveError {
    /// The input batch is not eight states per record.
    InputLength,
    /// A wide input batch differs from the admitted permutation count.
    PermutationInputs {
        /// Required input states across all records.
        expected: usize,
        /// Supplied input states across all records.
        actual: usize,
    },
    /// The instance point has the wrong dimension.
    InstanceLength,
    /// Prover storage exceeds address-space limits.
    Memory,
    /// A product challenge lies in a proper subfield.
    /// This is a completeness failure with probability at most 2^-64 per layer
    /// for uniform challenges. No challenge is resampled by this crate.
    SubfieldChallenge,
}
impl fmt::Display for ProveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputLength => f.write_str("input batch is not eight states per record"),
            Self::PermutationInputs { expected, actual } => {
                write!(f, "expected {expected} permutation inputs, got {actual}")
            }
            Self::InstanceLength => f.write_str("instance point length does not match log_records"),
            Self::Memory => f.write_str("prover storage exceeds address-space limits"),
            Self::SubfieldChallenge => {
                f.write_str("product challenge lies in a proper subfield (completeness failure)")
            }
        }
    }
}
impl std::error::Error for ProveError {}

/// Rejection of malformed input or an inconsistent reduction message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VerifierError {
    /// The product polynomial does not project to the incoming claim.
    KeccakProduct,
    /// A layer's terminal sumcheck identity fails.
    KeccakLayer,
    /// The closing of a chain claim over the instances of a pack fails.
    KeccakChainClosing,
    /// A point or table has an inconsistent dimension.
    Shape,
    /// A required proof message is missing.
    Truncated,
    /// Messages remain after the complete reduction.
    Trailing,
}
impl fmt::Display for VerifierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::KeccakProduct => "Keccak product projection check failed",
            Self::KeccakLayer => "Keccak layer terminal check failed",
            Self::KeccakChainClosing => "chain claim closing check failed",
            Self::Shape => "instance point or table dimension does not match the shape",
            Self::Truncated => "proof message stream is truncated",
            Self::Trailing => "proof contains trailing messages",
        })
    }
}
impl std::error::Error for VerifierError {}
