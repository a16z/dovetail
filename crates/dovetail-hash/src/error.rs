//! Errors. Every fallible boundary of this crate names its exact cause; no
//! boundary returns a bare boolean and none returns success for an obligation
//! it did not establish.

/// A rejected profile, witness, claim construction or proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Record count is not a power of two, or outside the admitted range.
    Records,
    /// The batch shape was rejected by the permutation reduction.
    Shape,
    /// A witness record has the wrong number of permutations, words or `mu` bytes.
    WitnessShape,
    /// A claim point has the wrong number of coordinates.
    PointLength,
    /// A bit-weight vector does not have exactly 128 entries.
    WeightCount,
    /// Two claims in one set disagree on owner or source geometry.
    ClaimGeometry,
    /// A claim set is empty, over the bound, or repeats a claim identity.
    ClaimSet,
    /// A claim returned by the chain reduction has an unexpected shape.
    OpeningShape,
    /// The proof's message count does not match the profile.
    ProofLength,
    /// A declared initial value disagrees with the reduction's target.
    TargetMismatch,
    /// The sumcheck's final claim disagrees with the declared source value.
    SourceValueMismatch,
    /// The permutation reduction rejected the proof.
    Permutation,
    /// Public inputs do not match the profile's record count.
    PublicShape,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let text = match self {
            Error::Records => "record count is not an admitted power of two",
            Error::Shape => "the permutation reduction rejected the batch shape",
            Error::WitnessShape => "witness record shape",
            Error::PointLength => "claim point coordinate count",
            Error::WeightCount => "a bit-weight vector is not 128 entries",
            Error::ClaimGeometry => "claims disagree on owner or source geometry",
            Error::ClaimSet => "empty, oversized or duplicated claim set",
            Error::OpeningShape => "unexpected claim shape from the chain reduction",
            Error::ProofLength => "proof message count",
            Error::TargetMismatch => "declared initial value disagrees with the mapped target",
            Error::SourceValueMismatch => "final sumcheck claim disagrees with the source value",
            Error::Permutation => "the permutation reduction rejected the proof",
            Error::PublicShape => "public input count does not match the profile",
        };
        f.write_str(text)
    }
}

impl std::error::Error for Error {}

/// This crate's result alias.
pub type Result<T> = core::result::Result<T, Error>;
