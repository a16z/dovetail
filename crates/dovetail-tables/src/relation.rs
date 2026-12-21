//! Verifier-facing immutable ML-DSA keys, public rows and circuit descriptors.
//!
//! Preprocess a canonical native `ExpandedVerifyingKey` with `key_public` and
//! share the resulting `Arc<KeyPublic>` across rows. `KeyPublic::new` instead
//! accepts validated raw tables without canonical-key provenance. Reconstruct
//! transported rows with `row_public_from_parts` and authenticate their key,
//! seed and high bits; check the final challenge hash separately.
//!
//! The aggregate prover calls `BatchRow::write_prepared` with the native key and
//! the verified record. Call `row_from_prepared` with a `ProverKey` to build
//! a full witness row. No prover transforms or
//! witnesses live here. Mutable public rows carry no native
//! verification claim. The aggregate protocol must bind its transcript and
//! evaluation challenge and supply its own commitment/PCS soundness argument.
//! Hashing belongs to `dovetail_mldsa::public`; its byte-based μ helper hashes
//! arbitrary key bytes without decoding or validating them.

mod bounds;
pub mod descriptor;
#[cfg(feature = "prover")]
mod rows;
pub mod sampler;

pub use bounds::{no_wrap_bound, product_bound, P64, PROVEN_QUOTIENT_WINDOW};
#[cfg(feature = "prover")]
pub use rows::{key_public, row_public_from_parts, KeyPublic, RowPublic};

use dovetail_mldsa::params::RING_DEGREE;

/// A coefficient vector, without a native-verification claim.
pub type Coefficients = Vec<[i32; RING_DEGREE]>;

/// Public table identified by a validation failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Centered public matrix.
    A,
    /// Shifted public-key coefficients.
    T1Shifted,
    /// Sparse challenge.
    C,
    /// Transported high bits.
    W1Prime,
}

impl std::fmt::Display for Part {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::A => "a",
            Self::T1Shifted => "t1_shifted",
            Self::C => "c",
            Self::W1Prime => "w1_prime",
        })
    }
}

/// Failures in public statement construction and validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Native public-data parsing or hashing failed.
    Native(dovetail_mldsa::Error),
    /// Wrong polynomial count.
    Shape(Part),
    /// Coefficient outside its specified window.
    Window(Part),
    /// Unsupported batch capacity.
    BatchCapacity,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Native(e) => e.fmt(f),
            Self::Shape(p) => write!(f, "invalid {p} shape"),
            Self::Window(p) => write!(f, "{p} outside its window"),
            Self::BatchCapacity => f.write_str("unsupported batch capacity"),
        }
    }
}

impl std::error::Error for Error {}

impl From<dovetail_mldsa::Error> for Error {
    fn from(error: dovetail_mldsa::Error) -> Self {
        Self::Native(error)
    }
}

/// Result of constructing or validating a public statement.
pub type Result<T> = std::result::Result<T, Error>;
