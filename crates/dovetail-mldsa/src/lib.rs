//! Native FIPS 204 ML-DSA verification and bounded Dovetail witness export.
//!
//! Use [`scheme::verify`] for pure-mode verification or
//! [`hoisted::ExpandedVerifyingKey`] to cache public-key preprocessing.
//! [`bounded::BoundedVerifyingKey::prepare`] exports a read-only arithmetic
//! witness and private SHAKE traces ([`shake_trace::PrivateHashTrace`]) for the
//! Dovetail pure-mode, empty-context relation. [`bounded::PreparedBatch`] admits
//! 1..=65536 records from one parameter set. Matrix expansion allows five
//! SHAKE128 blocks per entry plus one shared continuation; challenge sampling
//! allows 1/2/2 SHAKE256 blocks for ML-DSA-44/65/87.
//!
//! Default builds are verification-only. The optional `signing` feature adds
//! key generation and signing for test and benchmark fixtures, without a
//! constant-time audit. Native acceptance and trace generation do not establish
//! aggregate proof soundness; this crate contains no aggregation protocol or
//! polynomial commitment scheme.
// Only the kernels under `ntt` and `expand::simd` may allow unsafe code.
#![deny(clippy::undocumented_unsafe_blocks)]
// Use the names and signed coefficient representation from the ML-DSA arithmetic.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]
#![allow(clippy::cast_possible_wrap)]

pub mod bounded;
pub mod error;
mod expand;
mod hash;
pub mod hint_tuple;
pub mod hoisted;
mod ntt;
mod packing;
pub mod params;
mod poly;
mod polyvec;
pub mod primitives;
pub mod public;
mod reduce;
mod rounding;
pub mod scheme;
pub mod shake_trace;
pub mod witness;
#[cfg(target_arch = "x86_64")]
mod x86_level;

pub use error::{Error, Result};
pub use params::{ParameterSet, Params};
pub use poly::Poly;
pub use polyvec::PolyVec;

#[cfg(test)]
mod fips204_kat_internals;
