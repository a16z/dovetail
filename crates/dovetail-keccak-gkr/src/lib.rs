// Adapted from leanEthereum/leanVM at 5bd58de3, with changes through dd51f0f5.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Batched `Keccak-f[1600]` chain reduction over GF(2^128).
//!
//! [`chain`] reduces "every record's committed states follow the selected chained permutations"
//! to evaluation claims on tables the caller holds. It proves the rounds and that each
//! absorbed block is the difference of two states; what a block contains (SHAKE padding,
//! message encoding) is settled by the caller's discharge of the claims on the blocks.
//!
//! # Transcript and security
//!
//! Bind the commitment and the public statement before sampling the instance point. A point
//! supplied from outside must still be uniform and sampled after commitment; bind it to the
//! challenger before calling the prover or [`chain::verify_chain`]. Both bind a domain label
//! and the shape before their first message, and the verifier rejects trailing messages
//! itself. The [`Challenger`] must sample uniformly given all prior observations and encode
//! observations injectively with domain separation.
//!
//! This crate states no soundness figure. The error of the reduction, the work a caller's
//! schedule attaches to the classes of [`Draw`], the error of the commitment and the
//! authentication of every returned claim are the caller's to account for.
//!
//! The `prover` feature enables witness generation, Rayon and tracing; without it the crate
//! is the serial verifier. `test-hooks` exposes the deterministic test challenger and the
//! reference chain, which are not production components. Tests enable `prover` through a
//! dev-dependency to retain kernel coverage.
#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names, clippy::missing_errors_doc)]
#![deny(missing_docs)]

#[cfg(all(feature = "test-hooks", not(any(test, debug_assertions))))]
compile_error!("test-hooks is test-only. Use cargo test --profile ci for optimized tests.");

// Scope forced inlining to arithmetic kernels and their index/storage helpers.
// Preserve measured scheduling and specialization; reassess attributes with benchmarks.
#[cfg(feature = "prover")]
#[allow(clippy::inline_always)]
mod basis;
pub mod chain;
mod error;
#[allow(clippy::inline_always)]
mod keccak;
#[cfg(feature = "prover")]
#[allow(unsafe_code)] // Compile-time selected SIMD kernels.
#[allow(clippy::inline_always)]
mod kernels;
#[cfg(feature = "prover")]
mod open;
#[cfg(feature = "prover")]
#[allow(unsafe_code)] // Pointer wrapper requires bounded, disjoint writes.
mod parallel;
#[cfg(feature = "prover")]
#[allow(clippy::inline_always, dead_code)]
mod power;
mod primitives;
#[cfg(feature = "prover")]
mod protocol;
#[cfg(feature = "prover")]
#[allow(unsafe_code)] // SIMD accumulation and disjoint table writes.
#[allow(clippy::inline_always)]
mod prover;
#[cfg(feature = "prover")]
#[allow(clippy::inline_always)]
mod rmfe;
mod transcript;
mod verify;
#[cfg(feature = "prover")]
#[allow(unsafe_code)] // SIMD transposes.
#[allow(clippy::inline_always)]
mod witness;

pub use error::{ProveError, ShapeError, VerifierError};
#[cfg(feature = "prover")]
pub use primitives::field::Unreduced;
pub use primitives::field::F;
#[cfg(feature = "test-hooks")]
pub use transcript::test_challenger::TestChallenger;
pub use transcript::{Challenger, Draw};
#[cfg(feature = "test-hooks")]
pub use verify::test_instance_weights;
#[cfg(feature = "prover")]
pub use witness::transpose64;

// Either dispatcher needs runtime selection unless both wide kernels are enabled.
#[cfg(all(
    feature = "prover",
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))
))]
fn kernel_level<L>(
    variable: &str,
    forced: Option<&str>,
    strict: bool,
    select: impl Fn(Option<&str>) -> Result<L, String>,
    portable: L,
) -> L {
    // Tests supply names directly without changing the process environment.
    let value = forced
        .map(std::ffi::OsString::from)
        .or_else(|| std::env::var_os(variable));
    let name = value.as_deref().map(std::ffi::OsStr::to_string_lossy);
    match select(name.as_deref()) {
        Ok(level) => level,
        Err(error) if strict => panic!("{error}"),
        Err(_) => select(None).unwrap_or(portable),
    }
}

#[cfg(all(test, feature = "prover"))]
mod tests;

#[cfg(test)]
mod field_vectors;

/// Checked x86 population counts used by the parity bridge.
#[cfg(all(
    feature = "lift-counts",
    target_arch = "x86_64",
    not(any(target_feature = "popcnt", target_feature = "avx512vpopcntdq")),
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))
))]
#[allow(unsafe_code)]
pub mod x86_counts;

/// Checked macOS Apple Silicon SME2 population counts used by the parity bridge.
#[cfg(all(
    feature = "lift-counts",
    target_arch = "aarch64",
    target_os = "macos",
    target_endian = "little"
))]
#[allow(unsafe_code)]
pub mod sme2_counts;
