//! Booleanity checks, packed projections and sum-check kernels.
//! The aggregate supplies transcript challenges and authenticates the openings.
#![deny(clippy::undocumented_unsafe_blocks)]
// Inlining field, bit and SIMD kernels lets callers specialise them, including
// for each #[target_feature] setting.
#![allow(clippy::inline_always)]

pub mod aes_expand;
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
pub(crate) mod avx2_popcount;
pub mod engine;
pub mod extension_kernels;
pub mod field;
pub mod fused;
pub mod packed_bits;
pub(crate) mod packed_plane;
#[allow(unsafe_code)]
pub mod packed_projection;
pub mod prefix;
pub mod projection;
#[allow(unsafe_code)]
pub mod simd_contract;
#[allow(unsafe_code)]
pub mod simd_field;
#[allow(unsafe_code)]
pub(crate) mod simd_hamming;
pub mod simd_integer;
#[allow(unsafe_code)]
pub mod simd_materialize;
#[allow(unsafe_code)]
pub mod simd_projection;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[allow(unsafe_code)]
pub(crate) mod sme2;
#[allow(unsafe_code)]
pub(crate) mod verifier_lookup;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_level;
