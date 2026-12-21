//! ML-DSA commitment geometry and installed opening profiles.
#![allow(
    clippy::duplicate_mod,
    reason = "each ML-DSA set specializes the same source with distinct types and compile-time dimensions"
)]
#![forbid(unsafe_code)]
// Keep catalog steps and their local definitions together.
#![allow(clippy::items_after_statements, clippy::too_many_lines)]
// Approximate conversions are acceptable for reporting catalog statistics.
#![allow(clippy::cast_precision_loss)]
#![recursion_limit = "256"]

pub mod mldsa;

const _: () = assert!(
    akita_params::DEV_PROTOCOL,
    "Dovetail's catalogs require Akita's dev protocol"
);
