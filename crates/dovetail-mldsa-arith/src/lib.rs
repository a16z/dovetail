//! Extension field operations, per-key evaluation and quotient arithmetic
//! for the Dovetail prover and verifier.
#![deny(clippy::undocumented_unsafe_blocks)]
// Use the names and signed coefficient representation from the ML-DSA arithmetic.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]
#![allow(clippy::cast_possible_wrap)]

pub mod extension;
pub mod perkey;
pub mod quotient_bridge;
pub mod quotient_native;
pub mod quotient_weights;

#[cfg(target_arch = "x86_64")]
fn kernel_level<L>(
    variable: &str,
    forced: Option<&str>,
    strict: bool,
    select: impl Fn(Option<&str>) -> std::result::Result<L, String>,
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
