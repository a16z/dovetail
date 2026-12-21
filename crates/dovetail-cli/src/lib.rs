//! Strict public transport and ML-DSA aggregate commands.
//!
//! Every build verifies Dovetail v1 proofs. The default build also enables
//! `prover` for proving signed inputs and expanding keys.
//! `dovetail-types` defines the binary formats and transcript labels.
#![allow(
    clippy::duplicate_mod,
    reason = "each ML-DSA set specializes the same source with distinct types and compile-time dimensions"
)]
#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]

pub mod args;
#[cfg(feature = "prover")]
mod bundle;
mod error;
mod io;
mod options;
mod report;

#[path = ""]
pub mod mldsa44 {
    use dovetail_types::{wire::mldsa44 as wire, MlDsa44 as Set};
    use dovetail_verifier::mldsa44 as verifier;
    #[path = "commands.rs"]
    mod commands;
    pub use commands::*;
}

#[path = ""]
pub mod mldsa65 {
    use dovetail_types::{wire::mldsa65 as wire, MlDsa65 as Set};
    use dovetail_verifier::mldsa65 as verifier;
    #[path = "commands.rs"]
    mod commands;
    pub use commands::*;
}

#[path = ""]
pub mod mldsa87 {
    use dovetail_types::{wire::mldsa87 as wire, MlDsa87 as Set};
    use dovetail_verifier::mldsa87 as verifier;
    #[path = "commands.rs"]
    mod commands;
    pub use commands::*;
}

pub use error::CliError;

const PROOF_FORMAT: &str = "DOVETAIL-PROOF-V1";

#[cfg(test)]
fn fips204_lengths() -> [(dovetail_mldsa::ParameterSet, usize, usize, usize, usize); 3] {
    use dovetail_mldsa::ParameterSet;

    // FIPS 204 Tables 1 and 2, independent of the selected implementation.
    [
        (ParameterSet::MlDsa44, 4, 4, 18, 80, 32),
        (ParameterSet::MlDsa65, 6, 5, 20, 55, 48),
        (ParameterSet::MlDsa87, 8, 7, 20, 75, 64),
    ]
    .map(|(set, k, l, z_bits, omega, c_tilde)| {
        let key = 32 + k * 256 * 10 / 8;
        let signature = c_tilde + l * 256 * z_bits / 8 + omega + k;
        (set, k, l, key, signature)
    })
}

/// Least stack of each pool worker: what a main thread usually has, instead
/// of the 2 MiB default of a spawned thread. The whole proof and the whole
/// verification run on these workers. The size is a margin against nesting:
/// a worker that waits in a fork runs other pending work on top of its own
/// frames, and Rayon sets no bound on that. It is a margin and not a proof
/// that the stack suffices, and it does not mean that the kernels are
/// small: some jobs hold tables of several KiB as locals, and the same
/// kernels run on pools that this command line does not build. The stack is
/// reserved address space; only the pages a worker touches are resident.
const WORKER_STACK_BYTES: usize = 8 << 20;

/// The stack of each pool worker: [`WORKER_STACK_BYTES`], or the value of
/// `RUST_MIN_STACK` when that is a larger number of bytes. An explicit pool
/// stack replaces the variable for these threads, so a larger request is
/// kept here.
fn worker_stack_bytes(requested: Option<&str>) -> usize {
    requested
        .and_then(|bytes| bytes.parse().ok())
        .map_or(WORKER_STACK_BYTES, |bytes: usize| {
            bytes.max(WORKER_STACK_BYTES)
        })
}

/// The failure of a pool that could not be built with `stack` bytes per
/// worker. A stack above [`WORKER_STACK_BYTES`] comes from `RUST_MIN_STACK`
/// alone, so the failure then names the variable and the size it asked for.
/// The category stays `Resource` in both cases.
fn pool_failure(stack: usize) -> CliError {
    if stack <= WORKER_STACK_BYTES {
        return CliError::Resource;
    }
    CliError::ResearchFailure {
        classification: Box::new(CliError::Resource),
        chain: vec![
            CliError::Resource.name().to_owned(),
            format!("RUST_MIN_STACK={stack}: the pool could not be built with this worker stack"),
        ],
    }
}

// The driver dispatches the proof and verification onto the pool. Request
// foreground scheduling on those workers only, leaving the caller unchanged.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn set_worker_qos(_: usize) {
    // SAFETY: This call affects only the current pthread. The class is a
    // valid macOS QoS class and zero is a valid relative priority. If the
    // system refuses the hint, the worker retains its inherited scheduling.
    unsafe {
        let _ = libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INITIATED, 0);
    }
}

/// Keep nested Rayon kernels inside the requested pool.
///
/// `--threads N` is the number of workers of this pool.
pub(crate) fn thread_pool(threads: usize) -> Result<rayon::ThreadPool, CliError> {
    let requested = std::env::var("RUST_MIN_STACK").ok();
    let stack = worker_stack_bytes(requested.as_deref());
    let builder = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(stack);
    #[cfg(target_os = "macos")]
    let builder = builder.start_handler(set_worker_qos);
    let pool = builder.build().map_err(|_| pool_failure(stack))?;
    if pool.current_num_threads() != threads {
        return Err(CliError::Resource);
    }
    Ok(pool)
}

#[cfg(test)]
mod tests {
    use super::{worker_stack_bytes, WORKER_STACK_BYTES};

    #[test]
    fn worker_stack_is_the_larger_of_the_floor_and_a_valid_request() {
        assert_eq!(worker_stack_bytes(None), WORKER_STACK_BYTES);
        assert_eq!(worker_stack_bytes(Some("65536")), WORKER_STACK_BYTES);
        assert_eq!(worker_stack_bytes(Some("536870912")), 536_870_912);
        for invalid in ["", "8m", "-1", " 536870912"] {
            assert_eq!(worker_stack_bytes(Some(invalid)), WORKER_STACK_BYTES);
        }
    }
}
