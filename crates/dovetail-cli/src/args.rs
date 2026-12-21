//! Minimal strict argument parsing; paths remain native OS strings.

use std::ffi::OsString;
use std::path::PathBuf;

#[cfg(feature = "prover")]
use crate::options::ProveArgs;
use crate::options::PublicEncoding;
use crate::options::VerifyArgs;
#[cfg(feature = "prover")]
use crate::options::{ExpandKeysArgs, KeySource};
use crate::CliError;

pub const USAGE: &str = "dovetail [--parameter-set 44|65|87] verify --proof FILE --public FILE --records N
    [--public-encoding binary|json] [--threads N] [--setup-timing counted|apart]
dovetail [--parameter-set 44|65|87] prove --input FILE --records N --out NEW_DIRECTORY
    [--threads N] [--key-file FILE]
dovetail [--parameter-set 44|65|87] expand-keys --public FILE|--input FILE --out NEW_FILE [--threads N]

The expected parameter set defaults to ML-DSA-44.
Public encoding defaults to binary. JSON is transport only.
Use --records with one of 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 or 65536.
Parallel commands default to the available CPU count, up to 1024 workers.
Use --threads N to set the worker count. Serial commands use one worker.
Parallel proving and key expansion require parallel. Parallel verification
requires parallel-verifier (also included by parallel).
prove and expand-keys require prover, enabled by default.
expand-keys writes the expansions of the distinct keys of a binary public
statement, or of the statement of a signed input, for the prover alone.
prove --key-file reads the expansion of a key from that file when the
entry at the key's place holds exactly the key's bytes and expands the key
otherwise; the proof is the proof without the file. verify reads no such
file.
verify --setup-timing counted, the default, builds the opening's setup
inside the verifier, so verify_seconds counts it: the time of a cold
verification. --setup-timing apart builds it before the verify timer starts
and writes no verify_seconds: it reports setup_seconds, the bytes the setup
holds, verify_seconds_setup_kept (the verification without the setup) and
setup_then_verify_seconds (their sum).";

/// The feature required by both prover commands.
pub const PROVE_FEATURES: &str = "prover";

/// Commands of the executable. `Verify` is parsed in every build, `Prove`
/// and `ExpandKeys` in a build with `prover`. A build that lacks the
/// features of a parsed command answers it with
/// [`CliError::missing_features`].
#[derive(Debug)]
pub enum Command {
    Help,
    Verify(VerifyArgs),
    #[cfg(feature = "prover")]
    Prove(ProveArgs),
    #[cfg(feature = "prover")]
    ExpandKeys(ExpandKeysArgs),
}

/// Select a trusted set once, before any command reads a file.
pub fn invocation(
    args: impl IntoIterator<Item = OsString>,
) -> Result<(dovetail_mldsa::ParameterSet, Command), CliError> {
    use dovetail_mldsa::ParameterSet;
    let mut args = args.into_iter().peekable();
    let set = if args.next_if(|arg| arg == "--parameter-set").is_some() {
        match args.next().as_deref().and_then(std::ffi::OsStr::to_str) {
            Some("44") => ParameterSet::MlDsa44,
            Some("65") => ParameterSet::MlDsa65,
            Some("87") => ParameterSet::MlDsa87,
            _ => return Err(CliError::Usage),
        }
    } else {
        ParameterSet::MlDsa44
    };
    Ok((set, parse(args)?))
}

/// Parse arguments after the executable name, rejecting duplicates and extras.
pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Command, CliError> {
    let mut args = args.into_iter();
    let command = args.next().ok_or(CliError::Usage)?;
    match command.to_str() {
        Some("--help" | "-h") if args.next().is_none() => Ok(Command::Help),
        Some("prove") => parse_prove(args),
        Some("expand-keys") => parse_expand_keys(args),
        Some("verify") => parse_verify(args).map(Command::Verify),
        _ => Err(CliError::Usage),
    }
}

fn parse_verify(mut args: impl Iterator<Item = OsString>) -> Result<VerifyArgs, CliError> {
    let mut proof = None;
    let mut public = None;
    let mut records = None;
    let mut encoding = None;
    let mut threads = None;
    let mut setup_apart = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(CliError::Usage)?;
        match flag.to_str() {
            Some("--proof") if proof.is_none() => proof = Some(PathBuf::from(value)),
            Some("--setup-timing") if setup_apart.is_none() => {
                setup_apart = Some(match value.to_str() {
                    Some("counted") => false,
                    Some("apart") => true,
                    _ => return Err(CliError::Usage),
                });
            }
            Some("--threads") if threads.is_none() => {
                threads = Some(thread_count(&value, cfg!(feature = "parallel-verifier"))?);
            }
            Some("--public") if public.is_none() => public = Some(PathBuf::from(value)),
            Some("--records") if records.is_none() => {
                let text = value.to_str().ok_or(CliError::Usage)?;
                if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
                    return Err(CliError::Usage);
                }
                let count = text
                    .parse::<usize>()
                    .map_err(|_| CliError::UnsupportedProfile)?;
                if !dovetail_commitment::mldsa::aggregate::AggregateSize::RECORD_COUNTS
                    .contains(&count)
                {
                    return Err(CliError::UnsupportedProfile);
                }
                records = Some(count);
            }
            Some("--public-encoding") if encoding.is_none() => {
                encoding = Some(match value.to_str() {
                    Some("binary") => PublicEncoding::Binary,
                    Some("json") => PublicEncoding::Json,
                    _ => return Err(CliError::Usage),
                });
            }
            _ => return Err(CliError::Usage),
        }
    }
    VerifyArgs::new(
        proof.ok_or(CliError::Usage)?,
        public.ok_or(CliError::Usage)?,
        records.ok_or(CliError::Usage)?,
        encoding.unwrap_or(PublicEncoding::Binary),
    )?
    .with_threads(threads.unwrap_or_else(|| default_threads(cfg!(feature = "parallel-verifier"))))?
    .with_setup_apart(setup_apart.unwrap_or(false))
}

/// A build without `prover` has no prover arguments to parse: the word is
/// answered with a usage error that names the features of `prove`.
#[cfg(not(feature = "prover"))]
fn parse_prove(_args: impl Iterator<Item = OsString>) -> Result<Command, CliError> {
    Err(CliError::missing_features("prove", PROVE_FEATURES))
}

#[cfg(feature = "prover")]
fn parse_prove(mut args: impl Iterator<Item = OsString>) -> Result<Command, CliError> {
    let mut input = None;
    let mut out = None;
    let mut records = None;
    let mut threads = None;
    let mut key_file = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(CliError::Usage)?;
        match flag.to_str() {
            Some("--input") if input.is_none() => input = Some(PathBuf::from(value)),
            Some("--out") if out.is_none() => out = Some(PathBuf::from(value)),
            Some("--records") if records.is_none() => {
                records = Some(number(&value, CliError::UnsupportedProfile)?);
            }
            Some("--threads") if threads.is_none() => {
                threads = Some(thread_count(&value, cfg!(feature = "parallel"))?);
            }
            Some("--key-file") if key_file.is_none() => key_file = Some(PathBuf::from(value)),
            _ => return Err(CliError::Usage),
        }
    }
    let args = ProveArgs::new(
        input.ok_or(CliError::Usage)?,
        out.ok_or(CliError::Usage)?,
        records.ok_or(CliError::Usage)?,
        threads.unwrap_or_else(|| default_threads(cfg!(feature = "parallel"))),
    )?;
    Ok(Command::Prove(match key_file {
        Some(key_file) => args.with_key_file(key_file)?,
        None => args,
    }))
}

/// A build without `prover` has no arguments of `expand-keys` to parse: the
/// word is answered with a usage error that names the features of `prove`,
/// which are those of `expand-keys`.
#[cfg(not(feature = "prover"))]
fn parse_expand_keys(_args: impl Iterator<Item = OsString>) -> Result<Command, CliError> {
    Err(CliError::missing_features("expand-keys", PROVE_FEATURES))
}

#[cfg(feature = "prover")]
fn parse_expand_keys(mut args: impl Iterator<Item = OsString>) -> Result<Command, CliError> {
    let mut source = None;
    let mut out = None;
    let mut threads = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(CliError::Usage)?;
        match flag.to_str() {
            // Exactly one source of the keys.
            Some("--public") if source.is_none() => {
                source = Some(KeySource::Public(PathBuf::from(value)));
            }
            Some("--input") if source.is_none() => {
                source = Some(KeySource::Input(PathBuf::from(value)));
            }
            Some("--out") if out.is_none() => out = Some(PathBuf::from(value)),
            Some("--threads") if threads.is_none() => {
                threads = Some(thread_count(&value, cfg!(feature = "parallel"))?);
            }
            _ => return Err(CliError::Usage),
        }
    }
    Ok(Command::ExpandKeys(ExpandKeysArgs::new(
        source.ok_or(CliError::Usage)?,
        out.ok_or(CliError::Usage)?,
        threads.unwrap_or_else(|| default_threads(cfg!(feature = "parallel"))),
    )?))
}

// Only the CLI chooses a default. Explicit counts still go through each
// command's validation, even when they exceed the available CPU count.
fn default_threads(parallel: bool) -> usize {
    if !parallel {
        return 1;
    }
    std::thread::available_parallelism().map_or(1, |cpus| cpus.get().min(1024))
}

fn thread_count(value: &std::ffi::OsStr, parallel: bool) -> Result<usize, CliError> {
    // Match the command's error for a representable count above 1024.
    number(
        value,
        if parallel {
            CliError::Resource
        } else {
            CliError::Usage
        },
    )
}

fn number(value: &std::ffi::OsStr, overflow: CliError) -> Result<usize, CliError> {
    let text = value.to_str().ok_or(CliError::Usage)?;
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(CliError::Usage);
    }
    text.parse().map_err(|_| overflow)
}
