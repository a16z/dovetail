//! Prover arguments, early failures and verification of a published bundle.
#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]
#![cfg(feature = "prover")]

#[path = "support/huge_pages.rs"]
mod huge_pages;

#[path = "common/transport.rs"]
mod transport;

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command as Process, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use mldsa44::{PublicRecord, Statement};
#[path = "support/mldsa44.rs"]
mod mldsa44;

use dovetail_cli::args::{parse, Command};
use dovetail_cli::mldsa44::input::{SignedInput, MAX_SIGNED_INPUT_BYTES, SIGNATURE_BYTES};
use dovetail_cli::mldsa44::key_file::{run_expand_keys, ExpandKeysArgs, KeySource};
use dovetail_cli::mldsa44::prove::{run_prove, ProveArgs};
use dovetail_cli::CliError;
use dovetail_mldsa::{scheme, ParameterSet};

/// The line a started command writes to stderr
/// before its result.
const NOTICE: &[u8] = b"Dovetail ML-DSA-44 aggregate prover\n";

struct Files(PathBuf);

impl Files {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "dovetail-prove-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn args(&self) -> ProveArgs {
        ProveArgs::new(self.0.join("input.bin"), self.0.join("out"), 256, 1).unwrap()
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn parse_args(args: &[&str]) -> Result<Command, CliError> {
    parse(args.iter().map(|value| OsString::from(*value)))
}

fn invoke(args: &ProveArgs) -> Output {
    Process::new(env!("CARGO_BIN_EXE_dovetail"))
        .env_remove("DOVETAIL_CHROME_TRACE")
        .arg("prove")
        .arg("--input")
        .arg(args.input())
        .arg("--out")
        .arg(args.out())
        .args(["--records", &args.records().to_string()])
        .args(["--threads", &args.threads().to_string()])
        .output()
        .unwrap()
}

// A started command writes its notice line, then one failure object.
fn failed(output: &Output, error: &CliError) {
    assert_eq!(output.status.code(), Some(i32::from(error.exit_code())));
    assert_eq!(output.stdout.len(), 0);
    let bytes = output
        .stderr
        .strip_prefix(NOTICE)
        .expect("a started prove writes its notice line first");
    let receipt: serde_json::Value = huge_pages::failure(bytes);
    assert_eq!(receipt, serde_json::json!({"error": error.name()}));
}

fn input() -> SignedInput {
    let set = ParameterSet::MlDsa44;
    let (pk, sk) = scheme::keygen_internal(set, &[73; 32]);
    let message = b"command prover control";
    let signature: [u8; SIGNATURE_BYTES] = scheme::sign(set, &sk, message, b"", &[31; 32])
        .unwrap()
        .try_into()
        .unwrap();
    let statement = Statement::new(vec![PublicRecord::new(&pk, message).unwrap(); 256]).unwrap();
    SignedInput::new(statement, vec![signature; 256]).unwrap()
}

#[test]
fn json_cli_and_verifier_accept_the_same_bundle() {
    let files = Files::new();
    let args = files.args();
    let signed = input();
    fs::write(args.input(), signed.encode()).unwrap();
    let proved = invoke(&args);
    assert!(proved.status.success(), "{proved:?}");

    let public = fs::read(args.out().join("public.bin")).unwrap();
    assert_eq!(public, signed.statement().encode());
    let json = files.0.join("public.json");
    fs::write(&json, transport::json(signed.statement()).to_string()).unwrap();
    let proof_path = args.out().join("proof.bin");
    let verified = Process::new(env!("CARGO_BIN_EXE_dovetail"))
        .env_remove("DOVETAIL_CHROME_TRACE")
        .args(["verify", "--public"])
        .arg(json)
        .args(["--public-encoding", "json", "--records", "256"])
        .args(["--threads", "1", "--proof"])
        .arg(&proof_path)
        .output()
        .unwrap();
    assert!(verified.status.success(), "{verified:?}");
    let receipt: serde_json::Value = serde_json::from_slice(&verified.stdout).unwrap();

    let statement = Statement::decode(&public).unwrap();
    let proof = fs::read(proof_path).unwrap();
    // Match the CLI's single worker and stack size for the library call.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let report = pool
        .install(|| dovetail_verifier::mldsa44::verify(&statement, &proof))
        .unwrap();
    assert_eq!(receipt["implemented_checks_passed"], true);
    assert_eq!(receipt["inner_eof_checked"], true);
    assert_eq!(receipt["outer_eof_checked"], true);
    assert_eq!(receipt["unchecked"], serde_json::json!([]));
    assert_eq!(receipt["production_admitted"], false);
    assert_eq!(receipt["parameter_set"], "ML-DSA-44");
    assert_eq!(receipt["records"], report.records());
    assert_eq!(receipt["research_notice"], report.warning());
    assert_eq!(receipt["proof_bytes"], proof.len());
}

#[test]
fn prove_parser_requires_exact_unique_arguments_and_explicit_worker_policy() {
    let valid = ["prove", "--input", "i", "--out", "o", "--records", "256"];
    let Command::Prove(args) = parse_args(&valid).unwrap() else {
        panic!("expected prove");
    };
    assert_eq!(args.input(), Path::new("i"));
    assert_eq!(args.out(), Path::new("o"));
    assert_eq!(args.records(), 256);
    let expected = if cfg!(feature = "parallel") {
        std::thread::available_parallelism().map_or(1, |count| count.get().min(1024))
    } else {
        1
    };
    assert_eq!(args.threads(), expected);
    let mut single = valid.to_vec();
    single.extend(["--threads", "1"]);
    let Command::Prove(single) = parse_args(&single).unwrap() else {
        panic!("expected Prove");
    };
    assert_eq!(single.threads(), 1);
    for missing in [1, 3, 5] {
        let mut args = valid.to_vec();
        args.drain(missing..missing + 2);
        assert_eq!(parse_args(&args).unwrap_err(), CliError::Usage);
    }
    for flag in [
        "--input",
        "--out",
        "--records",
        "--proof",
        "--public",
        "--wire",
        "--context",
        "--skip-opening",
        "--research",
        "--unchecked-input",
    ] {
        let mut args = valid.to_vec();
        args.extend([flag, "x"]);
        assert_eq!(parse_args(&args).unwrap_err(), CliError::Usage);
    }
    for count in [
        "0",
        "255",
        "257",
        "32769",
        "131072",
        "184467440737095516160",
    ] {
        let mut args = valid;
        args[6] = count;
        assert_eq!(parse_args(&args).unwrap_err(), CliError::UnsupportedProfile);
    }
    for value in ["0", "-1", "+1", "1.0", ""] {
        let mut args = valid.to_vec();
        args.extend(["--threads", value]);
        assert_eq!(parse_args(&args).unwrap_err(), CliError::Usage);
    }
    for index in [2, 4] {
        let mut args = valid;
        args[index] = "";
        assert_eq!(parse_args(&args).unwrap_err(), CliError::Usage);
    }
    let mut args = valid.to_vec();
    args.extend(["--threads", "1", "--threads", "1"]);
    assert_eq!(parse_args(&args).unwrap_err(), CliError::Usage);
    let mut args = valid.to_vec();
    args.extend(["--threads", "2"]);
    if cfg!(feature = "parallel") {
        assert!(parse_args(&args).is_ok());
    } else {
        assert_eq!(parse_args(&args).unwrap_err(), CliError::Usage);
    }
    check_excess_threads(&valid);
}

fn check_excess_threads(valid: &[&str]) {
    let expected = if cfg!(feature = "parallel") {
        CliError::Resource
    } else {
        CliError::Usage
    };
    for text in ["1025", "184467440737095516160"] {
        let mut args = valid.to_vec();
        args.extend(["--threads", text]);
        assert_eq!(parse_args(&args).unwrap_err(), expected);
    }
}

#[test]
fn prove_prototype_is_rejected() {
    let arguments = ["--input", "i", "--out", "o", "--records", "256"];
    let mut plain = vec!["prove"];
    plain.extend(arguments);
    let mut earlier = vec!["prove-prototype"];
    earlier.extend(arguments);
    let (plain, earlier) = (parse_args(&plain), parse_args(&earlier));
    assert!(matches!(plain, Ok(Command::Prove(_))));
    assert_eq!(earlier.unwrap_err(), CliError::Usage);
}

#[test]
fn invalid_io_and_framing_leave_no_output_or_success_receipt() {
    let files = Files::new();
    let args = files.args();
    failed(&invoke(&args), &CliError::Io);
    fs::create_dir(args.input()).unwrap();
    failed(&invoke(&args), &CliError::Io);
    fs::remove_dir(args.input()).unwrap();
    fs::write(args.input(), b"not a signed input").unwrap();
    failed(&invoke(&args), &CliError::Encoding);
    fs::File::create(args.input())
        .unwrap()
        .set_len(u64::try_from(MAX_SIGNED_INPUT_BYTES + 1).unwrap())
        .unwrap();
    failed(&invoke(&args), &CliError::Resource);
    assert!(!args.out().exists());
    assert_eq!(fs::read_dir(&files.0).unwrap().count(), 1);
}

#[test]
fn existing_output_and_dangling_symlink_are_never_replaced() {
    let files = Files::new();
    let args = files.args();
    fs::create_dir(args.out()).unwrap();
    fs::write(args.out().join("keep"), b"existing output").unwrap();
    failed(&invoke(&args), &CliError::Io);
    assert_eq!(
        fs::read(args.out().join("keep")).unwrap(),
        b"existing output"
    );
    #[cfg(unix)]
    {
        let link = files.0.join("link");
        std::os::unix::fs::symlink("absent", &link).unwrap();
        let args = ProveArgs::new(args.input().to_owned(), link.clone(), 256, 1).unwrap();
        failed(&invoke(&args), &CliError::Io);
        assert_eq!(fs::read_link(link).unwrap(), Path::new("absent"));
    }
}

#[test]
fn signed_input_framing_and_record_count_are_checked_before_proving() {
    let files = Files::new();
    let args = files.args();
    let input = input();
    fs::write(args.input(), input.statement().encode()).unwrap();
    failed(&invoke(&args), &CliError::Encoding);
    fs::write(args.input(), input.encode()).unwrap();
    let mismatched =
        ProveArgs::new(args.input().to_owned(), args.out().to_owned(), 1024, 1).unwrap();
    assert_eq!(run_prove(&mismatched).unwrap_err(), CliError::InvalidInput);
    assert!(!args.out().exists());
    assert_eq!(fs::read_dir(&files.0).unwrap().count(), 1);
}

#[test]
fn prove_parser_takes_at_most_one_key_file_and_verify_takes_none() {
    let valid = ["prove", "--input", "i", "--out", "o", "--records", "256"];
    let Command::Prove(args) = parse_args(&valid).unwrap() else {
        panic!("expected prove");
    };
    assert!(args.key_file().is_none());
    let mut with = valid.to_vec();
    with.extend(["--key-file", "k"]);
    let Command::Prove(args) = parse_args(&with).unwrap() else {
        panic!("expected prove");
    };
    assert_eq!(args.key_file(), Some(Path::new("k")));
    with.extend(["--key-file", "k"]);
    assert_eq!(parse_args(&with).unwrap_err(), CliError::Usage);
    let mut empty = valid.to_vec();
    empty.extend(["--key-file", ""]);
    assert_eq!(parse_args(&empty).unwrap_err(), CliError::Usage);
    let mut missing = valid.to_vec();
    missing.push("--key-file");
    assert_eq!(parse_args(&missing).unwrap_err(), CliError::Usage);
    let verify = [
        "verify",
        "--proof",
        "p",
        "--public",
        "s",
        "--records",
        "256",
    ];
    assert!(matches!(parse_args(&verify), Ok(Command::Verify(_))));
    let mut verify = verify.to_vec();
    verify.extend(["--key-file", "k"]);
    assert_eq!(parse_args(&verify).unwrap_err(), CliError::Usage);
}

#[test]
fn expand_keys_parser_requires_exactly_one_source_and_one_new_file() {
    let valid = ["expand-keys", "--input", "i", "--out", "o"];
    let Command::ExpandKeys(args) = parse_args(&valid).unwrap() else {
        panic!("expected expand-keys");
    };
    assert!(matches!(args.source(), KeySource::Input(path) if path == Path::new("i")));
    assert_eq!(args.out(), Path::new("o"));
    let expected = if cfg!(feature = "parallel") {
        std::thread::available_parallelism().map_or(1, |count| count.get().min(1024))
    } else {
        1
    };
    assert_eq!(args.threads(), expected);
    let mut single = valid.to_vec();
    single.extend(["--threads", "1"]);
    let Command::ExpandKeys(single) = parse_args(&single).unwrap() else {
        panic!("expected expand-keys");
    };
    assert_eq!(single.threads(), 1);
    let mut two = valid.to_vec();
    two.extend(["--threads", "2"]);
    if cfg!(feature = "parallel") {
        let Command::ExpandKeys(parsed) = parse_args(&two).unwrap() else {
            panic!("expected expand-keys");
        };
        assert_eq!(parsed.threads(), 2);
    } else {
        assert_eq!(parse_args(&two).unwrap_err(), CliError::Usage);
    }
    check_excess_threads(&valid);
    let public = ["expand-keys", "--public", "s", "--out", "o"];
    let Command::ExpandKeys(args) = parse_args(&public).unwrap() else {
        panic!("expected expand-keys");
    };
    assert!(matches!(args.source(), KeySource::Public(path) if path == Path::new("s")));
    for invalid in [
        &["expand-keys"][..],
        &["expand-keys", "--input", "i"],
        &["expand-keys", "--out", "o"],
        &["expand-keys", "--input", "i", "--public", "s", "--out", "o"],
        &["expand-keys", "--input", "i", "--input", "i", "--out", "o"],
        &["expand-keys", "--input", "i", "--out", "o", "--out", "o"],
        &["expand-keys", "--input", "", "--out", "o"],
        &["expand-keys", "--input", "i", "--out", ""],
        &[
            "expand-keys",
            "--input",
            "i",
            "--out",
            "o",
            "--threads",
            "0",
        ],
        &[
            "expand-keys",
            "--input",
            "i",
            "--out",
            "o",
            "--records",
            "256",
        ],
        &["expand-keys", "--input", "i", "--out"],
    ] {
        assert_eq!(
            parse_args(invalid).unwrap_err(),
            CliError::Usage,
            "{invalid:?}"
        );
    }
}

/// The file of the 256 records of one key holds one entry, whether the keys
/// are read from the signed input or from the public statement, and an
/// existing path is never replaced.
#[test]
fn expand_keys_writes_one_entry_per_distinct_key_to_a_new_file() {
    let files = Files::new();
    let input = input();
    let signed = files.0.join("input.bin");
    let public = files.0.join("public.bin");
    fs::write(&signed, input.encode()).unwrap();
    fs::write(&public, input.statement().encode()).unwrap();
    let from_input = files.0.join("keys-input.bin");
    let from_public = files.0.join("keys-public.bin");
    for (source, out) in [
        (KeySource::Input(signed.clone()), &from_input),
        (KeySource::Public(public.clone()), &from_public),
    ] {
        let args = ExpandKeysArgs::new(source, out.clone(), 1).unwrap();
        let report = run_expand_keys(&args).unwrap();
        assert_eq!(report["parameter_set"], "ML-DSA-44");
        assert_eq!(report["distinct_keys"], 1);
        assert_eq!(report["entries"], 1);
        assert_eq!(report["entry_bytes"], 21_872);
        assert_eq!(report["file_bytes"], 32 + 21_872);
        assert_eq!(fs::metadata(out).unwrap().len(), 32 + 21_872);
        assert_eq!(run_expand_keys(&args).unwrap_err(), CliError::Io);
    }
    let bytes = fs::read(&from_input).unwrap();
    assert_eq!(bytes, fs::read(&from_public).unwrap());
    assert!(bytes.starts_with(b"DOVETAIL"));
    // The entry starts with the bytes of the key.
    let key = input.statement().records()[0].public_key();
    assert_eq!(&bytes[32..32 + key.len()], &key[..]);
    // A source that is no statement leaves no file.
    let out = files.0.join("keys-none.bin");
    let args = ExpandKeysArgs::new(KeySource::Input(public), out.clone(), 1).unwrap();
    assert_eq!(run_expand_keys(&args).unwrap_err(), CliError::Encoding);
    assert!(!out.exists());
}

/// A missing key file is an input/output error, and a file that is no key
/// file is refused with its cause, in both cases before the prover runs and
/// with no output.
#[test]
fn a_file_that_is_no_key_file_is_refused_before_proving() {
    let files = Files::new();
    let key_file = files.0.join("keys.bin");
    let args = files.args().with_key_file(key_file.clone()).unwrap();
    fs::write(args.input(), input().encode()).unwrap();
    assert_eq!(run_prove(&args).unwrap_err(), CliError::Io);
    let mut other_version = [0; 32];
    other_version[..8].copy_from_slice(b"DOVETAIL");
    other_version[8] = 2;
    for (bytes, cause) in [
        (&b""[..], "stored keys: no header of stored keys"),
        (
            &b"not a key file"[..],
            "stored keys: no header of stored keys",
        ),
        (&[0; 64][..], "stored keys: no header of stored keys"),
        (&other_version[..], "stored keys: unsupported version"),
    ] {
        fs::write(&key_file, bytes).unwrap();
        let error = run_prove(&args).unwrap_err();
        assert_eq!(error.name(), "Encoding");
        assert_eq!(error.exit_code(), 2);
        let CliError::ResearchFailure { chain, .. } = error else {
            panic!("a refusal with its cause");
        };
        assert_eq!(chain, ["Encoding", cause]);
        assert!(!args.out().exists());
    }
}
