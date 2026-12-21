#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]

#[path = "support/huge_pages.rs"]
mod huge_pages;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command as Process, Output};

use dovetail_cli::args::{parse, Command};
use dovetail_cli::mldsa44::public::PublicEncoding;
use dovetail_cli::mldsa44::verify::VerifyArgs;
use dovetail_cli::CliError;

fn command(args: &[&str]) -> Result<Command, CliError> {
    parse(args.iter().copied().map(OsString::from))
}

fn assert_failure(output: &Output, error: &CliError) {
    assert_eq!(output.status.code(), Some(i32::from(error.exit_code())));
    assert_eq!(output.stdout.len(), 0);
    assert_eq!(String::from_utf8_lossy(&output.stderr).lines().count(), 1);
    let value: serde_json::Value = huge_pages::failure(&output.stderr);
    assert_eq!(value, serde_json::json!({"error": error.name()}));
    for field in [
        "verified",
        "proof_count",
        "cold_verify_seconds",
        "public_sha256",
        "proof_sha256",
    ] {
        assert!(value.get(field).is_none());
    }
}

#[test]
fn parser_supports_only_exact_public_arguments() {
    let Command::Verify(args) = command(&[
        "verify",
        "--proof",
        "proof.bin",
        "--public",
        "public.bin",
        "--records",
        "256",
    ])
    .unwrap() else {
        panic!("expected verify");
    };
    assert_eq!(args.proof(), Path::new("proof.bin"));
    assert_eq!(args.public(), Path::new("public.bin"));
    assert_eq!(args.records(), 256);
    assert_eq!(args.encoding(), PublicEncoding::Binary);
    let Command::Verify(args) = command(&[
        "verify",
        "--records",
        "1024",
        "--public-encoding",
        "json",
        "--public",
        "a b.json",
        "--proof",
        "p.bin",
    ])
    .unwrap() else {
        panic!("expected verify");
    };
    assert_eq!(args.records(), 1024);
    assert_eq!(args.encoding(), PublicEncoding::Json);
    assert_eq!(args.public(), Path::new("a b.json"));
}

#[test]
fn usage_rejects_missing_duplicate_and_semantic_switches() {
    for args in [
        vec![],
        vec!["verify"],
        vec!["unknown"],
        vec!["--help", "extra"],
    ] {
        assert_eq!(command(&args).unwrap_err(), CliError::Usage);
    }
    let valid = [
        "verify",
        "--proof",
        "p",
        "--public",
        "s",
        "--records",
        "256",
    ];
    for missing in [1, 3, 5] {
        let mut args = valid.to_vec();
        args.drain(missing..missing + 2);
        assert_eq!(command(&args).unwrap_err(), CliError::Usage);
    }
    for flag in [
        "--proof",
        "--public",
        "--records",
        "--input",
        "--wire",
        "--skip-opening",
        "--profile",
        "--context",
        "--raw-field",
        "--unchecked-input",
        "--out",
    ] {
        let mut args = valid.to_vec();
        args.extend([flag, "256"]);
        assert_eq!(command(&args).unwrap_err(), CliError::Usage, "{flag}");
    }
    let mut args = valid.to_vec();
    args.extend(["--public-encoding", "json", "--public-encoding", "binary"]);
    assert_eq!(command(&args).unwrap_err(), CliError::Usage);
    for tail in [
        vec!["--input"],
        vec!["extra"],
        vec!["--public-encoding", "auto"],
    ] {
        let mut args = valid.to_vec();
        args.extend(tail);
        assert_eq!(command(&args).unwrap_err(), CliError::Usage);
    }
    for text in ["", "true", "256.0", "1e3", "-256", "+256"] {
        let mut args = valid;
        args[6] = text;
        assert_eq!(command(&args).unwrap_err(), CliError::Usage);
    }
    for text in [
        "0",
        "255",
        "257",
        "32769",
        "131072",
        "184467440737095516160",
    ] {
        let mut args = valid;
        args[6] = text;
        assert_eq!(command(&args).unwrap_err(), CliError::UnsupportedProfile);
    }
}

#[test]
fn commands_require_an_exact_installed_record_count() {
    for power in 8..=16 {
        let records = 1_usize << power;
        for count in [records - 1, records, records + 1] {
            let text = count.to_string();
            let verify = command(&[
                "verify",
                "--proof",
                "p",
                "--public",
                "s",
                "--records",
                &text,
            ]);
            let expected = if count == records {
                Ok(count)
            } else {
                Err(CliError::UnsupportedProfile)
            };
            assert_eq!(
                verify.map(|cmd| {
                    let Command::Verify(args) = cmd else {
                        panic!("expected verify");
                    };
                    args.records()
                }),
                expected
            );
            #[cfg(feature = "prover")]
            {
                let prove = command(&["prove", "--input", "s", "--out", "o", "--records", &text]);
                assert_eq!(
                    prove.map(|cmd| {
                        let Command::Prove(args) = cmd else {
                            panic!("expected prove");
                        };
                        args.records()
                    }),
                    expected
                );
            }
        }
    }
}

#[test]
fn verifier_threads_are_explicit_and_bounded() {
    let valid = [
        "verify",
        "--proof",
        "p",
        "--public",
        "s",
        "--records",
        "256",
    ];
    // Thread selection is now a verifier option, with the prover's bounds.
    let Command::Verify(default) = command(&valid).unwrap() else {
        panic!("expected verify");
    };
    let expected = if cfg!(feature = "parallel-verifier") {
        std::thread::available_parallelism().map_or(1, |count| count.get().min(1024))
    } else {
        1
    };
    assert_eq!(default.threads(), expected);
    for text in ["1", "2", "1024"] {
        let mut args = valid.to_vec();
        args.extend(["--threads", text]);
        if text == "1" || cfg!(feature = "parallel-verifier") {
            let Command::Verify(parsed) = command(&args).unwrap() else {
                panic!("expected verify");
            };
            assert_eq!(parsed.threads(), text.parse::<usize>().unwrap());
        } else {
            assert_eq!(command(&args).unwrap_err(), CliError::Usage);
        }
    }
    for text in ["0", "-1", "+1", "1.5", "", "all"] {
        let mut args = valid.to_vec();
        args.extend(["--threads", text]);
        assert_eq!(command(&args).unwrap_err(), CliError::Usage);
    }
    let expected = if cfg!(feature = "parallel-verifier") {
        CliError::Resource
    } else {
        CliError::Usage
    };
    for text in ["1025", "184467440737095516160"] {
        let mut args = valid.to_vec();
        args.extend(["--threads", text]);
        assert_eq!(command(&args).unwrap_err(), expected);
    }
    let mut args = valid.to_vec();
    args.extend(["--threads", "1", "--threads", "1"]);
    assert_eq!(command(&args).unwrap_err(), CliError::Usage);
    let mut args = valid.to_vec();
    args.push("--threads");
    assert_eq!(command(&args).unwrap_err(), CliError::Usage);
}

/// The setup timing of `verify` is `counted` unless the option says `apart`.
/// An unknown value, a repeated option and an option without its word are usage errors.
#[test]
fn verifier_setup_timing_is_counted_unless_the_option_says_apart() {
    let valid = [
        "verify",
        "--proof",
        "p",
        "--public",
        "s",
        "--records",
        "256",
    ];
    let Command::Verify(default) = command(&valid).unwrap() else {
        panic!("expected verify");
    };
    assert!(!default.setup_apart());
    let mut args = valid.to_vec();
    args.extend(["--setup-timing", "counted"]);
    let Command::Verify(counted) = command(&args).unwrap() else {
        panic!("expected verify");
    };
    assert!(!counted.setup_apart());
    let mut args = valid.to_vec();
    args.extend(["--setup-timing", "apart"]);
    let Command::Verify(apart) = command(&args).unwrap() else {
        panic!("expected verify");
    };
    assert!(apart.setup_apart());
    for text in ["", "Apart", "yes", "1"] {
        let mut args = valid.to_vec();
        args.extend(["--setup-timing", text]);
        assert_eq!(command(&args).unwrap_err(), CliError::Usage);
    }
    let mut args = valid.to_vec();
    args.extend(["--setup-timing", "counted", "--setup-timing", "counted"]);
    assert_eq!(command(&args).unwrap_err(), CliError::Usage);
    let mut args = valid.to_vec();
    args.push("--setup-timing");
    assert_eq!(command(&args).unwrap_err(), CliError::Usage);
}

#[test]
fn help_lists_the_global_set_option_for_each_command() {
    let help = Process::new(env!("CARGO_BIN_EXE_dovetail"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(help.status.success());
    assert_eq!(help.stderr.len(), 0);
    let text = String::from_utf8_lossy(&help.stdout);
    for command in ["verify", "prove", "expand-keys"] {
        assert!(text.contains(&format!("dovetail [--parameter-set 44|65|87] {command} ")));
    }
}

#[test]
fn removed_command_words_are_usage_failures() {
    for name in ["bench", "prove-research", "verify-research"] {
        assert_eq!(command(&[name]).unwrap_err(), CliError::Usage);
        let output = Process::new(env!("CARGO_BIN_EXE_dovetail"))
            .arg(name)
            .output()
            .unwrap();
        assert_failure(&output, &CliError::Usage);
    }
}

#[test]
fn verify_prototype_is_rejected() {
    let arguments = ["--proof", "p", "--public", "s", "--records", "256"];
    let mut plain = vec!["verify"];
    plain.extend(arguments);
    let mut earlier = vec!["verify-prototype"];
    earlier.extend(arguments);
    let (plain, earlier) = (command(&plain), command(&earlier));
    assert!(matches!(plain, Ok(Command::Verify(_))));
    assert_eq!(earlier.unwrap_err(), CliError::Usage);
}

#[cfg(not(feature = "prover"))]
#[test]
fn prove_without_the_prover_feature_is_a_usage_failure_that_names_the_features() {
    let error = command(&["prove"]).unwrap_err();
    assert_eq!(error.name(), "Usage");
    assert_eq!(error.exit_code(), 2);
    assert_eq!(
        error,
        CliError::missing_features("prove", dovetail_cli::args::PROVE_FEATURES)
    );
}

#[test]
fn an_unsupported_record_count_is_refused_when_arguments_are_built() {
    assert_eq!(
        VerifyArgs::new(
            PathBuf::from("p"),
            PathBuf::from("s"),
            32769,
            PublicEncoding::Binary,
        )
        .unwrap_err(),
        CliError::UnsupportedProfile
    );
}

#[test]
fn every_failure_category_has_the_documented_nonzero_exit() {
    for (error, code) in [
        (CliError::Usage, 2),
        (CliError::Encoding, 2),
        (CliError::FormatIdentifier, 2),
        (CliError::UnsupportedProfile, 3),
        (CliError::OpeningUnavailable, 3),
        (CliError::InvalidInput, 4),
        (CliError::InvalidProof, 4),
        (CliError::Io, 5),
        (CliError::Resource, 5),
        (CliError::Receipt, 5),
    ] {
        assert_eq!(error.exit_code(), code);
    }
    let output = Process::new(env!("CARGO_BIN_EXE_dovetail"))
        .args(["verify", "--input", "private.bin"])
        .output()
        .unwrap();
    assert_failure(&output, &CliError::Usage);
}

#[test]
fn parser_failures_retain_exact_output() {
    let output = Process::new(env!("CARGO_BIN_EXE_dovetail"))
        .arg("not-a-command")
        .output()
        .unwrap();
    assert_failure(&output, &CliError::Usage);
    assert_eq!(output.stderr, b"{\"error\":\"Usage\"}\n");
}

#[test]
fn parameter_set_precedes_the_command_and_defaults_to_44() {
    use dovetail_cli::args::invocation;
    use dovetail_mldsa::ParameterSet;
    let parse = |args: &[&str]| invocation(args.iter().map(OsString::from));
    assert_eq!(parse(&["--help"]).unwrap().0, ParameterSet::MlDsa44);
    for (tag, expected) in [
        ("44", ParameterSet::MlDsa44),
        ("65", ParameterSet::MlDsa65),
        ("87", ParameterSet::MlDsa87),
    ] {
        let (set, command) = parse(&["--parameter-set", tag, "--help"]).unwrap();
        assert_eq!(set, expected);
        assert!(matches!(command, Command::Help));
    }
    for args in [
        &["--parameter-set"][..],
        &["--parameter-set", "45", "--help"],
        &["--parameter-set", "44", "--parameter-set", "65", "--help"],
        &["--help", "--parameter-set", "65"],
    ] {
        assert!(matches!(parse(args), Err(CliError::Usage)));
    }
}
