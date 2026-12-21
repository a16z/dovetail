//! Public-only file loading followed by the aggregate verifier.

use super::verifier::Refusal;

use super::public::DecodeLimits;
use crate::io::read_file;
use crate::CliError;

pub use crate::options::VerifyArgs;

/// The decoded statement has the record count asserted on the command line.
fn check_record_count(args: &VerifyArgs, records: usize) -> Result<(), CliError> {
    if records != args.records {
        return Err(CliError::InvalidInput);
    }
    Ok(())
}

/// The outcome of the aggregate verifier as the command reports it, on the
/// worker that captures diagnostics. A key that the verifier refuses for its
/// bytes, a key that does not decode or a key over its matrix cap, is a
/// defect of the public input, whatever the proof holds: it is an invalid
/// input, with no cause chain. Every other refusal keeps its category and
/// carries its cause ([`CliError::aggregate`]).
fn reported<T>(verify: impl FnOnce() -> Result<T, Refusal>) -> Result<T, CliError> {
    let admitted = CliError::aggregate(|| match verify() {
        Ok(report) => Ok(Some(report)),
        Err(Refusal::Key) => Ok(None),
        Err(Refusal::Other(error)) => Err(error),
    })?;
    admitted.ok_or(CliError::InvalidInput)
}

/// What an accepting `verify` still owns when it returns its report: the
/// statement, the proof bytes, the worker pool, whose workers are idle, and
/// the opening's setup when the command built it before its timer. Dropping
/// it frees them and ends the workers.
#[must_use = "drop it to free the verifier's inputs, or leave it to a process that ends"]
pub struct Held {
    _statement: super::public::VerifierInput,
    _proof: Vec<u8>,
    _pool: rayon::ThreadPool,
    _setup: Option<super::verifier::VerifierSetup>,
}

impl Held {
    /// Leave everything held to the end of the process, which returns the
    /// memory and ends the workers at once. Only for a caller that ends its process
    /// after it has written the report: anywhere else this is a leak of the
    /// inputs and of the pool's threads.
    pub fn leave(self) {
        std::mem::forget(self);
    }
}

#[cfg(test)]
mod tests {
    use dovetail_types::Error;

    use super::*;

    /// The command reports the refusal of a key by the verifier's admission
    /// as an invalid input with no cause chain; any other refusal keeps its
    /// category, with its cause, and an accepting verifier's report is
    /// returned as it is.
    #[test]
    fn a_refused_key_is_an_invalid_input_and_other_refusals_keep_their_category() {
        assert_eq!(
            reported(|| Err::<(), _>(Refusal::Key)),
            Err(CliError::InvalidInput)
        );
        for (error, name, code) in [
            (Error::InvalidProof, "InvalidProof", 4),
            (Error::StatementMismatch, "InvalidProof", 4),
            (Error::ManifestUnavailable, "OpeningUnavailable", 3),
            (Error::Magic, "FormatIdentifier", 2),
        ] {
            let refusal = reported(|| Err::<(), _>(Refusal::Other(error))).unwrap_err();
            assert!(
                matches!(refusal, CliError::ResearchFailure { .. }),
                "{error:?}"
            );
            assert_eq!(refusal.name(), name, "{error:?}");
            assert_eq!(refusal.exit_code(), code, "{error:?}");
        }
        assert_eq!(reported(|| Ok::<_, Refusal>(7)), Ok(7));
    }
}

/// The time and the size of an opening setup that the command built before
/// its verify timer.
struct SetupApart {
    seconds: f64,
    shared_matrix: usize,
    small_modulus_matrices: usize,
    terminal_matrices: usize,
}

/// The report of an accepted proof, written when the
/// verification that started at `started` has returned.
///
/// `verify_seconds` is the time of a verification that derived its setup,
/// and only that verification writes the key. A verification that read a
/// setup built before the timer writes its time as
/// `verify_seconds_setup_kept`, with the setup's time, the sum of the two
/// and the bytes the setup holds, so that no reader of `verify_seconds`
/// takes a time without the setup for the time of a cold verification.
fn verify_report(
    notice: &str,
    rayon_threads: usize,
    records: usize,
    proof_bytes: usize,
    started: std::time::Instant,
    setup_apart: Option<&SetupApart>,
) -> serde_json::Value {
    let mut written = serde_json::json!({
        "research_notice": notice,
        "parameter_set": super::SELECTED_SET.name(),
        "rayon_threads": rayon_threads,
        "records": records,
        "format": crate::PROOF_FORMAT,
        "unchecked": super::verifier::UNCHECKED,
        "implemented_checks_passed": true, "production_admitted": false,
        "inner_eof_checked": true, "outer_eof_checked": true,
        "proof_bytes": proof_bytes,
    });
    let verify_seconds = started.elapsed().as_secs_f64();
    if let Some(setup) = setup_apart {
        written["setup_timing"] = "apart".into();
        written["setup_seconds"] = setup.seconds.into();
        written["verify_seconds_setup_kept"] = verify_seconds.into();
        written["setup_then_verify_seconds"] = (setup.seconds + verify_seconds).into();
        written["setup_bytes_held"] = serde_json::json!({
            "total": setup.shared_matrix + setup.small_modulus_matrices + setup.terminal_matrices,
            "shared_matrix": setup.shared_matrix,
            "small_modulus_matrices": setup.small_modulus_matrices,
            "terminal_matrices": setup.terminal_matrices,
        });
    } else {
        written["verify_seconds"] = verify_seconds.into();
    }
    written
}

#[cfg(test)]
mod report_tests {
    use super::{verify_report, SetupApart};

    const COMMON_KEYS: [&str; 11] = [
        "format",
        "implemented_checks_passed",
        "inner_eof_checked",
        "outer_eof_checked",
        "production_admitted",
        "proof_bytes",
        "parameter_set",
        "rayon_threads",
        "research_notice",
        "records",
        "unchecked",
    ];
    const KEPT_KEYS: [&str; 5] = [
        "setup_bytes_held",
        "setup_seconds",
        "setup_then_verify_seconds",
        "setup_timing",
        "verify_seconds_setup_kept",
    ];

    fn keys(report: &serde_json::Value) -> Vec<&str> {
        let mut keys: Vec<&str> = report
            .as_object()
            .expect("the report is an object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn receipt_names_the_format() {
        let receipt = verify_report("w", 2, 256, 106_185, std::time::Instant::now(), None);
        assert_eq!(receipt["format"], "DOVETAIL-PROOF-V1");
    }

    #[test]
    fn dovetail_receipt() {
        use super::super::verifier::DOVETAIL_NOTICE;
        use dovetail_mldsa::ParameterSet;

        let (prefix, extension) = match super::super::SELECTED_SET {
            ParameterSet::MlDsa44 => ("Dovetail ML-DSA-44 knowledge soundness", false),
            ParameterSet::MlDsa65 => ("Dovetail ML-DSA-65 research implementation", true),
            ParameterSet::MlDsa87 => ("Dovetail ML-DSA-87 research implementation", true),
        };
        assert!(DOVETAIL_NOTICE.starts_with(prefix));
        assert_eq!(
            DOVETAIL_NOTICE.contains("theorem covers ML-DSA-44 only"),
            extension
        );

        for &records in super::super::wire::installed_sizes() {
            let report = verify_report(
                DOVETAIL_NOTICE,
                2,
                records,
                1,
                std::time::Instant::now(),
                None,
            );
            assert_eq!(report["unchecked"], serde_json::json!([]));
            assert_eq!(report["research_notice"], DOVETAIL_NOTICE);
            assert_eq!(report["parameter_set"], super::super::SELECTED_SET.name());
            assert_eq!(report["rayon_threads"], 2);
            assert_eq!(report["implemented_checks_passed"], true);
            assert_eq!(report["production_admitted"], false);
        }
    }

    /// A verification that derived its setup reports `verify_seconds` and
    /// none of the keys of a kept setup.
    #[test]
    fn the_report_of_a_counted_setup_holds_verify_seconds_and_no_kept_key() {
        let report = verify_report("w", 2, 256, 106_185, std::time::Instant::now(), None);
        let mut expected = COMMON_KEYS.to_vec();
        expected.push("verify_seconds");
        expected.sort_unstable();
        assert_eq!(keys(&report), expected);
        for key in KEPT_KEYS {
            assert!(report.get(key).is_none(), "{key}");
        }
        assert!(report["verify_seconds"].as_f64().expect("a time") >= 0.0);
        assert_eq!(report["records"], 256);
        assert_eq!(report["proof_bytes"], 106_185);
        assert_eq!(report["research_notice"], "w");
        assert_eq!(report["rayon_threads"], 2);
    }

    /// A verification that read a setup built before the timer reports no
    /// `verify_seconds`: its time is under `verify_seconds_setup_kept`,
    /// beside the setup's time, their sum and the bytes held with their
    /// total.
    #[test]
    fn the_report_of_a_setup_apart_holds_the_kept_keys_and_no_verify_seconds() {
        let setup = SetupApart {
            seconds: 0.25,
            shared_matrix: 5,
            small_modulus_matrices: 7,
            terminal_matrices: 11,
        };
        let report = verify_report(
            "w",
            2,
            1024,
            108_097,
            std::time::Instant::now(),
            Some(&setup),
        );
        let mut expected = COMMON_KEYS.to_vec();
        expected.extend(KEPT_KEYS);
        expected.sort_unstable();
        assert_eq!(keys(&report), expected);
        assert!(report.get("verify_seconds").is_none());
        assert_eq!(report["setup_timing"], "apart");
        assert_eq!(report["setup_seconds"], 0.25);
        let kept = report["verify_seconds_setup_kept"]
            .as_f64()
            .expect("a time");
        assert!(kept >= 0.0);
        assert_eq!(
            report["setup_then_verify_seconds"].as_f64(),
            Some(0.25 + kept)
        );
        assert_eq!(
            report["setup_bytes_held"],
            serde_json::json!({
                "total": 23,
                "shared_matrix": 5,
                "small_modulus_matrices": 7,
                "terminal_matrices": 11,
            })
        );
        // The keys shared with the other report hold the same values.
        let counted = verify_report("w", 2, 1024, 108_097, std::time::Instant::now(), None);
        for key in COMMON_KEYS {
            assert_eq!(report[key], counted[key], "{key}");
        }
    }
}

pub fn run_verify(args: &VerifyArgs) -> Result<(serde_json::Value, Held), CliError> {
    eprintln!("Dovetail {} aggregate verifier", super::SELECTED_SET.name());
    eprintln!("UNCHECKED: {:?}", super::verifier::UNCHECKED);
    let limits = DecodeLimits::default();
    #[cfg(feature = "trace")]
    let read = tracing::info_span!("dovetail.public.read").entered();
    let public = crate::io::selected::read(
        super::SELECTED_SET,
        &args.public,
        limits.public_bytes(args.encoding),
        crate::io::selected::Transport::Public(args.encoding),
    )?;
    #[cfg(feature = "trace")]
    drop(read);
    let pool = crate::thread_pool(args.threads())?;
    #[cfg(feature = "trace")]
    let decode = tracing::info_span!("dovetail.public.decode").entered();
    let statement = super::public::VerifierInput::decode_on(&pool, public, args.encoding, &limits)?;
    #[cfg(feature = "trace")]
    drop(decode);
    check_record_count(args, statement.view().record_count())?;
    let proof = read_file(&args.proof, super::wire::MAX_PROTOCOL_PROOF_FILE_BYTES)?;
    // With `--setup-timing apart` the opening's setup is built here, on the
    // pool, before the verify timer starts, and timed on its own.
    let (setup, setup_seconds) = if args.setup_apart() {
        let building = std::time::Instant::now();
        #[cfg(feature = "trace")]
        let before_timer = tracing::info_span!("dovetail.setup.before_timer").entered();
        let setup = pool.install(|| {
            CliError::aggregate(|| super::verifier::VerifierSetup::new(args.records()))
        })?;
        #[cfg(feature = "trace")]
        drop(before_timer);
        (Some(setup), building.elapsed().as_secs_f64())
    } else {
        (None, 0.0)
    };
    let started = std::time::Instant::now();
    let report = pool.install(|| {
        reported(|| match &setup {
            Some(setup) => {
                super::verifier::verify_admitting_with_setup(setup, statement.view(), &proof)
            }
            None => super::verifier::verify_admitting(statement.view(), &proof),
        })
    })?;
    let setup_apart = setup.as_ref().map(|setup| {
        let held = setup.held_matrix_bytes();
        SetupApart {
            seconds: setup_seconds,
            shared_matrix: held.shared_matrix,
            small_modulus_matrices: held.small_modulus_matrices,
            terminal_matrices: held.terminal_matrices,
        }
    });
    let written = verify_report(
        report.warning(),
        pool.current_num_threads(),
        report.records(),
        proof.len(),
        started,
        setup_apart.as_ref(),
    );
    let held = Held {
        _statement: statement,
        _proof: proof,
        _pool: pool,
        _setup: setup,
    };
    Ok((written, held))
}
