use super::SELECTED_SET;
use super::{Command, CLI, SET};
use dovetail_mldsa::ParameterSet;
use dovetail_types::{codec::encode_header_for, STATEMENT_MAGIC};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Output;

struct Directory(PathBuf);

impl Directory {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "dovetail-wide-{SET}-{label}-{}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn command(&self) -> Command {
        let mut command = Command::new(CLI);
        command
            .args(["--parameter-set", SET])
            .current_dir(&self.0)
            .env_remove("DOVETAIL_CHROME_TRACE");
        command
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

// Linux appends huge_pages to the final object. Both platforms print notices before it.
fn failure(output: &Output, code: i32, name: &str) -> Value {
    assert_eq!(output.status.code(), Some(code), "{output:?}");
    assert_eq!(output.stdout.len(), 0);
    let stderr = std::str::from_utf8(&output.stderr).unwrap();
    let error: Value = serde_json::from_str(stderr.lines().last().unwrap()).unwrap();
    assert_eq!(error["error"], name, "{stderr}");
    error
}

fn crossed(output: &Output) {
    let error = failure(output, 3, "UnsupportedProfile");
    assert_eq!(error["error_chain"][0], "ParameterSetMismatch");
    assert_eq!(
        error["error_chain"][1],
        format!("expected {}", SELECTED_SET.name())
    );
}

// Well-framed transport only. Zero key and signature bytes must never reach admission.
fn public(set: ParameterSet) -> Vec<u8> {
    let mut bytes = encode_header_for(STATEMENT_MAGIC, set, 256)
        .unwrap()
        .to_vec();
    bytes.resize(bytes.len() + 256 * (set.params().public_key_bytes() + 4), 0);
    bytes
}

#[test]
fn verify_rejects_foreign_binary_and_json_before_opening_proof() {
    let dir = Directory::new("verify");
    for set in ParameterSet::ALL {
        if set == SELECTED_SET {
            continue;
        }
        let entry = serde_json::json!({
            "public_key_hex": "00".repeat(set.params().public_key_bytes()),
            "message_hex": "",
        });
        let json = serde_json::json!({
            "schema": "dovetail-public-v1", "parameter_set": set.name(), "mode": "pure",
            "context_hex": "", "records": 256, "entries": vec![entry; 256],
        });
        fs::write(dir.0.join("binary"), public(set)).unwrap();
        fs::write(dir.0.join("json"), serde_json::to_vec(&json).unwrap()).unwrap();
        for encoding in ["binary", "json"] {
            let output = dir
                .command()
                .args([
                    "verify",
                    "--public",
                    encoding,
                    "--public-encoding",
                    encoding,
                ])
                .args(["--records", "256", "--proof", "missing"])
                .args(["--setup-timing", "apart"])
                .output()
                .unwrap();
            crossed(&output);
        }
    }
    fs::write(dir.0.join("binary"), public(SELECTED_SET)).unwrap();
    let output = dir
        .command()
        .args(["verify", "--public", "binary", "--proof", "missing"])
        .args(["--records", "256"])
        .output()
        .unwrap();
    failure(&output, 5, "Io");
}

#[cfg(feature = "prover")]
#[test]
fn prove_rejects_foreign_signed_frame_before_key_file() {
    let dir = Directory::new("prove");
    for set in ParameterSet::ALL {
        if set == SELECTED_SET {
            continue;
        }
        let statement = public(set);
        let mut bytes = dovetail_types::statement::INPUT_MAGIC.to_vec();
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&(statement.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&statement);
        bytes.extend_from_slice(&256_u32.to_le_bytes());
        bytes.resize(bytes.len() + 256 * set.params().signature_bytes(), 0);
        fs::write(dir.0.join("signed"), bytes).unwrap();
        let output = dir
            .command()
            .args(["prove", "--input", "signed", "--out", "bundle"])
            .args(["--records", "256", "--key-file", "missing"])
            .output()
            .unwrap();
        crossed(&output);
        assert!(!dir.0.join("bundle").exists());
    }
    let output = dir
        .command()
        .args(["prove", "--input", "missing", "--out", "bundle"])
        .args(["--records", "256"])
        .output()
        .unwrap();
    failure(&output, 5, "Io");
}

#[cfg(all(feature = "prover", feature = "parallel"))]
fn round_trip(records: usize, variable: &str) {
    let input = fs::canonicalize(std::env::var_os(variable).expect(variable)).unwrap();
    let verifier = std::env::var_os("DOVETAIL_WIDE_VERIFIER").map_or_else(
        || PathBuf::from(CLI),
        |path| fs::canonicalize(path).unwrap(),
    );
    let count = records.to_string();
    let dir = Directory::new(&count);
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get().min(1024));
    let workers = threads.to_string();
    let proved = dir
        .command()
        .args(["prove", "--input"])
        .arg(input)
        .args(["--records", &count, "--out", "bundle"])
        .args(["--threads", &workers])
        .output()
        .unwrap();
    assert!(proved.status.success(), "{proved:?}");
    let bundle = dir.0.join("bundle");
    let mut proof = fs::read(bundle.join("proof.bin")).unwrap();
    let check = |output: &Output, expected_threads: usize| {
        assert!(output.status.success(), "{output:?}");
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["parameter_set"], SELECTED_SET.name());
        assert_eq!(report["format"], "DOVETAIL-PROOF-V1");
        assert_eq!(report["production_admitted"], false);
        assert_eq!(report["research_notice"], super::DOVETAIL_NOTICE);
        assert_eq!(report["records"], records);
        assert_eq!(report["rayon_threads"], expected_threads);
        assert_eq!(report["proof_bytes"], proof.len());
        report
    };
    let report = check(&proved, threads);
    assert_eq!(report["proof_count"], 1);
    assert_eq!(report["distinct_keys"], records);
    for field in [
        "loading_seconds",
        "setup_seconds",
        "prove_seconds",
        "cold_complete_seconds",
    ] {
        assert!(report[field].as_f64().unwrap() >= 0.0);
    }
    let published: Value =
        serde_json::from_slice(&fs::read(bundle.join("result.json")).unwrap()).unwrap();
    assert_eq!(published, report);

    let verify = |file: &str, extra: &[&str]| {
        Command::new(&verifier)
            .args(["--parameter-set", SET])
            .current_dir(&bundle)
            .env_remove("DOVETAIL_CHROME_TRACE")
            .args(["verify", "--public", "public.bin", "--proof", file])
            .args(["--records", &count])
            .args(extra)
            .output()
            .unwrap()
    };
    let all = ["--threads", workers.as_str()];
    for (args, expected) in [
        (&[][..], threads),
        (&["--threads", "1"][..], 1),
        (all.as_slice(), threads),
    ] {
        let report = check(&verify("proof.bin", args), expected);
        assert!(report.get("distinct_keys").is_none());
        assert_eq!(report["implemented_checks_passed"], true);
        assert_eq!(report["format"], "DOVETAIL-PROOF-V1");
        assert!(report["verify_seconds"].as_f64().unwrap() >= 0.0);
        assert!(report.get("verify_seconds_setup_kept").is_none());
    }
    let kept = check(&verify("proof.bin", &["--setup-timing", "apart"]), threads);
    assert!(kept.get("distinct_keys").is_none());
    assert!(kept.get("verify_seconds").is_none());
    assert!(kept["verify_seconds_setup_kept"].as_f64().unwrap() >= 0.0);
    assert!(kept["setup_seconds"].as_f64().unwrap() >= 0.0);
    assert!(kept["setup_then_verify_seconds"].as_f64().unwrap() >= 0.0);

    // Flip a bit of the statement root without changing any framing or file length.
    proof[dovetail_types::codec::HEADER_BYTES] ^= 1;
    fs::write(bundle.join("tampered.bin"), proof).unwrap();
    failure(&verify("tampered.bin", &[]), 4, "InvalidProof");
}

#[cfg(all(feature = "prover", feature = "parallel"))]
#[test]
#[ignore = "Requires a distinct signed input for the selected set and record count in DOVETAIL_WIDE_DISTINCT_256_INPUT."]
fn wide_distinct_256_round_trip() {
    round_trip(256, "DOVETAIL_WIDE_DISTINCT_256_INPUT");
}

#[cfg(all(feature = "prover", feature = "parallel"))]
#[test]
#[ignore = "Requires a distinct signed input for the selected set and record count in DOVETAIL_WIDE_DISTINCT_1024_INPUT."]
fn wide_distinct_1024_round_trip() {
    round_trip(1_024, "DOVETAIL_WIDE_DISTINCT_1024_INPUT");
}

#[cfg(all(feature = "prover", feature = "parallel"))]
#[test]
#[ignore = "Requires a distinct signed input for the selected set and record count in DOVETAIL_WIDE_DISTINCT_4096_INPUT."]
fn wide_distinct_4096_round_trip() {
    round_trip(4_096, "DOVETAIL_WIDE_DISTINCT_4096_INPUT");
}

#[cfg(all(feature = "prover", feature = "parallel"))]
#[test]
#[ignore = "Requires a distinct signed input for the selected set and record count in DOVETAIL_WIDE_DISTINCT_32768_INPUT."]
fn wide_distinct_32768_round_trip() {
    round_trip(32_768, "DOVETAIL_WIDE_DISTINCT_32768_INPUT");
}

#[cfg(all(feature = "prover", feature = "parallel"))]
#[test]
#[ignore = "Requires a distinct signed input for the selected set in DOVETAIL_WIDE_DISTINCT_65536_INPUT."]
fn wide_distinct_65536_round_trip() {
    round_trip(65_536, "DOVETAIL_WIDE_DISTINCT_65536_INPUT");
}
