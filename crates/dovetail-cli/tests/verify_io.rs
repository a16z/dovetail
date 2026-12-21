//! Record count, file and proof framing failures of a started `verify`.
#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]

#[path = "support/huge_pages.rs"]
mod huge_pages;

use std::path::PathBuf;
use std::process::{Command as Process, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "support/proof.rs"]
mod proof;

use mldsa44::{PublicRecord, Statement};
#[path = "support/mldsa44.rs"]
mod mldsa44;

const PUBLIC_KEY_BYTES: usize =
    dovetail_types::public_key_bytes(dovetail_types::ParameterSet::MlDsa44);

use dovetail_cli::mldsa44::public::PublicEncoding;
use dovetail_cli::mldsa44::verify::VerifyArgs;
use dovetail_cli::CliError;

const PROOF_FILE_BYTES: usize = dovetail_types::wire::mldsa44::MAX_PROTOCOL_PROOF_FILE_BYTES;

// The CLI admits the full 96-byte prefix even at the body cap.
const _: () = assert!(PROOF_FILE_BYTES == (1 << 26) + 96);

/// The first line a started command writes to
/// stderr; its second line lists the items its verifier does not check.
const NOTICE: &[u8] = b"Dovetail ML-DSA-44 aggregate verifier\n";

struct Files(PathBuf);

impl Files {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "dovetail-verify-io-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn inputs(&self, statement: &Statement) -> VerifyArgs {
        let public = self.write("public.bin", &statement.encode());
        let proof = self.write("proof.bin", &proof::proof_frame(statement));
        VerifyArgs::new(
            proof,
            public,
            statement.records().len(),
            PublicEncoding::Binary,
        )
        .unwrap()
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

// Canonical public parser input only; not a signed or accepted statement.
fn statement(count: usize) -> Statement {
    let records = (0..count)
        .map(|index| {
            let message = u32::try_from(index % 5).unwrap().to_le_bytes();
            PublicRecord::new(&[0; PUBLIC_KEY_BYTES], &message).unwrap()
        })
        .collect();
    Statement::new(records).unwrap()
}

fn invoke(args: &VerifyArgs) -> Output {
    Process::new(env!("CARGO_BIN_EXE_dovetail"))
        .arg("verify")
        .arg("--proof")
        .arg(args.proof())
        .arg("--public")
        .arg(args.public())
        .args(["--records", &args.records().to_string()])
        .args(["--threads", &args.threads().to_string()])
        .output()
        .unwrap()
}

// The failure object of a started command: stderr
// after the notice line and the line of unchecked items.
fn failure_bytes(output: &Output) -> &[u8] {
    let rest = output
        .stderr
        .strip_prefix(NOTICE)
        .expect("a started verify writes its notice line first")
        .strip_prefix(b"UNCHECKED: ")
        .expect("the second line lists the unchecked items");
    let end = rest
        .iter()
        .position(|byte| *byte == b'\n')
        .expect("the line of unchecked items ends");
    &rest[end + 1..]
}

fn assert_failure(output: &Output, error: &CliError) {
    assert_eq!(output.status.code(), Some(i32::from(error.exit_code())));
    assert_eq!(output.stdout.len(), 0);
    let bytes = failure_bytes(output);
    assert_eq!(String::from_utf8_lossy(bytes).lines().count(), 1);
    let value: serde_json::Value = huge_pages::failure(bytes);
    assert_eq!(value, serde_json::json!({"error": error.name()}));
}

#[test]
fn record_assertion_cannot_pad_or_downgrade_a_statement() {
    let files = Files::new();
    let args = files.inputs(&statement(256));
    let wrong_count = VerifyArgs::new(
        args.proof().to_owned(),
        args.public().to_owned(),
        1024,
        PublicEncoding::Binary,
    )
    .unwrap();
    assert_failure(&invoke(&wrong_count), &CliError::InvalidInput);
}

#[test]
fn missing_and_short_hash_payloads_report_truncation() {
    use dovetail_commitment::mldsa::mldsa44::protocol::ProofProfile;
    use dovetail_types::{
        wire::ENVELOPE_FIXED_BYTES, ParameterSet::MlDsa44 as SELECTED_SET, MAX_PROOF_BODY_BYTES,
    };

    // Bind the envelope to an admitted key and the installed manifest so
    // verification reaches the inner length checks without generating a proof.
    let (pk, _) = dovetail_mldsa::scheme::keygen_internal(SELECTED_SET, &[73; 32]);
    let statement = Statement::new(vec![PublicRecord::new(&pk, b"test").unwrap(); 256]).unwrap();
    let files = Files::new();
    let args = files.inputs(&statement);
    let profile = ProofProfile::load(256).unwrap();
    let mut frame = proof::proof_frame(&statement);
    let length_at = ENVELOPE_FIXED_BYTES - 4;
    frame[length_at - 32..length_at].copy_from_slice(profile.manifest_digest());
    let hash_length_at = frame.len();
    frame.extend_from_slice(&0_u32.to_le_bytes());
    let hash = b"HASH-V1\0";
    frame.extend_from_slice(hash);
    frame.extend_from_slice(&1_u32.to_le_bytes());
    frame.push(0);
    let body_len = u32::try_from(frame.len() - ENVELOPE_FIXED_BYTES).unwrap();
    frame[length_at..ENVELOPE_FIXED_BYTES].copy_from_slice(&body_len.to_le_bytes());

    for declared in [MAX_PROOF_BODY_BYTES, hash.len()] {
        frame[hash_length_at..hash_length_at + 4]
            .copy_from_slice(&u32::try_from(declared).unwrap().to_le_bytes());
        std::fs::write(args.proof(), &frame).unwrap();
        let output = invoke(&args);
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        assert_eq!(output.stdout, b"");
        let failure = huge_pages::failure(failure_bytes(&output));
        assert_eq!(failure["error"], "Encoding");
        assert_eq!(failure["error_chain"][0], "Truncated");
    }
}

#[test]
fn io_and_resource_failures_never_emit_success() {
    let files = Files::new();
    let args = files.inputs(&statement(256));
    let missing = VerifyArgs::new(
        files.0.join("absent"),
        args.public().to_owned(),
        256,
        PublicEncoding::Binary,
    )
    .unwrap();
    assert_failure(&invoke(&missing), &CliError::Io);
    let directory = VerifyArgs::new(
        files.0.clone(),
        args.public().to_owned(),
        256,
        PublicEncoding::Binary,
    )
    .unwrap();
    assert_failure(&invoke(&directory), &CliError::Io);
    // Sparse file tests the metadata rejection without writing a large payload.
    std::fs::File::create(args.proof())
        .unwrap()
        .set_len(u64::try_from(PROOF_FILE_BYTES + 1).unwrap())
        .unwrap();
    assert_failure(&invoke(&args), &CliError::Resource);
    // A file at the bound is read, and refused for its content: its zero
    // bytes are no format identifier.
    std::fs::File::create(args.proof())
        .unwrap()
        .set_len(u64::try_from(PROOF_FILE_BYTES).unwrap())
        .unwrap();
    let at_bound = invoke(&args);
    assert_eq!(
        at_bound.status.code(),
        Some(i32::from(CliError::FormatIdentifier.exit_code()))
    );
    assert_eq!(at_bound.stdout.len(), 0);
    let value: serde_json::Value = huge_pages::failure(failure_bytes(&at_bound));
    assert_eq!(value["error"], CliError::FormatIdentifier.name());
}

#[cfg(target_os = "linux")]
#[test]
fn started_verify_failure_has_one_status_line() {
    let files = Files::new();
    let output = Process::new(env!("CARGO_BIN_EXE_dovetail"))
        .arg("verify")
        .arg("--public")
        .arg(files.0.join("missing-public.bin"))
        .arg("--proof")
        .arg(files.0.join("missing-proof.bin"))
        .args(["--records", "256"])
        .output()
        .unwrap();
    assert_failure(&output, &CliError::Io);
    let bytes = failure_bytes(&output);
    assert!(bytes.starts_with(b"{\"error\":\"Io\",\"huge_pages\":{"));
    assert!(bytes.ends_with(b"}}\n"));
}
