//! A prover run that fails reports the cause beside its category.
#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]
#![cfg(feature = "prover")]

use std::fs;
use std::path::PathBuf;

use mldsa44::{PublicRecord, Statement};
#[path = "support/mldsa44.rs"]
mod mldsa44;

use dovetail_cli::mldsa44::input::{SignedInput, SIGNATURE_BYTES};
use dovetail_cli::mldsa44::prove::{run_prove, ProveArgs};
use dovetail_mldsa::{scheme, ParameterSet};

struct Files(PathBuf);

impl Files {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("dovetail-cause-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

/// The prover refuses a signed input whose signatures do not verify. This is
/// an input failure before publication.
#[test]
fn prover_failure_names_its_cause_and_publishes_nothing() {
    let set = ParameterSet::MlDsa44;
    let (pk, sk) = scheme::keygen_internal(set, &[73; 32]);
    let message = b"prover failure control";
    let mut signature: [u8; SIGNATURE_BYTES] = scheme::sign(set, &sk, message, b"", &[31; 32])
        .unwrap()
        .try_into()
        .unwrap();
    signature[0] ^= 1;
    let statement = Statement::new(vec![PublicRecord::new(&pk, message).unwrap(); 256]).unwrap();
    let input = SignedInput::new(statement, vec![signature; 256]).unwrap();

    let files = Files::new();
    let args = ProveArgs::new(files.0.join("input.bin"), files.0.join("out"), 256, 1).unwrap();
    fs::write(args.input(), input.encode()).unwrap();
    let error = run_prove(&args).unwrap_err();
    assert!(!args.out().exists());

    let mut stderr = Vec::new();
    error.write_json(&mut stderr).unwrap();
    let value: serde_json::Value = serde_json::from_slice(&stderr).unwrap();
    assert_eq!(error.name(), "InvalidProof", "{value}");
    assert_eq!(value["error"], error.name());
    let chain = value["error_chain"].as_array().unwrap();
    assert_eq!(chain[0], "InvalidProof");
    let cause = chain[1].as_str().unwrap();
    assert_ne!(cause, "");
    assert_ne!(cause, error.name());
    assert!(cause.contains("native signature"), "{cause}");
    assert!(value.get("proof_count").is_none());
}
