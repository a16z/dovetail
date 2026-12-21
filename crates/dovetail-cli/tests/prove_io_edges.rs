//! OS input rejection by `prove` before any proof is made.
#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]
#![cfg(all(feature = "prover", any(target_os = "linux", target_os = "macos")))]

#[path = "support/huge_pages.rs"]
mod huge_pages;

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use dovetail_cli::mldsa44::prove::{run_prove, ProveArgs};
use dovetail_cli::CliError;

/// The line a started command writes to stderr
/// before its result.
const NOTICE: &[u8] = b"Dovetail ML-DSA-44 aggregate prover\n";

struct Files(PathBuf);

impl Files {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "dovetail-prove-io-edges-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn unwritten_fifo_input_returns_io_instead_of_waiting_for_a_writer() {
    let files = Files::new();
    let input = files.0.join("input.fifo");
    let output = files.0.join("out");
    assert!(Command::new("mkfifo")
        .arg(&input)
        .status()
        .unwrap()
        .success());
    let mut child = Command::new(env!("CARGO_BIN_EXE_dovetail"))
        .arg("prove")
        .arg("--input")
        .arg(&input)
        .arg("--out")
        .arg(&output)
        .args(["--records", "256", "--threads", "1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Bound this regression test itself if the nonblocking-open flag is lost.
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(10));
            }
            result => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("FIFO reader did not exit promptly: {result:?}");
            }
        }
    }
    let receipt = child.wait_with_output().unwrap();
    assert_eq!(receipt.status.code(), Some(5));
    assert_eq!(receipt.stdout.len(), 0);
    let failure = receipt
        .stderr
        .strip_prefix(NOTICE)
        .expect("a started prove writes its notice line first");
    assert_eq!(huge_pages::failure(failure)["error"], "Io");
    assert!(!output.exists());
    assert_eq!(fs::read_dir(&files.0).unwrap().count(), 1);
}

#[test]
fn dangling_input_and_embedded_nul_paths_return_typed_io_errors() {
    let files = Files::new();
    let input = files.0.join("dangling");
    let output = files.0.join("out");
    std::os::unix::fs::symlink("missing", &input).unwrap();
    let args = ProveArgs::new(input.clone(), output.clone(), 256, 1).unwrap();
    assert_eq!(run_prove(&args).unwrap_err(), CliError::Io);
    assert_eq!(fs::read_link(&input).unwrap(), PathBuf::from("missing"));

    let invalid_input = files.0.join("input\0invalid");
    let args = ProveArgs::new(invalid_input, output.clone(), 256, 1).unwrap();
    assert_eq!(run_prove(&args).unwrap_err(), CliError::Io);
    let invalid_output = files.0.join("out\0invalid");
    let args = ProveArgs::new(input, invalid_output, 256, 1).unwrap();
    assert_eq!(run_prove(&args).unwrap_err(), CliError::Io);
    assert!(!output.exists());
    assert_eq!(fs::read_dir(&files.0).unwrap().count(), 1);
}

#[test]
fn input_output_alias_never_truncates_the_existing_file() {
    let files = Files::new();
    let input = files.0.join("input.bin");
    let sentinel = b"existing input must survive rejection";
    fs::write(&input, sentinel).unwrap();
    let args = ProveArgs::new(input.clone(), input.clone(), 256, 1).unwrap();
    assert_eq!(run_prove(&args).unwrap_err(), CliError::Io);
    assert_eq!(fs::read(&input).unwrap(), sentinel);
    assert_eq!(fs::read_dir(&files.0).unwrap().count(), 1);
}
