#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]
#![cfg(feature = "trace")]

use std::fs;
use std::process::Command;

#[test]
fn chrome_trace_is_opt_in_flushes_on_error_and_refuses_overwrite() {
    let filename = format!("dovetail-chrome-trace-{}.json", std::process::id());
    let path = std::env::temp_dir().join(filename);
    let invoke = |trace: bool, argument: &str| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_dovetail"));
        command.arg(argument).env_remove("DOVETAIL_CHROME_TRACE");
        if trace {
            command.env("DOVETAIL_CHROME_TRACE", &path);
        }
        command.output().unwrap()
    };
    let plain = invoke(false, "--help");
    assert!(plain.status.success());
    assert!(!path.exists());
    let traced = invoke(true, "--help");
    assert!(traced.status.success());
    assert_eq!(traced.stdout, plain.stdout);
    assert_eq!(traced.stderr, plain.stderr);
    let original = fs::read(&path).unwrap();
    assert!(serde_json::from_slice::<serde_json::Value>(&original)
        .unwrap()
        .is_array());
    let overwrite = invoke(true, "--help");
    assert_eq!(overwrite.status.code(), Some(5));
    assert_eq!(overwrite.stdout.len(), 0);
    assert_eq!(overwrite.stderr, b"{\"error\":\"Io\"}\n");
    assert_eq!(fs::read(&path).unwrap(), original);
    fs::remove_file(&path).unwrap();
    let failed = invoke(true, "invalid-command");
    let plain_failed = invoke(false, "invalid-command");
    assert_eq!(failed.status.code(), Some(2));
    assert_eq!(failed.status.code(), plain_failed.status.code());
    assert_eq!(failed.stdout, plain_failed.stdout);
    assert_eq!(failed.stderr, plain_failed.stderr);
    assert!(
        serde_json::from_slice::<serde_json::Value>(&fs::read(&path).unwrap())
            .unwrap()
            .is_array()
    );
    fs::remove_file(path).unwrap();
}
