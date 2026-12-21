#![allow(
    clippy::duplicate_mod,
    reason = "each ML-DSA set specializes the same source with distinct types and compile-time dimensions"
)]
#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]

use std::process::Command;

const CLI: &str = env!("CARGO_BIN_EXE_dovetail");

#[test]
fn wide_usage_matches_the_command_grammar() {
    let run = |args: &[&str]| {
        Command::new(CLI)
            .env_remove("DOVETAIL_CHROME_TRACE")
            .args(args)
            .output()
            .unwrap()
    };
    let help = run(&["--help"]);
    assert!(help.status.success());
    assert_eq!(
        help.stdout,
        format!("{}\n", dovetail_cli::args::USAGE).as_bytes()
    );
    assert_eq!(help.stderr.len(), 0);

    let empty = run(&[]);
    assert_eq!(empty.status.code(), Some(2));
    assert_eq!(empty.stdout.len(), 0);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&empty.stderr).unwrap(),
        serde_json::json!({"error": "Usage"})
    );

    for name in ["prove", "prove-prototype", "verify", "verify-prototype"] {
        let output = run(&[name]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        assert!(output.stdout.is_empty(), "{name}");
        let error: serde_json::Value = serde_json::from_slice(&output.stderr).unwrap();
        if name == "prove" && !cfg!(feature = "prover") {
            assert_eq!(error["error"], "Usage");
            assert!(error["error_chain"][1]
                .as_str()
                .unwrap()
                .contains(dovetail_cli::args::PROVE_FEATURES));
        } else {
            assert_eq!(error, serde_json::json!({"error": "Usage"}), "{name}");
        }
    }
}

#[path = ""]
mod mldsa44 {
    use super::{Command, CLI};
    use dovetail_types::ParameterSet::MlDsa44 as SELECTED_SET;
    #[cfg(feature = "parallel")]
    use dovetail_verifier::mldsa44::DOVETAIL_NOTICE;
    const SET: &str = "44";
    #[path = "support/dispatch.rs"]
    mod dispatch;
}

#[path = ""]
mod mldsa65 {
    use super::{Command, CLI};
    use dovetail_types::ParameterSet::MlDsa65 as SELECTED_SET;
    #[cfg(feature = "parallel")]
    use dovetail_verifier::mldsa65::DOVETAIL_NOTICE;
    const SET: &str = "65";
    #[path = "support/dispatch.rs"]
    mod dispatch;
}

#[path = ""]
mod mldsa87 {
    use super::{Command, CLI};
    use dovetail_types::ParameterSet::MlDsa87 as SELECTED_SET;
    #[cfg(feature = "parallel")]
    use dovetail_verifier::mldsa87::DOVETAIL_NOTICE;
    const SET: &str = "87";
    #[path = "support/dispatch.rs"]
    mod dispatch;
}
