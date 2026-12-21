//! Integration coverage for public layouts, native records and FIPS 204.
#![forbid(unsafe_code)]

#[cfg(feature = "prover")]
use dovetail_tables::{relation, witness};

#[cfg(feature = "prover")]
mod support;

mod cross_crate_native;
mod fips204_hint_rule;
#[cfg(feature = "prover")]
mod fixture;
#[cfg(feature = "prover")]
mod frozen_vectors;
mod s2_tables;
#[cfg(feature = "prover")]
mod windows;
#[cfg(feature = "prover")]
mod witness_rows;

use std::{fs, path::Path};

const UNDECLARED: &str = "is not declared in tests/lane.rs";

/// With `autotests = false` a file under `tests/` that is not declared above
/// is never compiled or run. Declare every new integration file here.
#[test]
fn every_integration_file_is_a_lane_module() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let lane = fs::read_to_string(dir.join("lane.rs")).unwrap();
    let declared: Vec<&str> = lane
        .lines()
        .filter_map(|line| line.strip_prefix("mod ")?.strip_suffix(';'))
        .collect();
    let (found, undeclared) = integration_files(&dir, &declared);
    assert!(undeclared.is_empty(), "{undeclared:?}");
    assert_eq!(found, declared.len());
}

/// A directory with `main.rs` is a target of its own under Cargo's
/// autodiscovery, so with `autotests = false` it would never run.
#[test]
fn a_main_rs_test_directory_is_reported_as_undeclared() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("lane-discovery");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("standalone")).unwrap();
    fs::create_dir_all(dir.join("declared")).unwrap();
    fs::write(dir.join("standalone/main.rs"), "").unwrap();
    fs::write(dir.join("declared/mod.rs"), "").unwrap();
    fs::write(dir.join("lane.rs"), "").unwrap();
    let (found, undeclared) = integration_files(&dir, &["declared"]);
    assert_eq!(found, 1);
    let expected = format!("tests/standalone/main.rs {UNDECLARED}");
    assert_eq!(undeclared, [expected]);
}

/// Counts the declared modules among the integration files in `dir`
/// (`<name>.rs`, `<name>/mod.rs`) and names every file `tests/lane.rs` does not
/// compile, including any `<name>/main.rs`, which no `mod` item can load.
fn integration_files(dir: &Path, declared: &[&str]) -> (usize, Vec<String>) {
    let mut found = 0;
    let mut undeclared = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let stem = path.file_stem().unwrap().to_str().unwrap().to_owned();
        let module = if path.is_dir() {
            if path.join("main.rs").is_file() {
                undeclared.push(format!("tests/{stem}/main.rs {UNDECLARED}"));
            }
            path.join("mod.rs").is_file()
        } else {
            path.extension().is_some_and(|e| e == "rs")
        };
        if !module || stem == "lane" {
            continue;
        }
        if declared.contains(&stem.as_str()) {
            found += 1;
        } else {
            undeclared.push(format!("tests/{stem} {UNDECLARED}"));
        }
    }
    (found, undeclared)
}
