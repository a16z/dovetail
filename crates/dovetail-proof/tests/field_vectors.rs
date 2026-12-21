//! Independent values exported from the research lane's pinned field backend.
#![forbid(unsafe_code)]

use dovetail_proof::field::{decode_ext2, decode_fp, encode_ext2, Ext2, Fp};
use jolt_field::{Field, Ring};

const FRAME: &[u8] = include_bytes!("fixtures/research-arithmetic.fixture");
const RECORDS: usize = 8;
const RECORD_BYTES: usize = 4 * 8 + 4 * 8 + 5 * 16;

#[derive(Clone, Debug, PartialEq)]
struct Vector {
    inputs: [Fp; 4],
    base: [Fp; 4],
    extension: [Ext2; 5],
}

fn decode(frame: &[u8]) -> Result<Vec<Vector>, &'static str> {
    if frame.len() != 32 + RECORDS * RECORD_BYTES {
        return Err("length");
    }
    if &frame[..8] != b"MLDSAFA\0" {
        return Err("magic");
    }
    let integer = |start| u64::from_le_bytes(frame[start..start + 8].try_into().unwrap());
    if integer(8) != 1 || integer(16) != frame.len() as u64 || integer(24) != RECORDS as u64 {
        return Err("header");
    }
    let mut vectors = Vec::with_capacity(RECORDS);
    for record in frame[32..].as_chunks::<RECORD_BYTES>().0 {
        let mut base = Vec::with_capacity(8);
        for bytes in record[..64].as_chunks::<8>().0 {
            base.push(decode_fp(bytes).map_err(|_| "canonical")?);
        }
        let mut extension = Vec::with_capacity(5);
        for bytes in record[64..].as_chunks::<16>().0 {
            extension.push(decode_ext2(bytes).map_err(|_| "canonical")?);
        }
        vectors.push(Vector {
            inputs: base[..4].try_into().unwrap(),
            base: base[4..].try_into().unwrap(),
            extension: extension.try_into().unwrap(),
        });
    }
    Ok(vectors)
}

#[test]
fn stock_arithmetic_matches_independent_research_vectors() {
    for vector in decode(FRAME).unwrap() {
        let [a, b, c, d] = vector.inputs;
        let x = Ext2::new(a, b);
        let y = Ext2::new(c, d);
        let r = Ext2::new(Fp::from_u64(2), Fp::from_u64(7));
        assert_eq!(
            vector.base,
            [a + c, a - c, a * c, a.inverse().unwrap_or(Fp::from_u64(0))]
        );
        assert_eq!(
            vector.extension,
            [
                x + y,
                x - y,
                x * y,
                x.inverse().unwrap_or(Ext2::from_u64(0)),
                x + r * (y - x)
            ]
        );
        for &value in &vector.extension {
            assert_eq!(decode_ext2(&encode_ext2(value)), Ok(value));
        }
    }
}

#[test]
fn independent_frame_is_strictly_bounded_and_canonical() {
    for length in [0, 8, FRAME.len() - 1] {
        assert!(decode(&FRAME[..length]).is_err());
    }
    let mut bad = FRAME.to_vec();
    bad.push(0);
    assert_eq!(decode(&bad), Err("length"));
    for offset in [8, 16, 24] {
        let mut bad = FRAME.to_vec();
        bad[offset] ^= 1;
        assert_eq!(decode(&bad), Err("header"));
    }
    let mut bad = FRAME.to_vec();
    bad[32..40].copy_from_slice(&(u64::MAX - 58).to_le_bytes());
    assert_eq!(decode(&bad), Err("canonical"));
}

/// Recompute fixture, exporter and runner hashes from repository files.
/// The listed external research-tree hashes are recorded and syntax-checked
/// only: the research tree is not in this repository. `evidence_files` entries
/// and the recorded source-unchanged assertion are not independently verified.
#[test]
fn receipt_recomputes_local_hashes_and_syntax_checks_recorded_research_hashes() {
    use sha2::{Digest, Sha256};
    fn digest(bytes: &[u8]) -> String {
        use std::fmt::Write;
        Sha256::digest(bytes)
            .iter()
            .fold(String::new(), |mut out, byte| {
                write!(out, "{byte:02x}").unwrap();
                out
            })
    }
    let receipt: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/research-arithmetic.receipt.json")).unwrap();
    let hash = digest(FRAME);
    assert_eq!(receipt["fixture_sha256"], hash);
    assert_eq!(receipt["fixture_bytes"], FRAME.len());
    assert_eq!(receipt["fixture_version"], 1);
    assert_eq!(receipt["receipt_version"], 1);
    assert_eq!(receipt["source_unchanged_after_run"], true);
    for key in [
        "research_tree_id",
        "source_files_sha256",
        "materialized_tree_sha256",
        "research_overlay_sha256",
        "exporter_sha256",
        "runner_sha256",
    ] {
        let value = receipt[key].as_str().unwrap();
        assert_eq!(value.len(), if key == "research_tree_id" { 40 } else { 64 });
        assert!(value.bytes().all(|c| c.is_ascii_hexdigit()));
    }
    assert_eq!(
        receipt["exporter_sha256"],
        digest(include_bytes!("fixtures/research_exporter.rs"))
    );
    assert_eq!(
        receipt["runner_sha256"],
        digest(include_bytes!("fixtures/export_research.py"))
    );
}
