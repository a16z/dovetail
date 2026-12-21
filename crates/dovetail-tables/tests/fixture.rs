use crate::support::{self, Fixture, COLUMNS, MAX_BYTES, TABLES};

#[test]
fn every_field_roundtrips() {
    let f = Fixture::native();
    assert_eq!(COLUMNS.len(), 9);
    assert_eq!(TABLES.len(), 9);
    let bytes = f.encode();
    let decoded = Fixture::decode(&bytes).unwrap();
    assert_eq!(decoded, f);
    assert_eq!(decoded.encode(), bytes);
    assert_eq!(decoded.rows.len(), 4);
}

#[test]
fn malformed_frames_reject() {
    let f = Fixture::native();
    let good = f.encode();
    for (offset, value, error) in [
        (8, 2, "version"),
        (16, 0, "length"),
        (24, 65, "parameter/descriptor"),
        (32, 129, "parameter/descriptor"),
        (40, u64::MAX, "rows"),
        (48, u64::MAX, "bytes"),
        (1368, u64::MAX, "values length"),
        (1376, i64::MAX as u64, "value"),
    ] {
        let mut b = good.clone();
        b[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        assert_eq!(Fixture::decode(&b), Err(error), "offset {offset}");
    }
    for n in [0, 7, 47] {
        assert_eq!(Fixture::decode(&good[..n]), Err("size"));
    }
    assert_eq!(Fixture::decode(&good[..good.len() - 1]), Err("length"));
    assert_eq!(Fixture::decode(&vec![0; MAX_BYTES + 1]), Err("size"));
}

#[test]
fn malformed_body_fields_reject() {
    use dovetail_tables::relation::P64;

    type Mutation = fn(&mut Fixture);

    // Mutate decoded fields so each case reaches its intended body check.
    let native = Fixture::decode(&Fixture::native().encode()).unwrap();
    let cases: &[(&str, Mutation, &str)] = &[
        (
            "witness coefficient window",
            |f| f.rows[0].1.z[0][0] = i32::MAX,
            "value",
        ),
        ("witness relation", |f| f.rows[0].1.z[0][0] += 1, "witness"),
        ("witness bound", |f| f.row_bounds[0][0].0 += 1, "bound"),
        ("signature byte", |f| f.signatures[0][0] ^= 1, "signature"),
        ("message byte", |f| f.messages[0][0] ^= 1, "signature"),
        ("table cell", |f| f.tables[0][0] += 1, "table"),
        ("claim value", |f| f.claims[0] ^= 1, "evaluation"),
        ("noncanonical claim", |f| f.claims[0] = P64 as u64, "field"),
        ("point coordinate", |f| f.points[0][0] = P64 as u64, "field"),
        ("zero points", |f| f.points.clear(), "points"),
        (
            "17 points",
            |f| f.points = vec![f.points[0].clone(); 17],
            "points",
        ),
        (
            "point dimension",
            |f| {
                f.points[0].pop();
            },
            "dimension",
        ),
        ("layout", |f| f.layout[0] += 1, "layout"),
        (
            "three rows",
            |f| {
                f.rows.pop();
            },
            "rows",
        ),
    ];
    for &(name, mutate, error) in cases {
        let mut bad = native.clone();
        mutate(&mut bad);
        assert_eq!(Fixture::decode(&bad.encode()), Err(error), "{name}");
    }

    let mut truncated = native.encode();
    truncated.truncate(truncated.len() / 2);
    repair_outer_length(&mut truncated);
    assert_eq!(Fixture::decode(&truncated), Err("truncated"));

    let mut trailing = native.encode();
    trailing.push(0);
    repair_outer_length(&mut trailing);
    assert_eq!(Fixture::decode(&trailing), Err("trailing"));
}

fn repair_outer_length(bytes: &mut [u8]) {
    let len = bytes.len() as u64;
    bytes[16..24].copy_from_slice(&len.to_le_bytes());
}

#[test]
fn asymmetric_lsb_evaluations() {
    assert_eq!(support::evaluate(&[3, 5, 7, 11], &[1, 0]), 5);
    assert_eq!(support::evaluate(&[3, 5, 7, 11], &[0, 1]), 7);
    assert_eq!(support::evaluate(&[3, 5, 7, 11], &[2, 3]), 31);
}

#[test]
fn native_export_matches_recorded_research_digest() {
    use sha2::{Digest, Sha256};
    use std::fmt::Write as _;
    fn sha256_hex(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(64);
        for byte in Sha256::digest(bytes) {
            write!(&mut out, "{byte:02x}").unwrap();
        }
        out
    }
    let receipt: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/research-44-four-rows.receipt.json")).unwrap();
    // The one-time research export for these inputs had this digest.
    // Keep the native export matching it without storing a duplicate fixture.
    let fixture = Fixture::native().encode();
    let hash = sha256_hex(&fixture);
    assert_eq!(receipt["fixture_sha256"], hash);
    assert_eq!(receipt["native_fixture_sha256"], hash);
    assert_eq!(receipt["fixture_bytes"], fixture.len());
    assert_eq!(receipt["receipt_version"], 1);
    assert_eq!(receipt["fixture_version"], 1);
    assert_eq!(receipt["rows"], 4);
    assert_eq!(receipt["key_count"], 1);
    assert_eq!(receipt["parameter_set"], "ML-DSA-44");
    assert_eq!(receipt["witness_columns"], serde_json::json!(COLUMNS));
    assert_eq!(receipt["ordered_tables"], serde_json::json!(TABLES));
    assert_eq!(receipt["differences"], serde_json::json!([]));
    assert_eq!(receipt["pins_preserved"], true);
    assert_eq!(receipt["source_unchanged_after_run"], true);
    assert_eq!(receipt["expected_claim_count"], 45);
    for (field, length) in [
        ("research_tree_id", 40),
        ("materialized_tree_sha256", 64),
        ("research_overlay_sha256", 64),
        ("harness_overlay_sha256", 64),
        ("runner_sha256", 64),
        ("exporter_sha256", 64),
    ] {
        let value = receipt[field].as_str().expect(field);
        assert_eq!(value.len(), length, "{field}");
        assert!(value.bytes().all(|b| b.is_ascii_hexdigit()), "{field}");
    }
}
