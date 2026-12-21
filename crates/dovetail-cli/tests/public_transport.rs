#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]

mod common;

#[path = "support/proof.rs"]
mod proof;

#[path = "support/mldsa44.rs"]
mod mldsa44;

use dovetail_cli::mldsa44::public::{
    decode_public, encode_public, DecodeLimits, PublicEncoding, MAX_PUBLIC_JSON_BYTES,
};
use dovetail_cli::CliError;
use dovetail_types::wire::mldsa44::ProofEnvelope;
use dovetail_types::{Error, MAX_MESSAGE_BYTES};
use mldsa44::{PublicRecord, Statement};

const PUBLIC_KEY_BYTES: usize =
    dovetail_types::public_key_bytes(dovetail_types::ParameterSet::MlDsa44);
const MAX_STATEMENT_BYTES: usize =
    dovetail_types::statement::max_statement_bytes(dovetail_types::ParameterSet::MlDsa44);

fn decode_json(bytes: &[u8]) -> Result<Statement, CliError> {
    decode_public(bytes, PublicEncoding::Json, &DecodeLimits::default())
}

fn decode_binary(bytes: &[u8]) -> Result<Statement, CliError> {
    decode_public(bytes, PublicEncoding::Binary, &DecodeLimits::default())
}

fn decode_value(value: &serde_json::Value) -> Result<Statement, CliError> {
    decode_json(&serde_json::to_vec(value).unwrap())
}

#[test]
fn both_transports_have_exactly_the_same_canonical_statement() {
    for count in [256, 1024, 32768] {
        let statement = common::statement(count);
        let canonical = statement.encode();
        let from_binary = decode_binary(&canonical).unwrap();
        let from_json = decode_value(&common::json(&statement)).unwrap();
        assert_eq!(from_binary, statement);
        assert_eq!(from_json, statement);
        assert_eq!(encode_public(&from_json), canonical);
        assert_eq!(from_json.digest(), from_binary.digest());
        assert_eq!(from_json.records()[1], from_json.records()[6]);
        assert_eq!(from_json.records()[0].message().len(), 0);
    }
}

#[test]
fn canonical_key_coefficients_cover_the_full_ten_bit_range() {
    let mut key = [0; PUBLIC_KEY_BYTES];
    key[32..].fill(255);
    let record = PublicRecord::new(&key, b"").unwrap();
    let statement = Statement::new(vec![record; 256]).unwrap();
    assert_eq!(decode_binary(&statement.encode()).unwrap(), statement);
    assert_eq!(decode_value(&common::json(&statement)).unwrap(), statement);
}

/// 256 records, each with a key of its own. The first byte of record `i` is
/// `31 i` modulo 256, so no two keys are equal.
fn distinct_keys() -> Statement {
    let records = (0..256_usize)
        .map(|i| {
            let key: [u8; PUBLIC_KEY_BYTES] =
                std::array::from_fn(|j| (i * 31 + j * 7).to_le_bytes()[0]);
            PublicRecord::new(&key, &[key[0]]).unwrap()
        })
        .collect();
    Statement::new(records).unwrap()
}

#[test]
fn distinct_keys_are_admitted_by_both_transports() {
    let statement = distinct_keys();
    assert_eq!(decode_binary(&statement.encode()).unwrap(), statement);
    assert_eq!(decode_value(&common::json(&statement)).unwrap(), statement);
}

#[test]
fn whitespace_key_order_and_json_escapes_preserve_raw_message_bytes() {
    let mut records = common::statement(256).records().to_vec();
    records[0] = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], &[0, 255, 128, 0]).unwrap();
    let statement = Statement::new(records).unwrap();
    let value = common::json(&statement);
    let pretty = serde_json::to_string_pretty(&value).unwrap();
    assert_eq!(decode_json(pretty.as_bytes()).unwrap(), statement);
    let reordered = format!(
        "{{\"entries\":{},\"records\":256,\"context_hex\":\"\",\"mode\":\"pure\",\
         \"parameter_set\":\"ML-DSA-44\",\"schema\":\"dovetail-public-v1\"}}",
        value["entries"]
    );
    assert_eq!(decode_json(reordered.as_bytes()).unwrap(), statement);
    let escaped = reordered.replacen("00ff8000", "00\\u0066f8000", 1);
    assert_eq!(decode_json(escaped.as_bytes()).unwrap(), statement);
}

#[test]
fn duplicate_fields_are_rejected_at_both_object_levels() {
    let json = common::json(&common::statement(256)).to_string();
    for field in [
        "schema",
        "parameter_set",
        "mode",
        "context_hex",
        "records",
        "entries",
    ] {
        let value = &common::json(&common::statement(256))[field];
        let duplicate = format!("{{\"{field}\":{value},{}", &json[1..]);
        assert_eq!(
            decode_json(duplicate.as_bytes()),
            Err(CliError::Encoding),
            "{field}"
        );
    }
    for field in ["public_key_hex", "message_hex"] {
        let target = format!("\"{field}\":");
        let duplicate = json.replacen(&target, &format!("\"{field}\":\"\",{target}"), 1);
        assert_eq!(decode_json(duplicate.as_bytes()), Err(CliError::Encoding));
    }
    let duplicate = json.replacen("\"records\":", "\"rec\\u006frds\":256,\"records\":", 1);
    assert_eq!(decode_json(duplicate.as_bytes()), Err(CliError::Encoding));
}

#[test]
fn unknown_missing_and_private_fields_are_rejected() {
    let original = common::json(&common::statement(256));
    for field in [
        "mu",
        "signature_hex",
        "private",
        "profile",
        "verified",
        "coefficients",
    ] {
        let mut changed = original.clone();
        changed[field] = serde_json::json!("00");
        assert_eq!(decode_value(&changed), Err(CliError::Encoding));
        let mut changed = original.clone();
        changed["entries"][0][field] = serde_json::json!("00");
        assert_eq!(decode_value(&changed), Err(CliError::Encoding));
    }
    for field in [
        "schema",
        "parameter_set",
        "mode",
        "context_hex",
        "records",
        "entries",
    ] {
        let mut changed = original.clone();
        changed.as_object_mut().unwrap().remove(field);
        assert_eq!(decode_value(&changed), Err(CliError::Encoding));
    }
    for field in ["public_key_hex", "message_hex"] {
        let mut changed = original.clone();
        changed["entries"][0].as_object_mut().unwrap().remove(field);
        assert_eq!(decode_value(&changed), Err(CliError::Encoding));
    }
}

#[test]
fn json_requires_objects_and_integer_counts() {
    let original = common::json(&common::statement(256));
    let text = original.to_string();
    for count in [
        "true", "false", "null", "256.0", "2.56e2", "-256", "\"256\"", "{}", "[]",
    ] {
        let changed = text.replacen("\"records\":256", &format!("\"records\":{count}"), 1);
        assert_eq!(decode_json(changed.as_bytes()), Err(CliError::Encoding));
    }
    for count in ["0", "255", "257", "32769", "4294967295"] {
        let changed = text.replacen("\"records\":256", &format!("\"records\":{count}"), 1);
        assert_eq!(
            decode_json(changed.as_bytes()),
            Err(CliError::UnsupportedProfile)
        );
    }
    let huge = text.replacen("\"records\":256", "\"records\":184467440737095516160", 1);
    assert_eq!(decode_json(huge.as_bytes()), Err(CliError::Encoding));
    let positional = serde_json::json!([
        "dovetail-public-v1",
        "ML-DSA-44",
        "pure",
        "",
        256,
        original["entries"]
    ]);
    assert_eq!(decode_value(&positional), Err(CliError::Encoding));
    let mut entry_array = original;
    entry_array["entries"][0] = serde_json::json!(["00".repeat(PUBLIC_KEY_BYTES), ""]);
    assert_eq!(decode_value(&entry_array), Err(CliError::Encoding));
}

#[test]
fn count_mismatches_and_oversized_entry_arrays_fail() {
    let original = common::json(&common::statement(256));
    for count in [0, 255, 257, 1024, 1025] {
        let mut changed = original.clone();
        changed["entries"] = serde_json::Value::Array(vec![original["entries"][0].clone(); count]);
        assert!(decode_value(&changed).is_err(), "entry count {count}");
    }
}

#[test]
fn strict_schema_parameter_mode_and_context() {
    let original = common::json(&common::statement(256));
    for (field, value, error) in [
        ("schema", "dovetail-public-v2", CliError::Encoding),
        ("schema", "dovetail-signed-v1", CliError::Encoding),
        ("parameter_set", "ML-DSA-65", CliError::UnsupportedProfile),
        ("parameter_set", "ML-DSA-87", CliError::UnsupportedProfile),
        ("mode", "prehash", CliError::Encoding),
        ("context_hex", "00", CliError::Encoding),
    ] {
        let mut changed = original.clone();
        changed[field] = serde_json::json!(value);
        assert_eq!(decode_value(&changed), Err(error));
    }
}

#[test]
fn hex_rejects_odd_uppercase_nonhex_unicode_and_wrong_types() {
    let original = common::json(&common::statement(256));
    for bad in ["0", "FF", "gg", " 0", "0x", "é", "\n0", "\0\0"] {
        for field in ["public_key_hex", "message_hex"] {
            let mut changed = original.clone();
            changed["entries"][0][field] = serde_json::json!(bad);
            assert_eq!(decode_value(&changed), Err(CliError::Encoding));
        }
    }
    for bad in [
        serde_json::json!(null),
        serde_json::json!(false),
        serde_json::json!([0]),
    ] {
        let mut changed = original.clone();
        changed["entries"][0]["message_hex"] = bad;
        assert_eq!(decode_value(&changed), Err(CliError::Encoding));
    }
    for length in [0, PUBLIC_KEY_BYTES - 1, PUBLIC_KEY_BYTES + 1] {
        let mut changed = original.clone();
        changed["entries"][0]["public_key_hex"] = serde_json::json!("00".repeat(length));
        assert!(decode_value(&changed).is_err());
    }
}

#[test]
fn message_and_total_budgets_are_checked_before_native_work() {
    let mut value = common::json(&common::statement(256));
    value["entries"][0]["message_hex"] = serde_json::json!("00".repeat(MAX_MESSAGE_BYTES));
    assert!(decode_value(&value).is_ok());
    value["entries"][0]["message_hex"] = serde_json::json!("00".repeat(MAX_MESSAGE_BYTES + 1));
    assert_eq!(decode_value(&value), Err(CliError::Resource));
    for entry in value["entries"].as_array_mut().unwrap() {
        entry["message_hex"] = serde_json::json!("");
    }
    for index in 0..16 {
        value["entries"][index]["message_hex"] = serde_json::json!("00".repeat(MAX_MESSAGE_BYTES));
    }
    // Exact 16 MiB total is admitted; one additional byte is rejected while
    // remaining below the raw JSON transport cap.
    assert!(decode_value(&value).is_ok());
    value["entries"][16]["message_hex"] = serde_json::json!("00");
    assert_eq!(decode_value(&value), Err(CliError::Resource));
}

#[test]
fn raw_transport_caps_are_fixed() {
    let limits = DecodeLimits::default();
    assert_eq!(
        limits.public_bytes(PublicEncoding::Binary),
        MAX_STATEMENT_BYTES
    );
    assert_eq!(
        limits.public_bytes(PublicEncoding::Json),
        MAX_PUBLIC_JSON_BYTES
    );
    assert_eq!(
        decode_binary(&vec![0; MAX_STATEMENT_BYTES + 1]),
        Err(CliError::Resource)
    );
    assert_eq!(
        decode_json(&vec![b' '; MAX_PUBLIC_JSON_BYTES + 1]),
        Err(CliError::Resource)
    );
}

#[test]
fn binary_header_mutations_and_length_overflows_do_not_fall_back() {
    let original = common::statement(256).encode();
    for offset in [0, 15, 16, 17, 18, 19, 20, 21, 22, 23] {
        let mut changed = original.clone();
        changed[offset] ^= 1;
        assert!(decode_binary(&changed).is_err(), "header byte {offset}");
    }
    for count in [0_u32, 1, 255, 257, 32769, u32::MAX] {
        let mut changed = original.clone();
        changed[24..28].copy_from_slice(&count.to_le_bytes());
        assert_eq!(decode_binary(&changed), Err(CliError::UnsupportedProfile));
    }
    let mut huge = original.clone();
    huge[28 + PUBLIC_KEY_BYTES..32 + PUBLIC_KEY_BYTES].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(decode_binary(&huge), Err(CliError::Resource));
    for length in [
        0,
        1,
        15,
        16,
        27,
        28,
        28 + PUBLIC_KEY_BYTES,
        original.len() - 1,
    ] {
        assert_eq!(decode_binary(&original[..length]), Err(CliError::Encoding));
    }
    let mut trailing = original;
    trailing.push(0);
    assert_eq!(decode_binary(&trailing), Err(CliError::Encoding));
}

#[test]
fn json_requires_exact_eof_and_valid_utf8() {
    let original = common::json(&common::statement(256)).to_string();
    for tail in ["{}", "[]", "null", "\0"] {
        assert_eq!(
            decode_json(format!("{original}{tail}").as_bytes()),
            Err(CliError::Encoding)
        );
    }
    assert!(decode_json(format!(" {original}\n\t ").as_bytes()).is_ok());
    assert_eq!(decode_json(&[b'{', 255, b'}']), Err(CliError::Encoding));
    assert_eq!(
        decode_json(&original.as_bytes()[..original.len() - 1]),
        Err(CliError::Encoding)
    );
}

#[test]
fn private_and_proof_containers_are_never_public_input() {
    let statement = common::statement(256);
    let mut private = statement.encode();
    private[..16].copy_from_slice(b"DOVETAIL-SIGNED\0");
    let proof = proof::proof_frame(&statement);
    for bytes in [&private, &proof] {
        assert_eq!(decode_binary(bytes), Err(CliError::Encoding));
        assert_eq!(decode_json(bytes), Err(CliError::Encoding));
    }
    assert_eq!(
        decode_binary(common::json(&statement).to_string().as_bytes()),
        Err(CliError::Encoding)
    );
    assert_eq!(decode_json(&statement.encode()), Err(CliError::Encoding));
}

#[test]
fn record_reordering_or_raw_message_change_breaks_expected_binding() {
    let statement = common::statement(256);
    let proof = proof::proof_frame(&statement);
    let mut changed = common::json(&statement);
    changed["entries"].as_array_mut().unwrap().swap(0, 1);
    let reordered = decode_value(&changed).unwrap();
    let frame = ProofEnvelope::decode(&proof).unwrap();
    assert!(matches!(
        frame.bind_and_decode_body(reordered.records().len(), &reordered.digest(), &[0; 32]),
        Err(Error::StatementMismatch)
    ));
    // Different UTF-8 representations remain different raw messages.
    for message in ["c3a9", "65cc81"] {
        changed["entries"][0]["message_hex"] = serde_json::json!(message);
        let changed = decode_value(&changed).unwrap();
        assert_ne!(changed.digest(), statement.digest());
    }
}
