//! These are parser/binding controls, never fake aggregate acceptance tests.
#![forbid(unsafe_code)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]

use dovetail::mldsa44::{
    protocol::{
        wire::{ProofEnvelope, MAX_PROTOCOL_ENVELOPE_BYTES},
        PROOF_MAGIC,
    },
    Error, PublicRecord, Statement, FORMAT_VERSION, MAX_MESSAGE_BYTES, MAX_PROOF_BODY_BYTES,
    MAX_RECORDS, MAX_STATEMENT_BYTES, MAX_TOTAL_MESSAGE_BYTES, PUBLIC_KEY_BYTES, STATEMENT_MAGIC,
    TRANSCRIPT_VERSION,
};
#[path = "support/statement_digest.rs"]
mod statement_digest_reference;

const HEADER: usize = 28;
const BODY_LENGTH: usize = 92;
const BODY: usize = 96;

// Independent Dovetail v1 framing for parser checks. The payload is opaque.
fn frame(statement: &Statement, body: &[u8]) -> Vec<u8> {
    let mut bytes = raw_header(PROOF_MAGIC, statement.records().len());
    bytes.extend_from_slice(&statement.digest());
    bytes.extend_from_slice(&[0; 32]);
    bytes.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
    bytes.extend_from_slice(body);
    bytes
}

fn bind_expected(statement: &Statement, proof: &[u8]) -> Result<(), Error> {
    ProofEnvelope::decode(proof)?.bind_and_decode_body(
        statement.records().len(),
        &statement.digest(),
        &[0; 32],
    )?;
    Ok(())
}

fn statement(count: usize) -> Statement {
    let records = (0..count)
        .map(|index| {
            let message = u32::try_from(index).unwrap().to_le_bytes();
            PublicRecord::new(&[0; PUBLIC_KEY_BYTES], &message).unwrap()
        })
        .collect();
    Statement::new(records).unwrap()
}

fn write_u32(bytes: &mut [u8], offset: usize, value: usize) {
    bytes[offset..offset + 4].copy_from_slice(&u32::try_from(value).unwrap().to_le_bytes());
}

fn raw_header(magic: &[u8; 16], count: usize) -> Vec<u8> {
    // Independent grammar control, not the implementation's private encoder.
    let mut bytes = magic.to_vec();
    bytes.extend_from_slice(&[1, 0, 1, 0, 44, 0, 0, 0]);
    bytes.extend_from_slice(&u32::try_from(count).unwrap().to_le_bytes());
    assert_eq!(bytes.len(), HEADER);
    bytes
}

#[test]
fn protocol_identifiers_and_independent_empty_message_encoding() {
    assert_eq!(STATEMENT_MAGIC, b"DOVETAIL-PUBLIC\0");
    assert_eq!(PROOF_MAGIC, b"DOVETAIL-PROOF\0\0");
    assert_ne!(STATEMENT_MAGIC, PROOF_MAGIC);
    assert_eq!(FORMAT_VERSION, 1);
    assert_eq!(TRANSCRIPT_VERSION, 1);
    assert_eq!(
        PUBLIC_KEY_BYTES,
        dovetail_mldsa::ParameterSet::MlDsa44
            .params()
            .public_key_bytes()
    );
    let record = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], b"").unwrap();
    for count in [256, 1024, 32768, 65536] {
        let statement = Statement::new(vec![record.clone(); count]).unwrap();
        let mut expected = raw_header(STATEMENT_MAGIC, count);
        expected.resize(HEADER + count * (PUBLIC_KEY_BYTES + 4), 0);
        assert_eq!(statement.encode(), expected);
        assert_eq!(Statement::decode(&expected).unwrap(), statement);

        let digest = statement_digest_reference::digest(
            &expected,
            PUBLIC_KEY_BYTES,
            b"dovetail/mldsa44/statement-parallel-hash/v1",
        );
        assert_eq!(statement.digest(), digest);
    }
}

#[test]
fn arbitrary_message_bytes_repeated_keys_and_record_order_round_trip() {
    let mut records = statement(256).records().to_vec();
    records[0] = PublicRecord::new(&[255; PUBLIC_KEY_BYTES], &[0, 255, 128, 0]).unwrap();
    records[1] = records[0].clone();
    records[2] = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], b"").unwrap();
    let original = Statement::new(records).unwrap();
    let bytes = original.encode();
    let decoded = Statement::decode(&bytes).unwrap();
    assert_eq!(decoded, original);
    assert_eq!(decoded.encode(), bytes);
    assert_eq!(decoded.records()[0].message(), &[0, 255, 128, 0]);
    assert_eq!(decoded.records()[0].public_key(), &[255; PUBLIC_KEY_BYTES]);
}

#[test]
fn both_parsers_reject_wrong_header_fields_and_versions() {
    let statement = statement(256);
    let inputs = [statement.encode(), frame(&statement, &[7, 8])];
    let mutations = [
        (0, 0, Error::Magic),
        (15, 1, Error::Magic),
        (16, 0, Error::FormatVersion),
        (16, 2, Error::FormatVersion),
        (16, 37, Error::FormatVersion),
        (17, 1, Error::FormatVersion),
        (18, 0, Error::TranscriptVersion),
        (18, 2, Error::TranscriptVersion),
        (19, 1, Error::TranscriptVersion),
        (20, 65, Error::ParameterSet),
        (20, 87, Error::ParameterSet),
        (21, 1, Error::Mode),
        (21, 255, Error::Mode),
        (22, 1, Error::Context),
        (22, 255, Error::Context),
        (23, 1, Error::Flags),
        (23, 128, Error::Flags),
    ];
    for (which, input) in inputs.iter().enumerate() {
        for (offset, value, error) in mutations {
            let mut changed = input.clone();
            changed[offset] = value;
            let result = if which == 0 {
                Statement::decode(&changed).map(|_| ())
            } else {
                ProofEnvelope::decode(&changed).map(|_| ())
            };
            assert_eq!(result, Err(error), "parser {which}, offset {offset}");
        }
    }
}

#[test]
fn statement_and_proof_formats_cannot_be_substituted() {
    let statement = statement(256);
    let encoded = statement.encode();
    assert_eq!(ProofEnvelope::decode(&encoded).unwrap_err(), Error::Magic);
    let proof = frame(&statement, &[0]);
    assert_eq!(Statement::decode(&proof).unwrap_err(), Error::Magic);
    for legacy in [
        b"MLDSAIN1".as_slice(),
        &[37],
        b"dovetail/mldsa44/aggregate/v1",
    ] {
        let mut bytes = vec![0; BODY];
        bytes[..legacy.len()].copy_from_slice(legacy);
        assert_eq!(ProofEnvelope::decode(&bytes).unwrap_err(), Error::Magic);
    }
}

#[test]
fn rejects_nonempty_context_bytes_without_a_mode_fallback() {
    let statement = statement(256);
    let mut proof = frame(&statement, b"body");
    proof[22] = 3;
    proof.splice(23..23, b"ctx".iter().copied());
    assert_eq!(
        bind_expected(&statement, &proof).unwrap_err(),
        Error::Context
    );
}

#[test]
fn count_admission_is_not_native_maximum_or_rounded_capacity() {
    let record = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], b"").unwrap();
    for count in [0, 1, 255, 257, 1023, 1025] {
        assert_eq!(
            Statement::new(vec![record.clone(); count]).unwrap_err(),
            Error::RecordCount
        );
    }
    for count in [0, 1, 255, 257, 1023, 1025, 32769, 65535, 65537] {
        let bytes = raw_header(STATEMENT_MAGIC, count);
        assert_eq!(Statement::decode(&bytes).unwrap_err(), Error::RecordCount);
        let bytes = raw_header(PROOF_MAGIC, count);
        assert_eq!(
            ProofEnvelope::decode(&bytes).unwrap_err(),
            Error::RecordCount
        );
    }
    let mut bytes = raw_header(STATEMENT_MAGIC, 256);
    bytes[24..28].fill(255);
    assert_eq!(Statement::decode(&bytes).unwrap_err(), Error::RecordCount);
}

#[test]
fn rejects_truncations_before_owned_record_allocation() {
    let statement = statement(256);
    let bytes = statement.encode();
    for end in 0..HEADER {
        assert_eq!(
            Statement::decode(&bytes[..end]).unwrap_err(),
            Error::Truncated
        );
    }
    let mut offset = HEADER;
    for record in statement.records() {
        for end in [
            offset,
            offset + PUBLIC_KEY_BYTES - 1,
            offset + PUBLIC_KEY_BYTES + 3,
            offset + PUBLIC_KEY_BYTES + 4 + record.message().len() - 1,
        ] {
            assert_eq!(
                Statement::decode(&bytes[..end]).unwrap_err(),
                Error::Truncated
            );
        }
        offset += PUBLIC_KEY_BYTES + 4 + record.message().len();
    }
    assert_eq!(offset, bytes.len());
    let mut trailing = bytes;
    trailing.push(0);
    assert_eq!(
        Statement::decode(&trailing).unwrap_err(),
        Error::TrailingBytes
    );
}

#[test]
fn exact_framing_rejects_short_long_and_extra_encodings() {
    let statement = statement(256);
    let proof = frame(&statement, &[0, 1, 2, 3]);
    for end in 0..proof.len() {
        assert!(ProofEnvelope::decode(&proof[..end]).is_err());
    }
    for (length, error) in [(3, Error::TrailingBytes), (5, Error::Truncated)] {
        let mut changed = proof.clone();
        write_u32(&mut changed, BODY_LENGTH, length);
        assert_eq!(ProofEnvelope::decode(&changed).unwrap_err(), error);
    }
    let mut changed = proof.clone();
    changed.push(0);
    assert_eq!(
        ProofEnvelope::decode(&changed).unwrap_err(),
        Error::TrailingBytes
    );
    let mut changed = proof;
    changed.splice(BODY..BODY, [0]); // No redundant padding after a length.
    assert_eq!(
        ProofEnvelope::decode(&changed).unwrap_err(),
        Error::TrailingBytes
    );
    let mut changed = statement.encode();
    changed.splice(HEADER + PUBLIC_KEY_BYTES..HEADER + PUBLIC_KEY_BYTES, [0]);
    assert!(Statement::decode(&changed).is_err());
}

#[test]
fn key_and_message_lengths_are_checked_before_copying() {
    for length in [0, PUBLIC_KEY_BYTES - 1, PUBLIC_KEY_BYTES + 1, 1952, 2592] {
        assert_eq!(
            PublicRecord::new(&vec![0; length], b"").unwrap_err(),
            Error::PublicKeyLength
        );
    }
    let message = vec![0; MAX_MESSAGE_BYTES + 1];
    assert!(PublicRecord::new(&[0; PUBLIC_KEY_BYTES], &message[..MAX_MESSAGE_BYTES]).is_ok());
    assert_eq!(
        PublicRecord::new(&[0; PUBLIC_KEY_BYTES], &message).unwrap_err(),
        Error::MessageLength
    );
    for length in [MAX_MESSAGE_BYTES + 1, usize::try_from(u32::MAX).unwrap()] {
        let mut bytes = raw_header(STATEMENT_MAGIC, 256);
        bytes.resize(HEADER + PUBLIC_KEY_BYTES + 4, 0);
        write_u32(&mut bytes, HEADER + PUBLIC_KEY_BYTES, length);
        // No payload is supplied: the declared budget fails before a copy/read.
        assert_eq!(Statement::decode(&bytes).unwrap_err(), Error::MessageLength);
    }
}

#[test]
fn maximum_statement_round_trips_and_total_message_budget_rejects() {
    let empty = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], b"").unwrap();
    let full = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], &vec![0; MAX_MESSAGE_BYTES]).unwrap();
    let mut records = vec![empty; MAX_RECORDS];
    for record in &mut records[..MAX_TOTAL_MESSAGE_BYTES / MAX_MESSAGE_BYTES] {
        *record = full.clone();
    }
    let statement = Statement::new(records.clone()).unwrap();
    let bytes = statement.encode();
    assert_eq!(bytes.len(), MAX_STATEMENT_BYTES);
    assert_eq!(Statement::decode(&bytes).unwrap(), statement);
    // Use a count of 256 to leave room under the whole-frame ceiling, so this
    // exercises the independent sum-of-messages budget in both constructors.
    records.truncate(256);
    records[16] = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], &[1]).unwrap();
    assert_eq!(
        Statement::new(records).unwrap_err(),
        Error::TotalMessageLength
    );
    let mut bytes = raw_header(STATEMENT_MAGIC, 256);
    for _ in 0..16 {
        bytes.extend_from_slice(full.public_key());
        bytes.extend_from_slice(&u32::try_from(MAX_MESSAGE_BYTES).unwrap().to_le_bytes());
        bytes.extend_from_slice(full.message());
    }
    bytes.extend_from_slice(full.public_key());
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    assert_eq!(
        Statement::decode(&bytes).unwrap_err(),
        Error::TotalMessageLength
    );
    bytes.resize(MAX_STATEMENT_BYTES + 1, 0);
    assert_eq!(
        Statement::decode(&bytes).unwrap_err(),
        Error::StatementLength
    );
}

#[test]
fn proof_limit_is_inclusive_and_checked_on_both_declared_and_actual_lengths() {
    let statement = statement(256);
    let mut bytes = frame(&statement, &[0]);
    for length in [
        0,
        MAX_PROOF_BODY_BYTES + 1,
        usize::try_from(u32::MAX).unwrap(),
    ] {
        write_u32(&mut bytes, BODY_LENGTH, length);
        assert_eq!(
            ProofEnvelope::decode(&bytes).unwrap_err(),
            Error::ProofLength
        );
    }
    write_u32(&mut bytes, BODY_LENGTH, MAX_PROOF_BODY_BYTES);
    bytes.resize(MAX_PROTOCOL_ENVELOPE_BYTES, 0);
    let envelope = ProofEnvelope::decode(&bytes).unwrap();
    assert_eq!(envelope.body.len(), MAX_PROOF_BODY_BYTES);
    assert_eq!(envelope.body.as_ptr(), bytes[BODY..].as_ptr());
    bytes.push(0);
    assert_eq!(
        ProofEnvelope::decode(&bytes).unwrap_err(),
        Error::ProofLength
    );
}

#[test]
fn expected_statement_substitution_rejects_count_key_message_and_order() {
    let original = statement(256);
    let proof = frame(&original, b"unverified");
    let mut variants = Vec::new();
    let mut records = original.records().to_vec();
    records[0] = PublicRecord::new(&[1; PUBLIC_KEY_BYTES], records[0].message()).unwrap();
    variants.push(Statement::new(records).unwrap());
    let mut records = original.records().to_vec();
    records[0] = PublicRecord::new(records[0].public_key(), b"changed").unwrap();
    variants.push(Statement::new(records).unwrap());
    let mut records = original.records().to_vec();
    records.swap(0, 1);
    variants.push(Statement::new(records).unwrap());
    variants.push(statement(1024));
    for changed in variants {
        assert_ne!(original.digest(), changed.digest());
        assert_eq!(
            bind_expected(&changed, &proof).unwrap_err(),
            Error::StatementMismatch
        );
    }
    for offset in HEADER..BODY_LENGTH {
        let mut changed = proof.clone();
        changed[offset] ^= 1;
        assert_eq!(
            bind_expected(&original, &changed).unwrap_err(),
            Error::StatementMismatch
        );
    }
    let mut changed = proof;
    write_u32(&mut changed, 24, 1024);
    assert_eq!(
        bind_expected(&original, &changed).unwrap_err(),
        Error::StatementMismatch
    );
}

#[test]
fn length_framing_binds_message_boundaries() {
    let original = statement(256);
    let mut left = original.records().to_vec();
    let mut right = left.clone();
    left[0] = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], b"a").unwrap();
    left[1] = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], b"bc").unwrap();
    right[0] = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], b"ab").unwrap();
    right[1] = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], b"c").unwrap();
    let left = Statement::new(left).unwrap();
    let right = Statement::new(right).unwrap();
    assert_ne!(left.digest(), right.digest());
}

#[test]
fn valid_framing_borrows_the_body_unchanged() {
    for count in [256, 1024, 32768, 65536] {
        let statement = statement(count);
        for body in [b"\0".as_slice(), &[255; 256], b"opening receipt"] {
            let proof = frame(&statement, body);
            let envelope = ProofEnvelope::decode(&proof).unwrap();
            assert_eq!(envelope.body, body);
            assert_eq!(envelope.body.as_ptr(), proof[BODY..].as_ptr());
        }
    }
}
