use super::*;

/// The Dovetail v1 32-byte `ParallelHash256` digest over the header, key hashes and framed messages.
pub(super) fn statement_root_of(statement: &Statement) -> [u8; 32] {
    let key_slices: Vec<&[u8]> = statement
        .records()
        .iter()
        .map(|r| r.public_key().as_slice())
        .collect();
    let messages: Vec<&[u8]> = statement
        .records()
        .iter()
        .map(PublicRecord::message)
        .collect();
    binding::statement_digest_for::<P>(&key_slices, &messages).expect("statement digest")
}

/// `statement` with one byte of the key of record 0 changed.
pub(super) fn with_key_byte_changed(statement: &Statement) -> Statement {
    let mut records = statement.records().to_vec();
    let mut key = records[0].public_key().to_vec();
    key[32] ^= 0x01;
    records[0] = PublicRecord::new(&key, records[0].message()).expect("changed key record");
    Statement::new(records).expect("statement with a changed key")
}

/// `statement` with one byte of the message of record 0 changed.
pub(super) fn with_message_byte_changed(statement: &Statement) -> Statement {
    let mut records = statement.records().to_vec();
    let mut message = records[0].message().to_vec();
    assert!(!message.is_empty(), "test message must be non-empty");
    message[0] ^= 0x01;
    records[0] =
        PublicRecord::new(records[0].public_key(), &message).expect("changed message record");
    Statement::new(records).expect("statement with a changed message")
}

/// `statement` with records 0 and 1 in each other's place.
pub(super) fn with_two_records_swapped(statement: &Statement) -> Statement {
    let mut records = statement.records().to_vec();
    records.swap(0, 1);
    Statement::new(records).expect("statement with two records swapped")
}

/// `statement` with the keys of records 0 and 1 in each other's place and
/// their messages where they were.
pub(super) fn with_two_keys_swapped(statement: &Statement) -> Statement {
    let mut records = statement.records().to_vec();
    assert_ne!(records[0].public_key(), records[1].public_key());
    let (first, second) = (records[0].clone(), records[1].clone());
    records[0] = PublicRecord::new(second.public_key(), first.message()).expect("record 0");
    records[1] = PublicRecord::new(first.public_key(), second.message()).expect("record 1");
    Statement::new(records).expect("statement with two keys swapped")
}

/// A proof made by a build with another format version, another transcript
/// version or another work schedule is refused by this engine's verifier: the
/// three constants reach every challenge through the session statement, the
/// two sessions differ from the first draw on, and the first check that
/// depends on a draw refuses. The envelope of such a proof is this engine's
/// (identifier, count, statement root and manifest digest), so the refusal is
/// not an envelope refusal. Control: the same prover path with no constant
/// changed gives the honest proof, byte for byte, and it is accepted.
/// Change only the bytes absorbed by the session serializer, keeping both
/// tags, the count and both binding fields of the accepted proof.
pub(super) fn check_session_constants(statement: &Statement, slices: &[&[u8]], honest: &[u8]) {
    use dovetail_types::binding::SessionConstant;

    let prove_under = |changed| {
        prove_inner(
            statement,
            slices,
            None,
            ProverAttack::SessionOfAnotherBuild(changed),
        )
        .expect("the prover of the other build proves")
    };

    let control = prove_under(SessionConstant::Unchanged);
    assert_eq!(control, honest, "control: no constant changed");
    verify(statement, &control).expect("control accepted");

    for changed in [
        SessionConstant::FormatVersion,
        SessionConstant::TranscriptVersion,
        SessionConstant::WorkSchedule,
    ] {
        let proof = prove_under(changed);
        assert_ne!(proof, honest, "{changed:?}");
        let envelope = ProofEnvelope::decode_for::<P>(&proof).expect("envelope of this format");
        let honest_envelope = ProofEnvelope::decode_for::<P>(honest).expect("honest envelope");
        assert_eq!(envelope.records, honest_envelope.records, "{changed:?}");
        assert_eq!(envelope.statement, honest_envelope.statement, "{changed:?}");
        assert_eq!(envelope.manifest, honest_envelope.manifest, "{changed:?}");
        assert_eq!(
            verify(statement, &proof).unwrap_err(),
            Error::InvalidProof,
            "{changed:?}"
        );
        assert_eq!(last_fail_stage(), "hash_and_bridge", "{changed:?}");
    }
}

/// Refuse only at the ordered statement comparison, before the first commitment.
pub(super) fn refuse_changed_rows(changed: &Statement, proof: &[u8]) {
    assert_ne!(changed.digest(), proof[ROOT_AT]);
    assert_eq!(statement_root_of(changed), changed.digest());
    let _ = super::take_transcript_events();
    assert_eq!(
        verify(changed, proof).unwrap_err(),
        Error::StatementMismatch
    );
    assert_eq!(last_fail_stage(), "envelope_bind");
    assert_eq!(super::take_transcript_events().len(), 0);
}

/// Construct a pair with identical concatenation if message lengths are omitted.
/// The common suffix starts at row two and both first keys are identical.
pub(super) fn length_split_pair(statement: &Statement) -> [Statement; 2] {
    use crate::statement_digest_reference::shake64;

    let key = statement.records()[0].public_key();
    let split = |key_bytes: fn(&[u8]) -> Vec<u8>| {
        let mut left = statement.records().to_vec();
        let mut right = left.clone();
        let mut first = key_bytes(key);
        first.push(0x42);
        let mut second = vec![0x42];
        second.extend_from_slice(&key_bytes(key));
        left[0] = PublicRecord::new(key, &first).unwrap();
        left[1] = PublicRecord::new(key, &[]).unwrap();
        right[0] = PublicRecord::new(key, &[]).unwrap();
        right[1] = PublicRecord::new(key, &second).unwrap();
        let lengthless = |rows: &[PublicRecord]| {
            let mut bytes = Vec::new();
            for row in &rows[..2] {
                bytes.extend_from_slice(&key_bytes(row.public_key()));
                bytes.extend_from_slice(row.message());
            }
            bytes
        };
        assert_eq!(lengthless(&left), lengthless(&right));
        assert_eq!(left[2..], right[2..]);
        let pair = [
            Statement::new(left).unwrap(),
            Statement::new(right).unwrap(),
        ];
        for side in &pair {
            assert_eq!(statement_root_of(side), side.digest());
        }
        assert_ne!(pair[0].digest(), pair[1].digest());
        pair
    };
    // Keep the raw statement encoding control and sign the split that
    // matches the key hashes in the statement digest.
    let _ = split(<[u8]>::to_vec);
    split(|raw| shake64(raw).to_vec())
}

/// Test constructor limits before hashing. One extra byte crosses each limit.
#[cfg(feature = "test-hooks")]
fn check_message_limits(statement: &Statement) {
    let key = statement.records()[0].public_key();
    let bytes = vec![0; crate::MAX_MESSAGE_BYTES + 1];
    assert_eq!(
        PublicRecord::new(key, &bytes).unwrap_err(),
        Error::MessageLength
    );
    let full = PublicRecord::new(key, &bytes[..crate::MAX_MESSAGE_BYTES]).unwrap();
    let slots = crate::MAX_TOTAL_MESSAGE_BYTES / crate::MAX_MESSAGE_BYTES;
    assert_eq!(slots * full.message().len(), crate::MAX_TOTAL_MESSAGE_BYTES);
    let mut rows = vec![PublicRecord::new(key, &[]).unwrap(); statement.records().len()];
    rows[..slots].fill(full);
    let exact = Statement::new(rows).expect("exact total admitted");
    let mut over = exact.records().to_vec();
    over[slots] = PublicRecord::new(key, &[0]).unwrap();
    assert_eq!(Statement::new(over).unwrap_err(), Error::TotalMessageLength);
}

/// The same proof must bind the same digest for owned and indexed records.
#[cfg(feature = "test-hooks")]
fn check_indexed_digest(statement: &Statement, changed: &Statement, proof: &[u8]) {
    let file = BinaryStatement::decode(statement.encode()).unwrap();
    let indexed = StatementView::Binary(&file);
    let (keys, messages) = indexed.row_slices();
    assert_eq!(
        binding::statement_digest_for::<P>(&keys, &messages).unwrap(),
        statement.digest()
    );
    assert_eq!(
        verify_admitting(indexed, proof).unwrap().records(),
        statement.records().len()
    );
    let other = BinaryStatement::decode(changed.encode()).unwrap();
    let _ = super::take_transcript_events();
    assert_eq!(
        verify_admitting(StatementView::Binary(&other), proof).unwrap_err(),
        Refusal::Other(Error::StatementMismatch)
    );
    assert_eq!(last_fail_stage(), "envelope_bind");
    assert_eq!(super::take_transcript_events().len(), 0);
}

/// Forcing only the digest leaves the changed representative visible to hash replay.
/// Forcing both restores the honest proof's inputs to every downstream check.
#[cfg(feature = "test-hooks")]
fn check_forced_digest(statement: &Statement, changed: &Statement, proof: &[u8]) {
    use dovetail_tables::{profile::LaneProfile, public::RecordKeys};
    let seam = |forced_mus| StatementBindingSeam {
        forced_root: Some(statement.digest()),
        forced_mus,
    };
    assert_eq!(
        verify_admitting_with_statement_seam(changed, proof, seam(None)).unwrap_err(),
        Refusal::Other(Error::InvalidProof)
    );
    assert_eq!(last_fail_stage(), "hash_and_bridge");
    let (keys, messages) = StatementView::from(statement).row_slices();
    let lane = LaneProfile::new(P::SET, keys.len()).unwrap();
    let admitted = RecordKeys::for_verifier(lane, &keys).unwrap();
    let hashes = admitted.tables().key_hashes().unwrap();
    let mus = message_representatives(&messages, hashes).unwrap();
    verify_admitting_with_statement_seam(changed, proof, seam(Some(mus))).unwrap();
}

/// Check ordered statement digest binding at every count on fresh or kept setup.
#[cfg(feature = "test-hooks")]
pub(super) fn check_statement_digest(statement: &Statement, control: &[u8]) {
    assert_eq!(control[ROOT_AT], statement.digest());
    assert_eq!(statement_root_of(statement), statement.digest());

    // Later repeated occurrences only: key zero's first occurrence stays untouched.
    let mut rows = statement.records().to_vec();
    assert_eq!(rows[0].public_key(), rows[36].public_key());
    assert_eq!(rows[36].public_key(), rows[72].public_key());
    assert_ne!(rows[36].message(), rows[72].message());
    rows.swap(36, 72);
    refuse_changed_rows(&Statement::new(rows).unwrap(), control);

    // Move one byte across a record boundary.
    let mut rows = statement.records().to_vec();
    let mut first = rows[0].message().to_vec();
    let mut second = vec![first.pop().unwrap()];
    second.extend_from_slice(rows[1].message());
    rows[0] = PublicRecord::new(rows[0].public_key(), &first).unwrap();
    rows[1] = PublicRecord::new(rows[1].public_key(), &second).unwrap();
    refuse_changed_rows(&Statement::new(rows).unwrap(), control);
    let _ = length_split_pair(statement);
    check_message_limits(statement);

    // Swap two records and swap two keys alone.
    refuse_changed_rows(&with_two_records_swapped(statement), control);
    refuse_changed_rows(&with_two_keys_swapped(statement), control);

    // The extra half of a old format-width field occupies the manifest slot.
    let mut wide = control[..ROOT_AT.end].to_vec();
    wide.extend_from_slice(&[0xa5; 32]);
    wide.extend_from_slice(&control[ROOT_AT.end..]);
    let repaired = with_the_body_length_read_here_mended(&wide);
    let decoded = ProofEnvelope::decode_for::<P>(&repaired).unwrap();
    assert_eq!(decoded.statement, statement.digest());
    assert_eq!(decoded.manifest, [0xa5; 32]);
    assert_ne!(decoded.manifest, control[MANIFEST_AT]);
    let _ = super::take_transcript_events();
    assert_eq!(
        verify(statement, &repaired).unwrap_err(),
        Error::StatementMismatch
    );
    assert_eq!(last_fail_stage(), "envelope_bind");
    assert_eq!(super::take_transcript_events().len(), 0);

    let changed = with_message_byte_changed(statement);
    refuse_changed_rows(&changed, control);
    check_indexed_digest(statement, &changed, control);
    check_forced_digest(statement, &changed, control);
}
