//! The verifier recomputes the `ParallelHash256` digest over the
//! ordered statement rows and compares it with all 32 bytes in the envelope.
//! The 123-byte session binds that digest, the setup manifest, the set,
//! versions, record count and work schedule before the commitment to G.

#[cfg(any(test, feature = "test-layout"))]
use crate::{
    codec::{encode_header_for, HEADER_BYTES},
    params::ParamSet,
    statement::digest_domain,
    Error, STATEMENT_MAGIC,
};
use crate::{FORMAT_VERSION, TRANSCRIPT_VERSION};
#[cfg(any(test, feature = "test-layout"))]
use dovetail_keccak::{parallel_hash256_chaining_values, parallel_hash256_root, shake256_64_batch};
use dovetail_mldsa::ParameterSet;

/// Width of the Dovetail v1 statement digest in bytes.
pub const STATEMENT_ROOT_BYTES: usize = crate::statement::STATEMENT_DIGEST_BYTES;

/// Canonical FIPS 204 numeric tag for a parameter set (`44`, `65`, or `87`).
#[must_use]
pub const fn parameter_set_tag(set: ParameterSet) -> u8 {
    crate::codec::parameter_set_byte(set)
}

#[cfg(any(test, feature = "test-layout"))]
fn statement_header<P: ParamSet>(count: usize) -> Result<[u8; HEADER_BYTES], Error> {
    encode_header_for(STATEMENT_MAGIC, P::SET, count)
}

/// Independent row-by-row reference for the two statement representations.
#[cfg(any(test, feature = "test-layout"))]
#[doc(hidden)]
pub fn statement_digest_for<P: ParamSet>(
    keys: &[&[u8]],
    messages: &[&[u8]],
) -> Result<[u8; STATEMENT_ROOT_BYTES], Error> {
    if keys.is_empty() || keys.len() != messages.len() || u32::try_from(keys.len()).is_err() {
        return Err(Error::RecordCount);
    }
    let mut bytes = statement_header::<P>(keys.len())?.to_vec();
    for (&key, &message) in keys.iter().zip(messages) {
        if key.len() != crate::public_key_bytes(P::SET) {
            return Err(Error::PublicKeyLength);
        }
        let length = u32::try_from(message.len()).map_err(|_| Error::LengthOverflow)?;
        bytes.extend(shake256_64_batch(&[key])[0]);
        bytes.extend(length.to_le_bytes());
        bytes.extend_from_slice(message);
    }
    let blocks: Vec<_> = bytes.chunks(8192).collect();
    Ok(parallel_hash256_root(
        &parallel_hash256_chaining_values(&blocks),
        8192,
        digest_domain(P::SET),
    ))
}

/// The bytes the session is opened on, as they are, with no hash over them:
/// `parameter set tag (1) || LE16(format version) || LE16(transcript version)
/// || LE64(records) || manifest digest (32) || statement digest (32) ||
/// LE64(schedule length) || work schedule`.
///
/// It binds what identifies an instance of the format beside the session's
/// domain: the parameter set, the two version numbers that the statement and
/// envelope headers carry ([`FORMAT_VERSION`] and [`TRANSCRIPT_VERSION`], in
/// the width and byte order of those headers), the record count, the setup
/// manifest (layout, schedule of the opening and library revision), the
/// statement through its digest, and the classes and exponents of the work
/// steps. The six fields in front have fixed widths and the schedule carries
/// its length, so the bytes determine every field. The channel frames them
/// with their length beside the session's domain.
#[must_use]
pub fn session_statement(
    set: ParameterSet,
    records: usize,
    manifest_digest: &[u8; 32],
    statement_root: &[u8; STATEMENT_ROOT_BYTES],
) -> Vec<u8> {
    session_statement_of(
        set,
        FORMAT_VERSION,
        TRANSCRIPT_VERSION,
        records,
        manifest_digest,
        statement_root,
        &dovetail_proof::work::schedule(),
    )
}

/// [`session_statement`] with the three constants of a build as arguments:
/// the two version numbers and the work schedule.
fn session_statement_of(
    set: ParameterSet,
    format_version: u16,
    transcript_version: u16,
    records: usize,
    manifest_digest: &[u8; 32],
    statement_root: &[u8; STATEMENT_ROOT_BYTES],
    schedule: &[u8],
) -> Vec<u8> {
    let mut bytes =
        Vec::with_capacity(1 + 2 + 2 + 8 + 32 + STATEMENT_ROOT_BYTES + 8 + schedule.len());
    bytes.push(parameter_set_tag(set));
    bytes.extend_from_slice(&format_version.to_le_bytes());
    bytes.extend_from_slice(&transcript_version.to_le_bytes());
    bytes.extend_from_slice(&(records as u64).to_le_bytes());
    bytes.extend_from_slice(manifest_digest);
    bytes.extend_from_slice(statement_root);
    bytes.extend_from_slice(&(schedule.len() as u64).to_le_bytes());
    bytes.extend_from_slice(schedule);
    bytes
}

#[cfg(any(test, feature = "test-layout"))]
mod test_support;

#[cfg(any(test, feature = "test-layout"))]
#[doc(hidden)]
pub use test_support::{session_statement_with, SessionConstant};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{MlDsa44, MlDsa65, MlDsa87};
    use crate::statement::{
        max_statement_bytes, BinaryStatementFor, PublicRecordFor, StatementFor, StatementViewFor,
        RECORD_LENGTH_PREFIX_BYTES,
    };
    use crate::{MAX_MESSAGE_BYTES, MAX_TOTAL_MESSAGE_BYTES};

    /// Complete canonical files at the inclusive limits and one byte beyond.
    /// Use 256 records so the whole-file cap cannot mask a message error.
    #[test]
    fn statement_digest_at_the_message_limits() {
        fn check<P: ParamSet>() {
            let key_bytes = crate::public_key_bytes(P::SET);
            let key = vec![0x3c; key_bytes];
            let empty = PublicRecordFor::<P>::new(&key, &[]).unwrap();
            let full = PublicRecordFor::<P>::new(&key, &vec![0; MAX_MESSAGE_BYTES]).unwrap();
            let mut rows = vec![empty; 256];
            let slots = MAX_TOTAL_MESSAGE_BYTES / MAX_MESSAGE_BYTES;
            rows[..slots].fill(full);
            let statement = StatementFor::<P>::new(rows).unwrap();
            let bytes = statement.encode();
            assert_eq!(StatementFor::<P>::decode(&bytes).unwrap(), statement);
            let file = BinaryStatementFor::<P>::decode(bytes.clone()).unwrap();
            let (keys, messages) = StatementViewFor::Binary(&file).row_slices();
            let digest = statement_digest_for::<P>(&keys, &messages).unwrap();
            assert_eq!(digest, statement.digest());

            // A full first message and the first empty message, respectively.
            let first = HEADER_BYTES + key_bytes;
            let next = first + slots * (key_bytes + RECORD_LENGTH_PREFIX_BYTES + MAX_MESSAGE_BYTES);
            for (at, length, expected) in [
                (first, MAX_MESSAGE_BYTES + 1, Error::MessageLength),
                (next, 1, Error::TotalMessageLength),
            ] {
                let mut altered = bytes.clone();
                let start = at + RECORD_LENGTH_PREFIX_BYTES;
                altered[at..start].copy_from_slice(&u32::try_from(length).unwrap().to_le_bytes());
                altered.insert(start, 0);
                assert!(altered.len() <= max_statement_bytes(P::SET));
                assert_eq!(StatementFor::<P>::decode(&altered).unwrap_err(), expected);
                assert_eq!(
                    BinaryStatementFor::<P>::decode(altered).unwrap_err(),
                    expected
                );
            }
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    /// Compare owned and indexed verifier inputs with the public encoder.
    #[test]
    fn statement_digest_matches_owned_and_indexed_rows() {
        fn check<P: ParamSet>() {
            let key_bytes = crate::public_key_bytes(P::SET);
            let records: Vec<_> = (0..256_usize)
                .map(|idx| {
                    let mut key = vec![0_u8; key_bytes];
                    key[0] = idx as u8;
                    key[key_bytes - 1] = (idx.wrapping_mul(37)) as u8;
                    let msg = if idx.is_multiple_of(11) {
                        Vec::new()
                    } else {
                        vec![(idx ^ 0x5a) as u8; (idx % 17) + 1]
                    };
                    PublicRecordFor::<P>::new(&key, &msg).expect("record")
                })
                .collect();
            let owned = StatementFor::<P>::new(records).expect("owned statement");
            let indexed =
                BinaryStatementFor::<P>::decode(owned.encode()).expect("indexed statement");
            let (owned_keys, owned_msgs) = StatementViewFor::Records(&owned).row_slices();
            let (indexed_keys, indexed_msgs) = StatementViewFor::Binary(&indexed).row_slices();

            let from_owned =
                statement_digest_for::<P>(&owned_keys, &owned_msgs).expect("owned digest");
            let from_indexed =
                statement_digest_for::<P>(&indexed_keys, &indexed_msgs).expect("indexed digest");
            assert_eq!(from_owned, owned.digest());
            assert_eq!(from_indexed, from_owned);
            assert_eq!(StatementViewFor::Binary(&indexed).digest(), from_owned);

            assert_eq!(
                statement_digest_for::<P>(&[], &[]).unwrap_err(),
                Error::RecordCount
            );
            assert_eq!(
                statement_digest_for::<P>(&owned_keys, &owned_msgs[..255]).unwrap_err(),
                Error::RecordCount
            );
            let mut short_keys = owned_keys.clone();
            short_keys[0] = &owned_keys[0][..key_bytes - 1];
            assert_eq!(
                statement_digest_for::<P>(&short_keys, &owned_msgs).unwrap_err(),
                Error::PublicKeyLength
            );
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    #[test]
    fn session_statement_depends_on_every_field() {
        let manifest = [0x5a_u8; 32];
        let root = [0xc3_u8; 32];
        let base = session_statement(ParameterSet::MlDsa44, 256, &manifest, &root);
        let mut other_manifest = manifest;
        other_manifest[31] ^= 1;
        let mut other_root = root;
        other_root[0] ^= 1;
        // One bit in the upper half of the 32-byte digest, and its last byte.
        let mut upper_root = root;
        upper_root[16] ^= 1;
        let mut last_root = root;
        last_root[31] ^= 0x80;
        let others = [
            session_statement(ParameterSet::MlDsa65, 256, &manifest, &root),
            session_statement(ParameterSet::MlDsa87, 256, &manifest, &root),
            session_statement(ParameterSet::MlDsa44, 1024, &manifest, &root),
            session_statement(ParameterSet::MlDsa44, 256, &other_manifest, &root),
            session_statement(ParameterSet::MlDsa44, 256, &manifest, &other_root),
            session_statement(ParameterSet::MlDsa44, 256, &manifest, &upper_root),
            session_statement(ParameterSet::MlDsa44, 256, &manifest, &last_root),
            session_statement(ParameterSet::MlDsa44, 256, &root, &manifest),
        ];
        for (at, other) in others.iter().enumerate() {
            assert_ne!(*other, base, "field {at}");
            assert!(!others[..at].contains(other), "field {at}");
        }

        // The three constants of the build: the unchanged case is the session
        // statement itself, and each changed constant gives another value.
        let with =
            |changed| session_statement_with(changed, ParameterSet::MlDsa44, 256, &manifest, &root);
        assert_eq!(with(SessionConstant::Unchanged), base);
        let mut seen = others.to_vec();
        seen.push(base.clone());
        for changed in [
            SessionConstant::FormatVersion,
            SessionConstant::TranscriptVersion,
            SessionConstant::WorkSchedule,
        ] {
            let other = with(changed);
            assert!(!seen.contains(&other), "{changed:?}");
            seen.push(other);
        }
        // The two version numbers in each other's place.
        assert_ne!(
            session_statement_of(ParameterSet::MlDsa44, 7, 9, 256, &manifest, &root, &[]),
            session_statement_of(ParameterSet::MlDsa44, 9, 7, 256, &manifest, &root, &[])
        );

        // The bytes, written out: the two version numbers follow the set tag
        // as in the headers (16 bits each, little-endian), and the schedule
        // is the last field and carries its length. They fit the channel's
        // bound on an instance statement.
        let schedule = dovetail_proof::work::schedule();
        let mut record = vec![44_u8];
        record.extend_from_slice(&[1, 0, 1, 0]);
        assert_eq!((FORMAT_VERSION, TRANSCRIPT_VERSION), (1, 1));
        record.extend_from_slice(&256_u64.to_le_bytes());
        record.extend_from_slice(&manifest);
        record.extend_from_slice(&root);
        record.extend_from_slice(&(schedule.len() as u64).to_le_bytes());
        record.extend_from_slice(&schedule);
        assert_eq!(record.len(), 1 + 2 + 2 + 8 + 32 + 32 + 8 + 38);
        assert_eq!(base[45..77], root);
        assert_eq!(base[77..85], 38_u64.to_le_bytes());
        assert_eq!(base, record);
        assert!(base.len() <= dovetail_proof::transcript::MAX_EVENT_BYTES);
    }

    /// Pin the 18 Dovetail v1 classes and the separate lift independently of
    /// the encoder used by the session statement.
    const WORK_SCHEDULE_BYTES: [u8; 38] = [
        0x00, 0x01, 0x01, 0x02, 0x02, 0x01, 0x03, 0x03, // arithmetic and native
        0x0a, 0x01, 0x0b, 0x04, 0x0c, 0x03, // sampler
        0x16, 0x01, 0x17, 0x01, 0x18, 0x03, // bit test and shared sum-check rounds
        0x19, 0x06, 0x1a, 0x02, 0x1b, 0x01, 0x1c, 0x01, 0x1d, 0x01, 0x1e, 0x01, // hash
        0x21, 0x02, 0x25, 0x01, 0x26, 0x09, // sampler reduction, lane start, lift
    ];

    /// The session statement ends with the length of the work schedule and
    /// the schedule's bytes, and those bytes are the ones written out above,
    /// for each of the three parameter sets.
    #[test]
    fn session_statement_holds_the_written_out_work_schedule() {
        let schedule = dovetail_proof::work::schedule();
        assert_eq!(schedule.len(), WORK_SCHEDULE_BYTES.len());
        for (at, (got, want)) in schedule
            .chunks(2)
            .zip(WORK_SCHEDULE_BYTES.chunks(2))
            .enumerate()
        {
            assert_eq!(
                got, want,
                "pair {at} of the work schedule (class byte, exponent)"
            );
        }
        let root = [0x5a_u8; STATEMENT_ROOT_BYTES];
        for set in [
            ParameterSet::MlDsa44,
            ParameterSet::MlDsa65,
            ParameterSet::MlDsa87,
        ] {
            let statement = session_statement(set, 256, &[0x3c; 32], &root);
            let tail = statement.len() - WORK_SCHEDULE_BYTES.len();
            assert_eq!(tail, 85);
            assert_eq!(statement[tail - 8..tail], 38_u64.to_le_bytes());
            assert_eq!(statement[tail..], WORK_SCHEDULE_BYTES);
        }
    }
}
