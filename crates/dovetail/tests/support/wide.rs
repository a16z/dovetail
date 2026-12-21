use super::engine as dovetail;
use dovetail::{
    encode_header_for, parameter_set_byte,
    protocol::{prove, verify, wire::ENVELOPE_FIXED_BYTES, PROOF_MAGIC},
    prove_with_stored_keys,
    stored_keys::{self, StoredKeys},
    Error, PublicRecord, Statement, HEADER_BYTES, PARAMETER_SET_OFFSET, SELECTED_SET,
};
use dovetail_mldsa::{bounded::BoundedVerifyingKey, scheme, Error as NativeError, ParameterSet};
use std::{
    collections::HashSet,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
};

const RECORDS: u32 = 256;

// Generate deterministic distinct keys with capacity retries.
fn signed_record(index: u32) -> (PublicRecord, Vec<u8>) {
    let message = index.to_le_bytes();
    let mut seed = [0_u8; 32];
    seed[..13].copy_from_slice(b"aerie-figures");
    seed[13] = parameter_set_byte(SELECTED_SET);
    seed[16..20].copy_from_slice(&message);
    for attempt in 0..=u32::MAX {
        seed[20..24].copy_from_slice(&attempt.to_le_bytes());
        let (key, secret) = scheme::keygen_internal(SELECTED_SET, &seed);
        let bounded = match BoundedVerifyingKey::new(SELECTED_SET, &key) {
            Err(NativeError::MatrixCapacity) => continue,
            result => result.unwrap(),
        };
        let signature = scheme::sign(SELECTED_SET, &secret, &message, b"", &[0; 32]).unwrap();
        match bounded.prepare(&message, &signature) {
            Err(NativeError::ChallengeCapacity) => continue,
            result => {
                result.unwrap();
            }
        }
        return (PublicRecord::new(&key, &message).unwrap(), signature);
    }
    panic!("capacity retries exhausted at record {index}");
}

fn generate() -> (Vec<u8>, Vec<u8>) {
    let (rows, signatures): (Vec<_>, Vec<_>) = (0..RECORDS).map(signed_record).unzip();
    let keys: HashSet<_> = rows.iter().map(PublicRecord::public_key).collect();
    assert_eq!(keys.len(), rows.len());
    let statement = Statement::new(rows).unwrap();
    let refs: Vec<_> = signatures.iter().map(Vec::as_slice).collect();
    let proof = prove(&statement, &refs).unwrap();
    let mut file = Vec::new();
    stored_keys::write(&statement, &mut file).unwrap();
    let check_stored = |file: &[u8], expected_expansions: usize| {
        let expanded = AtomicUsize::new(0);
        let stored = StoredKeys::new(SELECTED_SET, file, &expanded).unwrap();
        let cached = prove_with_stored_keys(&statement, &refs, Some(stored)).unwrap();
        assert_eq!(expanded.load(Ordering::Relaxed), expected_expansions);
        assert_eq!(cached.proof, proof);
    };
    check_stored(&file, 0);

    // The first key's hash follows its bytes and one block count per matrix polynomial.
    let params = SELECTED_SET.params();
    let hash_at = StoredKeys::HEADER_BYTES + params.public_key_bytes() + params.k() * params.l();
    file[hash_at] ^= 1;
    check_stored(&file, 1);
    (statement.encode(), proof)
}

// Share the verified round trip across refusal tests.
pub(crate) fn fixture() -> &'static (Statement, Vec<u8>) {
    static PUBLIC: OnceLock<(Statement, Vec<u8>)> = OnceLock::new();
    PUBLIC.get_or_init(|| {
        let (bytes, proof) = generate();
        let public = Statement::decode(&bytes).unwrap();
        let report = verify(&public, &proof).unwrap();
        assert_eq!(report.records(), RECORDS as usize);
        (public, proof)
    })
}

#[test]
fn real_signatures_round_trip() {
    let (statement, _) = fixture();
    assert_eq!(statement.records().len(), RECORDS as usize);
}

fn length(proof: &[u8], at: usize) -> usize {
    u32::from_le_bytes(proof[at..at + 4].try_into().unwrap()) as usize
}

const BODY: usize = ENVELOPE_FIXED_BYTES;
const HASH: usize = BODY + 12;
const PERMUTATION: usize = HASH + 12;

fn reduction_count(proof: &[u8]) -> usize {
    PERMUTATION + 16 * length(proof, PERMUTATION - 4)
}

fn native_length(proof: &[u8]) -> usize {
    HASH + length(proof, HASH - 4)
}

fn refuse_flip(at: usize) {
    let (statement, proof) = fixture();
    let mut changed = proof.clone();
    changed[at] ^= 1;
    assert!(
        verify(statement, &changed).is_err(),
        "accepted flip at {at}"
    );
}

macro_rules! flip {
    ($test:ident, $offset:expr) => {
        #[test]
        fn $test() {
            refuse_flip($offset);
        }
    };
}

flip!(magic, 0);
flip!(format_version, 16);
flip!(transcript_version, 18);
flip!(parameter_set, PARAMETER_SET_OFFSET);
flip!(mode, 21);
flip!(context, 22);
flip!(flags, 23);
flip!(records, 24);
flip!(statement_root, HEADER_BYTES);
flip!(manifest, HEADER_BYTES + 32);
flip!(body_length, BODY - 4);
flip!(body_magic, BODY);
flip!(hash_length, HASH - 4);
flip!(hash_magic, HASH);
flip!(permutation_count, PERMUTATION - 4);
flip!(permutation_words, PERMUTATION);
flip!(reduction_word_count, reduction_count(&fixture().1));
flip!(reduction_words, reduction_count(&fixture().1) + 4);
flip!(native_byte_count, native_length(&fixture().1));

#[test]
fn native_stream() {
    let (_, proof) = fixture();
    let start = native_length(proof) + 4;
    assert_eq!(start + length(proof, start - 4), proof.len());
    assert!(start < proof.len());
    for at in (start..proof.len()).step_by(8192) {
        refuse_flip(at);
    }
    refuse_flip(proof.len() - 1);
}

#[test]
fn truncated_and_extended() {
    let (statement, proof) = fixture();
    assert!(verify(statement, &proof[..proof.len() - 1]).is_err());
    let mut extended = proof.clone();
    extended.push(0);
    assert!(verify(statement, &extended).is_err());
}

#[test]
fn changed_last_message() {
    let (statement, proof) = fixture();
    let mut bytes = statement.encode();
    *bytes.last_mut().unwrap() ^= 1;
    let changed = Statement::decode(&bytes).unwrap();
    assert!(matches!(
        verify(&changed, proof),
        Err(Error::StatementMismatch)
    ));
}

#[test]
fn other_wide_envelope() {
    let (statement, proof) = fixture();
    let other = match SELECTED_SET {
        ParameterSet::MlDsa65 => ParameterSet::MlDsa87,
        ParameterSet::MlDsa87 => ParameterSet::MlDsa65,
        ParameterSet::MlDsa44 => unreachable!(),
    };
    let header = encode_header_for(PROOF_MAGIC, other, RECORDS as usize).unwrap();
    let mut foreign = proof.clone();
    foreign[..HEADER_BYTES].copy_from_slice(&header);
    let refuse = |bytes: &[u8]| {
        assert_eq!(&bytes[..HEADER_BYTES], header.as_slice());
        assert!(matches!(verify(statement, bytes), Err(Error::ParameterSet)));
    };
    refuse(&foreign);
}
