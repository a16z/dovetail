//! The prover with stored key expansions against the prover without them,
//! and the library's verifier on its proofs.
#![forbid(unsafe_code)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]
#![cfg(feature = "prover")]

use dovetail::mldsa44::{
    protocol,
    stored_keys::{self, StoredKeys},
    PublicRecord, Statement, PUBLIC_KEY_BYTES,
};
use dovetail_mldsa::{scheme, ParameterSet};
use std::sync::atomic::{AtomicUsize, Ordering};

const RECORDS: usize = 256;
/// Record `i` has key `i % KEYS`: the first 56 keys have two records each
/// and the other 144 have one.
const KEYS: u8 = 200;

/// The offset of the key hash in an entry, behind the key bytes and the
/// sixteen block counts, and that of the first matrix coefficient.
const HASH_AT: usize = PUBLIC_KEY_BYTES + 16;
const MATRIX_AT: usize = HASH_AT + 64;

/// A record whose key has no other record: its key is the distinct key at
/// the same place.
const REPLACED: usize = 150;

/// A statement of 256 records under 200 keys with its signatures, and the
/// same records under the keys in the opposite order.
struct Fixture {
    statement: Statement,
    reversed: Statement,
    /// The statement with the key of record 150 replaced by a key that
    /// signed nothing.
    replaced: Statement,
    signatures: Vec<Vec<u8>>,
}

impl Fixture {
    fn new() -> Self {
        let set = ParameterSet::MlDsa44;
        let message = b"stored key expansions";
        let pairs: Vec<_> = (0..KEYS)
            .map(|key| scheme::keygen_internal(set, &[31 + key; 32]))
            .collect();
        let owner = |record: usize| record % usize::from(KEYS);
        let statement = |owner: &dyn Fn(usize) -> usize| {
            let records = (0..RECORDS)
                .map(|record| PublicRecord::new(&pairs[owner(record)].0, message).unwrap())
                .collect();
            Statement::new(records).unwrap()
        };
        let other = scheme::keygen_internal(set, &[9; 32]).0;
        let replaced = (0..RECORDS)
            .map(|record| {
                let key = if record == REPLACED {
                    &other
                } else {
                    &pairs[owner(record)].0
                };
                PublicRecord::new(key, message).unwrap()
            })
            .collect();
        let signatures = (0..RECORDS)
            .map(|record| {
                let secret = &pairs[owner(record)].1;
                scheme::sign(set, secret, message, b"", &[7; 32]).unwrap()
            })
            .collect();
        Self {
            statement: statement(&owner),
            reversed: statement(&|record| usize::from(KEYS) - 1 - owner(record)),
            replaced: Statement::new(replaced).unwrap(),
            signatures,
        }
    }

    fn signatures(&self) -> Vec<&[u8]> {
        self.signatures.iter().map(Vec::as_slice).collect()
    }

    /// The proof with the stored keys of `file`, and the number of
    /// expansions that the prover made from key bytes.
    fn prove_with(&self, file: &[u8]) -> (Result<Vec<u8>, dovetail::mldsa44::Error>, usize) {
        self.prove_statement_with(&self.statement, file)
    }

    /// [`Self::prove_with`] for `statement` and the signatures of the
    /// fixture.
    fn prove_statement_with(
        &self,
        statement: &Statement,
        file: &[u8],
    ) -> (Result<Vec<u8>, dovetail::mldsa44::Error>, usize) {
        let expanded = AtomicUsize::new(0);
        let stored = StoredKeys::new(ParameterSet::MlDsa44, file, &expanded).unwrap();
        let proof = protocol::prove_with_stored_keys(statement, &self.signatures(), Some(stored));
        let proof = proof.map(|result| {
            assert_eq!(result.distinct_keys, usize::from(KEYS));
            result.proof
        });
        (proof, expanded.load(Ordering::Relaxed))
    }
}

fn file_of(statement: &Statement) -> Vec<u8> {
    let mut file = Vec::new();
    let entries = stored_keys::write(statement, &mut file).unwrap();
    assert_eq!(entries, usize::from(KEYS));
    assert_eq!(
        file.len(),
        StoredKeys::HEADER_BYTES + entries * StoredKeys::entry_bytes(ParameterSet::MlDsa44)
    );
    file
}

/// The proof with the stored keys of the statement is the proof without
/// them, byte for byte, no key is expanded from its bytes, and the verifier,
/// which reads no stored key, accepts it.
#[test]
fn the_proof_with_stored_keys_is_the_proof_without_them() {
    let fixture = Fixture::new();
    let reference = protocol::prove(&fixture.statement, &fixture.signatures()).unwrap();
    let mut file = file_of(&fixture.statement);
    let (proof, expanded) = fixture.prove_with(&file);
    assert_eq!(proof.unwrap(), reference);
    assert_eq!(expanded, 0);
    let report = protocol::verify(&fixture.statement, &reference).unwrap();
    assert_eq!(report.records(), RECORDS);

    // A bad hash triggers one fresh expansion for a single-use key or a
    // repeated key. Both recover the exact proof the verifier accepted.
    for key in [REPLACED, 3] {
        let entry = StoredKeys::HEADER_BYTES + key * StoredKeys::entry_bytes(ParameterSet::MlDsa44);
        file[entry + HASH_AT] ^= 1;
        let (proof, expanded) = fixture.prove_with(&file);
        assert_eq!(expanded, 1, "key {key}");
        assert_eq!(
            proof.expect("recover from a damaged hash"),
            reference,
            "key {key}"
        );
        file[entry + HASH_AT] ^= 1;
    }
}

/// With the stored keys of another statement every entry holds the bytes of
/// another key. Each distinct key falls back exactly once, including keys
/// used by just one record. The proof is the proof without stored keys.
#[test]
fn stored_keys_of_another_statement_change_no_proof_byte() {
    let fixture = Fixture::new();
    let reference = protocol::prove(&fixture.statement, &fixture.signatures()).unwrap();
    let (proof, expanded) = fixture.prove_with(&file_of(&fixture.reversed));
    assert_eq!(proof.unwrap(), reference);
    assert_eq!(expanded, usize::from(KEYS));
}

/// A different canonical matrix coefficient leaves the key hash intact.
/// Either the prover refuses the input or the verifier refuses the proof.
#[test]
fn a_stored_key_with_a_changed_matrix_gives_no_accepted_proof() {
    let fixture = Fixture::new();
    let file = file_of(&fixture.statement);
    for key in [REPLACED, 3] {
        let entry = StoredKeys::HEADER_BYTES + key * StoredKeys::entry_bytes(ParameterSet::MlDsa44);
        let mut damaged = file.clone();
        let cell = &mut damaged[entry + MATRIX_AT..entry + MATRIX_AT + 4];
        let value = i32::from_le_bytes((&*cell).try_into().unwrap());
        let other = if value == 0 { 1 } else { value - 1 };
        cell.copy_from_slice(&other.to_le_bytes());
        let (proof, expanded) = fixture.prove_with(&damaged);
        assert_eq!(expanded, 0, "key {key} used the stored matrix");
        if let Ok(proof) = proof {
            assert!(
                protocol::verify(&fixture.statement, &proof).is_err(),
                "key {key}"
            );
        }
    }
}

/// The signing key's stored hash belongs to a different public key. After
/// expanding the statement's actual key the prover must refuse the signature.
#[test]
fn the_prover_refuses_stored_values_from_a_different_signing_key() {
    let fixture = Fixture::new();
    let signing = file_of(&fixture.statement);
    let mut file = file_of(&fixture.replaced);
    // Behind the key bytes of the entry: the block counts, the hash, the
    // matrix and the vector of the key that signed record 150.
    let entry =
        StoredKeys::HEADER_BYTES + REPLACED * StoredKeys::entry_bytes(ParameterSet::MlDsa44);
    let values = entry + PUBLIC_KEY_BYTES..entry + StoredKeys::entry_bytes(ParameterSet::MlDsa44);
    file[values.clone()].copy_from_slice(&signing[values]);
    let (proof, expanded) = fixture.prove_statement_with(&fixture.replaced, &file);
    assert_eq!(expanded, 1, "expand the replacement key once");
    let expected = protocol::prove(&fixture.replaced, &fixture.signatures()).unwrap_err();
    assert_eq!(proof.unwrap_err(), expected);
}
