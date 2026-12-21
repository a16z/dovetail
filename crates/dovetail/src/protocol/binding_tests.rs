//! Pin the session domain against the public API and verifier.

use crate::api::mldsa44::statement::{DIGEST_DOMAIN, PUBLIC_KEY_BYTES};
use crate::codec::{decode_header_reader_expecting, encode_header_for, Reader, HEADER_BYTES};
use crate::mldsa44::{PublicRecord, Statement};
use crate::params::{MlDsa44, ParamSet};
use crate::STATEMENT_MAGIC;
use dovetail_hash::mldsa44::{
    self as hash, claims::BinarySourceOwner, layout::MU_BYTES, Challenger, HashProof, Profile,
};
use dovetail_keccak_gkr::{Draw, F};
use dovetail_mldsa::ParameterSet;
use dovetail_proof::transcript::MAX_EVENT_BYTES;
use dovetail_types::wire::{self, proof_domain};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;

fn statement_header<P: ParamSet>(count: usize) -> Result<[u8; HEADER_BYTES], crate::Error> {
    encode_header_for(STATEMENT_MAGIC, P::SET, count)
}

/// A challenger that keeps the labels it is asked to observe before its
/// first draw, which are the labels of a relation's binding.
#[derive(Default)]
struct BindingLabels {
    labels: Vec<Vec<u8>>,
    draws: u64,
}

impl Challenger for BindingLabels {
    fn observe_label(&mut self, label: &[u8]) {
        if self.draws == 0 {
            self.labels.push(label.to_vec());
        }
    }

    fn observe(&mut self, _: F) {}

    fn sample(&mut self) -> F {
        self.draws += 1;
        F::new(self.draws, 1)
    }

    fn sample_at(&mut self, _: Draw) -> F {
        self.sample()
    }
}

/// The label under which the hash relation absorbs the message
/// representatives when it binds them itself. Read from the relation: it
/// is the one label that its binding observes when it runs alone and
/// leaves out in a session that has bound its inputs, beside the bytes of
/// the commitment. The protocol verifier runs the relation in a bound
/// session, so its transcript holds no such label.
fn representatives_label() -> Vec<u8> {
    let profile = Profile::new(64).expect("admitted record count");
    let commitment = vec![0x51_u8; 32];
    let owner = BinarySourceOwner::new(&profile, commitment.clone()).expect("owner");
    let mus = vec![[0_u8; MU_BYTES]; profile.records()];
    let [permutation, reduction] = HashProof::lengths(&profile);
    let proof = HashProof {
        permutation: vec![F::ZERO; permutation],
        reduction: vec![F::ZERO; reduction],
    };
    let mut alone = BindingLabels::default();
    assert!(hash::verify(&profile, &owner, &mus, &proof, &mut alone).is_err());
    let mut bound = BindingLabels::default();
    assert!(hash::verify_in_bound_session(&profile, &owner, &mus, &proof, &mut bound).is_err());
    let mut own = alone.labels;
    for label in bound.labels.iter().chain([&commitment]) {
        let at = own
            .iter()
            .position(|kept| kept == label)
            .expect("a label of the binding that runs alone");
        own.remove(at);
    }
    assert_eq!(own.len(), 1, "one label for the representatives");
    own.remove(0)
}

/// The values of byte `at` of the 28-byte statement header that the
/// binary reader of the statement admits.
fn admitted_header_values(at: usize) -> Vec<u8> {
    (0..=u8::MAX)
        .filter(|&value| {
            let mut bytes = statement_header::<MlDsa44>(256).unwrap();
            bytes[at] = value;
            decode_header_reader_expecting(&mut Reader::new(&bytes), STATEMENT_MAGIC, MlDsa44::SET)
                .is_ok()
        })
        .collect()
}

/// Editors maintain these descriptions of the statement grammar.
/// Editing a line changes the manifest even if the sampled bytes stay equal.
const UNABSORBED_RULES: [&str; 8] = [
    "statement header: magic (16) || LE16 format version || LE16 transcript version || \
     parameter set (1) || mode (1) || context length (1) || flags (1) || LE32 records",
    "statement record: public key || LE32 message length || message, with the end of the \
     input after the last record",
    "statement digest: ParallelHash256 with 8192-byte blocks, 32-byte output and the set's \
     digest domain as customization, over the header followed by each ordered \
     SHAKE256(public key, 64) || LE32 message length || message",
    "mode: pure ML-DSA only, mode byte zero",
    "context: empty only, context length byte zero and no context byte",
    "flags: reserved, zero",
    "message representative: SHAKE256(tr || 0 || 0 || message, 64), the pure mode with the \
     empty context",
    "JSON statement input: mode \"pure\" and an empty context only",
];

/// The reader admits counts starting at 256. Round-trip 128 copies of the
/// pair, then set the count to two and keep one encoded pair.
fn two_record_encoding() -> Vec<u8> {
    const COPIES: usize = 128;
    let pair = [
        PublicRecord::new(&[0x11; PUBLIC_KEY_BYTES], b"x").expect("first record"),
        PublicRecord::new(&[0x22; PUBLIC_KEY_BYTES], b"y\0z").expect("second record"),
    ];
    let count = pair.len() * COPIES;
    let statement = Statement::new(pair.iter().cycle().take(count).cloned().collect())
        .expect("supported record count");
    let encoded = statement.encode();
    assert_eq!(
        Statement::decode(&encoded).expect("read records"),
        statement
    );

    let mut bytes = statement_header::<MlDsa44>(count).unwrap().to_vec();
    let rows = encoded
        .strip_prefix(bytes.as_slice())
        .expect("writer's statement header");
    let pair_bytes = &rows[..rows.len() / COPIES];
    assert_eq!(rows, pair_bytes.repeat(COPIES));
    bytes[24..28].copy_from_slice(&u32::try_from(pair.len()).unwrap().to_le_bytes());
    bytes.extend_from_slice(pair_bytes);
    bytes
}

/// The literals, framings and parser rules that the transcript of the
/// format does not absorb, as one byte string: every item behind its
/// length as 64 bits, little-endian, in a fixed order.
fn unabsorbed_manifest() -> Vec<u8> {
    fn item(manifest: &mut Vec<u8>, bytes: &[u8]) {
        manifest.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        manifest.extend_from_slice(bytes);
    }

    let mut manifest = Vec::new();
    // The statement magic, and the bytes of mode, context length and
    // flags: as the writer of the header sets them, then the values of
    // each that the reader admits.
    item(&mut manifest, STATEMENT_MAGIC);
    let header = statement_header::<MlDsa44>(256).unwrap();
    item(&mut manifest, &header[21..24]);
    for at in 21..24 {
        item(&mut manifest, &admitted_header_values(at));
    }
    item(&mut manifest, &(MAX_EVENT_BYTES as u64).to_le_bytes());
    item(&mut manifest, DIGEST_DOMAIN);
    item(&mut manifest, &representatives_label());
    let tr = std::array::from_fn(|i| u8::try_from(i).expect("index in a 64-byte key hash"));
    let mus = crate::protocol::verifier::message_representatives(&[b"pin"], &[tr])
        .expect("representative of the fixed message");
    let [mu] = mus.as_slice() else {
        panic!("one representative for one message");
    };
    item(&mut manifest, mu);
    item(&mut manifest, &two_record_encoding());
    for rule in UNABSORBED_RULES {
        item(&mut manifest, rule.as_bytes());
    }
    for &records in MlDsa44::installed_record_counts() {
        let count = u32::try_from(records).expect("record count fits the statement header");
        item(&mut manifest, &count.to_le_bytes());
    }
    manifest
}

/// With the pin fixed, a change to a value the manifest reads from code
/// fails this test, while maintaining the hand-kept items and changing
/// the session domain are conventions for editors that no verifier check
/// enforces.
///
/// The manifest samples the statement magic, written and admitted header
/// bytes, event bound, digest domain, label of
/// the representatives, one representative and one pair of binary records.
/// Editors maintain [`UNABSORBED_RULES`].
/// Changes outside the samples, including changes to the JSON reader or
/// channel padding, can pass with the same digest. An editor can also
/// replace the pin and keep the same domain.
#[test]
fn session_domain_is_pinned_with_what_the_transcript_no_longer_absorbs() {
    const DOMAIN: &[u8] = b"dovetail/mldsa44/signature-aggregation/v1";
    const DIGEST: &str = "ee4109f48bfbaf7c694c011df8c263cdba1f859b9538efc6b4368d07da2f05e2";

    let domain = proof_domain(ParameterSet::MlDsa44);
    assert_eq!(
        domain, DOMAIN,
        "the session domain changed: pin it here, then pin the digest below again"
    );
    assert_eq!(wire::mldsa44::PROOF_DOMAIN, DOMAIN);
    // The domains of the other two parameter sets move with it.
    for (set, name) in [
        (ParameterSet::MlDsa65, "mldsa65"),
        (ParameterSet::MlDsa87, "mldsa87"),
    ] {
        let expected = String::from_utf8_lossy(DOMAIN).replace("mldsa44", name);
        assert_eq!(proof_domain(set), expected.as_bytes());
    }

    let mut hash = Sha256::new();
    hash.update((domain.len() as u64).to_le_bytes());
    hash.update(domain);
    hash.update(unabsorbed_manifest());
    let mut digest = String::new();
    for byte in hash.finalize() {
        write!(digest, "{byte:02x}").expect("writing to a string");
    }
    assert_eq!(
        digest, DIGEST,
        "computed manifest digest {digest}. If a listed format rule changed, change the \
         session domain (`proof_domain`) before pinning again"
    );
}
