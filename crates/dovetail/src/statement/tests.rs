use super::{
    digest_domain, statement_encoded_len, BinaryStatementFor, PublicRecordFor, StatementFor,
    StatementViewFor, DIGEST_DOMAIN_44, DIGEST_DOMAIN_65, DIGEST_DOMAIN_87, STATEMENT_DIGEST_BYTES,
};
use crate::frame_errors::check_frame_errors;
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
use crate::statement_digest_reference;
use crate::{
    encode_header_for, parameter_set_byte, Error, HEADER_BYTES, PARAMETER_SET_OFFSET,
    STATEMENT_MAGIC,
};
use dovetail_mldsa::ParameterSet;

#[test]
fn all_sets_match_the_canonical_encoding_and_indexed_view() {
    fn check<P: ParamSet>(width: usize, domain: &[u8]) {
        let key = vec![0x5a; width];
        let record = PublicRecordFor::<P>::new(&key, b"abc").unwrap();
        let statement = StatementFor::new(vec![record; RECORDS]).unwrap();
        let mut bytes = encode_header_for(STATEMENT_MAGIC, P::SET, RECORDS)
            .unwrap()
            .to_vec();
        for _ in 0..RECORDS {
            append_record(&mut bytes, &key, b"abc");
        }
        assert_eq!(statement.encode(), bytes);
        assert_eq!(StatementFor::<P>::decode(&bytes).unwrap(), statement);
        let indexed = BinaryStatementFor::<P>::decode(bytes.as_slice()).unwrap();
        let binary = StatementViewFor::Binary(&indexed);
        let digest = statement_digest_reference::digest(&bytes, width, domain);
        assert_eq!(statement.digest(), digest);
        assert_eq!(binary.digest(), digest);
        assert_eq!(
            binary.row_slices(),
            StatementViewFor::Records(&statement).row_slices()
        );
    }

    check::<MlDsa44>(1312, DIGEST_DOMAIN_44);
    check::<MlDsa65>(1952, DIGEST_DOMAIN_65);
    check::<MlDsa87>(2592, DIGEST_DOMAIN_87);
}

#[cfg(feature = "parallel-verifier")]
#[test]
fn statement_digest_matches_reference_across_batches_and_pools() {
    fn check<P: ParamSet, const WIDTH: usize>(domain: &[u8]) {
        let mut bytes = encode_header_for(STATEMENT_MAGIC, P::SET, RECORDS)
            .unwrap()
            .to_vec();
        // Vary both keys and messages across two complete 64 KiB batches and a tail.
        let mut framed = 0;
        for i in 0..RECORDS {
            let tag = u8::try_from(i).unwrap();
            let message = vec![!tag; 447 + i % 9];
            append_record(&mut bytes, &[tag; WIDTH], &message);
            framed += 64 + 4 + message.len();
        }
        assert!(framed > 2 * 65_536);
        let expected = statement_digest_reference::digest(&bytes, WIDTH, domain);
        for workers in [1, 3] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    // Decode inside each pool so no cached digest crosses runs.
                    let owned = StatementFor::<P>::decode(&bytes).unwrap();
                    let indexed = BinaryStatementFor::<P>::decode(bytes.as_slice()).unwrap();
                    assert_eq!(
                        owned.digest(),
                        expected,
                        "owned, set={:?}, workers={workers}",
                        P::SET
                    );
                    assert_eq!(
                        StatementViewFor::Binary(&indexed).digest(),
                        expected,
                        "indexed, set={:?}, workers={workers}",
                        P::SET
                    );
                });
        }
    }

    check::<MlDsa44, 1312>(DIGEST_DOMAIN_44);
    check::<MlDsa65, 1952>(DIGEST_DOMAIN_65);
    check::<MlDsa87, 2592>(DIGEST_DOMAIN_87);
}

#[test]
fn digest_domains_match_literal_bytes() {
    assert_eq!(
        digest_domain(ParameterSet::MlDsa44),
        crate::api::mldsa44::statement::DIGEST_DOMAIN
    );
    assert_eq!(
        digest_domain(ParameterSet::MlDsa65),
        crate::api::mldsa65::statement::DIGEST_DOMAIN
    );
    assert_eq!(
        digest_domain(ParameterSet::MlDsa87),
        crate::api::mldsa87::statement::DIGEST_DOMAIN
    );
    assert_eq!(
        digest_domain(ParameterSet::MlDsa44),
        b"dovetail/mldsa44/statement-parallel-hash/v1"
    );
    assert_eq!(
        digest_domain(ParameterSet::MlDsa65),
        b"dovetail/mldsa65/statement-parallel-hash/v1"
    );
    assert_eq!(
        digest_domain(ParameterSet::MlDsa87),
        b"dovetail/mldsa87/statement-parallel-hash/v1"
    );
}

const RECORDS: usize = 256;

fn append_record(bytes: &mut Vec<u8>, key: &[u8], message: &[u8]) {
    bytes.extend_from_slice(key);
    bytes.extend_from_slice(&u32::try_from(message.len()).unwrap().to_le_bytes());
    bytes.extend_from_slice(message);
}

#[test]
fn statement_round_trips_native_keys_and_refuses_foreign_frames() {
    use dovetail_mldsa::scheme::{keygen_internal, sign, verify};

    fn check<P: ParamSet>(set: ParameterSet, key: &[u8], bytes: &[u8]) {
        if set != P::SET {
            assert_eq!(
                PublicRecordFor::<P>::new(key, b"m"),
                Err(Error::PublicKeyLength)
            );
            assert_eq!(StatementFor::<P>::decode(bytes), Err(Error::ParameterSet));
            assert_eq!(
                StatementFor::<P>::decode(&bytes[..PARAMETER_SET_OFFSET]),
                Err(Error::Truncated)
            );
            assert_eq!(
                StatementFor::<P>::decode(&bytes[..=PARAMETER_SET_OFFSET]),
                Err(Error::ParameterSet)
            );
            let mut bytes = bytes.to_vec();
            bytes[PARAMETER_SET_OFFSET + 1..HEADER_BYTES].fill(255);
            assert_eq!(StatementFor::<P>::decode(&bytes), Err(Error::ParameterSet));
            return;
        }

        let stmt = StatementFor::<P>::decode(bytes).unwrap();
        assert_eq!(stmt.encoded_len(), bytes.len());
        assert_eq!(stmt.encode(), bytes);
        let mut streamed = Vec::new();
        stmt.write_to(&mut streamed).unwrap();
        assert_eq!(streamed, bytes);
        let expected_digest: [u8; STATEMENT_DIGEST_BYTES] =
            statement_digest_reference::digest(bytes, key.len(), digest_domain(set));
        assert_eq!(stmt.digest(), expected_digest);
    }

    for (set_idx, set) in ParameterSet::ALL.into_iter().enumerate() {
        let mut keypairs = Vec::new();
        for key_idx in 0_u8..4 {
            let seed_byte = u8::try_from(set_idx * 16 + usize::from(key_idx) + 1).unwrap();
            let (pk, sk) = keygen_internal(set, &[seed_byte; 32]);
            assert_eq!(pk.len(), crate::public_key_bytes(set), "{set:?}");
            let msg = format!("dovetail/test/statement/{}/{key_idx}", set.name()).into_bytes();
            let sig = sign(set, &sk, &msg, b"", &[0; 32]).unwrap();
            assert_eq!(sig.len(), crate::signature_bytes(set), "{set:?}");
            assert!(verify(set, &pk, &msg, b"", &sig).is_ok(), "{set:?}");
            keypairs.push((pk, msg));
        }

        let mut bytes = encode_header_for(STATEMENT_MAGIC, set, RECORDS)
            .unwrap()
            .to_vec();
        let mut total = 0;
        for row in 0..RECORDS {
            let (pk, base_msg) = &keypairs[row % keypairs.len()];
            let msg: &[u8] = if row == 0 { b"" } else { base_msg.as_slice() };
            append_record(&mut bytes, pk, msg);
            total += msg.len();
        }
        assert_eq!(bytes[PARAMETER_SET_OFFSET], parameter_set_byte(set));
        assert_eq!(
            Some(bytes.len()),
            statement_encoded_len(set, RECORDS, total)
        );

        check::<MlDsa44>(set, &keypairs[0].0, &bytes);
        check::<MlDsa65>(set, &keypairs[0].0, &bytes);
        check::<MlDsa87>(set, &keypairs[0].0, &bytes);
    }
}

macro_rules! statement_tests {
    ($api:ident) => {
        mod $api {
            use crate::api::$api::statement::{
                BinaryStatement, PublicRecord, Statement, StatementView, DIGEST_DOMAIN,
                MAX_STATEMENT_BYTES, PUBLIC_KEY_BYTES,
            };
            use crate::api::$api::SELECTED_SET as SET;

            use dovetail_commitment::mldsa::$api::protocol::installed_sizes;

            include!("tests/per_set.rs");
        }
    };
}

statement_tests!(mldsa44);
statement_tests!(mldsa65);
statement_tests!(mldsa87);
