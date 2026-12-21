#![deny(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]
#![cfg(feature = "prover")]

#[path = "support/mldsa44.rs"]
mod mldsa44;

use dovetail_cli::mldsa44::input::{BorrowedSignedInput, SignedInput, SIGNATURE_BYTES};
use dovetail_cli::CliError;
use dovetail_mldsa::{scheme, ParameterSet};
use dovetail_types::wire::mldsa44::ProofEnvelope;
use mldsa44::{PublicRecord, Statement};

#[test]
fn complete_private_frame_scan_rejects_length_count_version_and_eof_attacks() {
    for count in [256, 1024, 32768] {
        let records = (0..count)
            .map(|index| {
                PublicRecord::new(&[0; 1312], &u32::try_from(index).unwrap().to_le_bytes()).unwrap()
            })
            .collect();
        let statement = Statement::new(records).unwrap();
        let input = SignedInput::new(statement.clone(), vec![[0; SIGNATURE_BYTES]; count]).unwrap();
        let encoded = input.encode();
        assert_eq!(&encoded[..20], b"DOVETAIL-SIGNED\0\x01\0\0\0");
        assert_eq!(&encoded[28..48], b"DOVETAIL-PUBLIC\0\x01\0\x01\0");
        let decoded = SignedInput::decode(&encoded).unwrap();
        assert_eq!(decoded.statement(), &statement);
        assert_eq!(decoded.encode(), encoded);
        assert!(Statement::decode(&encoded).is_err());
        assert!(ProofEnvelope::decode(&encoded).is_err());
        assert!(SignedInput::decode(&statement.encode()).is_err());
        let count_offset = 28 + statement.encode().len();
        for end in [
            0,
            15,
            16,
            19,
            20,
            27,
            28,
            count_offset,
            count_offset + 3,
            count_offset + 4,
            encoded.len() - 1,
        ] {
            assert!(SignedInput::decode(&encoded[..end]).is_err());
        }
        let mut changed = encoded.clone();
        changed.push(0);
        assert!(SignedInput::decode(&changed).is_err());
        for offset in [0, 16, 18, 19] {
            let mut changed = encoded.clone();
            changed[offset] ^= 1;
            assert!(SignedInput::decode(&changed).is_err());
        }
        let mut changed = encoded.clone();
        changed[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            SignedInput::decode(&changed),
            Err(CliError::Resource)
        ));
        for bad in [0_u32, 255, 257, u32::MAX] {
            let mut changed = encoded.clone();
            changed[count_offset..count_offset + 4].copy_from_slice(&bad.to_le_bytes());
            assert!(SignedInput::decode(&changed).is_err());
        }
        assert!(SignedInput::new(statement, vec![[0; SIGNATURE_BYTES]; count - 1]).is_err());
    }
}

#[test]
fn native_preparation_checks_each_ordered_key_message_and_signature() {
    let set = ParameterSet::MlDsa44;
    let (pk, sk) = scheme::keygen_internal(set, &[43; 32]);
    let message = b"aggregate private input control";
    let signature: [u8; SIGNATURE_BYTES] = scheme::sign(set, &sk, message, b"", &[11; 32])
        .unwrap()
        .try_into()
        .unwrap();
    let statement = Statement::new(vec![PublicRecord::new(&pk, message).unwrap(); 256]).unwrap();
    let input = SignedInput::new(statement.clone(), vec![signature; 256]).unwrap();
    assert!(SignedInput::decode(&input.encode())
        .unwrap()
        .prepare()
        .is_ok());
    let mut signatures = vec![signature; 256];
    signatures[255][0] ^= 1;
    let invalid = SignedInput::new(statement.clone(), signatures).unwrap();
    assert!(matches!(invalid.prepare(), Err(CliError::InvalidInput)));
    let mut records = statement.records().to_vec();
    records[0] = PublicRecord::new(&pk, b"changed message").unwrap();
    let invalid = SignedInput::new(Statement::new(records).unwrap(), vec![signature; 256]).unwrap();
    assert!(matches!(invalid.prepare(), Err(CliError::InvalidInput)));
    let (other_pk, _) = scheme::keygen_internal(set, &[44; 32]);
    let mut records = statement.records().to_vec();
    records[128] = PublicRecord::new(&other_pk, message).unwrap();
    let invalid = SignedInput::new(Statement::new(records).unwrap(), vec![signature; 256]).unwrap();
    assert!(matches!(invalid.prepare(), Err(CliError::InvalidInput)));
}

#[test]
fn prepared_rows_match_serial_native_values_in_input_order() {
    use dovetail_mldsa::bounded::BoundedVerifyingKey;

    let set = ParameterSet::MlDsa44;
    let fixtures: Vec<_> = [43_u8, 44, 45]
        .into_iter()
        .map(|seed| {
            let (pk, sk) = scheme::keygen_internal(set, &[seed; 32]);
            let message = [seed, 7, 19];
            let signature: [u8; SIGNATURE_BYTES] = scheme::sign(set, &sk, &message, b"", &[11; 32])
                .unwrap()
                .try_into()
                .unwrap();
            let prepared = BoundedVerifyingKey::new(set, &pk)
                .unwrap()
                .prepare(&message, &signature)
                .unwrap();
            (
                PublicRecord::new(&pk, &message).unwrap(),
                signature,
                prepared,
            )
        })
        .collect();
    let statement = Statement::new(
        (0..256)
            .map(|index| fixtures[index % fixtures.len()].0.clone())
            .collect(),
    )
    .unwrap();
    let signatures = (0..256)
        .map(|index| fixtures[index % fixtures.len()].1)
        .collect();
    let input = SignedInput::new(statement, signatures).unwrap();
    let check = || {
        let actual = input.prepare().unwrap();
        assert_eq!(actual.records().len(), 256);
        for (index, actual) in actual.records().iter().enumerate() {
            let expected = &fixtures[index % fixtures.len()].2;
            assert_eq!(actual.mu(), expected.mu());
            assert_eq!(actual.tr(), expected.tr());
            assert_eq!(actual.w1_encoded(), expected.w1_encoded());
            assert_eq!(actual.sampler().draw_ends(), expected.sampler().draw_ends());
            assert_eq!(actual.verified().z(), expected.verified().z());
            assert_eq!(actual.verified().hints(), expected.verified().hints());
            assert_eq!(
                actual.verified().challenge_ntt(),
                expected.verified().challenge_ntt(),
            );
            assert_eq!(
                actual.hash_trace().challenge_hash().output(),
                expected.hash_trace().challenge_hash().output(),
            );
            assert_eq!(
                actual.hash_trace().sample_in_ball().output(),
                expected.hash_trace().sample_in_ball().output(),
            );
        }
    };
    #[cfg(feature = "parallel")]
    for threads in [1, 2, 16] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(check);
    }
    #[cfg(not(feature = "parallel"))]
    check();
}

/// The reading in place refuses what the owning decode refuses, with the same
/// error, and reads the same statement and the same encodings in order.
#[test]
fn borrowed_decode_agrees_with_the_owning_decode_on_every_frame() {
    let same = |bytes: &[u8]| {
        let owned = SignedInput::decode(bytes);
        let borrowed = BorrowedSignedInput::decode(bytes);
        match (&owned, &borrowed) {
            (Ok(owned), Ok(borrowed)) => {
                assert_eq!(
                    dovetail_types::StatementViewFor::from(owned.statement()).row_slices(),
                    borrowed.statement().row_slices()
                );
                let mut again = Vec::new();
                for encoding in borrowed.encodings() {
                    again.extend_from_slice(encoding);
                }
                let tail = bytes.len() - again.len();
                assert_eq!(&bytes[tail..], again.as_slice());
                assert_eq!(owned.encode(), bytes);
                assert_eq!(
                    borrowed.encodings().len(),
                    owned.statement().records().len()
                );
            }
            (Err(owned), Err(borrowed)) => assert_eq!(owned, borrowed),
            _ => panic!("the two decodes disagree on acceptance"),
        }
        owned.is_ok()
    };
    for count in [256, 1024] {
        let records = (0..count)
            .map(|index| {
                PublicRecord::new(&[0; 1312], &u32::try_from(index).unwrap().to_le_bytes()).unwrap()
            })
            .collect();
        let statement = Statement::new(records).unwrap();
        let signatures = (0..count)
            .map(|index| [u8::try_from(index % 251).unwrap(); SIGNATURE_BYTES])
            .collect();
        let encoded = SignedInput::new(statement.clone(), signatures)
            .unwrap()
            .encode();
        assert!(same(&encoded));
        assert!(!same(&statement.encode()));
        assert!(!same(&[]));
        let count_offset = 28 + statement.encode().len();
        for end in [
            0,
            15,
            16,
            19,
            20,
            27,
            28,
            count_offset,
            count_offset + 3,
            count_offset + 4,
            encoded.len() - SIGNATURE_BYTES,
            encoded.len() - 1,
        ] {
            assert!(!same(&encoded[..end]));
        }
        let mut changed = encoded.clone();
        changed.push(0);
        assert!(!same(&changed));
        for offset in [0, 16, 18, 19, 28, 29, 28 + 16, count_offset - 1] {
            let mut changed = encoded.clone();
            changed[offset] ^= 1;
            same(&changed);
        }
        let mut changed = encoded.clone();
        changed[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(!same(&changed));
        for bad in [0_u32, 255, 257, 1024, 4096, u32::MAX] {
            let mut changed = encoded.clone();
            changed[count_offset..count_offset + 4].copy_from_slice(&bad.to_le_bytes());
            if usize::try_from(bad).unwrap() != count {
                assert!(!same(&changed));
            }
        }
        // A statement of another admitted size inside a frame of this size.
        let other = if count == 256 { 1024 } else { 256 };
        let records = (0..other)
            .map(|_| PublicRecord::new(&[0; 1312], b"").unwrap())
            .collect();
        let public = Statement::new(records).unwrap().encode();
        let mut mixed = encoded[..20].to_vec();
        mixed.extend_from_slice(&u64::try_from(public.len()).unwrap().to_le_bytes());
        mixed.extend_from_slice(&public);
        mixed.extend_from_slice(&encoded[count_offset..]);
        assert!(!same(&mixed));
    }
}
