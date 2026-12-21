use super::{append_record, check_frame_errors, RECORDS};
use crate::statement::RECORD_LENGTH_PREFIX_BYTES;
use crate::statement_digest_reference;
use crate::{
    encode_header_for, parameter_set_byte, Error, HEADER_BYTES, MAX_MESSAGE_BYTES,
    MAX_TOTAL_MESSAGE_BYTES, STATEMENT_MAGIC,
};
use dovetail_mldsa::ParameterSet;

#[test]
fn cached_digest_preserves_encoding_cloning_and_equality() {
    let record = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], b"digest").unwrap();
    let statement = Statement::new(vec![record; 256]).unwrap();
    let cold = statement.clone();
    let bytes = statement.encode();
    let expected = statement_digest_reference::digest(&bytes, PUBLIC_KEY_BYTES, DIGEST_DOMAIN);
    assert_eq!(statement.digest(), expected);
    assert_eq!(statement, cold);
    assert_eq!(statement.digest(), statement.clone().digest());
    assert_eq!(Statement::decode(&bytes).unwrap().digest(), expected);
    assert_eq!(statement.encode(), bytes);
}

#[test]
fn statement_digest_at_parallel_hash_block_boundaries() {
    let key = [0xa5; PUBLIC_KEY_BYTES];
    let empty = PublicRecord::new(&key, b"").unwrap();
    let fixed = HEADER_BYTES + RECORDS * (64 + 4);
    let exact = 3 * 8192 - fixed;
    for len in [exact - 1, exact, exact + 1] {
        let mut rows = vec![empty.clone(); RECORDS];
        rows[RECORDS - 1] = PublicRecord::new(&key, &vec![0x3c; len]).unwrap();
        let statement = Statement::new(rows).unwrap();
        let bytes = statement.encode();
        let expected = statement_digest_reference::digest(&bytes, PUBLIC_KEY_BYTES, DIGEST_DOMAIN);
        let indexed = BinaryStatement::decode(bytes.as_slice()).unwrap();
        assert_eq!(statement.digest(), expected);
        assert_eq!(StatementView::Binary(&indexed).digest(), expected);
    }
}

#[test]
fn all_installed_sizes_stream_and_round_trip() {
    let record = PublicRecord::new(&[0; PUBLIC_KEY_BYTES], &[0; 4]).unwrap();
    for &count in dovetail_commitment::mldsa::aggregate::AggregateSize::RECORD_COUNTS {
        let statement = Statement::new(vec![record.clone(); count]).unwrap();
        let mut streamed = Vec::new();
        statement.write_to(&mut streamed).unwrap();
        assert_eq!(streamed.len(), statement.encoded_len());
        assert_eq!(streamed, statement.encode());
        assert_eq!(Statement::decode(&streamed).unwrap(), statement);
        let mut short = &mut [0_u8; 8][..];
        assert!(statement.write_to(&mut short).is_err());
    }
}

#[cfg(feature = "parallel-verifier")]
fn check_pool_decoding() {
    let records: Vec<_> = (0..256_usize)
        .map(|i| {
            let mut key = [0_u8; PUBLIC_KEY_BYTES];
            for (j, byte) in key.iter_mut().enumerate() {
                *byte = (i * 31 + j * 7).to_le_bytes()[0];
            }
            PublicRecord::new(&key, &vec![i.to_le_bytes()[0]; i % 5]).unwrap()
        })
        .collect();
    let statement = Statement::new(records).unwrap();
    let bytes = statement.encode();
    assert_eq!(Statement::decode_on_pool(&bytes), Ok(statement));
    let mut cases = vec![bytes.clone()];
    // Record 0 has an empty message and record 1 a one-byte message;
    // `first` and `second` are the offsets of their length fields.
    let first = HEADER_BYTES + PUBLIC_KEY_BYTES;
    let second = first + 4 + PUBLIC_KEY_BYTES;
    // Cuts inside the header, a key, a length and a message, and between records.
    for cut in [
        0,
        15,
        HEADER_BYTES,
        HEADER_BYTES + 1,
        first + 2,
        first + 4,
        second + 2,
        second + 4,
        bytes.len() - 1,
    ] {
        cases.push(bytes[..cut].to_vec());
    }
    let mut trailing = bytes.clone();
    trailing.push(0);
    cases.push(trailing);
    // Magic, both versions, parameter set, mode, context, flags and count.
    for index in [0, 16, 18, 20, 21, 22, 23, 24] {
        let mut altered = bytes.clone();
        altered[index] ^= 1;
        cases.push(altered);
    }
    // An inadmissible declared message length in the first and in a later record.
    for at in [first, second] {
        let mut long = bytes.clone();
        long[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        cases.push(long);
    }
    // Every malformed case fails in the framing scan the two decoders share.
    for case in &cases {
        assert_eq!(Statement::decode_on_pool(case), Statement::decode(case));
    }
    assert!(cases[1..]
        .iter()
        .all(|case| Statement::decode(case).is_err()));
}

#[cfg(feature = "parallel-verifier")]
#[test]
fn pool_decoding_matches_serial_decoding() {
    check_pool_decoding();
    for workers in [1, 2, 32] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(check_pool_decoding);
    }
}

// Statements of every supported count, with messages of several lengths,
// decode to the same value on a pool as on the caller.
#[cfg(feature = "parallel-verifier")]
#[test]
fn pool_decoding_matches_serial_decoding_at_every_supported_count() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for &count in dovetail_commitment::mldsa::aggregate::AggregateSize::RECORD_COUNTS {
        let records: Vec<_> = (0..count)
            .map(|i| {
                let key = [(i % 251).to_le_bytes()[0]; PUBLIC_KEY_BYTES];
                PublicRecord::new(&key, &vec![i.to_le_bytes()[0]; i % 7]).unwrap()
            })
            .collect();
        let statement = Statement::new(records).unwrap();
        let bytes = statement.encode();
        let serial = Statement::decode(&bytes);
        assert_eq!(serial.as_ref(), Ok(&statement));
        assert_eq!(pool.install(|| Statement::decode_on_pool(&bytes)), serial);
        let mut trailing = bytes.clone();
        trailing.push(0);
        let on_pool = pool.install(|| Statement::decode_on_pool(&trailing));
        assert_eq!(on_pool, Err(Error::TrailingBytes));
        assert_eq!(Statement::decode(&trailing), on_pool);
        let short = &bytes[..bytes.len() - 1];
        let on_pool = pool.install(|| Statement::decode_on_pool(short));
        assert_eq!(on_pool, Err(Error::Truncated));
        assert_eq!(Statement::decode(short), on_pool);
    }
}

#[cfg(feature = "parallel-verifier")]
#[test]
fn pool_decoding_runs_on_256_kib_stacks() {
    const STACK: usize = 256 * 1024;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(STACK)
        .build()
        .unwrap();
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK)
            .spawn_scoped(scope, || pool.install(check_pool_decoding))
            .unwrap()
            .join()
            .unwrap();
    });
}

// The constructor does not run the native key decoding: that decoding
// accepts every key the constructor's length test accepts, with every
// ten-bit pattern, and refuses the other lengths.
#[test]
fn native_key_decoding_refuses_what_the_length_test_refuses() {
    use dovetail_mldsa::public::shifted_t1;

    let set = SET;
    for fill in [0_u8, 1, 0x55, 0xaa, 255] {
        let key = [fill; PUBLIC_KEY_BYTES];
        assert!(shifted_t1(set, &key).is_ok());
        assert!(PublicRecord::new(&key, b"").is_ok());
    }
    let long = [0_u8; PUBLIC_KEY_BYTES + 1];
    for length in [0, 32, PUBLIC_KEY_BYTES - 1, PUBLIC_KEY_BYTES + 1] {
        let key = &long[..length];
        assert!(shifted_t1(set, key).is_err());
        assert_eq!(PublicRecord::new(key, b""), Err(Error::PublicKeyLength));
    }
}

#[test]
fn verification_checks_the_installed_catalog_before_reading_rows() {
    for &count in dovetail_commitment::mldsa::aggregate::AggregateSize::RECORD_COUNTS {
        let header = encode_header_for(STATEMENT_MAGIC, SET, count).unwrap();
        // A header alone reaches the first missing key only after admission.
        assert_eq!(
            BinaryStatement::decode(header.as_slice()).unwrap_err(),
            Error::Truncated
        );
        let expected = if installed_sizes().contains(&count) {
            Error::Truncated
        } else {
            Error::RecordCount
        };
        assert_eq!(
            BinaryStatement::decode_for_verification(header.as_slice()).unwrap_err(),
            expected,
            "{SET:?}, {count} records"
        );
    }
}

/// Every malformed file below is refused by the indexing decoder with the
/// error of the copying decoder: an empty file, each proper prefix of the
/// header, a changed byte in each header field, an unsupported count, a
/// count smaller and a count larger than the rows, and a file that ends
/// inside a key, inside a length field or inside a message.
#[test]
fn indexed_binary_refuses_malformed_headers_counts_and_truncations_as_the_copying_decoder() {
    let encoded = |count: usize| {
        let records = (0..count)
            .map(|i| {
                let fill = u8::try_from(i % 251).expect("below 251");
                PublicRecord::new(&[fill; PUBLIC_KEY_BYTES], &[fill; 3][..i % 4]).unwrap()
            })
            .collect();
        Statement::new(records).unwrap().encode()
    };
    let compare = |bytes: Vec<u8>, expected| {
        assert_eq!(Statement::decode(&bytes).unwrap_err(), expected);
        assert_eq!(BinaryStatement::decode(bytes).unwrap_err(), expected);
    };
    let honest = encoded(256);
    assert_eq!(
        StatementView::Binary(&BinaryStatement::decode(honest.clone()).unwrap()).record_count(),
        256
    );

    // The empty file, each proper prefix of the header, and the header alone.
    for length in 0..=HEADER_BYTES {
        compare(honest[..length].to_vec(), Error::Truncated);
    }

    for (at, expected) in [
        (0, Error::Magic),
        (15, Error::Magic),
        (16, Error::FormatVersion),
        (17, Error::FormatVersion),
        (18, Error::TranscriptVersion),
        (19, Error::TranscriptVersion),
        (20, Error::ParameterSet),
        (21, Error::Mode),
        (22, Error::Context),
        (23, Error::Flags),
    ] {
        let mut bytes = honest.clone();
        bytes[at] ^= 1;
        compare(bytes, expected);
    }

    let with_count = |bytes: &[u8], count: u32| {
        let mut bytes = bytes.to_vec();
        bytes[24..28].copy_from_slice(&count.to_le_bytes());
        bytes
    };
    for count in [0, 255, 257, u32::MAX] {
        compare(with_count(&honest, count), Error::RecordCount);
    }
    // A supported count smaller than the rows leaves rows after the last
    // counted one; a supported count larger than the rows runs out of file.
    compare(with_count(&encoded(1024), 256), Error::TrailingBytes);
    compare(with_count(&honest, 1024), Error::Truncated);

    // The first row has an empty message and the last a message of three bytes.
    let first_length = HEADER_BYTES + PUBLIC_KEY_BYTES;
    let last_row = honest.len() - (PUBLIC_KEY_BYTES + 4 + 3);
    let last_length = last_row + PUBLIC_KEY_BYTES;
    for end in [
        HEADER_BYTES + 1,
        first_length - 1,
        first_length,
        first_length + 2,
        last_row + 1,
        last_length - 1,
        last_length,
        last_length + 3,
        last_length + 4,
        last_length + 4 + 2,
    ] {
        compare(honest[..end].to_vec(), Error::Truncated);
    }
}

fn small_statement_bytes() -> Vec<u8> {
    let key = [parameter_set_byte(SET); PUBLIC_KEY_BYTES];
    let mut records = vec![PublicRecord::new(&key, b"").unwrap(); RECORDS];
    records[0] = PublicRecord::new(&key, b"abc").unwrap();
    Statement::new(records).unwrap().encode()
}

#[test]
fn statement_refuses_truncations() {
    let valid = small_statement_bytes();
    assert!(Statement::decode(&valid).is_ok());
    let check = |cut| {
        assert_eq!(
            Statement::decode(&valid[..cut]),
            Err(Error::Truncated),
            "cut {cut}"
        );
    };
    if SET == ParameterSet::MlDsa44 {
        for cut in 0..valid.len() {
            check(cut);
        }
        return;
    }

    // Cut at every byte through the first message and throughout the last row.
    let row_bytes = PUBLIC_KEY_BYTES + RECORD_LENGTH_PREFIX_BYTES;
    let first_end = HEADER_BYTES + row_bytes + 3;
    for cut in (0..first_end).chain(valid.len() - row_bytes..valid.len()) {
        check(cut);
    }
    // In each intervening row, cut at the start and middle of each field.
    for start in (first_end..valid.len() - row_bytes).step_by(row_bytes) {
        check(start);
        check(start + PUBLIC_KEY_BYTES / 2);
        check(start + PUBLIC_KEY_BYTES);
        check(start + PUBLIC_KEY_BYTES + RECORD_LENGTH_PREFIX_BYTES / 2);
    }
}

#[test]
fn statement_refuses_malformed_headers_counts_and_trailing_bytes() {
    let mut bytes = small_statement_bytes();
    check_frame_errors(SET, &bytes, |frame| Statement::decode(frame).err());
    assert_eq!(Statement::new(Vec::new()), Err(Error::RecordCount));

    let end = bytes.len();
    bytes.resize(end + PUBLIC_KEY_BYTES + RECORD_LENGTH_PREFIX_BYTES, 0);
    assert_eq!(Statement::decode(&bytes), Err(Error::TrailingBytes));
    bytes[24..28].copy_from_slice(&1024_u32.to_le_bytes());
    assert_eq!(Statement::decode(&bytes[..end]), Err(Error::Truncated));
}

#[test]
fn statement_checks_message_budgets_before_copying() {
    let key = [0; PUBLIC_KEY_BYTES];
    let message = vec![0; MAX_MESSAGE_BYTES + 1];
    assert_eq!(PublicRecord::new(&key, &message), Err(Error::MessageLength));

    let mut bytes = small_statement_bytes();
    let at = HEADER_BYTES + PUBLIC_KEY_BYTES;
    for (length, error) in [
        (MAX_MESSAGE_BYTES + 1, Error::MessageLength),
        (MAX_MESSAGE_BYTES, Error::Truncated),
    ] {
        bytes[at..at + RECORD_LENGTH_PREFIX_BYTES]
            .copy_from_slice(&u32::try_from(length).unwrap().to_le_bytes());
        assert_eq!(Statement::decode(&bytes), Err(error));
    }

    let mut records = vec![PublicRecord::new(&key, b"").unwrap(); RECORDS];
    let full = PublicRecord::new(&key, &message[..MAX_MESSAGE_BYTES]).unwrap();
    records[..=MAX_TOTAL_MESSAGE_BYTES / MAX_MESSAGE_BYTES].fill(full);
    let mut over_budget = encode_header_for(STATEMENT_MAGIC, SET, RECORDS)
        .unwrap()
        .to_vec();
    for record in &records {
        append_record(&mut over_budget, record.public_key(), record.message());
    }
    assert_eq!(Statement::new(records), Err(Error::TotalMessageLength));
    assert_eq!(
        Statement::decode(&over_budget),
        Err(Error::TotalMessageLength)
    );
}

#[test]
fn statement_enforces_the_set_cap_before_reading_the_header() {
    let mut bytes = vec![0; MAX_STATEMENT_BYTES + 1];
    bytes[..HEADER_BYTES]
        .copy_from_slice(&encode_header_for(STATEMENT_MAGIC, SET, RECORDS).unwrap());
    assert_eq!(
        Statement::decode(&bytes[..MAX_STATEMENT_BYTES]),
        Err(Error::TrailingBytes)
    );
    assert_eq!(Statement::decode(&bytes), Err(Error::StatementLength));
    bytes[0] ^= 1;
    assert_eq!(Statement::decode(&bytes), Err(Error::StatementLength));
}

#[test]
fn direct_decode_matches_constructor_and_pool_at_one_thread() {
    let records: Vec<_> = (0..256usize)
        .map(|i| {
            let mut key = [0u8; PUBLIC_KEY_BYTES];
            key[0] = i.to_le_bytes()[0];
            key[PUBLIC_KEY_BYTES - 1] = i.wrapping_mul(29).to_le_bytes()[0];
            let msg = vec![(i % 251).to_le_bytes()[0]; i % 113];
            PublicRecord::new(&key, &msg).unwrap()
        })
        .collect();
    let expected = Statement::new(records).unwrap();
    let bytes = expected.encode();
    let decoded = Statement::decode(&bytes).unwrap();
    assert_eq!(decoded, expected);
    assert_eq!(decoded.encoded_len(), expected.encoded_len());
    assert_eq!(decoded.digest(), expected.digest());
    #[cfg(feature = "parallel-verifier")]
    {
        let one_thread = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let decoded_1t = one_thread
            .install(|| Statement::decode_on_pool(&bytes))
            .unwrap();
        assert_eq!(decoded_1t, expected);
        assert_eq!(decoded_1t.encoded_len(), expected.encoded_len());
        assert_eq!(
            one_thread.install(|| Statement::decode_on_pool(&bytes[..bytes.len() - 1])),
            Err(Error::Truncated)
        );
    }
}
