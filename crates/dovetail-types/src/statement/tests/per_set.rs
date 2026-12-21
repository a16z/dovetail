#[cfg(feature = "parallel-verifier")]
use super::{scripted_refusal, REFUSED_KEY, REFUSED_MESSAGE};
use crate::codec::{encode_header_for, HEADER_BYTES};
#[cfg(feature = "parallel-verifier")]
use crate::statement::checked_on_pool;
use crate::{Error, MAX_MESSAGE_BYTES, MAX_TOTAL_MESSAGE_BYTES, STATEMENT_MAGIC};

/// A check that refuses a row by its message alone. Every other row
/// goes through the constructor.
#[cfg(feature = "parallel-verifier")]
fn scripted(key: &[u8], message: &[u8]) -> Result<PublicRecord, Error> {
    scripted_refusal(message).map_or_else(|| PublicRecord::new(key, message), Err)
}

/// The loop of `decode` with the check as an argument: it stops at the
/// first refused row. Kept here as the reference of the pool form.
#[cfg(feature = "parallel-verifier")]
fn checked_in_order(
    rows: &[(&[u8], &[u8])],
    check: &impl Fn(&[u8], &[u8]) -> Result<PublicRecord, Error>,
) -> Result<Vec<PublicRecord>, Error> {
    let mut records = Vec::with_capacity(rows.len());
    for &(key, message) in rows {
        records.push(check(key, message)?);
    }
    Ok(records)
}

// The framing scan leaves the constructor nothing to refuse, so the
// refusals are those of a scripted check, on row counts that no statement
// has: one row, and counts that no split in halves divides evenly.
#[cfg(feature = "parallel-verifier")]
fn check_pool_refusals() {
    let keys: Vec<_> = (0..259_usize)
        .map(|i| [i.to_le_bytes()[0]; PUBLIC_KEY_BYTES])
        .collect();
    let plain: &[u8] = b"plain";
    for count in [1, 2, 3, 7, 255, 256, 257, 259] {
        let valid: Vec<(&[u8], &[u8])> = keys[..count]
            .iter()
            .map(|key| (key.as_slice(), plain))
            .collect();
        let records = checked_on_pool(&valid, &PublicRecord::new).unwrap();
        assert_eq!(records.len(), count);
        for (record, &(key, message)) in records.iter().zip(&valid) {
            assert_eq!(record.public_key().as_slice(), key);
            assert_eq!(record.message(), message);
        }
        assert_eq!(checked_in_order(&valid, &PublicRecord::new), Ok(records));
        // Refused rows: none, the first, the last, the middle, and pairs
        // of refusals of two kinds in both orders.
        let last = count - 1;
        let (third, half) = (count / 3, count / 2);
        let scripts: [Vec<(usize, &[u8])>; 7] = [
            vec![],
            vec![(0, REFUSED_KEY)],
            vec![(last, REFUSED_MESSAGE)],
            vec![(half, REFUSED_KEY)],
            vec![(0, REFUSED_KEY), (last, REFUSED_MESSAGE)],
            vec![(0, REFUSED_MESSAGE), (last, REFUSED_KEY)],
            vec![
                (third, REFUSED_MESSAGE),
                (half, REFUSED_KEY),
                (last, REFUSED_KEY),
            ],
        ];
        for script in scripts {
            let mut rows = valid.clone();
            for (row, message) in script {
                rows[row].1 = message;
            }
            let expected = checked_in_order(&rows, &scripted);
            assert_eq!(checked_on_pool(&rows, &scripted), expected, "{count}");
            // The refusal of the first refused row, whatever follows it.
            let first = rows
                .iter()
                .find_map(|&(_, message)| scripted_refusal(message));
            assert_eq!(expected.err(), first, "{count}");
        }
    }
}

#[cfg(feature = "parallel-verifier")]
#[test]
fn pool_refusal_is_the_first_refused_row_of_the_serial_loop() {
    check_pool_refusals();
    for workers in [1, 2, 3, 32] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(check_pool_refusals);
    }
}

// The rows are checked by workers of the pool the caller is in. A check
// on any other thread, such as one of Rayon's global pool, fails here.
#[cfg(feature = "parallel-verifier")]
#[test]
fn pool_checks_run_on_workers_of_the_pool_of_the_caller() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .thread_name(|index| format!("statement-pool-{index}"))
        .build()
        .unwrap();
    let zero = [0_u8; PUBLIC_KEY_BYTES];
    let rows: Vec<(&[u8], &[u8])> = vec![(zero.as_slice(), b"".as_slice()); 259];
    let named = |key: &[u8], message: &[u8]| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or_default();
        assert!(name.starts_with("statement-pool-"), "{name}");
        PublicRecord::new(key, message)
    };
    let records = pool.install(|| checked_on_pool(&rows, &named)).unwrap();
    assert_eq!(records.len(), rows.len());
}

#[cfg(feature = "parallel-verifier")]
#[test]
fn pool_workers_share_a_cold_statement_digest() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    // Span multiple hash batches so each caller can schedule more work.
    let records = (0..=u8::MAX)
        .map(|i| PublicRecord::new(&[i; PUBLIC_KEY_BYTES], &[i; 512]).unwrap())
        .collect();
    let statement = Statement::new(records).unwrap();
    let expected = pool.install(|| StatementView::Records(&statement).digest_rows());
    assert!(statement.digest.get().is_none());
    let start = std::sync::Barrier::new(pool.current_num_threads());
    let results = pool.broadcast(|_| {
        start.wait();
        statement.digest()
    });
    assert_eq!(results, [expected; 2]);
    assert_eq!(statement.digest.get(), Some(&expected));
    assert_eq!(statement.digest(), expected);
}

#[test]
fn indexed_binary_borrows_original_rows_and_preserves_decode_errors() {
    let records = (0..=u8::MAX)
        .map(|i| PublicRecord::new(&[i; PUBLIC_KEY_BYTES], &[i; 3][..usize::from(i % 4)]).unwrap())
        .collect();
    let owned = Statement::new(records).unwrap();
    let bytes = owned.encode();
    let allocation = bytes.as_ptr();
    let indexed = BinaryStatement::decode(bytes).unwrap();
    assert_eq!(allocation, indexed.bytes.as_ptr());
    assert_eq!(indexed.ends.len(), 256);
    assert_eq!(
        StatementView::Binary(&indexed).row_slices(),
        StatementView::Records(&owned).row_slices()
    );
    for (index, (key, message)) in indexed.rows().enumerate() {
        let start = if index == 0 {
            HEADER_BYTES
        } else {
            indexed.ends[index - 1]
        };
        assert_eq!(key.as_ptr(), indexed.bytes[start..].as_ptr());
        assert_eq!(
            message.as_ptr(),
            indexed.bytes[start + PUBLIC_KEY_BYTES + 4..].as_ptr()
        );
    }

    let compare = |bytes: Vec<u8>, expected| {
        assert_eq!(Statement::decode(&bytes).unwrap_err(), expected);
        assert_eq!(BinaryStatement::decode(bytes).unwrap_err(), expected);
    };
    let mut bytes = indexed.bytes.into_owned();
    bytes.push(0);
    compare(bytes.clone(), Error::TrailingBytes);
    bytes.truncate(bytes.len() - 2);
    compare(bytes.clone(), Error::Truncated);
    bytes[24..28].copy_from_slice(&257_u32.to_le_bytes());
    compare(bytes, Error::RecordCount);

    // At the total budget, another declared byte fails before the
    // missing message. An oversized individual length fails first.
    let mut bytes = encode_header_for(STATEMENT_MAGIC, SET, 256)
        .unwrap()
        .to_vec();
    for _ in 0..MAX_TOTAL_MESSAGE_BYTES / MAX_MESSAGE_BYTES {
        bytes.extend_from_slice(&[0; PUBLIC_KEY_BYTES]);
        bytes.extend_from_slice(
            &u32::try_from(MAX_MESSAGE_BYTES)
                .expect("the message cap fits u32")
                .to_le_bytes(),
        );
        bytes.resize(bytes.len() + MAX_MESSAGE_BYTES, 0);
    }
    bytes.extend_from_slice(&[0; PUBLIC_KEY_BYTES]);
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    compare(bytes.clone(), Error::TotalMessageLength);
    let length = bytes.len() - 4;
    bytes[length..].copy_from_slice(&u32::MAX.to_le_bytes());
    compare(bytes, Error::MessageLength);
}
