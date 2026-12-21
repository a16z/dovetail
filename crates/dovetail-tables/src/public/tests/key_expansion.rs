use super::*;

/// Both constructors, and the writer with a reader of every record,
/// against one record at a time: the key hash of the record's own
/// expansion. The tables of every constructor hold those key hashes and
/// no cell. The kept bytes are the distinct keys in the order of first
/// occurrence. In the prover's keys a key has a kept expansion exactly
/// when it has several records; in the verifier's no key has one. The
/// key of every record is read as the expansion of that record's bytes:
/// the records of a key with a kept expansion give that one expansion,
/// and the record of a key without one gives that key's bytes. The
/// writer's reader of a record is given the expansion of that record's
/// bytes, and the records of a key of several records are given one
/// expansion, the one that the admitted keys then keep.
fn check_against_records(set: ParameterSet, keys: &[&[u8]]) {
    let profile = LaneProfile::new(set, keys.len()).unwrap();
    let layout = BatchLayout::new(profile);
    let mut expected_hashes = Vec::new();
    let mut distinct = Vec::<&[u8]>::new();
    let mut records = Vec::new();
    for &bytes in keys {
        let key = BoundedVerifyingKey::new(set, bytes).unwrap();
        expected_hashes.push(*key.verifying_key().tr());
        let seen = distinct.iter().position(|&seen| seen == bytes);
        records.push(seen.unwrap_or_else(|| {
            distinct.push(bytes);
            distinct.len() - 1
        }));
    }
    let check = || {
        let writer = KeyWriter::new(profile, keys).unwrap();
        // Where the expansion that each record read was, by distinct key.
        let mut read_at = vec![None; distinct.len()];
        for (row, writer_row) in writer.rows().into_iter().enumerate() {
            let (hash, at) = writer_row
                .write(|native| (*native.verifying_key().tr(), std::ptr::from_ref(native)))
                .unwrap();
            // The key hash binds the expansion to the bytes of the record.
            assert_eq!(hash, expected_hashes[row], "record {row}");
            // A key of one record has one reading; the readings of a key
            // of several records are of one expansion.
            let first = *read_at[records[row]].get_or_insert(at);
            assert!(std::ptr::eq(first, at), "record {row}");
        }
        let written = writer.finish().unwrap();
        let prover = RecordKeys::from_keys(profile, keys).unwrap();
        let verifier = RecordKeys::for_verifier(profile, keys).unwrap();
        assert_eq!(written.tables().key_hashes().unwrap(), expected_hashes);
        assert_eq!(prover.tables().key_hashes().unwrap(), expected_hashes);
        assert!(verifier.shared.is_empty());
        for kept in [&written, &prover] {
            assert_eq!(kept.shared.len(), distinct.len());
            for (key, shared) in kept.shared.iter().enumerate() {
                let one = records.iter().filter(|&&record| record == key).count() == 1;
                if one {
                    assert!(shared.is_none(), "key {key} has no expansion");
                } else {
                    let expansion = shared.as_ref().unwrap();
                    let first = records.iter().position(|&record| record == key).unwrap();
                    assert_eq!(*expansion.verifying_key().tr(), expected_hashes[first]);
                }
            }
        }
        for kept in [&written, &prover, &verifier] {
            let tables = kept.tables();
            assert_eq!(tables.layout(), layout);
            // The tables of every constructor hold the key hash of every
            // record and no cell.
            assert!(tables.a().is_none() && tables.t1_shifted().is_none());
            assert_eq!(tables.key_hashes(), Some(expected_hashes.as_slice()));
            assert_eq!(*tables, *verifier.tables());
            assert_eq!(kept.records(), records);
            assert_eq!(kept.bytes(), distinct);
            let of_records = kept.of_records();
            assert_eq!(of_records.len(), keys.len());
            for (row, (&bytes, key)) in keys.iter().zip(&of_records).enumerate() {
                let read = key.read(set, |key| *key.tr()).unwrap();
                assert_eq!(read, expected_hashes[row], "record {row}");
                match (key, kept.shared.get(records[row]).and_then(Option::as_ref)) {
                    (RecordKey::Shared(shared), Some(expansion)) => {
                        assert!(
                            std::ptr::eq(*shared, expansion.verifying_key()),
                            "record {row}"
                        );
                    }
                    (RecordKey::Own(own), None) => assert_eq!(*own, bytes, "record {row}"),
                    _ => panic!("record {row} has the key of another kind"),
                }
            }
        }
    };
    #[cfg(feature = "parallel-verifier")]
    for workers in [1, 2, 32] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(check);
    }
    #[cfg(not(feature = "parallel-verifier"))]
    check();
}

#[test]
fn independent_key_expansion_preserves_the_key_hashes() {
    for set in ParameterSet::ALL {
        let keys = [17, 29, 41].map(|seed| generated_key(set, seed));
        let keys: Vec<_> = (0..256)
            .map(|row| keys[row % keys.len()].as_slice())
            .collect();
        check_against_records(set, &keys);
        let profile = LaneProfile::new(set, keys.len()).unwrap();
        let mut invalid = keys.clone();
        invalid[255] = &invalid[255][..10];
        assert_eq!(
            RecordKeys::from_keys(profile, &invalid).unwrap_err(),
            length_error(set, 10)
        );
        assert_eq!(
            RecordKeys::for_verifier(profile, &invalid).unwrap_err(),
            length_error(set, 10)
        );
    }
}

#[test]
fn a_key_of_one_record_is_read_in_that_record_only() {
    for set in ParameterSet::ALL {
        let keys = [17, 29, 53].map(|seed| generated_key(set, seed));
        // The third key has record seven alone.
        let keys: Vec<_> = (0..256)
            .map(|row| keys[if row == 7 { 2 } else { row % 2 }].as_slice())
            .collect();
        check_against_records(set, &keys);
    }
}

#[test]
fn keys_that_are_all_distinct_have_no_kept_expansion() {
    for set in ParameterSet::ALL {
        let keys: Vec<_> = (0..=255_u8).map(|seed| generated_key(set, seed)).collect();
        let keys: Vec<_> = keys.iter().map(Vec::as_slice).collect();
        check_against_records(set, &keys);
        // The row of a key of one record that is dropped without a write
        // refuses the keys.
        let profile = LaneProfile::new(set, keys.len()).unwrap();
        let writer = KeyWriter::new(profile, &keys).unwrap();
        let mut rows = writer.rows();
        drop(rows.pop());
        for row in rows {
            row.write(|_| ());
        }
        assert_eq!(writer.finish().err(), Some(PublicError::Shape));
    }
}

#[test]
fn the_first_record_and_the_last_record_each_have_a_key_of_their_own() {
    for set in ParameterSet::ALL {
        let keys = [17, 29, 53, 61].map(|seed| generated_key(set, seed));
        let keys: Vec<_> = (0..256)
            .map(|row| {
                let key = match row {
                    0 => 2,
                    255 => 3,
                    _ => row % 2,
                };
                keys[key].as_slice()
            })
            .collect();
        check_against_records(set, &keys);
    }
}

#[test]
fn shared_keys_and_keys_of_one_record_mix_over_more_records() {
    for set in ParameterSet::ALL {
        let keys = [17, 29, 53, 61, 67].map(|seed| generated_key(set, seed));
        // Two keys have one record each, in different halves; three keys
        // share the other records in unequal numbers.
        let keys: Vec<_> = (0..1024)
            .map(|row| {
                let key = match row {
                    300 => 2,
                    1023 => 3,
                    _ if row % 5 == 0 => 4,
                    _ => row % 2,
                };
                keys[key].as_slice()
            })
            .collect();
        check_against_records(set, &keys);
    }
}

#[test]
fn batched_rows_keep_singletons_repeats_and_rejections_in_order() {
    for set in ParameterSet::ALL {
        let profile = LaneProfile::new(set, 256).unwrap();
        let mut state = 0x7984_e573_908a_9f31;
        let keys = random_keys(30, key_bytes(set), &mut state);
        let mut records = vec![keys[0].as_slice(); 256];
        for (i, key) in keys[1..].iter().enumerate() {
            records[i + 1] = key;
        }
        records[7] = records[0];
        records[255] = records[29];
        records[29] = records[0];
        let shared = BoundedVerifyingKey::new(set, records[0]).unwrap();
        for invalid in [false, true] {
            if invalid {
                records[2] = &keys[2][..9];
                records[24] = &keys[24][..7];
            }
            let writer = KeyWriter::new(profile, &records).unwrap();
            let mut rows = writer.rows().into_iter().zip(0..records.len());
            for start in (0..records.len()).step_by(KeyRow::BATCH_SIZE) {
                let chunk = rows.by_ref().take(KeyRow::BATCH_SIZE).collect();
                let results = KeyRow::write_batch(chunk, |i, key| {
                    let singleton;
                    let native = if records[i] == records[0] {
                        &shared
                    } else {
                        singleton = BoundedVerifyingKey::new(set, records[i]).unwrap();
                        &singleton
                    };
                    assert_eq!(key.verifying_key().tr(), native.verifying_key().tr());
                    assert_eq!(
                        key.verifying_key().transformed_key().transformed(),
                        native.verifying_key().transformed_key().transformed()
                    );
                    i
                });
                assert_eq!(
                    results.len(),
                    (records.len() - start).min(KeyRow::BATCH_SIZE)
                );
                for (offset, result) in results.into_iter().enumerate() {
                    let i = start + offset;
                    assert_eq!(result, (records[i].len() == key_bytes(set)).then_some(i));
                }
            }
            if invalid {
                assert_eq!(writer.finish().unwrap_err(), length_error(set, 9));
            } else {
                let admitted = writer.finish().unwrap();
                let reference = RecordKeys::for_verifier(profile, &records).unwrap();
                assert_eq!(admitted.tables(), reference.tables());
            }
        }
    }
}
