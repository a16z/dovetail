use super::*;
#[cfg(feature = "prover")]
use crate::batch_layout::RING;
#[cfg(feature = "prover")]
use crate::relation::{key_public, KeyPublic, RowPublic};
use dovetail_mldsa::scheme::keygen_internal;

// Keep the fixture widths independent of the profile used by key_index.
fn key_bytes(set: ParameterSet) -> usize {
    match set {
        ParameterSet::MlDsa44 => 1_312,
        ParameterSet::MlDsa65 => 1_952,
        ParameterSet::MlDsa87 => 2_592,
    }
}

fn generated_key(set: ParameterSet, seed: u8) -> Vec<u8> {
    let bytes = keygen_internal(set, &[seed; 32]).0;
    assert_eq!(bytes.len(), key_bytes(set));
    bytes
}

fn length_error(set: ParameterSet, got: usize) -> PublicError {
    PublicError::Native(dovetail_mldsa::Error::InvalidLength {
        what: "public key",
        expected: key_bytes(set),
        got,
    })
}

/// Key bytes with no structure, from a xorshift sequence. Every string
/// of the length of a key decodes.
fn random_keys(count: usize, len: usize, state: &mut u64) -> Vec<Vec<u8>> {
    (0..count)
        .map(|_| {
            (0..len)
                .map(|_| {
                    *state ^= *state << 13;
                    *state ^= *state >> 7;
                    *state ^= *state << 17;
                    *state as u8
                })
                .collect()
        })
        .collect()
}

/// The verifier's constructor hashes the distinct keys in batches and
/// keeps no expansion. For a batch with a tail, one batch exactly, a
/// batch and one key, and several batches, the key hash of every record
/// is that of its bytes expanded alone, every distinct key is given as
/// its bytes, and a refused key at the first, a middle or the last place
/// gives the error of the first failing record.
#[test]
fn the_verifier_keeps_no_expansion_and_the_hash_of_every_key_alone() {
    for set in ParameterSet::ALL {
        let profile = LaneProfile::new(set, 256).unwrap();
        let mut state = 0x4528_21e6_38d0_1377_u64;
        let keys = random_keys(256, key_bytes(set), &mut state);
        for distinct in [
            1,
            KEYS_PER_BATCH - 1,
            KEYS_PER_BATCH,
            KEYS_PER_BATCH + 1,
            256,
        ] {
            let bytes: Vec<&[u8]> = (0..256)
                .map(|row| keys[row % distinct].as_slice())
                .collect();
            let admitted = RecordKeys::for_verifier(profile, &bytes).unwrap();
            let hashes = admitted.tables().key_hashes().unwrap();
            assert_eq!(admitted.bytes().len(), distinct);
            assert_eq!(hashes.len(), bytes.len());
            assert_eq!(admitted.distinct().len(), distinct);
            #[cfg(feature = "prover")]
            assert!(admitted.shared.is_empty());
            for (key, given) in admitted.distinct().iter().enumerate() {
                assert!(
                    matches!(given, RecordKey::Own(own) if *own == keys[key].as_slice()),
                    "key {key} of {distinct}"
                );
            }
            for (row, hash) in hashes.iter().enumerate() {
                let bytes = &keys[row % distinct];
                let alone = BoundedVerifyingKey::new(set, bytes).unwrap();
                assert_eq!(hash, alone.verifying_key().tr(), "record {row}");
            }
            for at in [0, distinct / 2, distinct - 1] {
                // The key at this place is ten bytes long, and the next
                // distinct key, in a later record, is nine bytes long.
                let short = &keys[at][..10];
                let shorter = &keys[at][..9];
                let refused: Vec<&[u8]> = (0..256)
                    .map(|row| match row % distinct {
                        key if key == at => short,
                        key if key == at + 1 => shorter,
                        key => keys[key].as_slice(),
                    })
                    .collect();
                let expected = BoundedVerifyingKey::new(set, short).unwrap_err();
                assert_eq!(PublicError::Native(expected), length_error(set, 10));
                assert_eq!(
                    RecordKeys::for_verifier(profile, &refused).unwrap_err(),
                    PublicError::Native(expected),
                    "key {at} of {distinct}"
                );
            }
        }
    }
}

/// The admitted keys of the verifier answer that their expansion refuses
/// none of them, for a batch with a tail and for several batches, and
/// that it refuses one when a key at the first, a middle or the last
/// place is ten bytes long, the other keys being as they were.
#[test]
fn the_expansion_of_admitted_keys_refuses_a_key_at_every_place() {
    for set in ParameterSet::ALL {
        let profile = LaneProfile::new(set, 256).unwrap();
        let mut state = 0x9216_d5d9_8979_fb1b_u64;
        let keys = random_keys(256, key_bytes(set), &mut state);
        for distinct in [1, KEYS_PER_BATCH + 1, 256] {
            let bytes: Vec<&[u8]> = (0..256)
                .map(|row| keys[row % distinct].as_slice())
                .collect();
            let mut admitted = RecordKeys::for_verifier(profile, &bytes).unwrap();
            assert!(!admitted.refuses_an_expansion(), "{distinct} keys");
            for at in [0, distinct / 2, distinct - 1] {
                let whole = admitted.bytes[at];
                admitted.bytes[at] = &whole[..10];
                assert!(admitted.refuses_an_expansion(), "key {at} of {distinct}");
                admitted.bytes[at] = whole;
            }
            assert!(!admitted.refuses_an_expansion(), "{distinct} keys");
        }
    }
}

/// A reader of the transform-domain values is given, for a key as its
/// bytes, the values of the kept expansion of those bytes, whatever was
/// expanded into the buffer before: several keys through one buffer, in
/// their order and backwards, each of them also after a refused key.
/// The values are compared through the weights of the quotient stage,
/// which read every coefficient of them. A key of another length is
/// refused by the reading with the refusal of its expansion, and a kept
/// expansion is read where it is.
#[test]
fn a_key_read_into_reused_memory_is_the_kept_expansion_of_its_bytes() {
    use dovetail_mldsa::params::Q;
    use dovetail_mldsa_arith::quotient_weights::{QuotientFunctionals, CHALLENGE_WEIGHTS};

    for set in ParameterSet::ALL {
        let mut state = 0x3f84_d5b5_b547_0917_u64;
        let keys = random_keys(5, set.params().public_key_bytes(), &mut state);
        let kept: Vec<_> = keys
            .iter()
            .map(|bytes| BoundedVerifyingKey::new(set, bytes).unwrap())
            .collect();
        let residues: Vec<u32> = (0..u32::try_from(6 * set.params().k() * 256).unwrap())
            .map(|i| (7919 * i + 3) % Q)
            .collect();
        let functionals = QuotientFunctionals::new(set, &residues).unwrap();
        let weights = |key: TransformedKey<'_>| {
            let mut a = vec![0; functionals.response_weights()];
            let mut b = vec![0; CHALLENGE_WEIGHTS];
            functionals.weights_of(key, &mut a, &mut b).unwrap();
            (a, b)
        };
        let expected: Vec<_> = kept
            .iter()
            .map(|key| weights(key.verifying_key().transformed_key()))
            .collect();
        for (key, left) in expected.iter().enumerate() {
            for right in &expected[key + 1..] {
                assert_ne!(left, right);
            }
        }
        let short = &keys[0][..10];
        let refusal = PublicError::Native(BoundedVerifyingKey::new(set, short).unwrap_err());
        let mut scratch = KeyScratch::new(set);
        let order: Vec<usize> = (0..keys.len()).chain((0..keys.len()).rev()).collect();
        for &key in &order {
            let own = RecordKey::Own(&keys[key]);
            assert_eq!(
                own.read_in(set, &mut scratch, weights).unwrap(),
                expected[key]
            );
            assert_eq!(
                RecordKey::Own(short)
                    .read_in(set, &mut scratch, weights)
                    .err(),
                Some(refusal)
            );
            assert_eq!(
                own.read_in(set, &mut scratch, weights).unwrap(),
                expected[key]
            );
            let other = (key + 1) % keys.len();
            let shared = RecordKey::Shared(kept[other].verifying_key());
            assert_eq!(
                shared.read_in(set, &mut scratch, weights).unwrap(),
                expected[other]
            );
        }
    }
}

#[cfg(feature = "prover")]
#[test]
fn repeated_invalid_keys_keep_the_first_record_error() {
    for set in ParameterSet::ALL {
        let profile = LaneProfile::new(set, 256).unwrap();
        let key = vec![0; key_bytes(set)];
        let short = [0; 10];
        let shorter = [0; 9];
        let mut keys = vec![key.as_slice(); 256];
        keys[3] = &short;
        keys[4] = &shorter;
        keys[200] = &short;
        let expected = keys
            .iter()
            .find_map(|bytes| {
                BoundedVerifyingKey::new(set, bytes)
                    .err()
                    .map(PublicError::Native)
            })
            .unwrap();
        assert_eq!(expected, length_error(set, 10));
        let check = || {
            assert_eq!(
                RecordKeys::for_verifier(profile, &keys).unwrap_err(),
                expected
            );
            assert_eq!(RecordKeys::from_keys(profile, &keys).unwrap_err(), expected);
            // Repair record 3. The nine-byte error must now precede the repeat at 200.
            let mut repaired = keys.clone();
            repaired[3] = &key;
            assert_eq!(
                RecordKeys::for_verifier(profile, &repaired).unwrap_err(),
                length_error(set, 9)
            );
            assert_eq!(
                RecordKeys::from_keys(profile, &repaired).unwrap_err(),
                length_error(set, 9)
            );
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
}

/// The key hash of every record of `owners`, the key of every record as
/// an index into `keys`, each from the expansion of that record's own
/// bytes, once the tables of each constructor of key bytes were found to
/// hold them; neither constructor's tables hold a cell.
#[cfg(feature = "prover")]
fn key_hashes_of(set: ParameterSet, keys: &[Vec<u8>], owners: &[usize]) -> Vec<[u8; 64]> {
    let profile = LaneProfile::new(set, owners.len()).unwrap();
    let bytes: Vec<_> = owners.iter().map(|&key| keys[key].as_slice()).collect();
    let expected: Vec<_> = bytes
        .iter()
        .map(|bytes| {
            let key = BoundedVerifyingKey::new(set, bytes).unwrap();
            *key.verifying_key().tr()
        })
        .collect();
    let verifier = RecordKeys::for_verifier(profile, &bytes).unwrap();
    let verifier_hashes = verifier.tables().key_hashes().unwrap();
    let prover = RecordKeys::from_keys(profile, &bytes).unwrap();
    assert_eq!(verifier_hashes, expected);
    assert_eq!(prover.tables().key_hashes().unwrap(), expected);
    assert_eq!(verifier.tables().key_hashes(), Some(expected.as_slice()));
    assert_eq!(prover.tables().key_hashes(), Some(expected.as_slice()));
    // A clone shares the hashes, and they are part of the equality.
    let clone = verifier.tables().clone();
    assert_eq!(
        clone.key_hashes().map(<[_]>::as_ptr),
        verifier.tables().key_hashes().map(<[_]>::as_ptr)
    );
    assert_eq!(clone, *verifier.tables());
    assert!(verifier.tables().a().is_none());
    assert!(verifier.tables().t1_shifted().is_none());
    assert!(prover.tables().a().is_none());
    assert!(prover.tables().t1_shifted().is_none());
    assert_eq!(verifier.tables().layout(), prover.tables().layout());
    // The tables of the two constructors are the same tables, in either
    // order of the comparison.
    assert_eq!(*verifier.tables(), *prover.tables());
    assert_eq!(*prover.tables(), *verifier.tables());
    expected
}

#[cfg(feature = "prover")]
#[test]
fn tables_hold_the_key_hash_of_every_record_in_record_order() {
    for set in ParameterSet::ALL {
        let keys = [17, 29].map(|seed| generated_key(set, seed));
        // One key in every record: its hash once for each record.
        let one = vec![0; 256];
        let hashes = key_hashes_of(set, &keys, &one);
        let hash = *BoundedVerifyingKey::new(set, &keys[0])
            .unwrap()
            .verifying_key()
            .tr();
        assert_eq!(hashes, vec![hash; 256]);
        // Another key in one record, and the same two keys with the records
        // five and six exchanged.
        let mut fifth = one.clone();
        fifth[5] = 1;
        let mut sixth = one.clone();
        sixth[6] = 1;
        let lists = [
            hashes,
            key_hashes_of(set, &keys, &fifth),
            key_hashes_of(set, &keys, &sixth),
            key_hashes_of(set, &keys, &[1; 256]),
            // The same key in another number of records.
            key_hashes_of(set, &keys, &[0; 1024]),
        ];
        for (left, first) in lists.iter().enumerate() {
            for second in &lists[left + 1..] {
                assert_ne!(first, second);
            }
        }
        // The verifier's tables of other keys, or of the same keys in
        // another order, are other tables, though neither holds a cell; so
        // are the prover's tables of other keys beside the verifier's.
        let profile = LaneProfile::new(set, 256).unwrap();
        let tables = |owners: &[usize]| {
            let bytes: Vec<_> = owners.iter().map(|&key| keys[key].as_slice()).collect();
            let kept = RecordKeys::for_verifier(profile, &bytes).unwrap();
            kept.tables().clone()
        };
        let of_fifth = tables(&fifth);
        assert_ne!(of_fifth, tables(&sixth));
        assert_ne!(of_fifth, tables(&one));
        assert_eq!(of_fifth, tables(&fifth));
        let bytes: Vec<_> = sixth.iter().map(|&key| keys[key].as_slice()).collect();
        let written = RecordKeys::from_keys(profile, &bytes).unwrap();
        assert_ne!(of_fifth, *written.tables());
        assert_eq!(tables(&sixth), *written.tables());
    }
}

#[cfg(feature = "prover")]
#[test]
fn rows_give_the_key_hashes_of_their_keys_and_raw_tables_give_none() {
    for set in ParameterSet::ALL {
        let profile = LaneProfile::new(set, 256).unwrap();
        // Tables that no key was admitted for.
        assert_eq!(PublicTables::zeroed(profile).key_hashes(), None);
        let bytes = generated_key(set, 29);
        let key = BoundedVerifyingKey::new(set, &bytes).unwrap();
        let form = key_public(key.verifying_key());
        let raw = KeyPublic::new(set, form.a().to_vec(), form.t1_shifted().clone()).unwrap();
        let mut row = RowPublic {
            key: Arc::new(form),
            c: [0; RING],
            w1_prime: vec![[0; RING]; set.params().k()],
        };
        row.c[..set.params().tau() as usize].fill(1);
        let from_rows = PublicTables::from_rows(profile, &[&row; 256]).unwrap();
        let kept = RecordKeys::from_keys(profile, &[bytes.as_slice(); 256]).unwrap();
        assert_eq!(
            from_rows.key_hashes(),
            Some(kept.tables().key_hashes().unwrap())
        );
        assert_eq!(from_rows, *kept.tables());
        // One row whose key has the same coefficients and no key hash.
        let mut unbound = row.clone();
        unbound.key = Arc::new(raw);
        let mut rows = [&row; 256];
        rows[200] = &unbound;
        let mixed = PublicTables::from_rows(profile, &rows).unwrap();
        assert_eq!(mixed.key_hashes(), None);
        assert_eq!(mixed.a(), from_rows.a());
        assert_ne!(mixed, from_rows);
        // Tables without cells are never the tables of rows without key
        // hashes.
        let verifier = RecordKeys::for_verifier(profile, &[bytes.as_slice(); 256]).unwrap();
        assert_ne!(*verifier.tables(), mixed);
        assert_eq!(*verifier.tables(), from_rows);
    }
}

#[cfg(feature = "prover")]
#[test]
fn kept_keys_have_the_tables_of_their_rows_and_rows_keep_validation_order() {
    for set in ParameterSet::ALL {
        let profile = LaneProfile::new(set, 256).unwrap();
        let bytes = generated_key(set, 29);
        let key = BoundedVerifyingKey::new(set, &bytes).unwrap();
        let mut row = RowPublic {
            key: Arc::new(key_public(key.verifying_key())),
            c: [0; RING],
            w1_prime: vec![[0; RING]; set.params().k()],
        };
        row.c[..set.params().tau() as usize].fill(1);
        let rows = [&row; 256];
        let expected = PublicTables::from_rows(profile, &rows).unwrap();
        let kept = RecordKeys::from_keys(profile, &[bytes.as_slice(); 256]).unwrap();
        let public = kept.tables();
        let mut bad_challenge = row.clone();
        bad_challenge.c[0] = 2;
        let mut bad_high = row.clone();
        bad_high.w1_prime.clear();
        let check = || {
            // The tables of the kept keys hold no cell and are the tables of
            // the rows of the same key by their key hashes.
            assert!(public.a().is_none() && public.t1_shifted().is_none());
            assert_eq!(*public, expected);
            // A clone of the tables of rows shares their cells.
            let shared = expected.clone();
            assert_eq!(shared, expected);
            assert!(Arc::ptr_eq(&shared.a, &expected.a));
            assert!(Arc::ptr_eq(&shared.t1_shifted, &expected.t1_shifted));
            // One expansion is kept for the one key of all records.
            assert_eq!(kept.bytes(), [bytes.as_slice()]);
            let [Some(expansion)] = kept.shared.as_slice() else {
                panic!("the key of all records has a kept expansion");
            };
            assert_eq!(expansion.verifying_key().tr(), key.verifying_key().tr());
            assert_eq!(kept.records().len(), 256);
            assert!(kept.records().iter().all(|&key| key == 0));
            // Every record reads that one expansion.
            let of_records = kept.of_records();
            assert_eq!(of_records.len(), 256);
            assert!(of_records.iter().all(|key| matches!(
                key,
                RecordKey::Shared(shared) if std::ptr::eq(*shared, expansion.verifying_key())
            )));
            let mut invalid = rows;
            invalid[3] = &bad_challenge;
            invalid[7] = &bad_high;
            let expected_error = PublicError::Statement(bad_challenge.validate().unwrap_err());
            assert_eq!(
                PublicTables::from_rows(profile, &invalid),
                Err(expected_error)
            );
            invalid[3] = &row;
            assert_eq!(
                PublicTables::from_rows(profile, &invalid),
                Err(PublicError::Statement(bad_high.validate().unwrap_err()))
            );
            // Tables of rows with another cell are other tables of rows.
            // Beside tables without cells the equality reads the layout and
            // the key hashes alone, so the changed cell is not seen. This is
            // by design: the tables of admitted keys hold no cell to compare,
            // and no step of the prover or of the verifier reads a cell of A
            // or of shifted t1 from any tables. The stage tests that its keys
            // are those of its statement's tables by the key hash of every
            // record, and it binds the digest of the public statement.
            let mut different = expected.clone();
            Arc::make_mut(&mut different.a)[RING] += 1;
            assert_ne!(different, expected);
            assert_eq!(different, *public);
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
}

#[cfg(feature = "prover")]
mod key_expansion;

#[cfg(feature = "parallel-verifier")]
#[test]
fn verifier_admission_serial_fast_path_matches_parallel() {
    for set in ParameterSet::ALL {
        let profile = LaneProfile::new(set, 256).unwrap();
        let mut state = 0x1357_9bdf_2468_ace0_u64;
        let keys = random_keys(256, key_bytes(set), &mut state);
        let slices: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        let run = |workers: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| RecordKeys::for_verifier(profile, &slices).unwrap())
        };
        let mut serial_keys = run(1);
        let serial_hashes = serial_keys.tables().key_hashes().unwrap();
        let mut par_keys = run(2);
        let par_hashes = par_keys.tables().key_hashes().unwrap();
        assert_eq!(serial_keys.bytes(), slices);
        assert_eq!(serial_hashes.len(), slices.len());
        for (bytes, hash) in slices.iter().zip(serial_hashes) {
            let key = BoundedVerifyingKey::new(set, bytes).unwrap();
            assert_eq!(hash, key.verifying_key().tr());
        }
        assert_eq!(serial_hashes, par_hashes);
        assert_eq!(serial_keys.bytes(), par_keys.bytes());
        assert_eq!(serial_keys.records(), par_keys.records());
        assert_eq!(*serial_keys.tables(), *par_keys.tables());

        let run_refuses = |workers: usize, rk: &RecordKeys<'_>| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| rk.refuses_an_expansion())
        };
        assert!(!run_refuses(1, &serial_keys));
        assert!(!run_refuses(2, &par_keys));
        serial_keys.bytes[255] = &keys[255][..10];
        par_keys.bytes[255] = &keys[255][..10];
        assert!(run_refuses(1, &serial_keys));
        assert!(run_refuses(2, &par_keys));
    }
}

#[test]
fn for_verifier_distinct_and_repeated_match_native_key_hashes() {
    for set in ParameterSet::ALL {
        use dovetail_mldsa::public::key_hashes;

        let profile = LaneProfile::new(set, 256).unwrap();
        let len = key_bytes(set);
        let distinct_owned: Vec<Vec<u8>> = (0..256usize)
            .map(|i| {
                let mut key = vec![0u8; len];
                let le = i.to_le_bytes();
                key[0] = le[0];
                key[1] = le[1];
                key[len - 1] = (i.wrapping_mul(19) ^ 0x3c).to_le_bytes()[0];
                key
            })
            .collect();
        let distinct_slices: Vec<&[u8]> = distinct_owned.iter().map(Vec::as_slice).collect();
        let expected_distinct: Vec<[u8; 64]> = key_hashes(set, &distinct_slices)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            statement_key_hashes(set, &distinct_slices),
            expected_distinct
        );
        let rk = RecordKeys::for_verifier(profile, &distinct_slices).unwrap();
        let hashes = rk.tables().key_hashes().unwrap();
        assert_eq!(hashes, expected_distinct);
        assert_eq!(rk.tables().key_hashes(), Some(expected_distinct.as_slice()));

        // Equal keys in a decoded statement need not share an address.
        let repeated: Vec<_> = (0..256).map(|i| distinct_owned[i % 13].clone()).collect();
        let repeated_slices: Vec<_> = repeated.iter().map(Vec::as_slice).collect();
        let expected_repeated: Vec<[u8; 64]> = key_hashes(set, &repeated_slices)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            hash_distinct_keys(set, &repeated_slices, |unique| {
                assert_eq!(unique, &distinct_slices[..13]);
                dovetail_keccak::shake256_64_batch(unique)
            }),
            expected_repeated
        );
        let rk_rep = RecordKeys::for_verifier(profile, &repeated_slices).unwrap();
        let hashes_rep = rk_rep.tables().key_hashes().unwrap();
        assert_eq!(hashes_rep, expected_repeated);
        assert_eq!(
            rk_rep.tables().key_hashes(),
            Some(expected_repeated.as_slice())
        );

        let bad_short = vec![0u8; len - 2];
        let bad_long = vec![0u8; len + 4];
        let mut with_bad = distinct_slices;
        with_bad[7] = &bad_short;
        with_bad[99] = &bad_long;
        let expected_err = key_hashes(set, &with_bad)
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap_err();
        assert_eq!(
            PublicError::Native(expected_err),
            length_error(set, len - 2)
        );
        assert_eq!(
            RecordKeys::for_verifier(profile, &with_bad).unwrap_err(),
            PublicError::Native(expected_err)
        );
        with_bad[7] = &distinct_owned[7];
        assert_eq!(
            RecordKeys::for_verifier(profile, &with_bad).unwrap_err(),
            length_error(set, len + 4)
        );

        let good = generated_key(set, 29);
        let valid = [good.as_slice(); 256];
        let admitted = RecordKeys::for_verifier(profile, &valid).unwrap();
        assert_eq!(admitted.bytes(), [good.as_slice()]);
        #[cfg(feature = "prover")]
        assert!(RecordKeys::from_keys(profile, &valid).is_ok());
        for other in ParameterSet::ALL {
            if other == set {
                continue;
            }
            let foreign = keygen_internal(other, &[29; 32]).0;
            let native = BoundedVerifyingKey::new(other, &foreign).unwrap();
            let expected = length_error(set, foreign.len());
            assert_eq!(RecordKey::Own(&foreign).read(set, |_| ()), Err(expected));
            let shared = RecordKey::Shared(native.verifying_key());
            assert_eq!(shared.read(set, |_| ()), Err(PublicError::Shape));
            let mut keys = valid;
            keys[255] = &foreign;
            assert_eq!(
                RecordKeys::for_verifier(profile, &keys).unwrap_err(),
                expected
            );
            #[cfg(feature = "prover")]
            assert_eq!(RecordKeys::from_keys(profile, &keys).unwrap_err(), expected);
        }
    }
}

std::thread_local! {
    pub(super) static FLAT_COMPARISONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static MAP_COMPARISONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Eq)]
pub(super) struct CountedMapKey<'k>(pub(super) &'k [u8]);

impl Ord for CountedMapKey<'_> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        MAP_COMPARISONS.set(MAP_COMPARISONS.get() + 1);
        self.0.cmp(other.0)
    }
}

impl PartialOrd for CountedMapKey<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for CountedMapKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

fn key_index_btree_ref<'k>(
    profile: LaneProfile,
    keys: &[&'k [u8]],
) -> Result<(Vec<&'k [u8]>, Vec<usize>), PublicError> {
    if keys.len() != profile.batch_size() {
        return Err(PublicError::Shape);
    }
    let pk_len = key_bytes(profile.parameter_set());
    let mut unique = Vec::new();
    let mut ids = BTreeMap::new();
    let mut records = Vec::new();
    for &key in keys {
        let next = unique.len();
        let id = if key.len() == pk_len {
            *ids.entry(key).or_insert(next)
        } else {
            next
        };
        if id == next {
            unique.push(key);
        }
        records.push(id);
    }
    Ok((unique, records))
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the cases share the same key buffers for each profile"
)]
fn key_index_matches_btree_on_distinct_duplicates_prefixes_and_fallback() {
    for set in ParameterSet::ALL {
        let profile = LaneProfile::new(set, 256).unwrap();
        let pk_len = key_bytes(set);

        // 1. All 256 distinct pseudo-random keys.
        let mut rng = 0x243f_6a88_85a3_08d3_u64;
        let distinct_bufs: Vec<Vec<u8>> = (0..256_usize)
            .map(|_| {
                (0..pk_len)
                    .map(|_| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        rng.to_le_bytes()[0]
                    })
                    .collect()
            })
            .collect();
        let distinct_refs: Vec<&[u8]> = distinct_bufs.iter().map(Vec::as_slice).collect();
        assert_eq!(
            key_index(profile, &distinct_refs),
            key_index_btree_ref(profile, &distinct_refs)
        );

        // 2. Shared 16-byte prefix (equal hash and equal tag!), differing only at
        //    byte 16, 32, 655 or the last byte, plus bit-7 bytes 7/39 and malformed slices.
        let base = vec![0x42_u8; pk_len];
        let mut diff_16 = base.clone();
        diff_16[16] ^= 1;
        let mut diff_32 = base.clone();
        diff_32[32] ^= 1;
        let mut diff_655 = base.clone();
        diff_655[655] ^= 1;
        let mut diff_last = base.clone();
        diff_last[pk_len - 1] ^= 1;
        let mut diff_7_39 = base.clone();
        diff_7_39[7] ^= 0x80;
        diff_7_39[39] ^= 0x80;
        let short_bad = vec![0x11_u8; 10];
        let long_bad = vec![0x22_u8; pk_len + 1];

        let mixed: Vec<&[u8]> = (0..256_usize)
            .map(|row| match row {
                0 | 17 | 255 => short_bad.as_slice(),
                5 | 128 => long_bad.as_slice(),
                r if r % 11 == 0 => diff_7_39.as_slice(),
                r if r % 7 == 0 => diff_16.as_slice(),
                r if r % 5 == 0 => diff_32.as_slice(),
                r if r % 3 == 0 => diff_655.as_slice(),
                r if r % 2 == 0 => diff_last.as_slice(),
                _ => base.as_slice(),
            })
            .collect();
        let got_mixed = key_index(profile, &mixed).unwrap();
        let want_mixed = key_index_btree_ref(profile, &mixed).unwrap();
        assert_eq!(got_mixed, want_mixed);
        // Mutation control: keys sharing the entire 16-byte prefix and differing
        // only at the final byte must map to distinct unique indices.
        assert_ne!(got_mixed.1[2], got_mixed.1[1]);

        // 3. Distinct suffixes under one prefix force fallback amid repeats
        //    and malformed slices.
        let adv_bufs: Vec<Vec<u8>> = (0..200_usize)
            .map(|i| {
                let mut k = vec![0x7a_u8; pk_len];
                k[pk_len - 8..].copy_from_slice(&(i as u64).to_le_bytes());
                k
            })
            .collect();
        let adv_refs: Vec<&[u8]> = (0..256_usize)
            .map(|row| match row {
                10 | 250 => short_bad.as_slice(),
                100 => long_bad.as_slice(),
                r => adv_bufs[r % 200].as_slice(),
            })
            .collect();
        assert_eq!(
            key_index(profile, &adv_refs),
            key_index_btree_ref(profile, &adv_refs)
        );
        let (_, _, fell_back_adv) = key_index_inner(pk_len, &adv_refs);
        assert!(
            fell_back_adv,
            "200 keys sharing the first 16 bytes must trigger BTreeMap fallback"
        );

        // 4. All identical keys and shape mismatch error.
        let all_same = vec![base.as_slice(); 256];
        assert_eq!(
            key_index(profile, &all_same),
            key_index_btree_ref(profile, &all_same)
        );
        assert_eq!(
            key_index(profile, &distinct_refs[..255]),
            Err(PublicError::Shape)
        );
        assert_eq!(
            RecordKeys::for_verifier(profile, &distinct_refs[..255]).unwrap_err(),
            PublicError::Shape
        );
        #[cfg(feature = "prover")]
        assert_eq!(
            RecordKeys::from_keys(profile, &distinct_refs[..255]).unwrap_err(),
            PublicError::Shape
        );

        // 5. Full 32,768 distinct keys stay on the flat table without fallback.
        let n = 32_768_usize;
        let mut buf32k = vec![0_u8; n * pk_len];
        let mut s = 0x9e37_79b9_7f4a_7c15_u64;
        for i in 0..n {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let w0 = z ^ (z >> 31);
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z2 = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z2 = (z2 ^ (z2 >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let w1 = z2 ^ (z2 >> 31);
            let off = i * pk_len;
            buf32k[off..off + 8].copy_from_slice(&w0.to_le_bytes());
            buf32k[off + 8..off + 16].copy_from_slice(&w1.to_le_bytes());
        }
        let refs32k: Vec<&[u8]> = buf32k.chunks_exact(pk_len).collect();
        let (u32k, r32k, fell_back_32k) = key_index_inner(pk_len, &refs32k);
        assert!(
            !fell_back_32k,
            "32,768 distinct canonical keys must stay on the flat table"
        );
        assert_eq!(u32k.len(), n);
        assert_eq!(r32k.len(), n);
        assert!(r32k.iter().enumerate().all(|(i, &idx)| idx == i));
    }
}

#[test]
fn flat_table_retains_the_last_one_based_index() {
    // Exercise the index alone with minimal 16-byte prefixes. Append a
    // lookup of the last key to distinguish its one-based ID from zero.
    let count = 65_536_usize;
    let keys: Vec<_> = (0..count).map(|i| (i as u128).to_le_bytes()).collect();
    let mut rows: Vec<_> = keys.iter().map(<[u8; 16]>::as_slice).collect();
    rows.push(keys[count - 1].as_slice());
    let (unique, records, fell_back) = key_index_inner(16, &rows);
    assert!(!fell_back);
    assert_eq!(unique.len(), count);
    assert_eq!(records.len(), count + 1);
    assert_eq!(&records[count - 1..], &[count - 1, count - 1]);
}

#[test]
fn shared_prefix_groups_bound_slice_comparisons() {
    for set in ParameterSet::ALL {
        let pk_len = key_bytes(set);
        let profile = LaneProfile::new(set, 512 * 64).unwrap();
        let mut storage = vec![0_u8; profile.batch_size() * pk_len];
        for (i, key) in storage.chunks_exact_mut(pk_len).enumerate() {
            key[..8].copy_from_slice(&(i as u64 / 64).to_le_bytes());
            key[pk_len - 1] = (i % 64) as u8;
        }
        let keys: Vec<_> = storage.chunks_exact(pk_len).collect();

        MAP_COMPARISONS.set(0);
        let mut reference = BTreeMap::new();
        for (i, &key) in keys.iter().enumerate() {
            assert_eq!(*reference.entry(CountedMapKey(key)).or_insert(i), i);
        }
        let ordered_only = MAP_COMPARISONS.replace(0);
        FLAT_COMPARISONS.set(0);
        let (unique, records, fell_back) = key_index_inner(pk_len, &keys);
        let flat = FLAT_COMPARISONS.get();
        let ordered = MAP_COMPARISONS.get();

        assert!(fell_back);
        assert_eq!(unique, keys);
        assert!(records.into_iter().eq(0..keys.len()));
        // One miss on key 1, two on key 2. Seeding the two saved keys
        // visits the same empty and singleton trees as the reference.
        assert_eq!(flat, 3);
        assert!(ordered > 0);
        assert!(flat + ordered <= ordered_only + 3);
    }
}

#[test]
fn one_tag_miss_per_lookup_stays_on_the_flat_table() {
    let pk_len = ParameterSet::MlDsa44.params().public_key_bytes();
    let first = vec![0_u8; pk_len];
    let mut second = first.clone();
    second[pk_len - 1] = 1;
    let keys = [first.as_slice(), &second, &second, &first, &second];
    let (unique, records, fell_back) = key_index_inner(pk_len, &keys);
    assert!(!fell_back);
    assert_eq!(unique, [first.as_slice(), second.as_slice()]);
    assert_eq!(records, [0, 1, 1, 0, 1]);
}

mod set_key_tests {
    use super::*;

    #[test]
    fn profiles_bind_the_requested_set() {
        for set in ParameterSet::ALL {
            let profile = LaneProfile::for_set_test(set);
            assert_eq!(profile.descriptor().parameter_set(), set);
            assert_eq!(profile.parameter_set(), set);
            assert_eq!(LaneProfile::new(set, profile.batch_size()), Ok(profile));
        }
    }

    #[test]
    fn verifier_hashes_and_indexes_each_sets_keys_in_record_order() {
        for &set in LaneProfile::TEST_SETS {
            let profile = LaneProfile::for_set_test(set);
            let first = vec![0; set.params().public_key_bytes()];
            let mut second = first.clone();
            second[32] = 1;
            let keys =
                [first.as_slice(), &second, &second, &first].repeat(profile.batch_size() / 4);
            let indexed = key_index(profile, &keys).unwrap();
            assert_eq!(
                indexed,
                (
                    vec![keys[0], keys[1]],
                    [0, 1, 1, 0].repeat(profile.batch_size() / 4)
                )
            );
            let mut admitted = RecordKeys::for_verifier(profile, &keys).unwrap();
            let hashes = admitted.tables().key_hashes().unwrap();
            assert_eq!(admitted.bytes, indexed.0);
            assert_eq!(admitted.records, indexed.1);
            let [first_hash, second_hash] = [&first, &second].map(|bytes| {
                let key = BoundedVerifyingKey::new(set, bytes).unwrap();
                *key.verifying_key().tr()
            });
            let cycle = [first_hash, second_hash, second_hash, first_hash];
            let expected_hashes = cycle.repeat(profile.batch_size() / 4);
            assert_eq!(hashes, expected_hashes);
            assert_eq!(statement_key_hashes(set, &keys), expected_hashes);
            assert_eq!(admitted.tables().layout().profile(), profile);
            assert!(admitted.tables().a().is_none());
            assert!(admitted.tables().t1_shifted().is_none());
            assert_eq!(
                admitted.tables().key_hashes(),
                Some(expected_hashes.as_slice())
            );
            assert!(!admitted.refuses_an_expansion());

            let short = &first[..3];
            let mut bad = keys.clone();
            bad[1..4].copy_from_slice(&[short, &first[..1], short]);
            let error = PublicError::Native(BoundedVerifyingKey::new(set, short).unwrap_err());
            assert_eq!(RecordKeys::for_verifier(profile, &bad).unwrap_err(), error);
            assert_eq!(key_index(profile, &keys[..3]), Err(PublicError::Shape));
            assert_eq!(key_index(profile, &bad).unwrap().1[..4], [0, 1, 2, 3]);

            admitted.bytes[1] = short;
            assert!(admitted.refuses_an_expansion());
        }
    }

    #[test]
    fn owned_and_shared_keys_read_the_complete_native_expansion() {
        let cells =
            |key: &ExpandedVerifyingKey| (*key.tr(), key.coefficient_matrix(), key.shifted_t1());
        for set in ParameterSet::ALL {
            let bytes = vec![1; set.params().public_key_bytes()];
            let native = BoundedVerifyingKey::new(set, &bytes).unwrap();
            let expanded = expand_for(set, &bytes).unwrap();
            let expected = cells(native.verifying_key());
            assert_eq!(cells(expanded.verifying_key()), expected);
            let own = RecordKey::Own(&bytes);
            let shared = RecordKey::Shared(expanded.verifying_key());
            for key in [own, shared] {
                assert_eq!(key.read(set, cells).unwrap(), expected);
                let mut scratch = KeyScratch::new(set);
                assert_eq!(
                    key.read_in(set, &mut scratch, |k| k.params().parameter_set()),
                    Ok(set)
                );
                for other in ParameterSet::ALL.into_iter().filter(|&other| other != set) {
                    assert_eq!(
                        key.read_in(other, &mut scratch, |_| ()),
                        Err(PublicError::Shape)
                    );
                    assert!(key.read(other, cells).is_err());
                    assert_eq!(shared.read(other, cells), Err(PublicError::Shape));
                }
            }
            let bad = &bytes[..1];
            let error = PublicError::Native(BoundedVerifyingKey::new(set, bad).unwrap_err());
            assert_eq!(expand_for(set, bad).unwrap_err(), error);
            assert_eq!(RecordKey::Own(bad).read(set, cells), Err(error));
        }
    }
}
