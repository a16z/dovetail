//! Dovetail v1 expanded public keys for the prover.
//!
//! The 32-byte header contains DOVETAIL (8 bytes), u32 version 1, u32 entry
//! width, u64 entry count and eight zero bytes. Integers are little-endian.
//! The file occupies 32 + count × width bytes. Each distinct key has one
//! entry in order of first occurrence. Widths for ML-DSA-44, 65 and 87 are
//! 21,872, 38,910 and 68,248 bytes respectively.
//!
//! [`BoundedVerifyingKey::write_stored`] writes the original public key,
//! one byte per matrix polynomial for its block count, the 64-byte key hash,
//! the transformed matrix and the transform of `t1 × 2^13`. Each transformed
//! polynomial occupies 256 little-endian 32-bit words. Both the counts and
//! the matrix use row-major order. For ML-DSA-44, 65 and 87 the key widths
//! are 1312, 1952 and 2592 bytes, the matrices have 16, 30 and 56 polynomials
//! and the vectors have 4, 6 and 8 polynomials, respectively.
//!
//! The prover uses entry `i` only if its key bytes match the distinct key
//! at index `i` exactly. Otherwise it expands the supplied key and increments
//! the fallback count. This handles files from another statement, missing
//! entries and damaged key bytes. A transform packed during record
//! preparation needs no further lookup. When the prover defers packing,
//! it applies the same matching rule to any key it reads again.
//!
//! The prover recomputes the key hash from the matched bytes. If the stored
//! hash differs, the prover expands the supplied key and increments the
//! fallback count. Otherwise it trusts the stored transforms. A damaged
//! transform can prevent proof generation or cause verification to fail.
//! The verifier derives every key from the statement bytes without reading
//! the stored file ([`RecordKeys::for_verifier`]).
//!
//! [`RecordKeys::for_verifier`]: super::RecordKeys::for_verifier

use super::{expand_in, key_index, LaneSet, PublicError};
use crate::profile::LaneProfile;
use dovetail_mldsa::{bounded::BoundedVerifyingKey, ParameterSet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

const MAGIC: [u8; 8] = *b"DOVETAIL";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 32;
/// The distinct keys that [`StoredKeys::write`] expands before it writes
/// their entries: about 22 MiB of entries at a time.
const KEYS_PER_WRITE: usize = 1024;

/// Why a file is not a file of stored keys, or was not written.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StoredKeysError {
    /// Shorter than a header, or another magic.
    Header,
    /// A version that this reader does not read.
    Version,
    /// Another entry length than this reader's.
    EntryLength,
    /// The bytes after the header are not the stated number of entries.
    Length,
    /// A key of the statement was refused, so nothing is stored for it.
    Key(PublicError),
    /// The sink of the written file failed.
    Io(std::io::ErrorKind),
}
impl core::fmt::Display for StoredKeysError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Header => f.write_str("stored keys: no header of stored keys"),
            Self::Version => f.write_str("stored keys: unsupported version"),
            Self::EntryLength => f.write_str("stored keys: unsupported entry length"),
            Self::Length => f.write_str("stored keys: length is not that of the stated entries"),
            Self::Key(error) => write!(f, "stored keys: refused key: {error}"),
            Self::Io(kind) => write!(f, "stored keys: write failed: {kind}"),
        }
    }
}
impl std::error::Error for StoredKeysError {}

/// The entries of a file of stored keys, read where they lie, with the
/// caller's count of the expansions that were made from key bytes although
/// stored keys were given.
#[derive(Clone, Copy)]
pub struct StoredKeys<'a> {
    entries: &'a [u8],
    expanded: &'a AtomicUsize,
    count: usize,
    set: ParameterSet,
}
impl core::fmt::Debug for StoredKeys<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StoredKeys")
            .field("keys", &self.len())
            .finish_non_exhaustive()
    }
}
impl<'a> StoredKeys<'a> {
    /// The length of the header.
    pub const HEADER_BYTES: usize = HEADER_BYTES;
    /// The stored keys of `file`, the complete bytes of a file that
    /// [`Self::write`] wrote. The header and the length are checked here and
    /// no entry is read. `expanded` is raised by one for every expansion
    /// that is made from key bytes through these stored keys.
    /// The entry width must match `set`.
    pub fn new(
        set: ParameterSet,
        file: &'a [u8],
        expanded: &'a AtomicUsize,
    ) -> Result<Self, StoredKeysError> {
        match set {
            ParameterSet::MlDsa44 => Self::new_in::<44>(file, expanded),
            ParameterSet::MlDsa65 => Self::new_in::<65>(file, expanded),
            ParameterSet::MlDsa87 => Self::new_in::<87>(file, expanded),
        }
    }

    /// The number of entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether there is no entry.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The bounded expansion of `bytes`, the distinct key at place `key`:
    /// read from the entry at that place when it is the stored form of
    /// exactly these bytes, and made from the bytes otherwise, which the
    /// caller's count records. The result for an entry that
    /// [`Self::write`] wrote for these bytes is the result of the expansion.
    pub(super) fn expand_in<const S: u8>(
        &self,
        key: usize,
        bytes: &[u8],
    ) -> Result<BoundedVerifyingKey, PublicError> {
        if self.set != LaneSet::<S>::SET {
            return Err(PublicError::Shape);
        }
        let stored = key
            .checked_mul(LaneSet::<S>::ENTRY_BYTES)
            .and_then(|start| self.entries.get(start..)?.get(..LaneSet::<S>::ENTRY_BYTES))
            .and_then(|entry| BoundedVerifyingKey::read_stored(LaneSet::<S>::SET, bytes, entry));
        if let Some(stored) = stored {
            Ok(stored)
        } else {
            self.expanded.fetch_add(1, Ordering::Relaxed);
            expand_in::<S>(bytes)
        }
    }

    /// Write the file of stored keys of `keys`, the key bytes of a
    /// statement's records in record order, to `out`, and return the number
    /// of entries: one per distinct key, in the order of first occurrence.
    /// Nothing but the key bytes is read. A refused key is the error, that
    /// of the first record with such a key; `out` then holds an unfinished
    /// file, which [`Self::new`] refuses for its length.
    pub fn write(
        profile: LaneProfile,
        keys: &[&[u8]],
        out: &mut impl std::io::Write,
    ) -> Result<usize, StoredKeysError> {
        let (distinct, _) = key_index(profile, keys).map_err(StoredKeysError::Key)?;
        let io = |error: std::io::Error| StoredKeysError::Io(error.kind());
        let set = profile.parameter_set();
        out.write_all(&Self::header_for(set, distinct.len()))
            .map_err(io)?;
        let mut entries = Vec::new();
        for chunk in distinct.chunks(KEYS_PER_WRITE) {
            #[cfg(feature = "parallel")]
            let each = chunk.par_iter();
            #[cfg(not(feature = "parallel"))]
            let each = chunk.iter();
            let expanded: Vec<_> = each.map(|&key| super::expand_for(set, key)).collect();
            entries.clear();
            // In the order of the distinct keys, so the first error is that
            // of the first failing record.
            for (key, &bytes) in expanded.into_iter().zip(chunk) {
                key.map_err(StoredKeysError::Key)?
                    .write_stored(bytes, &mut entries);
            }
            out.write_all(&entries).map_err(io)?;
        }
        out.flush().map_err(io)?;
        Ok(distinct.len())
    }
}

impl StoredKeys<'_> {
    /// The length of one stored-key entry for `set`, tied to
    /// `BoundedVerifyingKey::stored_bytes`.
    #[inline]
    #[must_use]
    pub const fn entry_bytes(set: ParameterSet) -> usize {
        BoundedVerifyingKey::stored_bytes(set)
    }

    /// Total byte length of a stored-keys file holding `entries` entries for `set`.
    #[inline]
    #[must_use]
    pub const fn file_bytes(set: ParameterSet, entries: usize) -> Option<usize> {
        let Some(payload) = entries.checked_mul(Self::entry_bytes(set)) else {
            return None;
        };
        Self::HEADER_BYTES.checked_add(payload)
    }

    /// The 32-byte header of a stored-keys file holding `entries` entries for `set`.
    #[inline]
    #[must_use]
    pub fn header_for(set: ParameterSet, entries: usize) -> [u8; HEADER_BYTES] {
        let entry_bytes =
            u32::try_from(Self::entry_bytes(set)).expect("stored key entry length fits u32");
        let count = u64::try_from(entries).expect("stored key count fits u64");
        let mut out = [0; HEADER_BYTES];
        out[..8].copy_from_slice(&MAGIC);
        out[8..12].copy_from_slice(&VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&entry_bytes.to_le_bytes());
        out[16..24].copy_from_slice(&count.to_le_bytes());
        out
    }

    /// Validate a stored-keys file header and total length for `set` without
    /// reading entries, returning the entry count on success.
    #[inline]
    pub fn check_file_for(set: ParameterSet, file: &[u8]) -> Result<usize, StoredKeysError> {
        let (hdr, entries) = file
            .split_at_checked(Self::HEADER_BYTES)
            .ok_or(StoredKeysError::Header)?;
        if hdr[..8] != MAGIC {
            return Err(StoredKeysError::Header);
        }
        let word = |at: usize| u32::from_le_bytes(hdr[at..at + 4].try_into().expect("4 bytes"));
        if word(8) != VERSION {
            return Err(StoredKeysError::Version);
        }
        let entry_bytes = Self::entry_bytes(set);
        if usize::try_from(word(12)).ok() != Some(entry_bytes) {
            return Err(StoredKeysError::EntryLength);
        }
        let count = u64::from_le_bytes(hdr[16..24].try_into().expect("8 bytes"));
        let count_usize = usize::try_from(count).map_err(|_| StoredKeysError::Length)?;
        let length = count_usize.checked_mul(entry_bytes);
        if hdr[24..] != [0; 8] || length != Some(entries.len()) {
            return Err(StoredKeysError::Length);
        }
        Ok(count_usize)
    }
}

const _: () = assert!(StoredKeys::entry_bytes(ParameterSet::MlDsa44) == 21_872);
impl<const S: u8> LaneSet<S> {
    const ENTRY_BYTES: usize = StoredKeys::entry_bytes(Self::SET);
}

const _: () = {
    let narrow = LaneSet::<44>::ENTRY_BYTES;
    let medium = LaneSet::<65>::ENTRY_BYTES;
    let wide = LaneSet::<87>::ENTRY_BYTES;
    assert!(narrow != medium && narrow != wide && medium != wide);
};

impl<'a> StoredKeys<'a> {
    fn new_in<const S: u8>(
        file: &'a [u8],
        expanded: &'a AtomicUsize,
    ) -> Result<Self, StoredKeysError> {
        let count = Self::check_file_for(LaneSet::<S>::SET, file)?;
        Ok(Self {
            entries: &file[Self::HEADER_BYTES..],
            expanded,
            count,
            set: LaneSet::<S>::SET,
        })
    }

    /// Read an entry under its file's parameter set, expanding the bytes on a miss.
    pub fn expand_for(
        &self,
        set: ParameterSet,
        key: usize,
        bytes: &[u8],
    ) -> Result<BoundedVerifyingKey, PublicError> {
        match set {
            ParameterSet::MlDsa44 => self.expand_in::<44>(key, bytes),
            ParameterSet::MlDsa65 => self.expand_in::<65>(key, bytes),
            ParameterSet::MlDsa87 => self.expand_in::<87>(key, bytes),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{KeyWriter, RecordKey, RecordKeys};
    use super::*;
    use std::sync::Arc;

    const RECORDS: usize = 256;

    /// Key bytes with no structure, from a xorshift sequence. Every string
    /// of the length of a key decodes.
    fn random_keys(set: ParameterSet, count: usize, mut state: u64) -> Vec<Vec<u8>> {
        (0..count)
            .map(|_| {
                (0..set.params().public_key_bytes())
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state as u8
                    })
                    .collect()
            })
            .collect()
    }

    /// The key bytes of 256 records over `distinct` keys: record `i` has key
    /// `i % distinct`.
    fn records(keys: &[Vec<u8>], distinct: usize) -> Vec<&[u8]> {
        (0..RECORDS)
            .map(|record| keys[record % distinct].as_slice())
            .collect()
    }

    fn profile(set: ParameterSet) -> LaneProfile {
        LaneProfile::new(set, RECORDS).unwrap()
    }

    fn file_of(set: ParameterSet, keys: &[&[u8]]) -> Vec<u8> {
        let mut file = Vec::new();
        let count = StoredKeys::write(profile(set), keys, &mut file).unwrap();
        assert_eq!(
            file.len(),
            StoredKeys::HEADER_BYTES + count * StoredKeys::entry_bytes(set)
        );
        file
    }

    /// The parts of an expansion of the key `bytes` that a reader of it can
    /// observe.
    fn observed(key: &BoundedVerifyingKey, bytes: &[u8]) -> ([u8; 64], Vec<u8>) {
        // The stored form holds the given key bytes, the block counts, the
        // hash, which is that of the bytes of the expanded key, and every
        // coefficient of the matrix and of the vector.
        let mut stored = Vec::new();
        key.write_stored(bytes, &mut stored);
        (*key.verifying_key().tr(), stored)
    }

    /// What the prover's writer and a later reader see of every record's
    /// key under `stored`: the expansion that each row's reader is given,
    /// the key hashes, and the expansion that the kernels of the transform
    /// domain read for every distinct key.
    #[allow(clippy::type_complexity)]
    fn readings(
        set: ParameterSet,
        keys: &[&[u8]],
        stored: Option<StoredKeys<'_>>,
    ) -> (Vec<([u8; 64], Vec<u8>)>, Arc<Vec<[u8; 64]>>, Vec<[u8; 64]>) {
        let writer = KeyWriter::with_stored(profile(set), keys, stored).unwrap();
        let rows: Vec<_> = writer
            .rows()
            .into_iter()
            .zip(keys)
            .map(|(row, &bytes)| row.write(|key| observed(key, bytes)).unwrap())
            .collect();
        let admitted = writer.finish().unwrap();
        let later = admitted
            .distinct_stored()
            .iter()
            .map(|key| key.read(set, |key| *key.tr()).unwrap())
            .collect();
        (rows, admitted.tables.key_hashes.unwrap(), later)
    }

    #[test]
    fn a_file_of_stored_keys_round_trips_every_distinct_key() {
        for set in ParameterSet::ALL {
            let keys = random_keys(set, RECORDS, 0x4528_21e6_38d0_1377);
            for distinct in [1, 3, RECORDS] {
                let bytes = records(&keys, distinct);
                let file = file_of(set, &bytes);
                let expanded = AtomicUsize::new(0);
                let stored = StoredKeys::new(set, &file, &expanded).unwrap();
                assert_eq!(stored.len(), distinct);
                assert!(!stored.is_empty());
                for (place, key) in keys[..distinct].iter().enumerate() {
                    let read = stored.expand_for(set, place, key).unwrap();
                    let made = super::super::expand_for(set, key).unwrap();
                    assert_eq!(observed(&read, key), observed(&made, key), "key {place}");
                    assert_eq!(read.usage(), made.usage(), "key {place}");
                }
                assert_eq!(expanded.load(Ordering::Relaxed), 0);
            }
        }
    }

    #[test]
    fn the_prover_reads_from_stored_keys_what_it_expands_without_them() {
        for set in ParameterSet::ALL {
            let keys = random_keys(set, RECORDS, 0xbe54_66cf_34e9_0c6c);
            for distinct in [1, 3, RECORDS] {
                let bytes = records(&keys, distinct);
                let file = file_of(set, &bytes);
                let expanded = AtomicUsize::new(0);
                let stored = StoredKeys::new(set, &file, &expanded).unwrap();
                assert_eq!(
                    readings(set, &bytes, Some(stored)),
                    readings(set, &bytes, None)
                );
                assert_eq!(expanded.load(Ordering::Relaxed), 0, "{distinct} keys");
            }
        }
    }

    /// The kernels of the transform domain are given a stored key for every
    /// key without a kept expansion, and the bytes alone without stored
    /// keys.
    #[test]
    fn a_key_of_one_record_is_read_through_the_stored_keys() {
        for set in ParameterSet::ALL {
            let keys = random_keys(set, RECORDS, 0xc0ac_29b7_c97c_50dd);
            let bytes = records(&keys, RECORDS);
            let file = file_of(set, &bytes);
            let expanded = AtomicUsize::new(0);
            let stored = StoredKeys::new(set, &file, &expanded).unwrap();
            let with = RecordKeys::from_keys(profile(set), &bytes).unwrap();
            assert!(with
                .distinct_stored()
                .iter()
                .all(|key| matches!(key, RecordKey::Own(_))));
            let writer = KeyWriter::with_stored(profile(set), &bytes, Some(stored)).unwrap();
            for row in writer.rows() {
                row.write(|_| ()).unwrap();
            }
            let with = writer.finish().unwrap();
            assert!(with
                .distinct_stored()
                .iter()
                .all(|key| matches!(key, RecordKey::Stored(..))));
            assert!(with
                .distinct()
                .iter()
                .all(|key| matches!(key, RecordKey::Own(_))));
        }
    }

    #[test]
    fn an_entry_of_another_key_falls_back_to_the_expansion_of_the_bytes() {
        for set in ParameterSet::ALL {
            let keys = random_keys(set, RECORDS + 1, 0x3f84_d5b5_b547_0917);
            let bytes = records(&keys, RECORDS);
            let expected = readings(set, &bytes, None);

            // The file of another statement: key 7 is replaced, so entry 7
            // holds the bytes and the values of another key.
            let mut other = bytes.clone();
            other[7] = keys[RECORDS].as_slice();
            let file = file_of(set, &other);
            let expanded = AtomicUsize::new(0);
            let stored = StoredKeys::new(set, &file, &expanded).unwrap();
            assert_eq!(readings(set, &bytes, Some(stored)), expected);
            // The writer's reading of record 7 and the later reading of its key.
            assert_eq!(expanded.load(Ordering::Relaxed), 2);

            // One byte of the key bytes of entry 9 is changed in a file of the
            // statement itself.
            let mut file = file_of(set, &bytes);
            file[StoredKeys::HEADER_BYTES + 9 * StoredKeys::entry_bytes(set) + 100] ^= 1;
            let expanded = AtomicUsize::new(0);
            let stored = StoredKeys::new(set, &file, &expanded).unwrap();
            assert_eq!(readings(set, &bytes, Some(stored)), expected);
            assert_eq!(expanded.load(Ordering::Relaxed), 2);

            // A file with fewer entries than the statement has keys: the keys
            // of the 3 records beyond it are expanded, each twice.
            let file = file_of(set, &bytes);
            let short = RECORDS - 3;
            let mut file =
                file[..StoredKeys::HEADER_BYTES + short * StoredKeys::entry_bytes(set)].to_vec();
            file[..StoredKeys::HEADER_BYTES].copy_from_slice(&StoredKeys::header_for(set, short));
            let expanded = AtomicUsize::new(0);
            let stored = StoredKeys::new(set, &file, &expanded).unwrap();
            assert_eq!(stored.len(), short);
            assert_eq!(readings(set, &bytes, Some(stored)), expected);
            assert_eq!(expanded.load(Ordering::Relaxed), 6);

            // A file of no entry.
            let file = StoredKeys::header_for(set, 0);
            let expanded = AtomicUsize::new(0);
            let stored = StoredKeys::new(set, &file, &expanded).unwrap();
            assert!(stored.is_empty());
            assert_eq!(readings(set, &bytes, Some(stored)), expected);
            assert_eq!(expanded.load(Ordering::Relaxed), 2 * RECORDS);
        }
    }

    #[test]
    fn a_truncated_file_or_another_header_is_refused() {
        for set in ParameterSet::ALL {
            let keys = random_keys(set, 3, 0xd1ae_5c2f_9b3a_7e11);
            let bytes = records(&keys, 3);
            let file = file_of(set, &bytes);
            let expanded = AtomicUsize::new(0);
            let refusal = |file: &[u8]| {
                StoredKeys::new(set, file, &expanded)
                    .map(|_| ())
                    .unwrap_err()
            };
            assert!(StoredKeys::new(set, &file, &expanded).is_ok());

            assert_eq!(refusal(&[]), StoredKeysError::Header);
            assert_eq!(
                refusal(&file[..StoredKeys::HEADER_BYTES - 1]),
                StoredKeysError::Header
            );
            let mut damaged = file.clone();
            damaged[0] ^= 1;
            assert_eq!(refusal(&damaged), StoredKeysError::Header);
            let mut damaged = file.clone();
            damaged[8] = 2;
            assert_eq!(refusal(&damaged), StoredKeysError::Version);
            let mut damaged = file.clone();
            damaged[12] ^= 1;
            assert_eq!(refusal(&damaged), StoredKeysError::EntryLength);

            // One byte short, one byte long, one entry short, a count of one
            // entry more, a count whose length overflows, and a nonzero byte in
            // the last field of the header.
            assert_eq!(refusal(&file[..file.len() - 1]), StoredKeysError::Length);
            let mut long = file.clone();
            long.push(0);
            assert_eq!(refusal(&long), StoredKeysError::Length);
            assert_eq!(
                refusal(&file[..file.len() - StoredKeys::entry_bytes(set)]),
                StoredKeysError::Length
            );
            let mut damaged = file.clone();
            damaged[16] += 1;
            assert_eq!(refusal(&damaged), StoredKeysError::Length);
            let mut damaged = file.clone();
            damaged[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
            assert_eq!(refusal(&damaged), StoredKeysError::Length);
            let mut damaged = file.clone();
            damaged[31] = 1;
            assert_eq!(refusal(&damaged), StoredKeysError::Length);
        }
    }

    #[test]
    fn a_refused_key_has_no_file_and_its_error_is_that_of_the_first_record() {
        for set in ParameterSet::ALL {
            let keys = random_keys(set, 3, 0x9e37_79b9_7f4a_7c15);
            let mut bytes = records(&keys, 3);
            bytes[5] = &keys[0][..10];
            bytes[200] = &keys[0][..9];
            let expected = RecordKeys::for_verifier(profile(set), &bytes).unwrap_err();
            let mut file = Vec::new();
            assert_eq!(
                StoredKeys::write(profile(set), &bytes, &mut file).unwrap_err(),
                StoredKeysError::Key(expected)
            );
            let expanded = AtomicUsize::new(0);
            assert!(StoredKeys::new(set, &file, &expanded).is_err());
            // Another number of keys than the profile's records.
            assert_eq!(
                StoredKeys::write(profile(set), &bytes[..255], &mut Vec::new()).unwrap_err(),
                StoredKeysError::Key(PublicError::Shape)
            );
        }
    }

    #[test]
    fn entry_bytes_matches_independent_formula_and_bounded_key_for_all_sets() {
        // Independent FIPS 204 Table 1/2 (k, l) and stored-entry layout:
        // pk_bytes + k * l (matrix block counts) + 64 (tr) + (k * l + k) * (256 * 4).
        let cases = [
            (ParameterSet::MlDsa44, 4_usize, 4_usize, 21_872_usize),
            (ParameterSet::MlDsa65, 6, 5, 38_910),
            (ParameterSet::MlDsa87, 8, 7, 68_248),
        ];
        for (set, k, l, expected_bytes) in cases {
            let pk = 32 + k * 256 * 10 / 8;
            let derived = pk + k * l + 64 + (k * l + k) * (256 * 4);
            assert_eq!(derived, expected_bytes, "{set:?}");
            assert_eq!(StoredKeys::entry_bytes(set), derived, "{set:?}");
            assert_eq!(
                StoredKeys::entry_bytes(set),
                BoundedVerifyingKey::stored_bytes(set),
                "{set:?}"
            );
            assert_eq!(StoredKeys::file_bytes(set, 0), Some(32), "{set:?}");
            assert_eq!(
                StoredKeys::file_bytes(set, 256),
                Some(32 + 256 * derived),
                "{set:?}"
            );
            assert_eq!(StoredKeys::file_bytes(set, usize::MAX), None, "{set:?}");
            let width = u32::try_from(expected_bytes).unwrap();
            for count in [0, 1].into_iter().chain(LaneProfile::BATCH_SIZES) {
                // The largest ML-DSA-87 file exceeds 4 GiB.
                let bytes = 32 + (count as u64) * u64::from(width);
                assert_eq!(
                    StoredKeys::file_bytes(set, count),
                    usize::try_from(bytes).ok()
                );
                let header = StoredKeys::header_for(set, count);
                assert_eq!(&header[..8], b"DOVETAIL");
                assert_eq!(header[8..12], 1_u32.to_le_bytes());
                assert_eq!(header[12..16], width.to_le_bytes());
                assert_eq!(header[16..24], (count as u64).to_le_bytes());
                assert_eq!(header[24..], [0; 8]);
            }
        }
        assert_eq!(StoredKeys::entry_bytes(ParameterSet::MlDsa44), 21_872);
    }

    #[test]
    fn stored_key_file_header_round_trips_and_refuses_cross_set_pairs() {
        use dovetail_mldsa::scheme::keygen_internal;

        let mut files = Vec::new();
        for set in ParameterSet::ALL {
            let mut found = None;
            for seed in 1_u8..=16 {
                let (pk, _) = keygen_internal(set, &[seed; 32]);
                if let Ok(key) = BoundedVerifyingKey::new(set, &pk) {
                    let mut entry = Vec::new();
                    key.write_stored(&pk, &mut entry);
                    assert_eq!(entry.len(), StoredKeys::entry_bytes(set), "{set:?}");
                    let mut file = StoredKeys::header_for(set, 1).to_vec();
                    file.extend_from_slice(&entry);
                    assert_eq!(
                        file.len(),
                        StoredKeys::file_bytes(set, 1).unwrap(),
                        "{set:?}"
                    );
                    found = Some(file);
                    break;
                }
            }
            files.push((set, found.expect("admitted native key for parameter set")));
        }

        for (file_set, file) in &files {
            for expected_set in ParameterSet::ALL {
                let result = StoredKeys::check_file_for(expected_set, file);
                if *file_set == expected_set {
                    assert_eq!(result, Ok(1), "{file_set:?} under {expected_set:?}");
                } else {
                    let expanded = AtomicUsize::new(0);
                    assert_eq!(
                        StoredKeys::new(expected_set, file, &expanded).unwrap_err(),
                        StoredKeysError::EntryLength
                    );
                    assert_eq!(
                        result,
                        Err(StoredKeysError::EntryLength),
                        "{file_set:?} under {expected_set:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn check_file_for_44_matches_stored_keys_new_errors() {
        let mut valid = StoredKeys::header_for(ParameterSet::MlDsa44, 1).to_vec();
        valid.resize(
            StoredKeys::HEADER_BYTES + StoredKeys::entry_bytes(ParameterSet::MlDsa44),
            0,
        );
        let expanded = AtomicUsize::new(0);

        for cut in 0..valid.len() {
            let prefix = &valid[..cut];
            let orig = StoredKeys::new(ParameterSet::MlDsa44, prefix, &expanded).err();
            assert!(orig.is_some(), "cut {cut}");
            assert_eq!(
                StoredKeys::check_file_for(ParameterSet::MlDsa44, prefix).err(),
                orig,
                "cut {cut}"
            );
        }

        let mut trailing = valid.clone();
        trailing.push(0);
        let mut wrong_magic = valid.clone();
        wrong_magic[0] ^= 1;
        let mut wrong_magic_bad_version = wrong_magic.clone();
        wrong_magic_bad_version[8..12].copy_from_slice(&2_u32.to_le_bytes());
        let mut wrong_version = valid.clone();
        wrong_version[8..12].copy_from_slice(&2_u32.to_le_bytes());
        let mut wrong_entry_len = valid.clone();
        let len_65 = u32::try_from(StoredKeys::entry_bytes(ParameterSet::MlDsa65)).unwrap();
        wrong_entry_len[12..16].copy_from_slice(&len_65.to_le_bytes());
        let mut count_zero = valid.clone();
        count_zero[16..24].copy_from_slice(&0_u64.to_le_bytes());
        let mut count_overflow = valid.clone();
        count_overflow[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        let mut reserved_nonzero = valid.clone();
        reserved_nonzero[24] = 1;

        for (label, case, expected) in [
            ("trailing", trailing.as_slice(), StoredKeysError::Length),
            (
                "wrong magic",
                wrong_magic.as_slice(),
                StoredKeysError::Header,
            ),
            (
                "wrong magic with bad version",
                wrong_magic_bad_version.as_slice(),
                StoredKeysError::Header,
            ),
            (
                "wrong version",
                wrong_version.as_slice(),
                StoredKeysError::Version,
            ),
            (
                "wrong entry length",
                wrong_entry_len.as_slice(),
                StoredKeysError::EntryLength,
            ),
            (
                "count 0 mismatch",
                count_zero.as_slice(),
                StoredKeysError::Length,
            ),
            (
                "count overflow",
                count_overflow.as_slice(),
                StoredKeysError::Length,
            ),
            (
                "reserved nonzero",
                reserved_nonzero.as_slice(),
                StoredKeysError::Length,
            ),
        ] {
            let orig = StoredKeys::new(ParameterSet::MlDsa44, case, &expanded).err();
            assert_eq!(orig, Some(expected), "{label}");
            assert_eq!(
                StoredKeys::check_file_for(ParameterSet::MlDsa44, case).err(),
                orig,
                "{label}"
            );
        }
    }

    #[test]
    fn check_file_for_refuses_every_error_variant_for_all_sets() {
        for set in ParameterSet::ALL {
            let entry_bytes = StoredKeys::entry_bytes(set);
            let mut valid = StoredKeys::header_for(set, 1).to_vec();
            valid.resize(StoredKeys::HEADER_BYTES + entry_bytes, 0);
            assert_eq!(StoredKeys::check_file_for(set, &valid), Ok(1));

            for cut in 0..StoredKeys::HEADER_BYTES {
                assert_eq!(
                    StoredKeys::check_file_for(set, &valid[..cut]),
                    Err(StoredKeysError::Header),
                    "{set:?} header cut {cut}"
                );
            }
            for magic_byte in [0, 7] {
                let mut bad_magic = valid.clone();
                bad_magic[magic_byte] ^= 1;
                assert_eq!(
                    StoredKeys::check_file_for(set, &bad_magic),
                    Err(StoredKeysError::Header)
                );
            }

            for bad_version in [0_u32, 2] {
                let mut bad = valid.clone();
                bad[8..12].copy_from_slice(&bad_version.to_le_bytes());
                assert_eq!(
                    StoredKeys::check_file_for(set, &bad),
                    Err(StoredKeysError::Version)
                );
            }

            let exact_u32 = u32::try_from(entry_bytes).unwrap();
            for bad_entry_len in [0_u32, exact_u32 - 1, exact_u32 + 1, u32::MAX] {
                let mut bad = valid.clone();
                bad[12..16].copy_from_slice(&bad_entry_len.to_le_bytes());
                assert_eq!(
                    StoredKeys::check_file_for(set, &bad),
                    Err(StoredKeysError::EntryLength)
                );
            }

            assert_eq!(
                StoredKeys::check_file_for(set, &valid[..valid.len() - 1]),
                Err(StoredKeysError::Length)
            );
            assert_eq!(
                StoredKeys::check_file_for(set, &valid[..StoredKeys::HEADER_BYTES]),
                Err(StoredKeysError::Length)
            );
            let mut trailing = valid.clone();
            trailing.push(0);
            assert_eq!(
                StoredKeys::check_file_for(set, &trailing),
                Err(StoredKeysError::Length)
            );

            let mul_overflow = u64::try_from(usize::MAX / entry_bytes + 1).unwrap();
            for bad_count in [0_u64, 2, mul_overflow, u64::MAX] {
                let mut bad = valid.clone();
                bad[16..24].copy_from_slice(&bad_count.to_le_bytes());
                assert_eq!(
                    StoredKeys::check_file_for(set, &bad),
                    Err(StoredKeysError::Length)
                );
            }

            for reserved_offset in 24..StoredKeys::HEADER_BYTES {
                let mut bad = valid.clone();
                bad[reserved_offset] = 1;
                assert_eq!(
                    StoredKeys::check_file_for(set, &bad),
                    Err(StoredKeysError::Length),
                    "{set:?} reserved offset {reserved_offset}"
                );
            }
        }
    }

    mod set_file_tests {
        use super::*;

        #[test]
        fn key_instances_read_the_second_entry_at_the_literal_width() {
            fn check<const S: u8>(set: ParameterSet, width: usize) {
                assert_eq!(LaneSet::<S>::SET, set);
                assert_eq!(LaneSet::<S>::ENTRY_BYTES, width);

                let bytes = vec![1; set.params().public_key_bytes()];
                let native = BoundedVerifyingKey::new(set, &bytes).unwrap();
                let expected = *native.verifying_key().tr();
                let mut file = StoredKeys::header_for(set, 2).to_vec();
                // A hit at index one must skip exactly the first entry.
                let first = vec![0; bytes.len()];
                expand_in::<S>(&first)
                    .unwrap()
                    .write_stored(&first, &mut file);
                assert_eq!(file.len(), StoredKeys::HEADER_BYTES + width);
                native.write_stored(&bytes, &mut file);
                assert_eq!(file.len(), StoredKeys::HEADER_BYTES + 2 * width);

                let expanded = AtomicUsize::new(0);
                let stored = StoredKeys::new_in::<S>(&file, &expanded).unwrap();
                let hit = stored.expand_in::<S>(1, &bytes).unwrap();
                assert_eq!(*hit.verifying_key().tr(), expected);
                let record = RecordKey::Stored(&bytes, 1, stored);
                let hash = record.read_set::<S, _>(|key| *key.tr());
                assert_eq!(hash, Ok(expected));
                assert_eq!(expanded.load(Ordering::Relaxed), 0);

                // Only the second entry's hash changes. It follows the key
                // and one block count per matrix polynomial.
                let params = set.params();
                let hash_at =
                    StoredKeys::HEADER_BYTES + width + bytes.len() + params.k() * params.l();
                file[hash_at] ^= 1;
                let stored = StoredKeys::new_in::<S>(&file, &expanded).unwrap();
                let recovered = stored.expand_in::<S>(1, &bytes).unwrap();
                assert_eq!(expanded.load(Ordering::Relaxed), 1);
                assert_eq!(observed(&recovered, &bytes), observed(&native, &bytes));
            }

            check::<44>(ParameterSet::MlDsa44, 21_872);
            check::<65>(ParameterSet::MlDsa65, 38_910);
            check::<87>(ParameterSet::MlDsa87, 68_248);
        }

        #[test]
        fn stored_keys_use_the_file_width_for_every_entry_and_fallback() {
            for &set in LaneProfile::TEST_SETS {
                let profile = LaneProfile::for_set_test(set);
                let a = vec![0; set.params().public_key_bytes()];
                let mut b = a.clone();
                b[32] = 7;
                let keys = [a.as_slice(), &b, &b, &a].repeat(profile.batch_size() / 4);
                let mut file = Vec::new();
                assert_eq!(StoredKeys::write(profile, &keys, &mut file), Ok(2));
                let mut expected = StoredKeys::header_for(set, 2).to_vec();
                for key in &keys[..2] {
                    BoundedVerifyingKey::new(set, key)
                        .unwrap()
                        .write_stored(key, &mut expected);
                }
                assert_eq!(file, expected);
                let expanded = AtomicUsize::new(0);
                let stored = StoredKeys::new(set, &file, &expanded).unwrap();
                assert_eq!(stored.len(), 2);
                let cells = |key: &dovetail_mldsa::hoisted::ExpandedVerifyingKey| {
                    (*key.tr(), key.coefficient_matrix(), key.shifted_t1())
                };
                let native = BoundedVerifyingKey::new(set, &b).unwrap();
                let expected_cells = cells(native.verifying_key());
                let record = RecordKey::Stored(&b, 1, stored);
                assert_eq!(record.read(set, cells).unwrap(), expected_cells);
                assert_eq!(stored.entries, &expected[StoredKeys::HEADER_BYTES..]);
                for other in ParameterSet::ALL.into_iter().filter(|&other| other != set) {
                    assert_eq!(record.read(other, cells), Err(PublicError::Shape));
                    let mut scratch = dovetail_mldsa::bounded::KeyScratch::new(other);
                    assert_eq!(
                        record.read_in(other, &mut scratch, |_| ()),
                        Err(PublicError::Shape)
                    );
                    assert_eq!(
                        stored.expand_for(other, usize::MAX, &b).unwrap_err(),
                        PublicError::Shape
                    );
                }
                assert_eq!(expanded.load(Ordering::Relaxed), 0);
                for index in [0, usize::MAX] {
                    let fallback = stored.expand_for(set, index, &b).unwrap();
                    assert_eq!(cells(fallback.verifying_key()), expected_cells);
                }
                assert_eq!(expanded.load(Ordering::Relaxed), 2);
                let short = &file[..file.len() - 1];
                assert_eq!(
                    StoredKeys::new(set, short, &expanded).unwrap_err(),
                    StoredKeysError::Length
                );
                let mut bad = keys.clone();
                bad[1] = &a[..3];
                bad[2] = &a[..1];
                let error = PublicError::Native(BoundedVerifyingKey::new(set, bad[1]).unwrap_err());
                let mut partial = Vec::new();
                assert_eq!(
                    StoredKeys::write(profile, &bad, &mut partial),
                    Err(StoredKeysError::Key(error))
                );
                assert_eq!(partial, StoredKeys::header_for(set, 4));
                assert_eq!(stored.expand_for(set, 1, bad[1]).unwrap_err(), error);
                assert_eq!(
                    RecordKey::Stored(bad[1], 1, stored).read(set, cells),
                    Err(error)
                );
            }
        }
    }
}
