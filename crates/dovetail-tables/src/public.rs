//! The admitted keys of a statement, with the tables of their key hashes.
//!
//! Each record names a key by its index in first-occurrence order. Both sides
//! hash every distinct key and reject keys over the matrix sampling budget,
//! even when a key has zero weight. The tables hold the hashes in record
//! order. The arithmetic stage binds the public statement digest directly.
//!
//! The prover expands repeated keys once before the record pass. Each worker
//! expands a single-use key while verifying its signature. When the packed
//! transforms fit the working-memory budget, the first record for each key
//! packs its transform for the module congruence proof. Otherwise the
//! prover defers packing until the hash proof has released its tables.
//! Stored expansions require an exact match of the public key bytes.
//!
//! The verifier derives the keys from the statement. It passes the distinct
//! key bytes to the batched kernel, which expands each key once while
//! evaluating the module congruence weights.
use crate::{batch_layout::BatchLayout, profile::LaneProfile};
use dovetail_mldsa::{
    bounded::{BoundedVerifyingKey, KeyScratch},
    hoisted::{ExpandedVerifyingKey, TransformedKey},
    ParameterSet,
};
#[cfg(feature = "parallel-verifier")]
use rayon::prelude::*;
use std::{collections::BTreeMap, sync::Arc};

#[cfg(feature = "prover")]
mod prover;
#[cfg(feature = "prover")]
pub use prover::{KeyRow, KeyWriter};
#[cfg(feature = "prover")]
mod stored;
#[cfg(feature = "prover")]
pub use stored::{StoredKeys, StoredKeysError};

/// Public preprocessing failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PublicError {
    /// Every row must have one key from the selected profile.
    Shape,
    /// Invalid key or unsupported bounded `ExpandA` input.
    Native(dovetail_mldsa::Error),
    /// Mutable public row did not satisfy its declared shape/windows.
    Statement(crate::relation::Error),
}
impl core::fmt::Display for PublicError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("public preprocessing shape mismatch"),
            Self::Native(e) => e.fmt(f),
            Self::Statement(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for PublicError {}

/// The admitted keys of a statement: the bytes of every distinct key in the
/// order of first occurrence, from the prover's constructors the expansion
/// of every key of several records, the key of every record as an index
/// into them, and the public tables derived from them.
#[derive(Debug)]
pub struct RecordKeys<'k> {
    bytes: Vec<&'k [u8]>,
    // Prover keys have one slot per distinct key. Verifier keys keep no slots.
    #[cfg(feature = "prover")]
    shared: Vec<Option<BoundedVerifyingKey>>,
    records: Vec<usize>,
    tables: PublicTables,
    /// The stored keys that the prover's writer was given, if any. The
    /// verifier's constructor sets none and no build without `prover` has
    /// the field.
    #[cfg(feature = "prover")]
    stored: Option<StoredKeys<'k>>,
}
impl<'k> RecordKeys<'k> {
    /// The verifier's constructor. Decode and hash every distinct key once,
    /// including zero-weight rows, and keep no expansion: nothing before the
    /// weights of the quotient stage reads one, and that stage expands every
    /// distinct key from its bytes. No caller-supplied hash is accepted,
    /// and reuse requires equality of the complete bytes within this invocation.
    /// Hashes follow record order. Errors name the first failing record.
    ///
    /// The one refusal of this constructor for the bytes of a key is that of
    /// the decoding, for a key of another length than the profile's. The
    /// matrix budget of a key is decided by its expansion alone, so a key
    /// over the budget is admitted here and refused where the weights of the
    /// quotient stage expand it: no key is left unexpanded by a verifier
    /// that accepts, whatever the weight of its records. A verifier that
    /// refuses asks [`Self::refuses_an_expansion`] whether a key is the
    /// cause.
    ///
    /// The tables of the result hold the key hash of every record and no
    /// cell. The stage binds the digest of the public statement, which its
    /// caller gives it, and reads no digest of the tables: no coefficient
    /// form is made and no row is derived. Message representatives borrow
    /// the ordered hashes through [`PublicTables::key_hashes`].
    pub fn for_verifier(profile: LaneProfile, keys: &[&'k [u8]]) -> Result<Self, PublicError> {
        let (bytes, records) = key_index(profile, keys)?;
        let set = profile.parameter_set();
        let hashes_span = tracing::info_span!("dovetail.setup.key_hashes").entered();
        let mut distinct = vec![[0u8; 64]; bytes.len()];
        #[cfg(feature = "parallel-verifier")]
        let hashed_in_parallel = if rayon::current_num_threads() > 1 {
            // Each batch already checks key lengths. Select the first error
            // in input order even if a later worker finishes first.
            if let Some(error) = bytes
                .par_chunks(KEYS_PER_BATCH)
                .zip(distinct.par_chunks_mut(KEYS_PER_BATCH))
                .find_map_first(|(chunk, out)| {
                    dovetail_mldsa::public::key_hashes_into(set, chunk, out).err()
                })
            {
                return Err(PublicError::Native(error));
            }
            true
        } else {
            false
        };
        #[cfg(not(feature = "parallel-verifier"))]
        let hashed_in_parallel = false;
        if !hashed_in_parallel {
            dovetail_mldsa::public::key_hashes_into(set, &bytes, &mut distinct)
                .map_err(PublicError::Native)?;
        }
        drop(hashes_span);
        let hashes = hashes_in_record_order(distinct, &records);
        Ok(Self {
            bytes,
            #[cfg(feature = "prover")]
            shared: Vec::new(),
            records,
            tables: PublicTables::unwritten(profile, hashes),
            #[cfg(feature = "prover")]
            stored: None,
        })
    }

    /// Whether the bounded expansion refuses a distinct key of these keys,
    /// for its length or for its matrix budget: the refusal that a reader
    /// of the key in the transform domain meets ([`RecordKey::read_in`]), a
    /// function of the bytes alone. Every distinct key is expanded until
    /// one is refused, each worker into one buffer that it reuses from key
    /// to key, and nothing is kept. The verifier calls it after a refusal
    /// only, to name the refusal of a key apart from a refusal of the
    /// proof: a verifier that accepts has expanded every key in its
    /// quotient stage and does not call it.
    #[must_use]
    pub fn refuses_an_expansion(&self) -> bool {
        let set = self.tables.layout.profile().parameter_set();
        let refused = |keys: &[&[u8]]| {
            let mut scratch = KeyScratch::new(set);
            keys.iter().any(|key| scratch.expand(key).is_err())
        };
        #[cfg(feature = "parallel-verifier")]
        {
            if rayon::current_num_threads() <= 1 {
                self.bytes.chunks(KEYS_PER_BATCH).any(refused)
            } else {
                self.bytes.par_chunks(KEYS_PER_BATCH).any(refused)
            }
        }
        #[cfg(not(feature = "parallel-verifier"))]
        {
            self.bytes.chunks(KEYS_PER_BATCH).any(refused)
        }
    }

    /// The bytes of every distinct key, in the order of first occurrence.
    #[must_use]
    pub fn bytes(&self) -> &[&'k [u8]] {
        &self.bytes
    }

    /// The key of every record, in record order, as an index into
    /// [`Self::bytes`].
    #[must_use]
    pub fn records(&self) -> &[usize] {
        &self.records
    }

    /// The public tables derived from these keys.
    #[must_use]
    pub fn tables(&self) -> &PublicTables {
        &self.tables
    }

    /// Every distinct key, in the order of [`Self::bytes`], as the kernels of
    /// the transform domain read it: the kept expansion of the key, which
    /// its records share, or the bytes of a key that has none, a key of one
    /// record in the prover's keys and every key in the verifier's.
    /// [`Self::records`] names the key of every record in this list.
    #[must_use]
    pub fn distinct(&self) -> Vec<RecordKey<'_>> {
        #[cfg(feature = "prover")]
        if !self.shared.is_empty() {
            return self
                .bytes
                .iter()
                .zip(&self.shared)
                .map(|(&bytes, shared)| match shared {
                    Some(shared) => RecordKey::Shared(shared.verifying_key()),
                    None => RecordKey::Own(bytes),
                })
                .collect();
        }
        self.bytes.iter().copied().map(RecordKey::Own).collect()
    }
}

/// The key of one record for a kernel that reads it in the transform domain.
#[derive(Clone, Copy, Debug)]
pub enum RecordKey<'a> {
    /// The kept expansion of a key: of a key of several records in the
    /// prover's keys.
    Shared(&'a ExpandedVerifyingKey),
    /// The bytes of a key that nothing is kept for: a key of one record in
    /// the prover's keys, admitted when the tables were derived, and every
    /// key in the verifier's, decoded and hashed then.
    Own(&'a [u8]),
    /// The bytes of a key of one record in the prover's keys, its place
    /// among the distinct keys, and the stored keys that the prover's writer
    /// was given. Only the prover's keys give it
    /// (`RecordKeys::distinct_stored`); no build without `prover` has it.
    #[cfg(feature = "prover")]
    Stored(&'a [u8], usize, StoredKeys<'a>),
}
impl RecordKey<'_> {
    /// Read the expanded key: the kept expansion, or a new expansion of the
    /// bytes, which is dropped when `read` returns, so that the worker's
    /// memory is reused by its next record. The expansion is the one of the
    /// admission, a function of the bytes alone. The prover's stored key is
    /// read from its entry when that entry holds exactly the bytes, and is
    /// expanded from the bytes otherwise.
    /// A shared or stored expansion must belong to `set`.
    pub fn read<R>(
        &self,
        set: ParameterSet,
        read: impl FnOnce(&ExpandedVerifyingKey) -> R,
    ) -> Result<R, PublicError> {
        match set {
            ParameterSet::MlDsa44 => self.read_set::<44, R>(read),
            ParameterSet::MlDsa65 => self.read_set::<65, R>(read),
            ParameterSet::MlDsa87 => self.read_set::<87, R>(read),
        }
    }

    /// Read the transform-domain values of the key: those of the kept
    /// expansion, or those of the bytes expanded into `scratch`, which the
    /// caller reuses from key to key, so that a reader of many keys makes
    /// one allocation for all of them. The values are those that
    /// [`Self::read`] gives its reader, a function of the bytes alone, and
    /// the refusal of a key is that of its bounded expansion: its length,
    /// or its matrix budget. The key hash is not computed. The prover's
    /// stored key is read as [`Self::read`] reads it, and not into
    /// `scratch`.
    /// The scratch is used only for owned bytes. Its expansion must match `set`.
    pub fn read_in<R>(
        &self,
        set: ParameterSet,
        scratch: &mut KeyScratch,
        read: impl FnOnce(TransformedKey<'_>) -> R,
    ) -> Result<R, PublicError> {
        if let Self::Own(bytes) = *self {
            let key = scratch.expand(bytes).map_err(PublicError::Native)?;
            if key.params().parameter_set() != set {
                return Err(PublicError::Shape);
            }
            return Ok(read(key));
        }
        self.read(set, |key| read(key.transformed_key()))
    }
}

/// The distinct keys that the verifier's admission hashes together.
///
/// A key has one hash stream, and the Keccak kernels run three, four or
/// eight streams at a time: 24 keys fill every one of them with no lane
/// left over. Only the last batch of a statement can leave a lane idle.
const KEYS_PER_BATCH: usize = 24;

/// Maximum linear-probe distance in the prefix hash table before falling back
/// to `BTreeMap` for guaranteed `O(n log n)` worst-case runtime on adversarial
/// shared-prefix key sets.
const KEY_INDEX_MAX_PROBES: usize = 64;

/// Deterministic 64-bit mixer over the first 16 bytes of a canonical key.
///
/// Reads only the first cache line of each key (avoiding a second full pass
/// over the 43 MB key buffer) and uses fixed constants (no OS entropy).
/// Lookup always confirms full-byte equality, and probing is bounded by
/// `KEY_INDEX_MAX_PROBES` with an ordered-map fallback.
#[inline]
fn key_prefix_hash(bytes: &[u8]) -> u64 {
    let w0 = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let w1 = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let mut h = w0.wrapping_add(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= w1.wrapping_add(0x94d0_49bb_1331_11eb);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Complete `key_index` from `remaining` using `BTreeMap`, seeded with all
/// valid-length keys already placed in `unique`.
fn key_index_finish_btree<'k>(
    pk_len: usize,
    remaining: &[&'k [u8]],
    mut unique: Vec<&'k [u8]>,
    mut records: Vec<usize>,
) -> (Vec<&'k [u8]>, Vec<usize>) {
    // In tests, count precisely the slice order comparisons made by the map.
    #[cfg(test)]
    use self::tests::CountedMapKey as map_key;
    #[cfg(not(test))]
    use core::convert::identity as map_key;
    let mut key_ids = BTreeMap::new();
    for (idx, &k) in unique.iter().enumerate() {
        if k.len() == pk_len {
            key_ids.insert(map_key(k), idx);
        }
    }
    for &bytes in remaining {
        // Do not compare unbounded malformed byte slices in the map.
        // Native decoding still produces the error in original order.
        if bytes.len() != pk_len {
            let index = unique.len();
            unique.push(bytes);
            records.push(index);
            continue;
        }
        let index = *key_ids.entry(map_key(bytes)).or_insert_with(|| {
            let fresh = unique.len();
            unique.push(bytes);
            fresh
        });
        records.push(index);
    }
    (unique, records)
}

/// Internal worker returning `(unique, records, fell_back)` so tests can verify
/// that 32,768 distinct canonical keys stay on the flat-table fast path while
/// adversarial shared-prefix batches trigger the `BTreeMap` fallback.
fn key_index_inner<'k>(pk_len: usize, keys: &[&'k [u8]]) -> (Vec<&'k [u8]>, Vec<usize>, bool) {
    debug_assert!(pk_len >= 16);
    if u32::try_from(keys.len()).is_err() {
        let (unique, records) =
            key_index_finish_btree(pk_len, keys, Vec::new(), Vec::with_capacity(keys.len()));
        return (unique, records, true);
    }

    // Flat power-of-two open-addressed table at <= 25% load factor (1.0 MiB for
    // 32,768 keys, L2-resident). At <= 25% load with 64-probe limit, the
    // expected average probe length is ~1.17 and random distinct batches of
    // 32,768 keys stay strictly below the fallback threshold.
    // Each bucket holds `(tag, index + 1)`; `0` marks an empty slot.
    let capacity = keys.len().saturating_mul(4).next_power_of_two().max(16);
    let mask = capacity - 1;
    let mut table = vec![(0_u32, 0_u32); capacity];
    let mut unique: Vec<&'k [u8]> = Vec::with_capacity(keys.len());
    let mut records = Vec::with_capacity(keys.len());

    for (pos, &bytes) in keys.iter().enumerate() {
        // Do not compare unbounded malformed byte slices in the table.
        // Native decoding still produces the error in original order.
        if bytes.len() != pk_len {
            let index = unique.len();
            unique.push(bytes);
            records.push(index);
            continue;
        }
        let hash = key_prefix_hash(bytes);
        let h_bytes = hash.to_le_bytes();
        let tag = u32::from_le_bytes([h_bytes[4], h_bytes[5], h_bytes[6], h_bytes[7]]);
        let mut bucket = usize::try_from(hash & (mask as u64)).unwrap_or(0);
        let mut resolved = None;
        let mut tag_misses = 0_u8;
        for _ in 0..KEY_INDEX_MAX_PROBES {
            let (entry_tag, entry_plus_one) = table[bucket];
            if entry_plus_one == 0 {
                let fresh = unique.len();
                let Ok(encoded) = u32::try_from(fresh + 1) else {
                    break;
                };
                unique.push(bytes);
                table[bucket] = (tag, encoded);
                resolved = Some(fresh);
                break;
            }
            let existing = (entry_plus_one - 1) as usize;
            if entry_tag == tag {
                #[cfg(test)]
                tests::FLAT_COMPARISONS.set(tests::FLAT_COMPARISONS.get() + 1);
                if unique[existing] == bytes {
                    resolved = Some(existing);
                    break;
                }
                // Bound long slice comparisons even below the probe limit.
                tag_misses += 1;
                if tag_misses == 2 {
                    break;
                }
            }
            bucket = (bucket + 1) & mask;
        }
        if let Some(index) = resolved {
            records.push(index);
        } else {
            let (unique, records) = key_index_finish_btree(pk_len, &keys[pos..], unique, records);
            return (unique, records, true);
        }
    }
    (unique, records, false)
}

/// The distinct keys of a statement in the order of first occurrence, and the
/// key of every record as an index into them. Two records have the same key
/// when the complete bytes are equal; a key of another length than the
/// profile's is never compared and has an index of its own at every
/// occurrence. The one index of the prover's constructor and the verifier's.
fn key_index<'k>(
    profile: LaneProfile,
    keys: &[&'k [u8]],
) -> Result<(Vec<&'k [u8]>, Vec<usize>), PublicError> {
    if keys.len() != profile.batch_size() {
        return Err(PublicError::Shape);
    }
    let _index = tracing::info_span!("dovetail.setup.key_index").entered();
    let pk_len = profile.parameter_set().params().public_key_bytes();
    let (unique, records, _) = key_index_inner(pk_len, keys);
    Ok((unique, records))
}

/// Hash the keys of an already framed statement in record order. Direct
/// digest callers have no verifier tables and need no lane profile.
#[must_use]
pub fn statement_key_hashes(set: ParameterSet, keys: &[&[u8]]) -> Vec<[u8; 64]> {
    hash_distinct_keys(set, keys, dovetail_keccak::shake256_64_batch)
}

fn hash_distinct_keys(
    set: ParameterSet,
    keys: &[&[u8]],
    hash: impl FnOnce(&[&[u8]]) -> Vec<[u8; 64]>,
) -> Vec<[u8; 64]> {
    let (unique, records, _) = key_index_inner(set.params().public_key_bytes(), keys);
    hashes_in_record_order(hash(&unique), &records)
}

fn hashes_in_record_order(distinct: Vec<[u8; 64]>, records: &[usize]) -> Vec<[u8; 64]> {
    // Both index paths append new keys in first-occurrence order. Equal
    // counts therefore mean every record introduced its own key.
    if records.len() == distinct.len() {
        distinct
    } else {
        records.iter().map(|&key| distinct[key]).collect()
    }
}

/// Public key tables, with zero module padding and no record padding.
///
/// The tables of admitted keys, the prover's and the verifier's, hold no
/// cell: they are the layout and the key hash of every record. Only tables
/// made of rows hold cells. No digest of cells is made of any tables.
#[derive(Clone, Debug)]
pub struct PublicTables {
    layout: BatchLayout,
    a: Arc<Vec<i32>>,
    t1_shifted: Arc<Vec<i32>>,
    /// Whether these tables hold cells: those of admitted keys hold none.
    cells: bool,
    /// The key hash of every record these tables were derived for, in record
    /// order, or nothing for tables of rows of which one has no key hash.
    /// Clones share them.
    key_hashes: Option<Arc<Vec<[u8; 64]>>>,
}
impl PartialEq for PublicTables {
    /// The key hash of every record is compared first, in record order. The
    /// stage refuses keys whose tables are not its statement's by this
    /// equality. Tables of which one holds no cell, as both sides' do,
    /// are equal when their layouts are and every record has the same key
    /// hash in both: equal tables are then tables of the same number of
    /// records with the same key hash in every record. Tables that both
    /// hold cells are equal when, beside that, their cells are. The value
    /// that the stage binds is no part of the comparison: the tables do not
    /// hold the digest of the public statement.
    fn eq(&self, other: &Self) -> bool {
        if self.layout != other.layout || self.key_hashes != other.key_hashes {
            return false;
        }
        if self.cells && other.cells {
            same_table(&self.a, &other.a) && same_table(&self.t1_shifted, &other.t1_shifted)
        } else {
            // Tables without cells always hold key hashes, so the hashes
            // compared above were present on that side.
            true
        }
    }
}
impl Eq for PublicTables {}

fn same_table(left: &Arc<Vec<i32>>, right: &Arc<Vec<i32>>) -> bool {
    if Arc::ptr_eq(left, right) {
        return true;
    }
    if left.len() != right.len() {
        return false;
    }
    #[cfg(feature = "parallel-verifier")]
    let chunks = left.par_chunks(4096).zip(right.par_chunks(4096));
    #[cfg(not(feature = "parallel-verifier"))]
    let mut chunks = left.chunks(4096).zip(right.chunks(4096));
    chunks.all(|(left, right)| left == right)
}

impl PublicTables {
    /// The 64-byte key hash of every record, in record order, the hash of a
    /// key of several records once for each of them: what the equality of
    /// two tables compares before any cell. The key hash is the native hash
    /// of the complete key bytes, so tables with the same hashes are tables
    /// of the same key in every record unless that hash collides. No hash of
    /// them is made and the transcript absorbs none. Tables of rows of which
    /// one has no key hash have none.
    #[must_use]
    pub fn key_hashes(&self) -> Option<&[[u8; 64]]> {
        self.key_hashes.as_deref().map(Vec::as_slice)
    }

    /// Tables of the profile's shape with no cell of A and none of shifted
    /// t1, and with `hashes`, their records' key hashes in order:
    /// the tables of the admitted keys of the prover and of the verifier.
    fn unwritten(profile: LaneProfile, hashes: Vec<[u8; 64]>) -> Self {
        Self {
            layout: BatchLayout::new(profile),
            a: Arc::default(),
            t1_shifted: Arc::default(),
            cells: false,
            key_hashes: Some(Arc::new(hashes)),
        }
    }

    /// Trusted domain shape.
    #[must_use]
    pub const fn layout(&self) -> BatchLayout {
        self.layout
    }
    /// Centered A, addressed with `BatchLayout::matrix_index`. `None` in the
    /// tables of admitted keys, which hold no cell: a reader of the cells
    /// takes tables made of rows, and the absent table is a case that it
    /// must name, never an empty slice that a loop passes over.
    #[must_use]
    pub fn a(&self) -> Option<&[i32]> {
        self.cells.then_some(self.a.as_slice())
    }
    /// Canonical t1 multiplied by 2^13, in the main column domain. `None` in
    /// the tables of admitted keys, as for [`Self::a`].
    #[must_use]
    pub fn t1_shifted(&self) -> Option<&[i32]> {
        self.cells.then_some(self.t1_shifted.as_slice())
    }
}

pub(crate) struct LaneSet<const S: u8>;

impl<const S: u8> LaneSet<S> {
    pub(crate) const SET: ParameterSet = match S {
        44 => ParameterSet::MlDsa44,
        65 => ParameterSet::MlDsa65,
        87 => ParameterSet::MlDsa87,
        _ => panic!("unsupported lane set"),
    };
}

fn expand_in<const S: u8>(bytes: &[u8]) -> Result<BoundedVerifyingKey, PublicError> {
    BoundedVerifyingKey::new(LaneSet::<S>::SET, bytes).map_err(PublicError::Native)
}

/// Expand the key bytes under the requested parameter set.
#[cfg(any(test, feature = "prover"))]
pub fn expand_for(set: ParameterSet, bytes: &[u8]) -> Result<BoundedVerifyingKey, PublicError> {
    match set {
        ParameterSet::MlDsa44 => expand_in::<44>(bytes),
        ParameterSet::MlDsa65 => expand_in::<65>(bytes),
        ParameterSet::MlDsa87 => expand_in::<87>(bytes),
    }
}

impl RecordKey<'_> {
    fn read_set<const S: u8, R>(
        &self,
        read: impl FnOnce(&ExpandedVerifyingKey) -> R,
    ) -> Result<R, PublicError> {
        match *self {
            Self::Shared(key) => {
                if key.params().parameter_set() != LaneSet::<S>::SET {
                    return Err(PublicError::Shape);
                }
                Ok(read(key))
            }
            Self::Own(bytes) => expand_in::<S>(bytes).map(|key| read(key.verifying_key())),
            #[cfg(feature = "prover")]
            Self::Stored(bytes, key, stored) => stored
                .expand_in::<S>(key, bytes)
                .map(|key| read(key.verifying_key())),
        }
    }
}

#[cfg(test)]
mod tests;
