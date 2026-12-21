//! The prover's side of the admitted keys: the constructor of the admitted
//! keys, the writer for a caller that reads every record's key while the keys
//! are admitted, and the tables made of validated rows.
//!
//! Compiled with `prover` only. The verifier's constructor, the index of the
//! distinct keys and the bounded expansion of one key, which both sides call,
//! are in the parent module.
//!
//! No step of the prover or of the verifier reads a cell of A or of shifted
//! t1 from the tables of admitted keys, so the prover's admitted keys hold
//! none, as the verifier's hold none, and no coefficient form of a key is
//! made for them: their tables are the layout and the key hash of every
//! record, which the equality of two tables compares. Only
//! [`PublicTables::from_rows`] makes tables that hold cells. The worker of a
//! record whose key has that record alone expands the key and hands the
//! expansion to the caller's reader of that record, so the key hash of the
//! record and the caller's work under the key come from one expansion.
use super::{expand_for, key_index, PublicError, PublicTables, RecordKey, RecordKeys, StoredKeys};
use crate::relation::{KeyPublic, RowPublic};
use crate::{
    batch_layout::{BatchLayout, RING},
    profile::LaneProfile,
};
use dovetail_mldsa::{bounded::BoundedVerifyingKey, ParameterSet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};
use tracing::Span;

impl<'k> RecordKeys<'k> {
    /// Keep only the record indices once the caller
    /// has packed the transforms and finished reading the public tables.
    #[must_use]
    pub fn into_record_indices(self) -> Vec<usize> {
        self.records
    }

    /// The prover's constructor for a caller that reads no key while the
    /// keys are admitted: every row of a [`KeyWriter`] is written and
    /// nothing reads it. The bytes and the index of the keys, the key hashes
    /// in record order, the error of a key that does not decode and the
    /// tables are those of [`Self::for_verifier`] on the same bytes: the
    /// tables hold the key hash of every record and no cell. This
    /// constructor expands every key, so it also refuses a key over its
    /// matrix budget, and keeps the expansion of a key of several records
    /// only.
    pub fn from_keys(profile: LaneProfile, keys: &[&'k [u8]]) -> Result<Self, PublicError> {
        Self::from_keys_with_stored(profile, keys, None)
    }

    /// Admit keys as in [`Self::from_keys`], using matching stored entries
    /// under the same conditions as [`KeyWriter::with_stored`].
    pub fn from_keys_with_stored(
        profile: LaneProfile,
        keys: &[&'k [u8]],
        stored: Option<StoredKeys<'k>>,
    ) -> Result<Self, PublicError> {
        let writer = KeyWriter::with_stored(profile, keys, stored)?;
        let tables_span = tracing::info_span!("dovetail.setup.key_tables").entered();
        let rows = writer.rows();
        #[cfg(feature = "parallel")]
        let rows = rows.into_par_iter();
        #[cfg(not(feature = "parallel"))]
        let rows = rows.into_iter();
        rows.for_each(|row| {
            row.write(|_| ());
        });
        drop(tables_span);
        writer.finish()
    }

    /// [`Self::distinct`] for the prover's kernels of the transform domain:
    /// a key that has no kept expansion is read through the stored keys that
    /// the writer of these keys was given, and from its bytes alone when it
    /// was given none. The keys, their order and the expansion that a
    /// reader is given are those of [`Self::distinct`].
    #[must_use]
    pub fn distinct_stored(&self) -> Vec<RecordKey<'_>> {
        let Some(stored) = self.stored else {
            return self.distinct();
        };
        self.bytes
            .iter()
            .zip(&self.shared)
            .enumerate()
            .map(|(key, (&bytes, shared))| match shared {
                Some(shared) => RecordKey::Shared(shared.verifying_key()),
                None => RecordKey::Stored(bytes, key, stored),
            })
            .collect()
    }

    /// The key of every record, in record order, as [`Self::distinct`] gives
    /// the key of that record: the reference by record of the tests.
    #[cfg(test)]
    pub(crate) fn of_records(&self) -> Vec<RecordKey<'_>> {
        let distinct = self.distinct();
        self.records.iter().map(|&key| distinct[key]).collect()
    }
}

/// The prover's writer of the admitted keys, for a caller that works under
/// every record's key while the keys are admitted.
///
/// The writer expands repeated keys once before it schedules the rows.
/// For a single-use key, [`KeyRow::write`] supplies the expansion to the
/// record callback and drops it when the callback returns. The prover can
/// pack the transform in that callback or defer packing until the module
/// congruence proof. [`RecordKey::read`] expands a key again when needed.
///
/// The public tables store a key hash per record. They hold no matrix or
/// shifted public vector.
///
/// [`RecordKey::read`]: super::RecordKey::read
pub struct KeyWriter<'k> {
    profile: LaneProfile,
    bytes: Vec<&'k [u8]>,
    records: Vec<usize>,
    held: Vec<Held>,
    stored: Option<StoredKeys<'k>>,
}
impl<'k> KeyWriter<'k> {
    /// Index the distinct keys and expand every key of several records. No
    /// row is written yet. Every expansion is made from the key's bytes.
    pub fn new(profile: LaneProfile, keys: &[&'k [u8]]) -> Result<Self, PublicError> {
        Self::with_stored(profile, keys, None)
    }

    /// [`Self::new`] with the source of the expansions: with `stored`, this
    /// writer, its rows and the later readers of its keys take the
    /// expansion of a key from the stored entry at the key's place when
    /// that entry holds exactly the key's bytes, and expand the bytes
    /// otherwise. The admitted keys, the key hashes and the errors are
    /// those of [`Self::new`] when every entry that is read was written for
    /// its key bytes by [`StoredKeys::write`].
    pub fn with_stored(
        profile: LaneProfile,
        keys: &[&'k [u8]],
        stored: Option<StoredKeys<'k>>,
    ) -> Result<Self, PublicError> {
        let (bytes, records) = key_index(profile, keys)?;
        let counts = record_counts(bytes.len(), &records);
        let _expansion = tracing::info_span!("dovetail.setup.key_expansion").entered();
        #[cfg(feature = "parallel")]
        let distinct = bytes.par_iter().zip(counts.par_iter());
        #[cfg(not(feature = "parallel"))]
        let distinct = bytes.iter().zip(&counts);
        let held = distinct
            .enumerate()
            .map(|(index, (&key, &count))| {
                if count > 1 {
                    Held::Several(expand_at(profile.parameter_set(), stored, index, key))
                } else {
                    Held::Own(OnceLock::new())
                }
            })
            .collect();
        Ok(Self {
            profile,
            bytes,
            records,
            held,
            stored,
        })
    }

    /// Distinct key count and each record's index in first-occurrence order.
    /// This lets callers assign disjoint output slots before workers start.
    #[must_use]
    pub fn key_index(&self) -> (usize, &[usize]) {
        (self.bytes.len(), &self.records)
    }

    /// One writer per record, in record order. Per-record spans are children
    /// of the span that is current here.
    #[must_use]
    pub fn rows(&self) -> Vec<KeyRow<'_>> {
        let parent = Span::current();
        self.records
            .iter()
            .map(|&key| KeyRow {
                set: self.profile.parameter_set(),
                key,
                bytes: self.bytes[key],
                held: &self.held[key],
                stored: self.stored,
                parent: parent.clone(),
            })
            .collect()
    }

    /// Return the admitted keys. Their tables hold the key hashes in record
    /// order and no cells. Borrow the hashes through [`PublicTables::key_hashes`].
    ///
    /// The first failing record determines the error. An unwritten row for
    /// a key used only once yields [`PublicError::Shape`]. A shared key's
    /// hash comes from its expansion even if its rows were never written.
    pub fn finish(self) -> Result<RecordKeys<'k>, PublicError> {
        // In record order, so the first error is that of the first failing
        // record.
        let hashes = self
            .records
            .iter()
            .map(|&key| match &self.held[key] {
                Held::Several(Ok(expansion)) => Ok(*expansion.verifying_key().tr()),
                Held::Several(Err(error)) => Err(*error),
                Held::Own(own) => own.get().copied().unwrap_or(Err(PublicError::Shape)),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let tables = PublicTables::unwritten(self.profile, hashes);
        let shared = self
            .held
            .into_iter()
            .map(|held| match held {
                Held::Several(Ok(expansion)) => Some(expansion),
                Held::Several(Err(_)) | Held::Own(_) => None,
            })
            .collect();
        Ok(RecordKeys {
            bytes: self.bytes,
            shared,
            records: self.records,
            tables,
            stored: self.stored,
        })
    }
}

/// The writer of one record's key hash, with the key of that record.
pub struct KeyRow<'a> {
    set: ParameterSet,
    /// The record's key as an index into the distinct keys.
    key: usize,
    bytes: &'a [u8],
    held: &'a Held,
    stored: Option<StoredKeys<'a>>,
    parent: Span,
}
impl KeyRow<'_> {
    /// Number of records per worker batch, chosen to fill the Keccak lanes.
    pub const BATCH_SIZE: usize = super::KEYS_PER_BATCH;

    /// Write a batch in record order. Each row travels with its own destination
    /// so a rejected key leaves a `None` in the result without shifting later rows.
    /// Shared keys and stored keys follow [`Self::write`]. Single-use keys of
    /// the same parameter set share the hash and matrix expansion kernels.
    pub fn write_batch<T, R>(
        rows: Vec<(Self, T)>,
        mut read: impl FnMut(T, &BoundedVerifyingKey) -> R,
    ) -> Vec<Option<R>> {
        let Some((first, _)) = rows.first() else {
            return Vec::new();
        };
        let set = first.set;
        let batchable =
            |row: &Self| row.set == set && row.stored.is_none() && matches!(row.held, Held::Own(_));
        let inputs: Vec<_> = rows
            .iter()
            .filter(|(row, _)| batchable(row))
            .map(|(row, _)| row.bytes)
            .collect();
        let mut expanded = if inputs.is_empty() {
            Vec::new()
        } else {
            let _span = tracing::info_span!(
                parent: &first.parent,
                "dovetail.setup.expand_key",
                keys = inputs.len()
            )
            .entered();
            BoundedVerifyingKey::new_batch(set, &inputs)
        }
        .into_iter();
        rows.into_iter()
            .map(|(row, dst)| {
                let expansion = batchable(&row).then(|| {
                    expanded
                        .next()
                        .expect("one result per single-use key")
                        .map_err(PublicError::Native)
                });
                row.write_with(expansion, |key| read(dst, key))
            })
            .collect()
    }

    /// Let `read` work under the record's key: it is given the expansion of
    /// the key, and its result is returned.
    ///
    /// The records of a key of several records read its one kept expansion.
    /// For a key of one record the expansion is made here, its key hash is
    /// written for [`KeyWriter::finish`], and the expansion is dropped when
    /// `read` returns. No coefficient form of the key is made.
    ///
    /// `read` is not called under a key that was refused: the result is
    /// `None`, and [`KeyWriter::finish`] reports the error.
    pub fn write<R>(self, read: impl FnOnce(&BoundedVerifyingKey) -> R) -> Option<R> {
        self.write_with(None, read)
    }

    fn write_with<R>(
        self,
        batched: Option<Result<BoundedVerifyingKey, PublicError>>,
        read: impl FnOnce(&BoundedVerifyingKey) -> R,
    ) -> Option<R> {
        match self.held {
            Held::Several(Ok(expansion)) => Some(read(expansion)),
            Held::Several(Err(_)) => None,
            Held::Own(verdict) => {
                let result = batched.unwrap_or_else(|| {
                    let key = self.key;
                    let _span = tracing::info_span!(
                        parent: &self.parent, "dovetail.setup.expand_key", key
                    )
                    .entered();
                    expand_at(self.set, self.stored, key, self.bytes)
                });
                let expansion = match result {
                    Ok(expansion) => expansion,
                    Err(error) => {
                        // A key of one record is written once.
                        let _ = verdict.set(Err(error));
                        return None;
                    }
                };
                let _ = verdict.set(Ok(*expansion.verifying_key().tr()));
                Some(read(&expansion))
            }
        }
    }
}

/// The bounded expansion of `bytes`, the distinct key at place `key`: the
/// one call of the prover's writer. With stored keys it is read from the
/// entry at that place when the entry holds exactly these bytes; in every
/// other case it is made from the bytes.
fn expand_at(
    set: ParameterSet,
    stored: Option<StoredKeys<'_>>,
    key: usize,
    bytes: &[u8],
) -> Result<BoundedVerifyingKey, PublicError> {
    match stored {
        Some(stored) => stored.expand_for(set, key, bytes),
        None => expand_for(set, bytes),
    }
}

/// What the prover's writer holds of a distinct key while the rows are
/// written. One vector has a slot for every distinct key either way; a box
/// around the larger variant would add an allocation per shared key.
#[allow(clippy::large_enum_variant)]
enum Held {
    /// A key of several records: its one expansion, which its records read
    /// and the admitted keys keep, or the error that refused it.
    Several(Result<BoundedVerifyingKey, PublicError>),
    /// A key of one record: its hash or its error, set by the worker that
    /// writes the row of that record.
    Own(OnceLock<Result<[u8; 64], PublicError>>),
}

/// The number of records of every one of `keys` distinct keys, from the key
/// of every record.
fn record_counts(keys: usize, records: &[usize]) -> Vec<usize> {
    let mut counts = vec![0_usize; keys];
    for &key in records {
        counts[key] += 1;
    }
    counts
}

/// The cells of A and of shifted t1 of the public tables, each with the
/// number of its cells in one record.
type RecordChunks<'t> = ((&'t mut [i32], usize), (&'t mut [i32], usize));

impl PublicTables {
    /// Materialize validated public rows, with the key hash of every row's
    /// key: the one constructor of tables that hold cells. Neither side of
    /// a proof makes them: both admit the statement's key bytes.
    pub fn from_rows(profile: LaneProfile, rows: &[&RowPublic]) -> Result<Self, PublicError> {
        validate_rows(profile, rows)?;
        let mut tables = Self::written(profile, |row, a, t1| {
            copy_key(a, t1, &rows[row].key);
        });
        // A key made from raw coefficient tables has no key hash.
        tables.key_hashes = rows
            .iter()
            .map(|row| row.key.tr().copied())
            .collect::<Option<Vec<_>>>()
            .map(Arc::new);
        Ok(tables)
    }

    /// Zeroed tables whose records are then written, each by one call of
    /// `write` with the record's index and its rows of A and of shifted t1.
    fn written(profile: LaneProfile, write: impl Fn(usize, &mut [i32], &mut [i32]) + Sync) -> Self {
        let mut tables = Self::zeroed(profile);
        let ((a, a_cells), (t1, t1_cells)) = tables.record_chunks();
        #[cfg(feature = "parallel")]
        let records = a.par_chunks_mut(a_cells).zip(t1.par_chunks_mut(t1_cells));
        #[cfg(not(feature = "parallel"))]
        let records = a.chunks_mut(a_cells).zip(t1.chunks_mut(t1_cells));
        records
            .enumerate()
            .for_each(|(row, (a, t1))| write(row, a, t1));
        tables
    }

    /// The cells of A and of shifted t1 of tables that nothing shares yet,
    /// each with the number of its cells in one record: the chunking of
    /// the tables by record.
    fn record_chunks(&mut self) -> RecordChunks<'_> {
        let d = self.layout.dimension();
        let a = Arc::get_mut(&mut self.a).expect("new public table");
        let t1 = Arc::get_mut(&mut self.t1_shifted).expect("new public table");
        (
            (a.as_mut_slice(), d * d * RING),
            (t1.as_mut_slice(), d * RING),
        )
    }

    pub(super) fn zeroed(profile: LaneProfile) -> Self {
        let layout = BatchLayout::new(profile);
        Self {
            layout,
            a: Arc::new(vec![0; layout.cells() * layout.dimension()]),
            t1_shifted: Arc::new(vec![0; layout.cells()]),
            cells: true,
            key_hashes: None,
        }
    }
}

fn validate_rows(profile: LaneProfile, rows: &[&RowPublic]) -> Result<(), PublicError> {
    if rows.len() != profile.batch_size() {
        return Err(PublicError::Shape);
    }
    #[cfg(feature = "parallel")]
    let records = rows.par_iter();
    #[cfg(not(feature = "parallel"))]
    let records = rows.iter();
    let checks: Vec<_> = records
        .map(|row| {
            if row.key.parameter_set() != profile.parameter_set() {
                return Err(PublicError::Shape);
            }
            row.validate().map_err(PublicError::Statement)
        })
        .collect();
    for check in checks {
        check?;
    }
    Ok(())
}

/// Write a key's coefficient form to one record's rows of A and of shifted
/// t1, whose module dimension may exceed the key's.
fn copy_key(a: &mut [i32], t1: &mut [i32], key: &KeyPublic) {
    let d = t1.len() / RING;
    for (i, source) in key.a().iter().enumerate() {
        for (j, poly) in source.iter().enumerate() {
            let start = (i * d + j) * RING;
            a[start..start + RING].copy_from_slice(poly);
        }
    }
    for (i, poly) in key.t1_shifted().iter().enumerate() {
        t1[i * RING..(i + 1) * RING].copy_from_slice(poly);
    }
}

#[cfg(test)]
mod set_row_tests {
    use super::*;
    use dovetail_mldsa::ParameterSet;

    #[test]
    fn row_validation_uses_the_profile_and_reports_the_first_bad_record() {
        for &set in LaneProfile::TEST_SETS {
            let profile = LaneProfile::for_set_test(set);
            let p = set.params();
            let key = KeyPublic::new(
                set,
                vec![vec![[0; RING]; p.l()]; p.k()],
                vec![[0; RING]; p.k()],
            )
            .unwrap();
            let mut c = [0; RING];
            c[..p.tau() as usize].fill(1);
            let row = RowPublic {
                key: Arc::new(key),
                c,
                w1_prime: vec![[0; RING]; p.k()],
            };
            let good = vec![&row; profile.batch_size()];
            assert_eq!(validate_rows(profile, &good), Ok(()));
            let mut first = row.clone();
            first.c[0] = 2;
            let mut later = row.clone();
            later.w1_prime.clear();
            let mut bad = good.clone();
            bad[1] = &first;
            bad[2] = &later;
            let expected = Err(PublicError::Statement(first.validate().unwrap_err()));
            assert_eq!(validate_rows(profile, &bad), expected);
            assert_eq!(validate_rows(profile, &good[..3]), Err(PublicError::Shape));
            if set != ParameterSet::MlDsa44 {
                assert_eq!(
                    validate_rows(LaneProfile::for_set_test(ParameterSet::MlDsa44), &good),
                    Err(PublicError::Shape)
                );
            }
        }
    }

    mod genuine_signature_tests {
        use super::*;
        use crate::relation::key_public;
        use crate::witness::{row_from_prepared, ProverKey, RowWitness};
        use crate::{
            batch_layout::Column,
            prover::batch::{Batch, BatchBuilder, BatchError},
        };
        use dovetail_mldsa::{params::Q, scheme, witness::VerifiedSignature, Params};
        use std::sync::atomic::{AtomicUsize, Ordering};

        // The same deterministic inputs as the witness crate's frozen row digests.
        const MESSAGE: &[u8] = b"relation row";
        const PADDED: usize = 8;
        const STRIDE: usize = PADDED * 256;

        struct SignedRow {
            pk: Vec<u8>,
            signature: Vec<u8>,
            public: RowPublic,
            witness: RowWitness,
            decoded: VerifiedSignature,
        }

        fn signed_row(set: ParameterSet, tag: u8) -> SignedRow {
            let (pk, sk) = scheme::keygen_internal(set, &[tag; 32]);
            let signature = scheme::sign(set, &sk, MESSAGE, b"", &[0; 32]).unwrap();
            let vk = BoundedVerifyingKey::new(set, &pk).unwrap();
            let record = vk.prepare(MESSAGE, &signature).unwrap();
            let key = ProverKey::new(Arc::new(key_public(vk.verifying_key())));
            let (public, witness) = row_from_prepared(&key, &record).unwrap();
            let decoded = scheme::verify(set, &pk, MESSAGE, b"", &signature).unwrap();
            assert_eq!(
                decoded.c_tilde(),
                &signature[..set.params().c_tilde_bytes()]
            );
            SignedRow {
                pk,
                signature,
                public,
                witness,
                decoded,
            }
        }

        fn copy_key_pads_with_zero(key: &KeyPublic) {
            let mut matrix = vec![0; PADDED * STRIDE];
            let mut shifted = vec![0; STRIDE];
            copy_key(&mut matrix, &mut shifted, key);
            for (i, block) in shifted.as_chunks::<RING>().0.iter().enumerate() {
                assert_eq!(block, key.t1_shifted().get(i).unwrap_or(&[0; RING]));
                for j in 0..PADDED {
                    let at = i * STRIDE + j * RING;
                    let expected = key.a().get(i).and_then(|row| row.get(j));
                    assert_eq!(&matrix[at..at + RING], expected.unwrap_or(&[0; RING]));
                }
            }
        }

        fn write_batch(
            profile: LaneProfile,
            rows: &[SignedRow; 2],
            order: &[usize],
            public: &PublicTables,
        ) -> Result<Batch, BatchError> {
            let set = profile.descriptor().parameter_set();
            let mut builder = BatchBuilder::new(profile);
            let checks = builder
                .rows()
                .into_iter()
                .zip(order)
                .map(|(target, &index)| {
                    let row = &rows[index];
                    target.write_for(set, &row.public, &row.witness)
                })
                .collect();
            builder.finish(checks, || Ok(public.clone()))
        }

        // FIPS 204 Decompose on a canonical residue, followed by the lane's
        // shifted-low and signed-step encoding. The native decoder supplies high.
        fn expected_tuple(gamma2: i32, w: i32, hint: i32, high: i32) -> [i32; 4] {
            let alpha = 2 * gamma2;
            let modulus = (Q.cast_signed() - 1) / alpha;
            let rounded = (w + gamma2 - 1) / alpha;
            let (base, low) = if rounded == modulus {
                (0, w - Q.cast_signed())
            } else {
                (rounded, w - rounded * alpha)
            };
            if low == -gamma2 {
                return [0, 0, -hint, 1 - hint];
            }
            let sign = i32::from(low > 0);
            let step = hint * (2 * sign - 1);
            let wrap = (base + step - high) / modulus;
            [low - 1 + gamma2 * (1 - sign), sign, step, wrap]
        }

        fn check_record(batch: &Batch, record: usize, p: &Params, decoded: &VerifiedSignature) {
            let stride = batch.layout().row_cells();
            let start = record * stride;
            let end = start + stride;
            let [z, low] = batch.words();
            let [sign, step, wrap, high] = batch.tuple();
            for j in 0..p.l() {
                let base = start + j * RING;
                assert_eq!(&z[base..base + RING], decoded.z().polys()[j].coeffs());
            }
            assert!(z[start + p.l() * RING..end].iter().all(|&v| v == 0));
            let mut slack = i64::from(p.omega());
            for j in 0..p.k() {
                for i in 0..RING {
                    let at = start + j * RING + i;
                    let w = decoded.w_approx().polys()[j].coeffs()[i];
                    let hint = decoded.hints().polys()[j].coeffs()[i];
                    let w1 = decoded.w1_prime().polys()[j].coeffs()[i];
                    slack -= i64::from(hint);
                    let tuple = [low[at], sign[at].into(), step[at].into(), wrap[at].into()];
                    assert_eq!(tuple, expected_tuple(p.gamma2().cast_signed(), w, hint, w1));
                    assert_eq!(i32::from(high[at]), w1);
                }
            }
            let padding = start + p.k() * RING..end;
            assert!(low[padding.clone()].iter().all(|&v| v == 0));
            for column in [sign, step, wrap, high] {
                assert!(column[padding.clone()].iter().all(|&v| v == 0));
            }
            assert_eq!(batch.column(Column::Slack)[record], slack);
            let challenge = &batch.challenge()[record * RING..(record + 1) * RING];
            assert!(challenge.iter().map(|&cell| i32::from(cell)).eq(decoded
                .challenge()
                .coeffs()
                .iter()
                .copied()));
        }

        fn set_response_at_bound(set: ParameterSet, row: &mut SignedRow) {
            let p = set.params();
            // BitPack stores gamma1 - z, least significant bit first. Preserve
            // every bit above the first field, including the next coefficient.
            let start = p.c_tilde_bytes();
            let word = &mut row.signature[start..start + 4];
            let original = u32::from_le_bytes(word[..].try_into().unwrap());
            let mask = (1_u32 << p.z_bits()) - 1;
            let unpack = |word: u32| p.gamma1().cast_signed() - (word & mask).cast_signed();
            assert_eq!(unpack(original), row.witness.z[0][0]);
            word.copy_from_slice(&((original & !mask) | p.beta()).to_le_bytes());
            row.witness.z[0][0] = unpack(u32::from_le_bytes(word[..].try_into().unwrap()));
            assert_eq!(row.witness.z[0][0], (p.gamma1() - p.beta()).cast_signed());
            // Refused by native too, but this error is also that of the hash
            // compare. The strict bound of native has its own test in hoisted.rs.
            assert_eq!(
                scheme::verify(set, &row.pk, MESSAGE, b"", &row.signature).unwrap_err(),
                dovetail_mldsa::Error::VerificationFailed
            );
        }

        fn check_set(set: ParameterSet) {
            let profile = LaneProfile::for_set_test(set);
            let mut rows = [signed_row(set, 41), signed_row(set, 42)];
            // The second key occurs only at record one, between two records of the first key.
            let mut order = vec![0; profile.batch_size()];
            order[1] = 1;
            let keys: Vec<_> = order.iter().map(|&i| rows[i].pk.as_slice()).collect();
            let admitted = RecordKeys::for_verifier(profile, &keys).unwrap();
            let hashes = admitted.tables().key_hashes().unwrap();
            assert_eq!(admitted.bytes(), &[keys[0], keys[1]]);
            assert_eq!(admitted.records(), order.as_slice());
            let mut file = Vec::new();
            assert_eq!(StoredKeys::write(profile, &keys, &mut file), Ok(2));
            let expansions = AtomicUsize::new(0);
            let stored = StoredKeys::new(set, &file, &expansions).unwrap();
            let distinct = admitted.distinct();
            for (i, row) in rows.iter().enumerate() {
                copy_key_pads_with_zero(&row.public.key);
                for key in [distinct[i], RecordKey::Stored(&row.pk, i, stored)] {
                    assert_eq!(key.read(set, key_public).unwrap(), *row.public.key);
                }
            }
            assert_eq!(expansions.load(Ordering::Relaxed), 0);
            let public: Vec<_> = order.iter().map(|&i| &rows[i].public).collect();
            for (hash, row) in hashes.iter().zip(&public) {
                assert_eq!(Some(hash), row.key.tr());
            }
            assert_eq!(hashes.len(), public.len());
            assert_eq!(validate_rows(profile, &public), Ok(()));
            let batch = write_batch(profile, &rows, &order, admitted.tables()).unwrap();
            assert_eq!(batch.layout().row_cells(), STRIDE);
            for (record, &i) in order.iter().enumerate() {
                check_record(&batch, record, set.params(), &rows[i].decoded);
            }

            set_response_at_bound(set, &mut rows[1]);
            assert_eq!(
                write_batch(profile, &rows, &order, batch.public()).unwrap_err(),
                BatchError::Window(Column::Z)
            );
            // Check the negative refusal and the stored response at both accepted edges.
            let p = set.params();
            let edge = (p.gamma1() - p.beta()).cast_signed();
            for (value, expected) in [
                (-edge, Err(BatchError::Window(Column::Z))),
                (edge - 1, Ok(edge - 1)),
                (1 - edge, Ok(1 - edge)),
            ] {
                rows[1].witness.z[0][0] = value;
                let written = write_batch(profile, &rows, &order, batch.public())
                    .map(|accepted| accepted.words()[0][STRIDE]);
                assert_eq!(written, expected);
            }
        }

        #[test]
        fn stored_keys_reach_shared_and_singleton_readers() {
            use dovetail_mldsa::bounded::KeyScratch;

            for set in ParameterSet::ALL {
                let profile = LaneProfile::new(set, 256).unwrap();
                let keys = [41, 42].map(|tag| scheme::keygen_internal(set, &[tag; 32]).0);
                let mut records = vec![keys[0].as_slice(); 256];
                records[1] = keys[1].as_slice();
                let mut file = Vec::new();
                assert_eq!(StoredKeys::write(profile, &records, &mut file), Ok(2));
                let misses = AtomicUsize::new(0);
                let stored = StoredKeys::new(set, &file, &misses).unwrap();
                let writer = KeyWriter::with_stored(profile, &records, Some(stored)).unwrap();
                let observed: Vec<_> = writer
                    .rows()
                    .into_iter()
                    .map(|row| row.write(|key| *key.verifying_key().tr()).unwrap())
                    .collect();
                let admitted = writer.finish().unwrap();
                assert_eq!(observed, admitted.tables().key_hashes().unwrap());
                let mut scratch = KeyScratch::new(set);
                for (key, pk) in admitted.distinct_stored().into_iter().zip(&keys) {
                    let expected = BoundedVerifyingKey::new(set, pk).unwrap();
                    assert_eq!(
                        key.read(set, key_public).unwrap(),
                        key_public(expected.verifying_key())
                    );
                    assert_eq!(
                        key.read_in(set, &mut scratch, |k| k.params().parameter_set()),
                        Ok(set)
                    );
                }
                assert_eq!(misses.load(Ordering::Relaxed), 0);
                for other in ParameterSet::ALL.into_iter().filter(|&other| other != set) {
                    assert!(
                        StoredKeys::new(set, &StoredKeys::header_for(other, 0), &misses).is_err()
                    );
                }
            }
        }

        #[test]
        fn key_writer_and_sampler_match_native_signatures() {
            use crate::challenge::derive::{layout::SamplerLayout, prover::SamplerBuilder};

            for set in ParameterSet::ALL {
                let profile = LaneProfile::new(set, 256).unwrap();
                let rows = [signed_row(set, 41), signed_row(set, 42)];
                let owner = |i: usize| usize::from(i == 1);
                let keys: Vec<_> = (0..256).map(|i| rows[owner(i)].pk.as_slice()).collect();
                let writer = KeyWriter::new(profile, &keys).unwrap();
                let mut integers = BatchBuilder::new(profile);
                let mut sampler = SamplerBuilder::new(profile);
                let mut integer_checks = Vec::new();
                let mut sampler_checks = Vec::new();
                let targets = writer
                    .rows()
                    .into_iter()
                    .zip(integers.rows())
                    .zip(sampler.rows());
                for (i, ((key, integer), sampler)) in targets.enumerate() {
                    let signature = &rows[owner(i)].signature;
                    key.write(|vk| {
                        let record = vk.prepare(MESSAGE, signature).unwrap();
                        integer_checks.push(integer.write_prepared(vk, &record).unwrap());
                        sampler_checks.push(sampler.write(&record));
                    })
                    .unwrap();
                }
                let admitted = writer.finish().unwrap();
                let sampler = sampler.finish(sampler_checks).unwrap();
                let batch = integers
                    .finish(integer_checks, || Ok(admitted.tables().clone()))
                    .unwrap()
                    .with_sampler(&sampler)
                    .unwrap();
                let layout = SamplerLayout::for_set(set);
                let stride = if set == ParameterSet::MlDsa44 {
                    4 * RING
                } else {
                    STRIDE
                };
                assert_eq!(layout.cells_per_table(), stride);
                for (i, a) in sampler.a().chunks_exact(stride).enumerate() {
                    let decoded = &rows[owner(i)].decoded;
                    check_record(&batch, i, set.params(), decoded);
                    let challenge = &a[SamplerLayout::A_CHALLENGE..][..RING];
                    let values = challenge.iter().map(|&cell| i32::from(cell) - 1);
                    assert!(values.eq(decoded.challenge().coeffs().iter().copied()));
                }
            }
        }

        #[test]
        fn genuine_mldsa65_signature_tables_and_response_bound() {
            check_set(ParameterSet::MlDsa65);
        }

        #[test]
        fn genuine_mldsa87_signature_tables_and_response_bound() {
            check_set(ParameterSet::MlDsa87);
        }
    }
}
