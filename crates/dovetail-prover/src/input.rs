//! Signature-to-witness preparation, with one ordered native validation per row.

use crate::diagnostics::{invalid, Step};
use dovetail_hash::mldsa44::Error as HashError;
use dovetail_mldsa::bounded::{BatchSize, BoundedVerifyingKey, PreparedRecord};
use dovetail_mldsa_arith::quotient_native::{pack_transformed_key, packed_key_bytes};
use dovetail_proof::field::Gf128;
use dovetail_tables::{
    challenge::derive::prover::{SamplerBuilder, SamplerRow, SamplerTables},
    profile::LaneProfile,
    prover::batch::{BatchBuilder, BatchError, BatchRow, RowCheck},
    public::{KeyRow, KeyWriter, PublicError, PublicTables, RecordKeys, StoredKeys},
};
use dovetail_types::{Error, MlDsa44, MlDsa65, MlDsa87, ParamSet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

// Preserve the original module target for existing tracing filters.
const TRACE_TARGET: &str = "dovetail::input";

// The hash crate exposes distinct fixed-size types for each set. Keep the
// record, profile and source together across the ordered join.
pub trait RecordSet: ParamSet {
    type Record: Send + Sync;
    type Profile: Send;
    type Source: Send;

    fn hash_record(record: &PreparedRecord) -> Result<Self::Record, HashError>;
    fn hash_profile(count: usize) -> Result<Self::Profile, HashError>;
    fn hash_source(
        profile: Self::Profile,
        records: &[Box<Self::Record>],
    ) -> Result<Self::Source, HashError>;
    fn hash_words(source: &Self::Source) -> &[Gf128];
}

macro_rules! record_set {
    ($marker:ident, $hash:ident) => {
        // K distinguishes all three layouts, even when the source widths agree.
        const _: () = assert!($marker::K == dovetail_hash::$hash::layout::SELECTED.k());

        impl RecordSet for $marker {
            type Record = dovetail_hash::$hash::RecordInput;
            type Profile = dovetail_hash::$hash::Profile;
            type Source = dovetail_hash::$hash::PreparedSource;

            fn hash_record(record: &PreparedRecord) -> Result<Self::Record, HashError> {
                dovetail_hash::$hash::record_from_prepared(record)
            }

            fn hash_profile(count: usize) -> Result<Self::Profile, HashError> {
                Self::Profile::new(count)
            }

            fn hash_source(
                profile: Self::Profile,
                records: &[Box<Self::Record>],
            ) -> Result<Self::Source, HashError> {
                Self::Source::new(profile, records)
            }

            fn hash_words(source: &Self::Source) -> &[Gf128] {
                source.words()
            }
        }
    };
}

record_set!(MlDsa44, mldsa44);
record_set!(MlDsa65, mldsa65);
record_set!(MlDsa87, mldsa87);

enum RecordError {
    Signature(dovetail_mldsa::Error),
    Witness(dovetail_tables::witness::Error),
    Hash(HashError),
    Prepared(dovetail_mldsa::Error),
    Sampler(akita_error::AkitaError),
    Batch(BatchError),
}

impl RecordError {
    // Diagnostics are thread-local and must be recorded on the joining caller.
    fn record(self) -> Error {
        match self {
            Self::Signature(error) => invalid(Step::NativeSignature)(error),
            Self::Witness(error) => invalid(Step::WitnessRow)(error),
            Self::Hash(error) => invalid(Step::HashRecord)(error),
            Self::Prepared(error) => invalid(Step::PreparedBatch)(error),
            Self::Sampler(error) => invalid(Step::SamplerTables)(error),
            Self::Batch(error) => invalid(Step::IntegerBatch)(error),
        }
    }
}

/// What one record leaves behind once its cells are in the tables. The hash
/// record is boxed so that the ordered pass over the results moves a pointer
/// per record; the two verdicts are reported after every record error.
struct Exported<P: RecordSet> {
    hash: Box<P::Record>,
    sampler: Result<(), akita_error::AkitaError>,
    row: RowCheck,
}

/// What the pass over the records leaves for the preparation of the private
/// sources: the result of every record, in record order, and the integer and
/// sampler tables that the workers of the pass wrote.
pub struct RecordRowsFor<P: RecordSet> {
    results: Vec<Result<Exported<P>, RecordError>>,
    integer_tables: BatchBuilder,
    sampler_tables: SamplerBuilder,
}

/// Key admission precedes any signature refusal.
pub struct RecordPass<'s, P: RecordSet> {
    pub keys: RecordKeys<'s>,
    pub packed_keys: Option<Vec<u8>>,
    pub rows: Result<RecordRowsFor<P>, Error>,
}

// Keep packed keys beside the witness only when the buffer fits this
// working-memory budget. On the M4 Max, retaining 480 MiB had little effect
// on peak RSS. Retaining 864 MiB or 1.5 GiB increased it substantially.
// This choice only changes when we pack the keys.
fn early_key_buffer(distinct: usize, stride: usize) -> Option<Vec<u8>> {
    const BUDGET: usize = 512 * 1024 * 1024;
    let bytes = distinct.checked_mul(stride)?;
    (bytes <= BUDGET).then(|| vec![0; bytes])
}

// Key indices increase in first-occurrence order. Give each disjoint chunk
// to its first record before scheduling, even for interleaved repeats.
fn packing_destinations<'a>(
    owners: &[usize],
    packed: &'a mut [u8],
    stride: usize,
) -> Vec<Option<&'a mut [u8]>> {
    let mut slots = packed.chunks_exact_mut(stride).enumerate().peekable();
    let destinations = owners
        .iter()
        .map(|&owner| {
            slots
                .next_if(|&(index, _)| index == owner)
                .map(|(_, dst)| dst)
        })
        .collect();
    debug_assert!(slots.next().is_none());
    destinations
}

impl<P: RecordSet> RecordRowsFor<P> {
    fn write_record(
        parent: &tracing::Span,
        record_index: usize,
        message: &[u8],
        signature: &[u8],
        native: &BoundedVerifyingKey,
        integer_row: BatchRow<'_>,
        sampler_row: SamplerRow<'_>,
    ) -> Result<Exported<P>, RecordError> {
        let phase = tracing::info_span!(
            target: TRACE_TARGET,
            parent: parent,
            "dovetail.witness.verify_signature",
            record_index
        )
        .entered();
        let private = native
            .prepare(message, signature)
            .map_err(RecordError::Signature)?;
        drop(phase);
        let _phase = tracing::info_span!(
            target: TRACE_TARGET,
            parent: parent,
            "dovetail.witness.write_rows",
            record_index
        )
        .entered();
        // Admission errors precede hashing. Keep the integer and sampler
        // verdicts for the ordered checks after all records are prepared.
        let row = integer_row
            .write_prepared(native, &private)
            .map_err(RecordError::Witness)?;
        let sampler = sampler_row.write(&private);
        let hash = P::hash_record(&private).map_err(RecordError::Hash)?;
        Ok(Exported {
            hash: Box::new(hash),
            sampler,
            row,
        })
    }

    /// Admit the keys of the statement and, in the same pass over the
    /// records, prepare every record under its key. `keys` holds the key
    /// bytes of the statement's records, in record order, and `lane` is the
    /// lane profile of their number.
    ///
    /// A worker verifies a signature once, then writes the integer and sampler
    /// columns directly from the immutable native record.
    /// When the packed transforms fit the early buffer, the first record of
    /// each key packs its transform for the native rounds. Otherwise the
    /// native rounds pack the keys after the hash proof releases its tables.
    ///
    /// The messages, the lane profile and the keys must be of one number of
    /// records; any other input is refused as a shape error before a key is
    /// read, so that no zip below can drop a record.
    ///
    /// A refused key is the error of this function, that of the first record
    /// with such a key, and outranks every error of a record. The errors of
    /// the records are kept until the private sources are prepared. A
    /// signature count mismatch is also kept in the result. In that case
    /// only the keys are admitted.
    pub fn write_slices<'s>(
        messages: &[&[u8]],
        signatures: &[&[u8]],
        lane: LaneProfile,
        keys: &[&'s [u8]],
        stored: Option<StoredKeys<'s>>,
    ) -> Result<RecordPass<'s, P>, PublicError> {
        let count = messages.len();
        if lane.batch_size() != count
            || keys.len() != count
            || lane.descriptor().parameter_set() != P::SET
        {
            return Err(PublicError::Shape);
        }
        if signatures.len() != count {
            let keys = RecordKeys::from_keys_with_stored(lane, keys, stored)?;
            return Ok(RecordPass {
                keys,
                packed_keys: None,
                rows: Err(Error::RecordCount),
            });
        }
        let phase = tracing::info_span!(target: TRACE_TARGET, "dovetail.witness.records").entered();
        // A key of several records is expanded here, once. A key of one
        // record shares its expansion kernels with the other single-use keys in its batch.
        let writer = KeyWriter::with_stored(lane, keys, stored)?;
        let (distinct, owners) = writer.key_index();
        let stride = packed_key_bytes(P::SET);
        let mut packed_keys = early_key_buffer(distinct, stride);
        let destinations = packing_destinations(
            owners,
            packed_keys.as_deref_mut().unwrap_or_default(),
            stride,
        );
        let rows_span =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.witness.record_rows").entered();
        // The tables are zero pages until a worker writes a record's cells, so
        // each page is first touched by the worker that fills it.
        let mut integer_tables = BatchBuilder::new(lane);
        let mut sampler_tables = SamplerBuilder::new(lane);
        let keys = writer.rows();
        let integers = integer_tables.rows();
        let samplers = sampler_tables.rows();
        #[cfg(feature = "parallel")]
        let chunks = keys
            .into_par_iter()
            .zip(
                integers
                    .into_par_iter()
                    .zip(samplers)
                    .zip(destinations)
                    .enumerate(),
            )
            .chunks(KeyRow::BATCH_SIZE);
        #[cfg(not(feature = "parallel"))]
        let chunks = {
            let mut rows = keys.into_iter().zip(
                integers
                    .into_iter()
                    .zip(samplers)
                    .zip(destinations)
                    .enumerate(),
            );
            std::iter::from_fn(move || {
                let chunk: Vec<_> = rows.by_ref().take(KeyRow::BATCH_SIZE).collect();
                (!chunk.is_empty()).then_some(chunk)
            })
        };
        let parent = tracing::Span::current();
        let batches = chunks.map(|chunk| {
            KeyRow::write_batch(
                chunk,
                |(record_index, ((integer_row, sampler_row), dst)), native| {
                    let message = messages[record_index];
                    let signature = signatures[record_index];
                    if let Some(dst) = dst {
                        pack_transformed_key(native.verifying_key().transformed_key(), dst);
                    }
                    Self::write_record(
                        &parent,
                        record_index,
                        message,
                        signature,
                        native,
                        integer_row,
                        sampler_row,
                    )
                },
            )
        });
        #[cfg(feature = "parallel")]
        let results: Vec<_> = batches.flatten_iter().collect();
        #[cfg(not(feature = "parallel"))]
        let results: Vec<_> = batches.flatten().collect();
        drop(rows_span);
        drop(phase);
        let keys = writer.finish()?;
        // Only the record of a refused key has no result, and `finish`
        // returned the error of such a key above.
        let results = results
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .expect("every record of an admitted key has a result");
        Ok(RecordPass {
            keys,
            packed_keys,
            rows: Ok(Self {
                results,
                integer_tables,
                sampler_tables,
            }),
        })
    }
}

#[cfg(test)]
mod packing;

impl<P: RecordSet> RecordRowsFor<P> {
    /// Prepare `Batch`, `SamplerTables`, and `PreparedSource` in parallel
    /// running `on_arith` beside `PreparedSource::new` + `on_hash`.
    pub fn prepare_protocol_with<A, H>(
        self,
        public: &PublicTables,
        on_arith: impl FnOnce(dovetail_tables::prover::batch::Batch, SamplerTables) -> Result<A, Error>
            + Send,
        on_hash: impl FnOnce(P::Source) -> Result<H, Error> + Send,
    ) -> Result<(A, H), Error>
    where
        A: Send,
        H: Send,
    {
        let Self {
            results,
            integer_tables,
            sampler_tables,
        } = self;
        let count = results.len();
        let hash_profile = P::hash_profile(count).map_err(|_| Error::RecordCount)?;
        let join_span =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.witness.record_join").entered();
        let mut hash_records = Vec::with_capacity(count);
        let mut sampler_checks = Vec::with_capacity(count);
        let mut row_checks = Vec::with_capacity(count);
        for result in results {
            let exported = result.map_err(RecordError::record)?;
            hash_records.push(exported.hash);
            sampler_checks.push(exported.sampler);
            row_checks.push(exported.row);
        }
        drop(join_span);
        let parent = tracing::Span::current();
        join_preparation(
            || {
                BatchSize::new(sampler_checks.len()).map_err(RecordError::Prepared)?;
                let sampler = sampler_tables
                    .finish(sampler_checks)
                    .map_err(RecordError::Sampler)?;
                let phase = tracing::info_span!(
                    target: TRACE_TARGET,
                    parent: &parent,
                    "dovetail.witness.integers"
                )
                .entered();
                let batch = integer_tables
                    .finish(row_checks, || Ok(public.clone()))
                    .map_err(RecordError::Batch)?;
                drop(phase);
                Ok(on_arith(batch, sampler))
            },
            || {
                let phase = tracing::info_span!(
                    target: TRACE_TARGET,
                    parent: &parent,
                    "dovetail.witness.hash_source"
                )
                .entered();
                let hash = P::hash_source(hash_profile, &hash_records)?;
                drop(hash_records);
                drop(phase);
                Ok(on_hash(hash))
            },
        )
    }
}

// The outer results carry typed preparation failures back to the thread
// that owns the diagnostic capture. The inner results come from callbacks.
// An arithmetic failure takes precedence over any hash failure.
fn join_preparation<A: Send, H: Send>(
    arithmetic: impl FnOnce() -> Result<Result<A, Error>, RecordError> + Send,
    hash: impl FnOnce() -> Result<Result<H, Error>, HashError> + Send,
) -> Result<(A, H), Error> {
    let (arith_res, hash_res) = dovetail_proof::parallel::join(arithmetic, hash);
    let arithmetic = arith_res.map_err(RecordError::record)??;
    let hash = hash_res.map_err(invalid(Step::HashSourcePreparation))??;
    Ok((arithmetic, hash))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dovetail_tables::public::RecordKey;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn preparation_records_the_first_failure_on_the_caller() {
        use dovetail_proof::diagnostics::FailureCapture;

        let capture = FailureCapture::begin();
        let result = join_preparation::<(), ()>(
            || Err(RecordError::Batch(BatchError::Shape)),
            || Err(HashError::WitnessShape),
        );
        assert!(matches!(result, Err(Error::InvalidProof)));
        let failure = capture.finish().unwrap();
        assert_eq!(failure.operation(), "integer batch");
        assert!(matches!(
            failure.error().downcast_ref::<BatchError>(),
            Some(BatchError::Shape)
        ));

        let capture = FailureCapture::begin();
        let result = join_preparation::<(), ()>(|| Ok(Ok(())), || Err(HashError::WitnessShape));
        assert!(matches!(result, Err(Error::InvalidProof)));
        let failure = capture.finish().unwrap();
        assert_eq!(failure.operation(), "hash source preparation");
        assert_eq!(
            failure.error().downcast_ref::<HashError>(),
            Some(&HashError::WitnessShape)
        );
    }

    #[test]
    fn signature_count_mismatch_keeps_stored_keys() {
        let lane = LaneProfile::new(MlDsa44::SET, 256).unwrap();
        let [first, second] =
            [0, 1].map(|byte| vec![byte; MlDsa44::SET.params().public_key_bytes()]);
        let mut keys = [first.as_slice(); 256];
        keys[1] = &second;
        let mut file = Vec::new();
        StoredKeys::write(lane, &keys, &mut file).unwrap();
        let expanded = AtomicUsize::new(0);
        let stored = StoredKeys::new(MlDsa44::SET, &file, &expanded).unwrap();
        let messages: [&[u8]; 256] = [&[]; 256];
        let pass =
            RecordRowsFor::<MlDsa44>::write_slices(&messages, &[], lane, &keys, Some(stored))
                .unwrap();
        assert!(matches!(pass.rows, Err(Error::RecordCount)));
        assert!(pass.packed_keys.is_none());
        assert!(matches!(
            pass.keys.distinct_stored().as_slice(),
            [RecordKey::Shared(_), RecordKey::Stored(_, 1, _)]
        ));
        assert_eq!(expanded.load(Ordering::Relaxed), 0);
    }
}
