use super::*;
use crate::hash::{record_from_prepared, PreparedSource, Profile};
use crate::mldsa44::{PublicRecord, Statement};
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
use crate::{Error, StatementFor};
use dovetail_mldsa::bounded::{BoundedVerifyingKey, PreparedBatch};
use dovetail_mldsa::ParameterSet;
use dovetail_proof::diagnostics::FailureCapture;
use dovetail_prover::input::RecordPass;
use dovetail_tables::challenge::derive::prover::SamplerTables;
use dovetail_tables::profile::LaneProfile;
use dovetail_tables::prover::batch::Batch;
use dovetail_tables::public::{PublicError, PublicTables, RecordKeys};
use dovetail_tables::witness::{row_from_prepared, ProverKey};
use std::sync::Arc;

type RecordRows = RecordRowsFor<MlDsa44>;

fn write_rows<'s, P: RecordSet>(
    statement: &StatementFor<P>,
    signatures: &[&[u8]],
    lane: LaneProfile,
    keys: &[&'s [u8]],
) -> Result<RecordPass<'s, P>, PublicError> {
    let messages: Vec<_> = statement
        .records()
        .iter()
        .map(dovetail_types::PublicRecordFor::message)
        .collect();
    RecordRowsFor::<P>::write_slices(&messages, signatures, lane, keys, None)
}

struct PreparedInput {
    batch: Batch,
    sampler: SamplerTables,
    hash: PreparedSource,
}

impl PreparedInput {
    fn new(statement: &Statement, signatures: &[&[u8]]) -> Result<Self, Error> {
        let lane = LaneProfile::new(MlDsa44::SET, statement.records().len())
            .map_err(|_| Error::RecordCount)?;
        let keys: Vec<_> = statement
            .records()
            .iter()
            .map(|r| r.public_key().as_slice())
            .collect();
        let pass =
            write_rows(statement, signatures, lane, &keys).map_err(|_| Error::InvalidProof)?;
        Self::from_rows(pass.rows?, pass.keys.tables())
    }

    fn from_rows(rows: RecordRows, public: &PublicTables) -> Result<Self, Error> {
        let ((batch, sampler), hash) =
            rows.prepare_protocol_with(public, |batch, sampler| Ok((batch, sampler)), Ok)?;
        Ok(Self {
            batch,
            sampler,
            hash,
        })
    }
}

/// The refusal of an input: its classification and the step that reported
/// it.
fn refusal(statement: &Statement, signatures: &[&[u8]]) -> (Error, &'static str) {
    let capture = FailureCapture::begin();
    let Err(error) = PreparedInput::new(statement, signatures) else {
        panic!("the input was accepted");
    };
    let context = capture.finish().expect("a recorded cause");
    (error, context.operation())
}

/// Every table of the prepared input against one record at a time: its own key
/// expansion, native preparation, row export and hash record, assembled by the
/// row-based constructors and one pass of each later table.
#[allow(clippy::too_many_lines)] // One record-by-record reference, table after table.
fn check_against_records(statement: &Statement, signatures: &[&[u8]]) {
    use dovetail_mldsa::hint_tuple::{hint_slack, hint_tuple};
    use dovetail_tables::batch_layout::Column;
    let count = signatures.len();
    let actual = PreparedInput::new(statement, signatures).unwrap();
    let mut rows = Vec::new();
    let mut private = Vec::new();
    let mut hashes = Vec::new();
    for (public, signature) in statement.records().iter().zip(signatures) {
        let key = BoundedVerifyingKey::new(ParameterSet::MlDsa44, public.public_key()).unwrap();
        let record = key.prepare(public.message(), signature).unwrap();
        let prover = ProverKey::new(Arc::new(dovetail_tables::relation::key_public(
            key.verifying_key(),
        )));
        rows.push(row_from_prepared(&prover, &record).unwrap());
        hashes.push(record_from_prepared(&record).unwrap());
        private.push(record);
    }
    let lane = LaneProfile::new(ParameterSet::MlDsa44, count).unwrap();
    let batch = PreparedBatch::new(ParameterSet::MlDsa44, private).unwrap();
    let sampler = SamplerTables::from_prepared(lane, &batch).unwrap();
    let references: Vec<_> = rows.iter().map(|(p, w)| (p, w)).collect();
    let reference = Batch::from_rows(lane, &references).unwrap();
    assert_eq!(actual.batch.columns(), reference.columns());
    assert_eq!(actual.batch.words(), reference.words());
    assert_eq!(actual.batch.challenge(), reference.challenge());
    assert_eq!(actual.batch.w1_prime(), reference.w1_prime());
    assert_eq!(actual.batch.public(), reference.public());
    // The same cells by plain indexing of the exported rows: record, then
    // module, then coefficient. The response is the row's; the signed tuple
    // is the native recipe's on the row's approximate commitment and hints;
    // the slack has one cell per record.
    let mut dense = vec![vec![0_i64; count * 1024]; 5];
    let mut slack = vec![0_i64; count];
    let mut challenge = vec![0_i64; count * 256];
    let mut high = vec![0_i64; count * 1024];
    for (record, (public, witness)) in rows.iter().enumerate() {
        for module in 0..4 {
            for coefficient in 0..256 {
                let cell = (record * 4 + module) * 256 + coefficient;
                let tuple = hint_tuple(
                    witness.w_approx[module][coefficient],
                    witness.hints[module][coefficient],
                )
                .unwrap();
                let values = [
                    witness.z[module][coefficient],
                    tuple.low,
                    tuple.sign,
                    tuple.step,
                    tuple.wrap,
                ];
                for (column, value) in dense.iter_mut().zip(values) {
                    column[cell] = i64::from(value);
                }
                assert_eq!(tuple.high, public.w1_prime[module][coefficient]);
                high[cell] = i64::from(public.w1_prime[module][coefficient]);
            }
        }
        slack[record] = i64::from(hint_slack(witness.hints.iter().flatten().copied()).unwrap());
        for (coefficient, &value) in public.c.iter().enumerate() {
            challenge[record * 256 + coefficient] = i64::from(value);
        }
    }
    let batch = &actual.batch;
    for (column, expected) in [Column::Z, Column::L, Column::S, Column::Delta, Column::E]
        .into_iter()
        .zip(&dense)
    {
        let [response, low] = batch.words();
        let cells: Vec<i64> = match column {
            Column::Z => response.iter().copied().map(i64::from).collect(),
            Column::L => low.iter().copied().map(i64::from).collect(),
            _ => batch.cells(column).values().collect(),
        };
        assert_eq!(&cells, expected, "{column:?}");
    }
    assert_eq!(batch.column(Column::Slack), slack.as_slice());
    let held = actual.batch.challenge();
    assert_eq!(held.len(), challenge.len());
    let wide = held.iter().map(|&cell| i64::from(cell));
    assert!(wide.eq(challenge.iter().copied()));
    let recovered = actual.batch.w1_prime().iter().copied();
    assert!(recovered.map(i64::from).eq(high.iter().copied()));
    assert_eq!(actual.sampler.a(), sampler.a());
    assert_eq!(actual.sampler.b(), sampler.b());
    let hash = PreparedSource::new(Profile::new(count).unwrap(), &hashes).unwrap();
    assert_eq!(actual.hash.words(), hash.words());
    check_shared_input(statement, signatures, &actual);
}

fn signed_record(message: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (key, secret) = dovetail_mldsa::scheme::keygen_internal(ParameterSet::MlDsa44, &[19; 32]);
    let signed =
        dovetail_mldsa::scheme::sign(ParameterSet::MlDsa44, &secret, message, b"", &[17; 32])
            .unwrap();
    (key, signed)
}

#[test]
fn first_signature_error_across_batches_with_fresh_and_stored_keys() {
    use dovetail_tables::public::StoredKeys;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let message = b"shared key".as_slice();
    let (key, signed) = signed_record(message);
    let lane = LaneProfile::new(MlDsa44::SET, 256).unwrap();
    let keys = [key.as_slice(); 256];
    let mut signatures = [signed.as_slice(); 256];
    // Give the last records of the first and final batches distinct lengths.
    signatures[dovetail_tables::public::KeyRow::BATCH_SIZE - 1] = &signed[..23];
    signatures[255] = &signed[..255];
    let mut file = Vec::new();
    StoredKeys::write(lane, &keys, &mut file).unwrap();
    let expanded = AtomicUsize::new(0);
    let stored = StoredKeys::new(MlDsa44::SET, &file, &expanded).unwrap();
    for source in [None, Some(stored)] {
        let capture = FailureCapture::begin();
        let pass =
            RecordRows::write_slices(&[message; 256], &signatures, lane, &keys, source).unwrap();
        let result = PreparedInput::from_rows(pass.rows.unwrap(), pass.keys.tables());
        assert!(matches!(result, Err(Error::InvalidProof)));
        let failure = capture.finish().unwrap();
        assert_eq!(failure.operation(), "native signature");
        assert!(matches!(
            failure.error().downcast_ref::<dovetail_mldsa::Error>(),
            Some(dovetail_mldsa::Error::InvalidLength {
                what: "signature",
                got: 23,
                ..
            })
        ));
    }
    assert_eq!(expanded.load(Ordering::Relaxed), 0);
}

#[test]
fn shared_key_and_overlapped_export_match_scalar_records() {
    let message = b"shared key";
    let (key, signed) = signed_record(message);
    let pk = key.as_slice();
    let signature = signed.as_slice();
    let statement = Statement::new(vec![PublicRecord::new(pk, message).unwrap(); 256]).unwrap();
    check_against_records(&statement, &[signature; 256]);
    let mut bad = signature.to_vec();
    bad[0] ^= 1;
    let mut signatures = vec![signature; 256];
    signatures[1] = &bad;
    assert_eq!(
        refusal(&statement, &signatures),
        (Error::InvalidProof, "native signature")
    );
    let lane = LaneProfile::new(ParameterSet::MlDsa44, 256).unwrap();
    // The pass admits the keys and keeps the error of the record for the
    // preparation of the sources.
    let pass = write_rows(&statement, &signatures, lane, &[pk; 256]).unwrap();
    assert!(PreparedInput::from_rows(pass.rows.unwrap(), pass.keys.tables()).is_err());
    // One signature fewer than records: the keys are admitted alone, with
    // the tables of the full pass, and the count is refused in the rows.
    let short = write_rows(&statement, &signatures[..255], lane, &[pk; 256]).unwrap();
    assert!(matches!(short.rows, Err(Error::RecordCount)));
    assert_eq!(short.keys.tables(), pass.keys.tables());
    assert_eq!(
        short.keys.tables().key_hashes(),
        pass.keys.tables().key_hashes()
    );
    assert_eq!(
        PreparedInput::new(&statement, &signatures[..255]).err(),
        Some(Error::RecordCount)
    );
    // A refused key is the error of the pass and outranks the invalid
    // signature of an earlier record.
    let mut keys = [pk; 256];
    keys[200] = &pk[..10];
    assert!(matches!(
        write_rows(&statement, &signatures, lane, &keys).err(),
        Some(PublicError::Native(_))
    ));
}

/// Records with a message each, signed under the key that `owner` names among
/// `keys` generated keys, against one record at a time.
fn check_owners(records: usize, keys: usize, owner: impl Fn(usize) -> usize) {
    use dovetail_mldsa::scheme;

    let keys: Vec<_> = (0..keys)
        .map(|key| {
            let seed = u8::try_from(key).unwrap();
            scheme::keygen_internal(ParameterSet::MlDsa44, &[seed; 32])
        })
        .collect();
    let mut public = Vec::new();
    let mut signatures = Vec::new();
    for index in 0..records {
        let (public_key, secret_key) = &keys[owner(index)];
        let message = u32::try_from(index).unwrap().to_le_bytes();
        public.push(PublicRecord::new(public_key, &message).unwrap());
        signatures.push(
            scheme::sign(ParameterSet::MlDsa44, secret_key, &message, b"", &[17; 32]).unwrap(),
        );
    }
    let statement = Statement::new(public).unwrap();
    let signatures: Vec<&[u8]> = signatures.iter().map(Vec::as_slice).collect();
    check_against_records(&statement, &signatures);
}

/// Four keys. The third key first appears at record five, the fourth has
/// record nine alone, and equal keys are never grouped, so a table that reads
/// one key's expansion for another record's row differs from the per-record
/// tables.
#[test]
fn distinct_keys_and_messages_match_scalar_records() {
    check_owners(256, 4, |index| match index {
        9 => 3,
        0..=4 => index % 2,
        _ => index % 3,
    });
}

/// Every record has a key of its own, so no key has a shared prover key.
#[test]
fn keys_that_are_all_distinct_match_scalar_records() {
    check_owners(256, 256, |index| index);
}

/// The first record and the last record each have a key of their own, among
/// two keys that share the other records.
#[test]
fn the_first_record_and_the_last_record_each_have_a_key_of_their_own() {
    check_owners(256, 4, |index| match index {
        0 => 2,
        255 => 3,
        _ => index % 2,
    });
}

/// 1,024 records: two keys with one record each, in different halves, and
/// three keys that share the other records in unequal numbers.
#[test]
fn shared_keys_and_keys_of_one_record_mix_over_more_records() {
    check_owners(1024, 5, |index| match index {
        300 => 2,
        1023 => 3,
        _ if index % 5 == 0 => 4,
        _ => index % 2,
    });
}

fn check_shared_input(statement: &Statement, signatures: &[&[u8]], actual: &PreparedInput) {
    let lane = actual.batch.profile();
    let keys: Vec<_> = statement
        .records()
        .iter()
        .map(|record| record.public_key().as_slice())
        .collect();
    // The keys admitted alone, by the constructor that reads no record.
    let kept = RecordKeys::from_keys(lane, &keys).unwrap();
    let check = || {
        let pass = write_rows(statement, signatures, lane, &keys).unwrap();
        assert_eq!(pass.keys.tables(), kept.tables());
        assert_eq!(pass.keys.bytes(), kept.bytes());
        assert_eq!(pass.keys.records(), kept.records());
        assert_eq!(
            pass.keys.tables().key_hashes().unwrap(),
            kept.tables().key_hashes().unwrap()
        );
        let public = pass.keys.tables();
        let shared = PreparedInput::from_rows(pass.rows.unwrap(), public).unwrap();
        let batch = &shared.batch;
        assert_eq!(batch.columns(), actual.batch.columns());
        assert_eq!(batch.words(), actual.batch.words());
        assert_eq!(batch.challenge(), actual.batch.challenge());
        assert_eq!(batch.w1_prime(), actual.batch.w1_prime());
        assert_eq!(batch.public(), actual.batch.public());
        assert_eq!(batch.public(), kept.tables());
        // The batch shares the tables of the pass: one copy of the key
        // hashes, and no cell on either side.
        assert_eq!(
            batch.public().key_hashes().map(<[_]>::as_ptr),
            public.key_hashes().map(<[_]>::as_ptr)
        );
        assert!(batch.public().a().is_none() && batch.public().t1_shifted().is_none());
        assert_eq!(shared.sampler.a(), actual.sampler.a());
        assert_eq!(shared.sampler.b(), actual.sampler.b());
        assert_eq!(shared.hash.words(), actual.hash.words());
        let linked = shared.batch.with_sampler(&shared.sampler).unwrap();
        assert_eq!(linked.sampler(), [actual.sampler.a(), actual.sampler.b()]);
    };
    #[cfg(feature = "parallel")]
    for workers in [1, 2, 32] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(check);
    }
    #[cfg(not(feature = "parallel"))]
    check();
}

#[test]
fn wide_signed_frame_to_protocol_rows_mldsa65() {
    wide_signed_frame_to_protocol_rows::<MlDsa65>();
}

#[test]
fn wide_signed_frame_to_protocol_rows_mldsa87() {
    wide_signed_frame_to_protocol_rows::<MlDsa87>();
}

fn wide_signed_frame_to_protocol_rows<P: RecordSet>() {
    use crate::statement::{signed_frame, PublicRecordFor, INPUT_MAGIC};
    use dovetail_mldsa::scheme;
    use dovetail_tables::batch_layout::{Column, RING};

    let set = P::SET;
    let n = 256_u32;
    let keys = [41, 42].map(|tag| scheme::keygen_internal(set, &[tag; 32]));
    let mut records = Vec::new();
    let mut signatures = Vec::new();
    for i in 0..n {
        let (pk, sk) = &keys[usize::from(i == 1)];
        let message = i.to_le_bytes();
        records.push(PublicRecordFor::<P>::new(pk, &message).unwrap());
        signatures.push(scheme::sign(set, sk, &message, b"", &[0; 32]).unwrap());
    }
    let public = StatementFor::<P>::new(records).unwrap().encode();
    let mut frame = INPUT_MAGIC.to_vec();
    frame.extend_from_slice(&1_u32.to_le_bytes());
    frame.extend_from_slice(&u64::try_from(public.len()).unwrap().to_le_bytes());
    frame.extend_from_slice(&public);
    frame.extend_from_slice(&n.to_le_bytes());
    for sig in &signatures {
        frame.extend_from_slice(sig);
    }

    let (public, count, bytes) = signed_frame(&frame, set).unwrap();
    let statement = StatementFor::<P>::decode(public).unwrap();
    assert_eq!(count, statement.records().len());
    let lane = LaneProfile::new(set, count).unwrap();
    let signature_width = P::SIGNATURE_BYTES;
    let signatures: Vec<_> = bytes.chunks_exact(signature_width).collect();
    let keys: Vec<_> = statement
        .records()
        .iter()
        .map(|r| r.public_key().as_ref())
        .collect();
    let pass = write_rows(&statement, &signatures, lane, &keys).unwrap();
    assert_eq!(pass.keys.bytes().len(), 2);
    let (batch, ()) = pass
        .rows
        .unwrap()
        .prepare_protocol_with(
            pass.keys.tables(),
            |batch, sampler| {
                batch
                    .with_sampler(&sampler)
                    .map_err(|_| Error::InvalidProof)
            },
            |_| Ok(()),
        )
        .unwrap();
    let stride = batch.layout().row_cells();
    assert_eq!(stride, 8 * RING);
    let z = batch.words()[0];
    let delta = batch.tuple()[1];
    let a = batch.sampler()[0];
    for (i, (r, sig)) in statement.records().iter().zip(signatures).enumerate() {
        let native = scheme::verify(set, r.public_key().as_ref(), r.message(), b"", sig).unwrap();
        let start = i * stride;
        for (block, poly) in native.z().polys().iter().enumerate() {
            assert_eq!(&z[start + block * RING..][..RING], poly.coeffs());
        }
        let mut weight = 0;
        for (block, poly) in native.hints().polys().iter().enumerate() {
            for (j, &hint) in poly.coeffs().iter().enumerate() {
                assert_eq!(i32::from(delta[start + block * RING + j]).abs(), hint);
                weight += i64::from(hint);
            }
        }
        let slack = i64::from(set.params().omega()) - weight;
        assert_eq!(batch.column(Column::Slack)[i], slack);
        for (j, &c) in native.challenge().coeffs().iter().enumerate() {
            assert_eq!(i32::from(a[start + j]), c + 1);
            assert_eq!(i32::from(batch.challenge()[i * RING + j]), c);
        }
    }
}
