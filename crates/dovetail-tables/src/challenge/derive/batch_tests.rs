//! Sampler tables attached to the batch built from real ML-DSA-44
//! signatures: the batch shares the sampler's A/B cells in its two sampler
//! columns and refuses tables of another challenge or size.
use super::prover::SamplerTables;
use crate::relation::{key_public, RowPublic};
use crate::witness::{row_from_prepared, ProverKey, RowWitness};
use crate::{
    batch_layout::Column,
    profile::LaneProfile,
    prover::batch::{Batch, BatchError},
};
use dovetail_mldsa::{
    bounded::{BoundedVerifyingKey, PreparedBatch},
    scheme, ParameterSet,
};
use dovetail_proof::cells::SignedCells;
use std::sync::Arc;

const RECORDS: usize = 256;

fn profile() -> LaneProfile {
    LaneProfile::new(ParameterSet::MlDsa44, RECORDS).unwrap()
}
/// Four distinct real signatures repeated in record order; `shift` rotates
/// which signature the first record carries.
fn real(shift: usize) -> (Vec<(RowPublic, RowWitness)>, PreparedBatch) {
    let set = ParameterSet::MlDsa44;
    let (pk, sk) = scheme::keygen_internal(set, &[23; 32]);
    let key = BoundedVerifyingKey::new(set, &pk).unwrap();
    let prover = ProverKey::new(Arc::new(key_public(key.verifying_key())));
    let signed = (0..4u8)
        .map(|i| {
            let message = format!("dovetail/test/challenge/batch/{i}").into_bytes();
            let signature = scheme::sign(set, &sk, &message, b"", &[i; 32]).unwrap();
            (message, signature)
        })
        .collect::<Vec<_>>();
    let records = (0..RECORDS)
        .map(|r| {
            let (message, signature) = &signed[(r + shift) % 4];
            key.prepare(message, signature).unwrap()
        })
        .collect::<Vec<_>>();
    let rows = records
        .iter()
        .map(|record| row_from_prepared(&prover, record).unwrap())
        .collect();
    (rows, PreparedBatch::new(set, records).unwrap())
}
fn batch(rows: &[(RowPublic, RowWitness)]) -> Batch {
    let refs = rows.iter().map(|(p, w)| (p, w)).collect::<Vec<_>>();
    Batch::from_rows(profile(), &refs).unwrap()
}
#[test]
fn with_sampler_fills_only_the_sampler_slots() {
    let (rows, prepared) = real(0);
    let plain = batch(&rows);
    let sampler = SamplerTables::from_prepared(profile(), &prepared).unwrap();
    assert!(plain.sampler()[0].iter().all(|&x| x == 0));
    let packed = batch(&rows).with_sampler(&sampler).unwrap();
    let [a, b] = packed.sampler();
    assert_eq!(a, sampler.a());
    assert_eq!(b, sampler.b());
    sampler.release();
    assert!(a.iter().any(|&x| x != 0));
    for column in [Column::S, Column::Delta, Column::E, Column::Slack] {
        assert_eq!(packed.cells(column), plain.cells(column), "{column:?}");
    }
    assert_eq!(packed.words(), plain.words());
    assert_eq!(packed.challenge(), plain.challenge());
    assert_eq!(packed.w1_prime(), plain.w1_prime());
}
#[test]
fn with_sampler_shares_columns_matching_independent_owned_construction() {
    let (rows, prepared) = real(0);
    let outputs: Vec<_> = prepared
        .records()
        .iter()
        .map(|record| {
            record.hash_trace().sample_in_ball().output()[..super::layout::OUTPUT_BYTES]
                .try_into()
                .unwrap()
        })
        .collect();
    // Re-derive independently: equality must not just compare shared aliases.
    let independent = SamplerTables::from_outputs(profile(), &outputs).unwrap();
    let plain = batch(&rows);
    let lent = [
        Column::S,
        Column::Delta,
        Column::E,
        Column::Slack,
        Column::SamplerA,
        Column::SamplerB,
    ];
    let copied: [Vec<i64>; 6] = lent.map(|column| match column {
        Column::SamplerA => SignedCells::Short(independent.a()).values().collect(),
        Column::SamplerB => SignedCells::Short(independent.b()).values().collect(),
        _ => plain.cells(column).values().collect(),
    });
    let matches_copy = |packed: &Batch| {
        let columns = packed.columns();
        let mut pairs = columns.iter().zip(&copied);
        pairs.all(|(cells, copy)| cells.values().eq(copy.iter().copied()))
            && packed.words() == plain.words()
    };
    let check = || {
        let sampler = SamplerTables::from_prepared(profile(), &prepared).unwrap();
        let packed = batch(&rows).with_sampler(&sampler).unwrap();
        assert!(matches_copy(&packed));
        let sources = [
            (Column::SamplerA, sampler.a()),
            (Column::SamplerB, sampler.b()),
        ];
        for ((column, source), lent) in sources.into_iter().zip(packed.sampler()) {
            assert_eq!(lent.as_ptr(), source.as_ptr());
            let SignedCells::Short(shared) = packed.cells(column) else {
                panic!("{column:?} is not held in cells of 16 bits");
            };
            assert_eq!(shared.as_ptr(), source.as_ptr());
        }
        assert_ne!(sampler.a().as_ptr(), independent.a().as_ptr());
        assert_ne!(sampler.b().as_ptr(), independent.b().as_ptr());
        sampler.release();
        assert!(matches_copy(&packed));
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

#[cfg(feature = "test-hooks")]
#[test]
fn with_sampler_mutations_detach_and_still_reject_a_different_challenge() {
    let (rows, prepared) = real(0);
    let mut sampler = SamplerTables::from_prepared(profile(), &prepared).unwrap();
    let mut packed = batch(&rows).with_sampler(&sampler).unwrap();
    let sibling = batch(&rows).with_sampler(&sampler).unwrap();
    dovetail_proof::rejection::with_cheating(|| {
        let cell = super::layout::A_CHALLENGE;
        let original = sampler.a()[cell];
        sampler.rejection_cell(Column::SamplerA, cell, i64::from(original) + 1);
        assert_eq!(packed.sampler()[0][cell], original);
        assert_eq!(sibling.sampler()[0][cell], original);
        assert!(matches!(
            batch(&rows).with_sampler(&sampler),
            Err(BatchError::Sampler)
        ));
        let original = sampler.b()[0];
        packed.rejection_cell(Column::SamplerB, 0, i64::from(original) + 1);
        assert_eq!(sampler.b()[0], original);
        assert_eq!(sibling.sampler()[1][0], original);
        assert_ne!(packed.sampler()[1], sampler.b());
    });
}

/// These rotated signatures carry another challenge in A's challenge cells;
/// the batch refuses them instead of committing a pair that
/// S3's private-c terminal and the sampler's A opening cannot both satisfy.
#[test]
fn with_sampler_rejects_tables_of_another_challenge() {
    let (rows, _) = real(0);
    let (_, rotated) = real(1);
    let other = SamplerTables::from_prepared(profile(), &rotated).unwrap();
    assert!(matches!(
        batch(&rows).with_sampler(&other),
        Err(BatchError::Sampler)
    ));
}
#[test]
fn with_sampler_rejects_tables_of_another_batch_size() {
    let (rows, prepared) = real(0);
    let other_profile = LaneProfile::new(ParameterSet::MlDsa44, 1024).unwrap();
    // Keep the batch's challenges as a prefix so the challenge check cannot
    // mask a missing profile/shape check before the tables are shared.
    let outputs = prepared
        .records()
        .iter()
        .cycle()
        .take(other_profile.batch_size())
        .map(|record| {
            record.hash_trace().sample_in_ball().output()[..super::layout::OUTPUT_BYTES]
                .try_into()
                .unwrap()
        })
        .collect::<Vec<_>>();
    let other = SamplerTables::from_outputs(other_profile, &outputs).unwrap();
    assert!(matches!(
        batch(&rows).with_sampler(&other),
        Err(BatchError::Sampler)
    ));
}
