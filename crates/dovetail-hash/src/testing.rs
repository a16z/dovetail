//! Prover fixtures for this parameter set.
use super::layout::SELECTED;
use dovetail_keccak_gkr::F;
use dovetail_mldsa::params::ParameterSet;

pub(crate) const SET: ParameterSet = match SELECTED.k() {
    4 => ParameterSet::MlDsa44,
    6 => ParameterSet::MlDsa65,
    8 => ParameterSet::MlDsa87,
    _ => unreachable!(),
};

pub(crate) mod signed {
    use super::super::{record_from_prepared, PreparedSource, Profile, RecordInput};
    use super::SET;
    use dovetail_keccak_gkr::chain::reference::State;
    use dovetail_mldsa::{
        bounded::{BoundedVerifyingKey, PreparedRecord},
        scheme::{keygen_internal, sign},
        ParameterSet,
    };

    pub(crate) fn signed_records(set: ParameterSet, n: usize, seed: u8) -> Vec<PreparedRecord> {
        let (pk, sk) = keygen_internal(set, &[seed; 32]);
        let key = BoundedVerifyingKey::new(set, &pk).unwrap();
        (0..n)
            .map(|index| {
                let message = (index as u64).to_le_bytes();
                let signature = sign(set, &sk, &message, b"", &[17; 32]).unwrap();
                key.prepare(&message, &signature).unwrap()
            })
            .collect()
    }

    pub(crate) fn edges_of(record: &PreparedRecord) -> Vec<(State, State)> {
        record
            .hash_trace()
            .permutations()
            .map(|edge| (edge.input, edge.output))
            .collect()
    }

    pub(crate) fn inputs_of(records: &[PreparedRecord]) -> Vec<RecordInput> {
        records
            .iter()
            .map(|record| record_from_prepared(record).unwrap())
            .collect()
    }

    pub(crate) fn source_of(inputs: &[RecordInput]) -> PreparedSource {
        PreparedSource::new(Profile::new(inputs.len()).unwrap(), inputs).unwrap()
    }

    pub(crate) fn signed_source(n: usize, seed: u8) -> PreparedSource {
        source_of(&inputs_of(&signed_records(SET, n, seed)))
    }
}

/// `sum_r eq(outer, r) * z(r, bit)` for every within-record coordinate, bit by bit.
pub(crate) fn reference_fold(words: &[F], outer: &[F]) -> Vec<F> {
    let eq = crate::equality::eq_table(outer);
    let width = SELECTED.words();
    assert_eq!(words.len(), eq.len() * width);
    let mut folded = vec![F::ZERO; SELECTED.bits()];
    for (row, &weight) in words.chunks_exact(width).zip(&eq) {
        for (bit, cell) in folded.iter_mut().enumerate() {
            if row[bit / 128].limbs()[(bit % 128) / 64] >> (bit % 64) & 1 == 1 {
                *cell += weight;
            }
        }
    }
    folded
}

super::super::tests_44! {
    mod mldsa44;
    pub(crate) use mldsa44::{native_source, records, source, Record, Run};
}
