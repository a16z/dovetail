//! Prover-side ML-DSA integer witnesses and executable relation checks.
//!
//! Build a canonical native bounded key, convert it with
//! `crate::relation::key_public`, and retain one `ProverKey` per shared
//! `Arc<KeyPublic>`. Prepare signatures natively and call `row_from_prepared`
//! to check profile, canonical key binding and the descriptor draw cap before
//! constructing mutable public/witness tables. `row_witness` applies the same
//! admission checks to an existing public row. Raw-table keys can be used for
//! arithmetic checks, but cannot authenticate a prepared record.
//!
//! The batch prover uses [`crate::prover::batch::BatchRow::write_prepared`].
//! It admits the record under its native key and writes directly from the
//! verified polynomials. Only the full witness export computes and checks
//! the modulus quotients here.
//!
//! `check_row` checks windows, auxiliary equations and one collapsed identity;
//! its output is not a verified native signature or a polynomial identity proof.
//! The aggregate protocol must authenticate public tables, bind a suitable random
//! evaluation challenge and provide transcript/commitment/PCS soundness. Public
//! statement reconstruction belongs to `crate::relation`; hashing belongs
//! to `dovetail_mldsa::public`, whose byte-based μ helper does not validate keys.

// Match related row and column names to the witness equations.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]

mod error;
mod exact_product;
mod key;
mod quotient_ntt;
mod rows;
mod validation;

use crate::relation::PROVEN_QUOTIENT_WINDOW;
pub use crate::relation::{Coefficients, KeyPublic, RowPublic};
use dovetail_mldsa::{
    bounded::{BoundedVerifyingKey, PreparedRecord},
    ParameterSet, PolyVec,
};
pub use error::{Error, Part, Result};
pub use key::ProverKey;
pub use rows::{check_row, ring_quotients, row_witness, RowScratch, RowWitness};

fn coefficients(vector: &PolyVec) -> Coefficients {
    vector.polys().iter().map(|p| *p.coeffs()).collect()
}

/// Reuse the bounded record's verified arithmetic and message representative.
/// The supplied key must be the key used to prepare the record. Rejects a
/// profile mismatch with `Shape(ParameterSet)`, an unbound/wrong key with
/// `Relation(Key)`, and an over-cap trace with `SampleInBallCapacity`.
pub fn row_from_prepared(
    key: &ProverKey,
    record: &PreparedRecord,
) -> Result<(RowPublic, RowWitness)> {
    row_from_prepared_with_scratch(key, record, &mut RowScratch::default())
}

/// Export the same validated row while reusing temporary polynomial transforms.
/// Scratch may be reused across keys and parameter sets; every live entry is
/// replaced before use. Admission and output ownership match [`row_from_prepared`].
pub fn row_from_prepared_with_scratch(
    key: &ProverKey,
    record: &PreparedRecord,
    scratch: &mut RowScratch,
) -> Result<(RowPublic, RowWitness)> {
    row_from_prepared_trace(key, record, record.sampler().draw_ends(), scratch)
}

pub(crate) fn admit_native(
    key: &BoundedVerifyingKey,
    record: &PreparedRecord,
    draw_ends: &[u16],
) -> Result<()> {
    admit_record(
        key.parameter_set(),
        Some(key.verifying_key().tr()),
        record,
        draw_ends,
    )
}

// The production caller supplies only the record's native replay trace. Keeping
// this boundary private also lets tests exercise astronomically rare cap tails
// without introducing a public PreparedRecord constructor.
fn row_from_prepared_trace(
    key: &ProverKey,
    record: &PreparedRecord,
    draw_ends: &[u16],
    scratch: &mut RowScratch,
) -> Result<(RowPublic, RowWitness)> {
    validate_prepared(key, record, draw_ends)?;
    let public = RowPublic {
        key: std::sync::Arc::clone(key.public()),
        c: *record.verified().challenge().coeffs(),
        w1_prime: coefficients(record.verified().w1_prime()),
    };
    let witness = rows::row_witness_with_scratch(key, &public, record.verified(), scratch)?;
    Ok((public, witness))
}

fn validate_prepared(key: &ProverKey, record: &PreparedRecord, draw_ends: &[u16]) -> Result<()> {
    let public = key.public();
    admit_record(public.parameter_set(), public.tr(), record, draw_ends)
}

/// The admission of a record under a key of `set` whose key hash is `tr`, or
/// under raw tables, which have none: the parameter set, then the key hash,
/// then the draw cap of the replay trace.
fn admit_record(
    set: ParameterSet,
    tr: Option<&[u8; 64]>,
    record: &PreparedRecord,
    draw_ends: &[u16],
) -> Result<()> {
    if set != record.parameter_set() {
        return Err(Error::Shape(Part::ParameterSet));
    }
    if tr != Some(record.tr()) {
        return Err(Error::Relation(Part::Key));
    }
    validate_draw_count(
        set,
        draw_ends
            .last()
            .copied()
            .map_or(0, u32::from)
            .saturating_sub(crate::relation::sampler::SIGN_BYTES),
    )
}

fn validate_draw_count(set: ParameterSet, draws: u32) -> Result<()> {
    if draws > crate::relation::sampler::default_cap(set) {
        return Err(Error::SampleInBallCapacity);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prepared(
        set: ParameterSet,
        seed: u8,
        message: &[u8],
        rnd: &[u8; 32],
    ) -> (BoundedVerifyingKey, ProverKey, PreparedRecord) {
        use dovetail_mldsa::scheme;

        let (pk, sk) = scheme::keygen_internal(set, &[seed; 32]);
        let bounded = BoundedVerifyingKey::new(set, &pk).unwrap();
        let sig = scheme::sign(set, &sk, message, b"", rnd).unwrap();
        let record = bounded.prepare(message, &sig).unwrap();
        let key = ProverKey::new(std::sync::Arc::new(crate::relation::key_public(
            bounded.verifying_key(),
        )));
        (bounded, key, record)
    }

    fn check_draws(
        set: ParameterSet,
        message: &[u8],
        cases: &[(u32, Result<()>)],
        scratch: &mut RowScratch,
    ) {
        let (native, key, record) = prepared(set, 41, message, &[0; 32]);
        let mut ends = record.sampler().draw_ends().to_vec();
        assert_eq!(ends.len(), set.params().tau() as usize);
        for &(draws, expected) in cases {
            let end = u16::try_from(draws + crate::relation::sampler::SIGN_BYTES).unwrap();
            assert!(ends[0] < end);
            *ends.last_mut().unwrap() = end;
            let row = row_from_prepared_trace(&key, &record, &ends, scratch).map(drop);
            assert_eq!(row, expected, "{set:?} draws={draws}");

            assert_eq!(
                admit_native(&native, &record, &ends),
                expected,
                "{set:?} draws={draws}"
            );
        }

        row_from_prepared(&key, &record).unwrap();
        admit_native(&native, &record, record.sampler().draw_ends()).unwrap();
    }

    #[test]
    fn full_and_native_draw_cap_for_every_profile() {
        let mut scratch = RowScratch::default();
        for set in ParameterSet::ALL {
            let cap = crate::relation::sampler::default_cap(set);
            let cases = [(cap, Ok(())), (cap + 1, Err(Error::SampleInBallCapacity))];
            check_draws(set, b"cap", &cases, &mut scratch);
        }
    }

    #[test]
    fn mldsa65_draw_cap_admits_150_and_264_and_refuses_265() {
        let set = ParameterSet::MlDsa65;
        assert_eq!(crate::relation::sampler::default_cap(set), 264);
        let cases = [
            (150, Ok(())),
            (264, Ok(())),
            (265, Err(Error::SampleInBallCapacity)),
        ];
        check_draws(set, b"cap65", &cases, &mut RowScratch::default());
    }

    #[test]
    fn reused_exports_match_native_values_and_admission_across_sets() {
        let mut order = ParameterSet::ALL.to_vec();
        order.extend(ParameterSet::ALL.iter().rev().copied());
        let mut scratch = RowScratch::default();
        for (index, set) in order.into_iter().enumerate() {
            let seed = 70 + u8::try_from(index).unwrap();
            for message in [b"tables".as_slice(), b"".as_slice(), &[9_u8; 300][..]] {
                let (native, key, record) = prepared(set, seed, message, &[seed; 32]);
                let ends = record.sampler().draw_ends();
                admit_native(&native, &record, ends).unwrap();
                let (public, row) =
                    row_from_prepared_with_scratch(&key, &record, &mut scratch).unwrap();
                let sig = record.verified();
                assert_eq!(public.c, *sig.challenge().coeffs());
                for (table, native) in [
                    (&public.w1_prime, sig.w1_prime()),
                    (&row.z, sig.z()),
                    (&row.w_approx, sig.w_approx()),
                    (&row.hints, sig.hints()),
                ] {
                    assert!(table
                        .iter()
                        .eq(native.polys().iter().map(dovetail_mldsa::Poly::coeffs)));
                }

                let other_seed = seed + 100;
                let (foreign, other, _) = prepared(set, other_seed, message, &[other_seed; 32]);
                let refused = admit_native(&foreign, &record, ends);
                assert_eq!(
                    refused,
                    row_from_prepared_with_scratch(&other, &record, &mut scratch).map(drop)
                );
                assert_eq!(refused, Err(Error::Relation(Part::Key)));
                assert_eq!(
                    row_from_prepared_with_scratch(&key, &record, &mut scratch),
                    Ok((public, row))
                );
            }
            // A key of another parameter set.
            let next = ParameterSet::ALL[(index + 1) % ParameterSet::ALL.len()];
            if next != set {
                let (native, key, _) = prepared(next, seed, b"set", &[seed; 32]);
                let (_, _, record) = prepared(set, seed, b"set", &[seed; 32]);
                let refused = admit_native(&native, &record, record.sampler().draw_ends());
                assert_eq!(refused, row_from_prepared(&key, &record).map(drop));
                assert_eq!(refused, Err(Error::Shape(Part::ParameterSet)));
            }
        }
    }
}
