#![forbid(unsafe_code)]
// Match related row and column names to the witness equations.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]

use dovetail_mldsa::params::RING_DEGREE;
use dovetail_mldsa::public::w1_challenge;
use dovetail_mldsa::{
    bounded::BoundedVerifyingKey, hoisted::ExpandedVerifyingKey, scheme, ParameterSet,
};
use dovetail_tables::relation::{
    key_public, row_public_from_parts, Error as StatementError, Part as StatementPart,
};
use dovetail_tables::relation::{no_wrap_bound, P64, PROVEN_QUOTIENT_WINDOW};
use dovetail_tables::witness::*;

fn key_public_from_bytes(set: ParameterSet, bytes: &[u8]) -> KeyPublic {
    key_public(&ExpandedVerifyingKey::new(set, bytes).unwrap())
}

fn setup(set: ParameterSet, tag: u8) -> (ProverKey, RowPublic, RowWitness) {
    let (pk, sk) = scheme::keygen_internal(set, &[tag; 32]);
    let sig = scheme::sign(set, &sk, b"relation row", b"", &[0; 32]).unwrap();
    let key = ExpandedVerifyingKey::new(set, &pk).unwrap();
    let bounded = BoundedVerifyingKey::new(set, &pk).unwrap();
    let record = bounded.prepare(b"relation row", &sig).unwrap();
    let verified = record.verified();
    let prover = ProverKey::new(std::sync::Arc::new(key_public(&key)));
    let (public, witness) = row_from_prepared(&prover, &record).unwrap();
    assert_eq!(
        w1_challenge(
            set,
            &key.message_representative(b"relation row", b"").unwrap(),
            &public.w1_prime
        )
        .unwrap(),
        verified.c_tilde()
    );
    (prover, public, witness)
}

#[test]
fn honest_rows_and_no_wrap() {
    for set in ParameterSet::ALL {
        let (prover, public, w) = setup(set, 41);
        for alpha in [0, 1, 2, 12345, P64 - 3, u128::MAX] {
            check_row(&prover, &public, &w, alpha).unwrap();
        }
        let bound = no_wrap_bound(set.params());
        assert!(bound < P64 / 2);
        assert!(bound > u128::from(dovetail_mldsa::params::Q) * PROVEN_QUOTIENT_WINDOW);
    }
}

#[test]
fn mutations_and_malformed_tables() {
    let (prover, public, w) = setup(ParameterSet::MlDsa44, 51);
    let changes: [fn(&mut RowWitness); 12] = [
        |w| w.z[0][7] += 1,
        |w| w.v[1][3] += 1,
        |w| w.hints[0][5] ^= 1,
        |w| w.s[0][11] ^= 1,
        |w| w.w_approx[0][7] += 1,
        |w| w.e[0][9] ^= 1,
        |w| w.r0[0][9] += 1,
        |w| w.r1[0][9] += 1,
        |w| w.u[0][9] += 1,
        |w| w.v[0][0] = i64::MIN,
        |w| w.z.clear(),
        |w| w.r0.clear(),
    ];
    let expected = [
        Error::Relation(Part::IntegerLift),
        Error::Relation(Part::IntegerLift),
        Error::Relation(Part::DecomposeUseHint),
        Error::Relation(Part::DecomposeUseHint),
        Error::Relation(Part::DecomposeUseHint),
        Error::Window(Part::R0),
        Error::Relation(Part::DecomposeUseHint),
        Error::Relation(Part::DecomposeUseHint),
        Error::Window(Part::U),
        Error::Window(Part::V),
        Error::Shape(Part::Z),
        Error::Shape(Part::R0),
    ];
    for (change, expected) in changes.into_iter().zip(expected) {
        let mut bad = w.clone();
        change(&mut bad);
        assert_eq!(
            check_row(&prover, &public, &bad, 0x0bad_cafe),
            Err(expected)
        );
    }
    let mut bad = public.clone();
    bad.w1_prime[0][9] = (bad.w1_prime[0][9] + 1) % 44;
    assert_eq!(
        check_row(&prover, &bad, &w, 0x0bad_cafe),
        Err(Error::Relation(Part::DecomposeUseHint))
    );
    let key = &public.key;
    assert_eq!(
        KeyPublic::new(key.parameter_set(), vec![], key.t1_shifted().clone()),
        Err(StatementError::Shape(StatementPart::A))
    );
    let mut a = key.a().to_vec();
    a[0][0][0] = i32::MAX;
    assert_eq!(
        KeyPublic::new(key.parameter_set(), a, key.t1_shifted().clone()),
        Err(StatementError::Window(StatementPart::A))
    );
}

#[test]
fn both_quotients_match_schoolbook() {
    let q = i64::from(dovetail_mldsa::params::Q);
    for set in ParameterSet::ALL {
        let (prover, p, w) = setup(set, 44);
        let rings = ring_quotients(&prover, &p, &w.z).unwrap();
        for (i, ring) in rings.iter().enumerate() {
            let mut product = [0i64; 512];
            let mut accumulate = |a: &[i32; RING_DEGREE], b: &[i32; RING_DEGREE], sign: i64| {
                for (j, &a) in a.iter().enumerate() {
                    for (k, &b) in b.iter().enumerate() {
                        product[j + k] += sign * i64::from(a) * i64::from(b);
                    }
                }
            };
            for (a, z) in p.key.a()[i].iter().zip(&w.z) {
                accumulate(a, z, 1);
            }
            accumulate(&p.c, &p.key.t1_shifted()[i], -1);
            for j in 0..RING_DEGREE {
                assert_eq!(ring[j], product[j + RING_DEGREE]);
                let lifted = product[j] - product[j + RING_DEGREE] - i64::from(w.w_approx[i][j]);
                assert_eq!(lifted % q, 0);
                assert_eq!(w.v[i][j], lifted / q);
            }
        }
    }
}

#[test]
fn bounded_records_reuse_verified_values() {
    use dovetail_mldsa::bounded::BoundedVerifyingKey;
    for set in ParameterSet::ALL {
        let (pk, sk) = scheme::keygen_internal(set, &[41; 32]);
        let sig = scheme::sign(set, &sk, b"bounded", b"", &[0; 32]).unwrap();
        let key = BoundedVerifyingKey::new(set, &pk).unwrap();
        let record = key.prepare(b"bounded", &sig).unwrap();
        let shared = std::sync::Arc::new(key_public(key.verifying_key()));
        let prover = ProverKey::new(std::sync::Arc::clone(&shared));
        let (public, w) = row_from_prepared(&prover, &record).unwrap();
        let second = key.prepare(b"bounded", &sig).unwrap();
        let (second_public, _) = row_from_prepared(&prover, &second).unwrap();
        assert!(std::sync::Arc::ptr_eq(&public.key, &second_public.key));
        assert!(std::sync::Arc::ptr_eq(&public.key, &shared));
        let unbound = std::sync::Arc::new(
            KeyPublic::new(set, shared.a().to_vec(), shared.t1_shifted().clone()).unwrap(),
        );
        assert_ne!(*unbound, *shared);
        assert_eq!(
            row_from_prepared(&ProverKey::new(unbound), &record),
            Err(Error::Relation(Part::Key))
        );
        assert_eq!(
            w1_challenge(set, record.mu(), &public.w1_prime).unwrap(),
            record.verified().c_tilde()
        );
        check_row(&prover, &public, &w, 12345).unwrap();
    }
}

#[test]
fn public_paths_and_guards() {
    use dovetail_mldsa::public;
    for set in ParameterSet::ALL {
        let p = set.params();
        let (pk, sk) = scheme::keygen_internal(set, &[41; 32]);
        let key = ExpandedVerifyingKey::new(set, &pk).unwrap();
        let shared = std::sync::Arc::new(key_public(&key));
        let message = b"public path message";
        let ctx = b"nonempty context";
        let sig = scheme::sign(set, &sk, message, ctx, &[0; 32]).unwrap();
        let verified = key.verify(message, ctx, &sig).unwrap();
        let row = row_public_from_parts(
            &shared,
            verified.c_tilde(),
            verified
                .w1_prime()
                .polys()
                .iter()
                .map(|p| *p.coeffs())
                .collect(),
        )
        .unwrap();
        let prover = ProverKey::new(std::sync::Arc::clone(&shared));
        let bounded = BoundedVerifyingKey::new(set, &pk).unwrap();
        let empty_sig = scheme::sign(set, &sk, message, b"", &[0; 32]).unwrap();
        let record = bounded.prepare(message, &empty_sig).unwrap();
        let (prepared_row, _) = row_from_prepared(&prover, &record).unwrap();
        assert!(std::sync::Arc::ptr_eq(&row.key, &shared));
        assert_eq!(
            row_public_from_parts(&shared, verified.c_tilde(), row.w1_prime.clone()).unwrap(),
            row
        );
        assert_eq!(
            public::shifted_t1(set, &pk)
                .unwrap()
                .polys()
                .iter()
                .map(|p| *p.coeffs())
                .collect::<Vec<_>>(),
            *shared.t1_shifted()
        );
        let mu = public::message_representative(&pk, message, ctx).unwrap();
        assert_eq!(mu, key.message_representative(message, ctx).unwrap());
        // Signing is an independent framing oracle, so a shared verifier helper
        // cannot make a framing mutation pass merely by agreeing with itself.
        assert_eq!(
            w1_challenge(set, &mu, &row.w1_prime).unwrap(),
            verified.c_tilde()
        );
        for value in [-1, p.high_bits_modulus().cast_signed()] {
            let mut high = row.w1_prime.clone();
            high[0][0] = value;
            assert_eq!(
                w1_challenge(set, &mu, &high),
                Err(dovetail_mldsa::Error::NonCanonical("high bits"))
            );
            assert_eq!(
                row_public_from_parts(&shared, verified.c_tilde(), high),
                Err(StatementError::Window(StatementPart::W1Prime))
            );
        }
        for len in [p.c_tilde_bytes() - 1, p.c_tilde_bytes() + 1] {
            let expected = dovetail_mldsa::Error::InvalidLength {
                what: "challenge seed",
                expected: p.c_tilde_bytes(),
                got: len,
            };
            assert_eq!(public::challenge(set, &vec![0; len]), Err(expected));
            assert_eq!(
                row_public_from_parts(&shared, &vec![0; len], row.w1_prime.clone()),
                Err(StatementError::Native(expected))
            );
        }
        let mut bad = prepared_row.clone();
        bad.c.iter_mut().filter(|x| **x != 0).for_each(|x| *x = -*x);
        assert_eq!(
            row_witness(&prover, &bad, &record),
            Err(Error::Relation(Part::VerifiedPublicValues))
        );
        bad = prepared_row.clone();
        bad.w1_prime[0][0] = (bad.w1_prime[0][0] + 1) % p.high_bits_modulus().cast_signed();
        assert_eq!(
            row_witness(&prover, &bad, &record),
            Err(Error::Relation(Part::VerifiedPublicValues))
        );
    }
}

#[test]
fn wrong_key_and_profile_reject_prepared_rows() {
    use dovetail_mldsa::{bounded::BoundedVerifyingKey, public};
    for set in ParameterSet::ALL {
        let (pk, sk) = scheme::keygen_internal(set, &[41; 32]);
        let key = ExpandedVerifyingKey::new(set, &pk).unwrap();
        let message = b"public path message";
        let (other_pk, _) = scheme::keygen_internal(set, &[42; 32]);
        let other = BoundedVerifyingKey::new(set, &other_pk).unwrap();
        // PreparedRecord deliberately supports only empty-context pure mode.
        let bounded = BoundedVerifyingKey::new(set, &pk).unwrap();
        let sig = scheme::sign(set, &sk, message, b"", &[0; 32]).unwrap();
        let record = bounded.prepare(message, &sig).unwrap();
        assert_eq!(
            public::message_representative(&pk, message, b"").unwrap(),
            *record.mu()
        );
        assert_eq!(
            key.message_representative(message, b"").unwrap(),
            *record.mu()
        );
        assert_eq!(
            row_from_prepared(
                &ProverKey::new(std::sync::Arc::new(key_public(other.verifying_key()))),
                &record
            ),
            Err(Error::Relation(Part::Key))
        );
        let correct_prover =
            ProverKey::new(std::sync::Arc::new(key_public(bounded.verifying_key())));
        let (correct_row, witness) = row_from_prepared(&correct_prover, &record).unwrap();
        let wrong_prover = ProverKey::new(std::sync::Arc::new(key_public(other.verifying_key())));
        assert_eq!(
            row_witness(&wrong_prover, &correct_row, &record),
            Err(Error::Relation(Part::Key))
        );
        assert_eq!(
            check_row(&wrong_prover, &correct_row, &witness, 7),
            Err(Error::Relation(Part::Key))
        );
        assert_eq!(
            ring_quotients(&wrong_prover, &correct_row, &witness.z),
            Err(Error::Relation(Part::Key))
        );
        let other_set = if set == ParameterSet::MlDsa44 {
            ParameterSet::MlDsa65
        } else {
            ParameterSet::MlDsa44
        };
        let (other_pk, _) = scheme::keygen_internal(other_set, &[41; 32]);
        let other = BoundedVerifyingKey::new(other_set, &other_pk).unwrap();
        let prover = ProverKey::new(std::sync::Arc::new(key_public(bounded.verifying_key())));
        let (mut row, witness) = row_from_prepared(&prover, &record).unwrap();
        let other_prover = ProverKey::new(std::sync::Arc::new(key_public(other.verifying_key())));
        assert_eq!(
            row_witness(&other_prover, &row, &record),
            Err(Error::Shape(Part::ParameterSet))
        );
        row.key = std::sync::Arc::clone(other_prover.public());
        assert_eq!(
            row.validate(),
            Err(StatementError::Shape(StatementPart::W1Prime))
        );
        assert_eq!(
            check_row(&other_prover, &row, &witness, 7),
            Err(Error::Statement(StatementError::Shape(
                StatementPart::W1Prime
            )))
        );
        assert_eq!(
            ring_quotients(&other_prover, &row, &witness.z),
            Err(Error::Statement(StatementError::Shape(
                StatementPart::W1Prime
            )))
        );

        assert_eq!(
            row_from_prepared(
                &ProverKey::new(std::sync::Arc::new(key_public(other.verifying_key()))),
                &record
            ),
            Err(Error::Shape(Part::ParameterSet))
        );
    }
}

#[test]
fn altered_key_tables_reject_independently() {
    let set = ParameterSet::MlDsa44;
    let (pk, sk) = scheme::keygen_internal(set, &[41; 32]);
    let key = ExpandedVerifyingKey::new(set, &pk).unwrap();
    let sig = scheme::sign(set, &sk, b"cache", b"", &[0; 32]).unwrap();
    let bounded = BoundedVerifyingKey::new(set, &pk).unwrap();
    let record = bounded.prepare(b"cache", &sig).unwrap();
    let shared = std::sync::Arc::new(key_public(&key));
    let prover = ProverKey::new(std::sync::Arc::clone(&shared));
    let (public, witness) = row_from_prepared(&prover, &record).unwrap();
    let (other_pk, _) = scheme::keygen_internal(set, &[42; 32]);
    let other = key_public_from_bytes(set, &other_pk);
    for edit_matrix in [true, false] {
        let mut changed = public.clone();
        let (a, t1) = if edit_matrix {
            (other.a().to_vec(), shared.t1_shifted().clone())
        } else {
            (shared.a().to_vec(), other.t1_shifted().clone())
        };
        changed.key = std::sync::Arc::new(KeyPublic::new(set, a, t1).unwrap());
        assert_eq!(changed.key.tr(), None);
        let changed_prover = ProverKey::new(std::sync::Arc::clone(&changed.key));
        assert_eq!(
            check_row(&changed_prover, &changed, &witness, 12345),
            Err(Error::Relation(Part::IntegerLift))
        );
        assert_eq!(
            row_witness(&changed_prover, &changed, &record),
            Err(Error::Relation(Part::Key))
        );
    }
}
