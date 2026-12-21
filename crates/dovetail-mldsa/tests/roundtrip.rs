//! Self-consistency: sign/verify roundtrips across parameter sets,
//! modes, context lengths, and message sizes, plus negative controls.

#![deny(clippy::undocumented_unsafe_blocks)]
// Use the names and signed coefficient representation from the ML-DSA arithmetic.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]
#![allow(clippy::cast_possible_wrap)]
#![cfg(feature = "signing")]
use dovetail_mldsa::scheme::{keygen_internal, sign, verify};
use dovetail_mldsa::{Error, ParameterSet};

fn xi(tag: u8) -> [u8; 32] {
    let mut x = [0u8; 32];
    for (i, b) in x.iter_mut().enumerate() {
        *b = tag ^ (i as u8).wrapping_mul(37);
    }
    x
}

#[test]
fn pure_roundtrip_all_sets_and_modes() {
    for set in ParameterSet::ALL {
        let p = set.params();
        let (pk, sk) = keygen_internal(set, &xi(1));
        assert_eq!(pk.len(), p.public_key_bytes());

        for (ctx, msg, rnd) in [
            (&b""[..], &b"hello world"[..], [0u8; 32]),
            (&b"dovetail"[..], &b""[..], [7u8; 32]),
            (&b"c"[..], &[0xAAu8; 3000][..], [255u8; 32]),
        ] {
            let sig = sign(set, &sk, msg, ctx, &rnd).unwrap();
            assert_eq!(sig.len(), p.signature_bytes(), "{}", set.name());
            let v = verify(set, &pk, msg, ctx, &sig).unwrap();
            assert_eq!(v.c_tilde(), &sig[..p.c_tilde_bytes()]);
            assert!(v
                .challenge_ntt()
                .coeffs()
                .iter()
                .all(|&c| (0..dovetail_mldsa::params::Q as i32).contains(&c)));

            // wrong message / wrong context / wrong key must fail
            assert!(verify(set, &pk, b"other", ctx, &sig).is_err());
            assert!(verify(set, &pk, msg, b"other-ctx", &sig).is_err());
            let (pk2, _) = keygen_internal(set, &xi(2));
            assert!(verify(set, &pk2, msg, ctx, &sig).is_err());
        }
    }
}

#[test]
fn deterministic_signing_is_deterministic_and_hedged_differs() {
    let set = ParameterSet::MlDsa44;
    let (pk, sk) = keygen_internal(set, &xi(3));
    let m = b"determinism";
    let s1 = sign(set, &sk, m, b"", &[0u8; 32]).unwrap();
    let s2 = sign(set, &sk, m, b"", &[0u8; 32]).unwrap();
    assert_eq!(s1, s2);
    let s3 = sign(set, &sk, m, b"", &[1u8; 32]).unwrap();
    assert_ne!(s1, s3);
    assert!(verify(set, &pk, m, b"", &s3).is_ok());
}

#[test]
fn context_length_limit() {
    let set = ParameterSet::MlDsa44;
    let (pk, sk) = keygen_internal(set, &xi(5));
    let long = [0u8; 256];
    assert_eq!(
        sign(set, &sk, b"m", &long, &[0u8; 32]).unwrap_err(),
        Error::ContextTooLong
    );
    let ok = sign(set, &sk, b"m", &long[..255], &[0u8; 32]).unwrap();
    assert!(verify(set, &pk, b"m", &long[..255], &ok).is_ok());
    assert_eq!(
        verify(set, &pk, b"m", &long, &ok).unwrap_err(),
        Error::ContextTooLong
    );
}

#[test]
fn keygen_is_deterministic_and_dimension_separated() {
    for set in ParameterSet::ALL {
        let (pk_a, sk_a) = keygen_internal(set, &xi(6));
        let (pk_b, sk_b) = keygen_internal(set, &xi(6));
        assert_eq!(pk_a, pk_b);
        assert_eq!(sk_a, sk_b);
    }
    // same seed, different sets -> unrelated rho (dimension domain sep)
    let (pk44, _) = keygen_internal(ParameterSet::MlDsa44, &xi(6));
    let (pk65, _) = keygen_internal(ParameterSet::MlDsa65, &xi(6));
    assert_ne!(pk44[..32], pk65[..32]);
}
