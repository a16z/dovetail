//! Mutation testing: every region of a valid signature and public key
//! gets targeted corruption; all must reject. Complements the ACVP
//! sigVer reasons with denser coverage of our own decoder.
#![deny(clippy::undocumented_unsafe_blocks)]
// Use the names and signed coefficient representation from the ML-DSA arithmetic.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]
#![allow(clippy::cast_possible_wrap)]

use dovetail_mldsa::scheme::verify;
use dovetail_mldsa::{Error, ParameterSet};

// Immutable accepting empty-message signatures shared with the fuzz corpus.
fn fixture(set: ParameterSet) -> (Vec<u8>, Vec<u8>) {
    let seed: &[u8] = match set {
        ParameterSet::MlDsa44 => include_bytes!("../fuzz/seeds/signature_parse/valid_0"),
        ParameterSet::MlDsa65 => include_bytes!("../fuzz/seeds/signature_parse/valid_1"),
        ParameterSet::MlDsa87 => include_bytes!("../fuzz/seeds/signature_parse/valid_2"),
    };
    let (pk, sig) = seed[1..].split_at(set.params().public_key_bytes());
    assert!(verify(set, pk, b"", b"", sig).is_ok());
    (pk.to_vec(), sig.to_vec())
}

#[test]
fn any_single_bit_flip_in_signature_rejects() {
    for set in ParameterSet::ALL {
        let (pk, sig) = fixture(set);
        let msg = b"";
        assert!(verify(set, &pk, msg, b"", &sig).is_ok());

        // Sample bit positions across all regions: full sweep is slow
        // (~37k bits x verify); step through every region densely.
        let step = 97; // prime, so positions cover all byte offsets mod regions
        let mut checked = 0usize;
        for bit in (0..sig.len() * 8).step_by(step) {
            let mut bad = sig.clone();
            bad[bit / 8] ^= 1 << (bit % 8);
            assert!(
                verify(set, &pk, msg, b"", &bad).is_err(),
                "{}: surviving bit flip at {bit}",
                set.name()
            );
            checked += 1;
        }
        assert!(checked > 150, "sweep too sparse");
    }
}

#[test]
fn any_single_bit_flip_in_public_key_rejects() {
    let set = ParameterSet::MlDsa44;
    let (pk, sig) = fixture(set);
    let msg = b"";
    for bit in (0..pk.len() * 8).step_by(101) {
        let mut bad = pk.clone();
        bad[bit / 8] ^= 1 << (bit % 8);
        assert!(
            verify(set, &bad, msg, b"", &sig).is_err(),
            "surviving pk bit flip at {bit}"
        );
    }
}

#[test]
fn truncation_and_extension_reject_with_length_error() {
    let set = ParameterSet::MlDsa65;
    let (pk, sig) = fixture(set);

    for bad_sig in [&sig[..sig.len() - 1], &[&sig[..], &[0u8][..]].concat()[..]] {
        assert!(matches!(
            verify(set, &pk, b"", b"", bad_sig),
            Err(Error::InvalidLength { .. })
        ));
    }
    for bad_pk in [&pk[..pk.len() - 1], &[&pk[..], &[0u8][..]].concat()[..]] {
        assert!(matches!(
            verify(set, bad_pk, b"", b"", &sig),
            Err(Error::InvalidLength { .. })
        ));
    }
    // cross-parameter-set confusion must fail on length, not panic
    assert!(verify(ParameterSet::MlDsa87, &pk, b"", b"", &sig).is_err());
}

#[test]
fn hint_region_rewrites_reject_as_non_canonical() {
    let set = ParameterSet::MlDsa44;
    let p = set.params();
    let (pk, sig) = fixture(set);

    let hint_off = sig.len() - (p.omega() as usize + p.k());

    // Move a used position byte above all later ones: ordering breaks
    // (or the hint changes and the hash check fails; either way, Err).
    let mut bad = sig.clone();
    bad[hint_off] = 255;
    assert!(verify(set, &pk, b"", b"", &bad).is_err());

    // Nonzero padding byte beyond the last used position.
    let mut bad = sig.clone();
    bad[hint_off + p.omega() as usize - 1] = 1;
    assert!(matches!(
        verify(set, &pk, b"", b"", &bad),
        Err(Error::NonCanonical(_))
    ));

    // Count byte exceeding omega.
    let mut bad = sig.clone();
    bad[hint_off + p.omega() as usize] = p.omega() as u8 + 1;
    assert!(matches!(
        verify(set, &pk, b"", b"", &bad),
        Err(Error::NonCanonical(_))
    ));
}

#[test]
fn garbage_inputs_never_panic() {
    // Fuzz-shaped smoke test: decoding arbitrary bytes returns errors,
    // never panics.
    let set = ParameterSet::MlDsa87;
    let p = set.params();
    let mut state = 0x8877_6655_4433_2211u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 24) as u8
    };
    for len in [0usize, 1, 100, p.signature_bytes(), p.signature_bytes() + 1] {
        let junk: Vec<u8> = (0..len).map(|_| next()).collect();
        let pk: Vec<u8> = (0..p.public_key_bytes()).map(|_| next()).collect();
        let _ = verify(set, &pk, b"", b"", &junk);
    }
}
