//! Exercise the public Dovetail v1 API without any internal test seams.
#![allow(
    clippy::duplicate_mod,
    reason = "each ML-DSA set specializes the same source with distinct types and compile-time dimensions"
)]
#![forbid(unsafe_code)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]
#![cfg(feature = "prover")]

#[path = ""]
mod mldsa65 {
    use dovetail::mldsa65 as engine;
    #[path = "support/wide.rs"]
    pub(super) mod protocol;
}

#[path = ""]
mod mldsa87 {
    use dovetail::mldsa87 as engine;
    #[path = "support/wide.rs"]
    pub(super) mod protocol;
}

#[test]
fn each_verifier_refuses_intact_proofs_from_other_sets() {
    use dovetail::{mldsa44 as small, mldsa65 as medium, mldsa87 as large, Error};

    // Each fixture already checked that its own verifier accepted the proof.
    let (s65, proof65) = mldsa65::protocol::fixture();
    let (s87, proof87) = mldsa87::protocol::fixture();
    assert_eq!(
        medium::verify(s65, proof87).err(),
        Some(Error::ParameterSet)
    );
    assert_eq!(large::verify(s87, proof65).err(), Some(Error::ParameterSet));

    let (key, _) = dovetail_mldsa::scheme::keygen_internal(small::SELECTED_SET, &[7; 32]);
    let row = small::PublicRecord::new(&key, b"").unwrap();
    let s44 = small::Statement::new(vec![row; s65.records().len()]).unwrap();
    for proof in [proof65, proof87] {
        assert_eq!(small::verify(&s44, proof).err(), Some(Error::ParameterSet));
    }
    assert_eq!(
        medium::Statement::decode(&s87.encode()).err(),
        Some(Error::ParameterSet)
    );
    assert_eq!(
        large::Statement::decode(&s65.encode()).err(),
        Some(Error::ParameterSet)
    );
}
