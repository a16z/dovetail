use super::*;

/// Setting an unused tail bit (`useful_bits()..bits()`) in a wide dense source
/// (ML-DSA-65 or ML-DSA-87) makes the verifier's `padding_weights` check in
/// `reduce::verify` refuse an unguarded proof with `Error::SourceValueMismatch`.
#[test]
fn unused_tail_bit_refused_in_bound_session() {
    let bound_ch = |owner: &BinarySourceOwner, mus: &[[u8; MU_BYTES]]| {
        let mut ch = challenger();
        ch.observe_label(owner.commitment());
        for mu in mus {
            ch.observe_label(mu);
        }
        ch
    };

    let mut source = signed::signed_source(64, 61);
    let profile = *source.profile();
    let mus = source.mus().to_vec();
    let owner = source_owner(&source);
    let mut ch = bound_ch(&owner, &mus);
    let (honest, claims) = prove_in_bound_session(&source, &owner, &mut ch).unwrap();
    let mut ch = bound_ch(&owner, &mus);
    let checked = verify_in_bound_session(&profile, &owner, &mus, &honest, &mut ch).unwrap();
    assert_eq!(checked, claims);

    // 1. Flip the first word-aligned tail bit directly in `PreparedSource`.
    let useful = SELECTED.useful_bits();
    let tail_word = useful.div_ceil(128);
    let tail_bit = tail_word * 128;
    assert!((useful..SELECTED.bits()).contains(&tail_bit));
    assert!(!source.bit(0, tail_bit));
    source.flip_word(tail_word);
    assert!(source.bit(0, tail_bit));

    let bad = source_owner(&source);
    assert_ne!(bad.commitment(), owner.commitment());
    let mut ch = bound_ch(&bad, &mus);
    let err = prove_in_bound_session(&source, &bad, &mut ch).unwrap_err();
    assert_eq!(err, Error::WitnessShape);

    let mut ch = bound_ch(&bad, &mus);
    bind(&mut ch, profile, &bad, &mus, Inputs::BoundBySession);
    let instance = instance_point(&mut ch, profile);
    let (permutation, claims) = chain::prove_chain(&mut ch, source.witness(), &instance).unwrap();
    let queries = build_queries(&claims, &mus).unwrap();
    let points: Vec<_> = queries.iter().map(|q| q.outer.as_slice()).collect();
    let folded = source.fold(&points).unwrap();
    assert_ne!(folded[0][tail_bit], F::ZERO);
    let guarded = reduce::prove(&queries, &folded, &mut ch.clone());
    assert_eq!(guarded.err(), Some(Error::SourceValueMismatch));
    let (reduction, _) = reduce::prove_unguarded(&queries, &folded, &mut ch).unwrap();
    let proof = HashProof {
        permutation,
        reduction,
    };
    assert_ne!(proof, honest);
    let mut ch = bound_ch(&bad, &mus);
    let res = verify_in_bound_session(&profile, &bad, &mus, &proof, &mut ch);
    assert_eq!(res.err(), Some(Error::SourceValueMismatch));

    // 2. Also check the exact first unused tail bit `SELECTED.useful_bits()`.
    source.flip_word(tail_word);
    assert!(!source.bit(0, tail_bit));
    let mut ch = bound_ch(&owner, &mus);
    bind(&mut ch, profile, &owner, &mus, Inputs::BoundBySession);
    let instance = instance_point(&mut ch, profile);
    let (permutation, claims) = chain::prove_chain(&mut ch, source.witness(), &instance).unwrap();
    let queries = build_queries(&claims, &mus).unwrap();
    let points: Vec<_> = queries.iter().map(|q| q.outer.as_slice()).collect();
    let mut folded = source.fold(&points).unwrap();
    assert_eq!(folded[0][useful], F::ZERO);
    folded[0][useful] = F::ONE;
    let guarded = reduce::prove(&queries, &folded, &mut ch.clone());
    assert_eq!(guarded.err(), Some(Error::SourceValueMismatch));
    let (reduction, _) = reduce::prove_unguarded(&queries, &folded, &mut ch).unwrap();
    let proof = HashProof {
        permutation,
        reduction,
    };
    assert_ne!(proof, honest);
    let mut ch = bound_ch(&owner, &mus);
    let res = verify_in_bound_session(&profile, &owner, &mus, &proof, &mut ch);
    assert_eq!(res.err(), Some(Error::SourceValueMismatch));
}
