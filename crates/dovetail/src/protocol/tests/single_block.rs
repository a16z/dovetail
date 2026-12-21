use super::*;

/// The key vectors of this test are built for the square shape of ML-DSA-44
/// (`SharedVectors::new` on the whole equality table); the other sets build
/// theirs in `prepared_key_vectors`, which the tests of the native stage cover.
#[test]
fn verifier_fused_dot_pass_matches_key_sums() {
    use dovetail_mldsa::hoisted::ExpandedVerifyingKey;
    use dovetail_mldsa_arith::{
        extension::{equality_table, Ext6},
        perkey::SharedVectors,
        quotient_native::KeySums,
    };
    use dovetail_proof::transcript::new_prover_channel;
    use dovetail_tables::{profile::LaneProfile, public::RecordKeys};

    let (statement, _) = generate_real_batch(256, 9);
    let lane = LaneProfile::new(P::SET, 256).expect("lane");
    let key_slices: Vec<&[u8]> = statement
        .records()
        .iter()
        .map(|r| r.public_key().as_slice())
        .collect();
    let keys = RecordKeys::for_verifier(lane, &key_slices).expect("admit keys");
    let mut ch = new_prover_channel(b"dovetail/test/dot-pass/v1", &[]).expect("ch");
    let draws = draw_native_for::<P, _>(256, &mut *ch).expect("native draws");

    let r_low: Vec<Ext6> = (0..10)
        .map(|i| Ext6::from_base((i as u32) * 17 + 5))
        .collect();
    let low = equality_table(&r_low);
    let shared = SharedVectors::new(P::SET, &draws.lambda, &low);

    let eq_rho_tail = equality_table(&draws.rho_tail);
    let lag = native::lagrange_grid(Ext6::from_base(42));
    let mut scales = vec![Ext6::ZERO; keys.distinct().len()];
    for (rec, &owner) in keys.records().iter().enumerate() {
        let sc = eq_rho_tail[rec / native::WIDE_FOLD] * lag[rec % native::WIDE_FOLD];
        scales[owner] = scales[owner] + sc;
    }

    let pks: Vec<&[u8]> = keys
        .distinct()
        .iter()
        .map(|k| match *k {
            dovetail_tables::public::RecordKey::Own(b) => b,
            _ => unreachable!("verifier keys are Own"),
        })
        .collect();
    let mut dots = vec![[Ext6::ZERO; 2]; pks.len()];
    shared.eval_keys_batch(&pks, &mut dots).expect("eval batch");

    let mut dot_wz = Ext6::ZERO;
    let mut dot_wc = Ext6::ZERO;
    let mut sums = KeySums::new(P::SET);
    for ((&pk, &sc), &[dz, dc]) in pks.iter().zip(&scales).zip(&dots) {
        dot_wz = dot_wz + sc * dz;
        dot_wc = dot_wc + sc * dc;
        let exp = ExpandedVerifyingKey::new(P::SET, pk).expect("expand");
        sums.add(exp.transformed_key(), sc).expect("add");
    }
    assert_eq!([dot_wz, dot_wc], sums.openings(&draws.lambda, &low));
}
