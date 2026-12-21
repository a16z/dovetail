use super::*;
use crate::params::{MlDsa44, MlDsa65, MlDsa87};
use dovetail_proof::transcript::{new_verifier_channel, BinaryChannel};
use dovetail_protocol::hash::bridge_shape_for;
use dovetail_protocol::hash::channel::{
    hash_draw_site, scheduled_draws, HashSites, HASH_FIELD_LABEL, HASH_TAG_LABEL,
    PENDING_FIELDS_CAP,
};

#[test]
fn hash_and_lift_event_labels_match_literal_bytes() {
    assert_eq!(HASH_FIELD_LABEL, b"dovetail/mldsa/hash/field/v1");
    assert_eq!(HASH_TAG_LABEL, b"dovetail/mldsa/hash/label/v1");
    assert_eq!(BINARY_CLAIMS_LABEL, b"dovetail/mldsa/binary-claims/v1");
    assert_eq!(
        LIFT_WIDTHS_LABEL,
        b"dovetail/mldsa/binary-to-prime/widths/v1"
    );
}

#[test]
fn hash_challenger_uses_the_proof_sets_schedule_and_dense_label() {
    fn check<P: HashVerifier>(label: &[u8]) {
        let (profile, _) = P::bind(256, vec![1]).unwrap();
        let mut channel = new_verifier_channel(b"hash-schedule", &[], &[]).unwrap();
        let ch = ChannelChallenger::new::<P>(&mut channel, profile).unwrap();
        assert_eq!(ch.dense_label(), label);
        assert_eq!(ch.adapter_limits(), scheduled_draws::<P>(8));
    }

    check::<MlDsa44>(b"dovetail/mldsa44/dense-source-reductions/v1");
    check::<MlDsa65>(b"dovetail/mldsa65/dense-source-reductions/v1");
    check::<MlDsa87>(b"dovetail/mldsa87/dense-source-reductions/v1");
}

#[test]
fn hash_draw_reservations_refuse_early_late_and_incomplete_phases() {
    let label = MlDsa44::DENSE_LABEL;
    for (prefix, dense) in [(0, 1), (2, 1), (1, 0), (1, 2)] {
        let mut channel = new_verifier_channel(b"hash-quota", &[], &[]).unwrap();
        let mut ch = ChannelChallenger::reserved(&mut channel, [1, 1], [1, 1], label).unwrap();
        for _ in 0..prefix {
            ch.sample();
        }
        ch.observe_label(label);
        for _ in 0..dense {
            ch.sample();
        }
        assert_eq!(ch.finish(true), Err(AkitaError::InvalidProof));
    }
    let mut channel = new_verifier_channel(b"hash-sites", &[], &[]).unwrap();
    let mut sites = HashSites {
        consumed: 0,
        end: 1,
        total: 2,
    };
    assert_eq!(sites.draw(&mut channel, 1), Err(AkitaError::InvalidProof));
    assert_eq!(sites.consumed, 0);
}

#[cfg(feature = "test-hooks")]
#[test]
fn worked_reservations_fail_before_the_label_or_nonce() {
    fn check<P: HashVerifier>() {
        // Exercise each worked reservation failure before the label or nonce.
        for &records in P::installed_record_counts() {
            let (profile, _) = P::bind(records, vec![1]).unwrap();
            let [end, _] = P::draw_counts(profile);
            for (consumed, ordinal) in [(0, 1), (end, end)] {
                let (result, events) = dovetail_proof::work::census::observe(|| {
                    let mut ch = new_verifier_channel(b"hash-sites", &[], &[]).unwrap();
                    let mut quota = ChannelChallenger::new::<P>(&mut ch, profile)
                        .unwrap()
                        .sites();
                    quota.consumed = consumed;
                    quota.draw_worked(&mut ch, ordinal, 1)
                });
                assert_eq!(result, Err(AkitaError::InvalidProof));
                assert_eq!(events.len(), 0);
            }
        }
    }
    check::<MlDsa44>();
    check::<MlDsa65>();
    check::<MlDsa87>();
}

#[test]
fn bridge_widths_payload_known_answers() {
    fn check<P: ParamSet>(third: u32) {
        for log_records in 8_usize..=16 {
            let second = u32::try_from(log_records - 6).unwrap();
            let mut expected = Vec::new();
            for width in [14_u32, second, third] {
                expected.extend_from_slice(&width.to_le_bytes());
            }
            assert_eq!(
                bridge_widths_payload(bridge_shape_for::<P>(log_records).unwrap()).as_slice(),
                expected.as_slice(),
                "records 2^{log_records}"
            );
        }
    }
    check::<MlDsa44>(7);
    check::<MlDsa65>(8);
    check::<MlDsa87>(8);
}

/// At all installed sizes, the bridge event absorbs the same widths
/// used to build the F8 weight in the batched sum-check.
#[test]
fn absorbed_bridge_shape_matches_f8_weight() {
    use crate::bit_table::claims::LinearPoints;

    fn check<P: ParamSet>() {
        for log_records in 8_usize..=16 {
            assert_eq!(
                bridge_shape_for::<P>(log_records).unwrap().widths(),
                LinearPoints::bridge_shape(&P::LAYOUT, log_records)
                    .unwrap()
                    .widths(),
                "records 2^{log_records}"
            );
        }
    }

    check::<MlDsa44>();
    check::<MlDsa65>();
    check::<MlDsa87>();
}

#[test]
fn bridge_coordinates_match_each_table_layout() {
    use crate::bit_table::claims::LinearPoints;

    fn check<P: ParamSet>() {
        let layout = P::LAYOUT;
        assert!(bridge_shape_for::<P>(5).is_err());
        for log_records in 6..=16 {
            assert_eq!(
                bridge_shape_for::<P>(log_records).unwrap().widths(),
                LinearPoints::bridge_shape(&layout, log_records)
                    .unwrap()
                    .widths()
            );
            let record_start = COEFF_BITS + layout.h_cube_slice_bits;
            let point: Vec<_> = (0..record_start + log_records)
                .map(|i| Gf128::new(i as u64, 0))
                .collect();
            let table = permute_hash_point_to_table::<P>(&point, log_records);
            let (coeff, rest) = table.split_at(COEFF_BITS);
            let (records, slices) = rest.split_at(log_records);
            assert_eq!(coeff, &point[..COEFF_BITS]);
            assert_eq!(records, &point[record_start..]);
            assert_eq!(slices, &point[COEFF_BITS..record_start]);
        }
    }

    check::<MlDsa44>();
    check::<MlDsa65>();
    check::<MlDsa87>();
}

#[test]
fn binary_claim_batch_takes_the_selected_number_of_hash_claims() {
    // Each hash module owns its concrete claim constructors.
    macro_rules! check {
        ($set:ident, $module:ident, $count:literal) => {{
            use dovetail_hash::$module::claims::{
                BinaryClaimSet, BitWeights128, ClaimId, PackedBitEvaluation, PackedWordPoint,
                MAX_CLAIMS,
            };

            let (profile, owner) = $set::bind(256, vec![1_u8; 32]).unwrap();
            let total_vars = profile.log_bits();
            let low: Vec<Gf128> = (0..7).map(|i| Gf128::new(3 + i, 11)).collect();
            let claim = |index: usize| {
                let word: Vec<Gf128> = (0..total_vars - SHARED_BIT_VARS)
                    .map(|j| Gf128::new(5 + j as u64, 7 + index as u64))
                    .collect();
                PackedBitEvaluation::new(
                    ClaimId::ordered()[index % MAX_CLAIMS],
                    PackedWordPoint::new(owner.shape(), word).unwrap(),
                    BitWeights128::from_low_point(&low).unwrap(),
                    Gf128::ONE,
                )
            };
            assert_eq!(MAX_CLAIMS, $count);
            let ordered = (0..MAX_CLAIMS).map(claim).collect();
            let full = BinaryClaimSet::new(owner.clone(), ordered).unwrap();
            let (shared, items) = $set::extract(&full, profile).unwrap();
            assert_eq!(shared, low);
            assert_eq!(items.len(), MAX_CLAIMS);
            for (item, original) in items.iter().zip(full.claims()) {
                assert_eq!(item.0, original.point().coordinates());
                assert_eq!(item.1, original.value());
            }
            let mut other_low = low.clone();
            other_low[0] += Gf128::ONE;
            let mut mixed = full.claims().to_vec();
            let last = mixed.last_mut().unwrap();
            *last = PackedBitEvaluation::new(
                last.id(),
                last.point().clone(),
                BitWeights128::from_low_point(&other_low).unwrap(),
                last.value(),
            );
            let mixed = BinaryClaimSet::new(owner.clone(), mixed).unwrap();
            assert_eq!(
                $set::extract(&mixed, profile),
                Err(AkitaError::InvalidProof)
            );
            let mut swapped = full.claims().to_vec();
            swapped.swap(1, MAX_CLAIMS - 2);
            let wrong = BinaryClaimSet::new(owner.clone(), swapped).unwrap();
            assert_eq!(
                $set::extract(&wrong, profile),
                Err(AkitaError::InvalidProof)
            );
            for missing in [0, 3, MAX_CLAIMS - 1] {
                let short = BinaryClaimSet::new(
                    owner.clone(),
                    (0..MAX_CLAIMS)
                        .filter(|&i| i != missing)
                        .map(claim)
                        .collect(),
                )
                .unwrap();
                assert_eq!(
                    $set::extract(&short, profile).map(|_| ()),
                    Err(AkitaError::InvalidProof),
                    "missing claim {missing}"
                );
            }
            // One extra claim already exceeds the selected set bound.
            assert!(
                BinaryClaimSet::new(owner.clone(), (0..=MAX_CLAIMS).map(claim).collect()).is_err()
            );
        }};
    }
    check!(MlDsa44, mldsa44, 8);
    check!(MlDsa65, mldsa65, 8);
    check!(MlDsa87, mldsa87, 10);
}

#[test]
fn channel_challenger_streaming_flush_matches_single_run() {
    let count = (PENDING_FIELDS_CAP / 16) * 3 + 37;
    let values: Vec<Gf128> = (0..count)
        .map(|i| {
            let n = u64::try_from(i).unwrap();
            Gf128::new(n.wrapping_mul(0x9e37_79b9) + 1, n ^ 0x55)
        })
        .collect();

    let mut single_ch = new_verifier_channel(b"stream-test", b"", &[]).unwrap();
    absorb_event(&mut single_ch, HASH_TAG_LABEL, b"head").unwrap();
    let mut flat = Vec::with_capacity(values.len() * 16);
    for &v in &values {
        flat.extend_from_slice(&v.to_le_bytes());
    }
    single_ch
        .absorb_events(HASH_FIELD_LABEL, &flat, 16)
        .unwrap();
    let single_draw = challenge_binary(&mut single_ch, hash_draw_site(0)).unwrap();

    let label = MlDsa44::DENSE_LABEL;
    let mut streamed_ch = new_verifier_channel(b"stream-test", b"", &[]).unwrap();
    let streamed_draw = {
        let mut ch =
            ChannelChallenger::reserved(&mut streamed_ch, [1, 23], [1, 23], label).unwrap();
        ch.observe_label(b"head");
        for &v in &values[..count / 2] {
            ch.observe(v);
        }
        ch.observe_slice(&values[count / 2..]);
        let d = ch.sample();
        ch.observe_label(label);
        for _ in 0..23 {
            ch.sample();
        }
        ch.finish(true).unwrap();
        d
    };

    assert_eq!(streamed_draw, single_draw);
}
