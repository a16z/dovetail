use super::*;
use crate::bit_table::claims::{
    eq_table_lsb, eval_linear_weight_at_point, eval_linear_weight_at_point_h_masked,
    split_binding_point,
};
use dovetail_mldsa::params::Q;
use dovetail_mldsa_arith::{
    extension::NON_RESIDUE,
    quotient_bridge::{centred, factor_lifts},
};
use dovetail_proof::{binary_to_prime_lift::Weight as BridgeWeight, field::Gf128};
use jolt_field::One;

// Keep the test entry points here so exact test selectors stay stable.
#[cfg(feature = "prover")]
mod replay;
mod verifier_residue;

#[cfg(feature = "prover")]
use replay::check_two_byte_seed;
#[cfg(feature = "parallel-verifier")]
use verifier_residue::check_parallel_weight;
use verifier_residue::{check_diagonal_form, check_wide_fold};

#[test]
fn linear_claims_follow_family_order_for_each_set() {
    fn check<P: ParamSet, const H: usize>(omega: u64) {
        // Number leaves in family order without consulting the offset constants.
        let mut next = (1_u64..).map(Ext2::from_u64);
        let mut leaf = |_| next.next().unwrap();
        let arithmetic = ArithmeticStageOutput::<H> {
            rho: vec![],
            rho_r: [Ext2::zero(); DEGREE],
            tau_f7: Ext2::from_u64(101),
            s_c: Ext2::zero(),
            r_i: vec![],
            r_j: vec![],
            r_t: vec![],
            f1_leaves: core::array::from_fn(&mut leaf),
            f2_leaves: core::array::from_fn(&mut leaf),
        };
        let sampler = SamplerStageOutput {
            r_a: vec![],
            r_t: vec![],
            r_s_tau: vec![],
            r_s_t: vec![],
            r_e: vec![],
            f3_leaves: core::array::from_fn(&mut leaf),
            f4_leaves: core::array::from_fn(&mut leaf),
            f5_target: leaf(0),
        };
        let bridge = BridgeResult {
            r_h_table: vec![],
            xi: Ext2::zero(),
            f8_target: Ext2::from_u64(102),
        };
        let (_, targets) = linear_claims_for::<P, H>(arithmetic, sampler, bridge);
        let expected = (1..=5 + H as u64 + 23 + 8 + 1).chain([omega, 101, 102]);
        assert!(targets
            .as_ref()
            .iter()
            .copied()
            .eq(expected.map(Ext2::from_u64)));
    }

    check::<MlDsa44, 6>(80);
    check::<MlDsa65, 4>(55);
    check::<MlDsa87, 4>(75);
}

#[test]
fn projection_nonce_out_of_range_and_noncanonical_are_refused() {
    use dovetail_proof::transcript::new_verifier_channel;
    let domain = b"projection-work";
    let sites = [0, 1].map(|i| (bit_test_site(0, i), DRAW_KIND_EXTENSION));
    // Both values must pass the hash test with the same prefix.
    for tag in 0..=255_u8 {
        let prefix = [tag];
        let mut zero = new_verifier_channel(domain, &prefix, &[0]).unwrap();
        let mut high = new_verifier_channel(domain, &prefix, &[0x80, 2]).unwrap();
        bind_draw_list(&mut high, sites).unwrap();
        if draw_seed(&mut zero).is_ok() && high.work(2).is_ok() {
            draw_seed_after_work(&mut high).unwrap();
            for proof in [[0x80, 2], [0x80, 0]] {
                let mut v = new_verifier_channel(domain, &prefix, &proof).unwrap();
                assert!(draw_seed(&mut v).is_err());
            }
            return;
        }
    }
    panic!("missing passing-work controls");
}

#[test]
fn factor_lifts_matches_each_wrapped_and_unwrapped_entry() {
    // Each column is multiplication by another power of x. Each
    // coefficient can wrap at most once in columns zero through five.
    for word in [1, (Q - 1) / 2, Q - 1] {
        for d in 0..DEGREE {
            let mut words = [0; DEGREE];
            words[d] = word;
            let lifts = factor_lifts(Ext6::new(words).unwrap());
            for (t, row) in lifts.iter().enumerate() {
                for (u, &entry) in row.iter().enumerate() {
                    let expected = if t >= u {
                        words[t - u]
                    } else {
                        let product = u64::from(words[DEGREE + t - u]) * u64::from(NON_RESIDUE);
                        u32::try_from(product % u64::from(Q)).unwrap()
                    };
                    assert_eq!(entry, centred(expected), "d={d}, t={t}, u={u}");
                }
            }
        }
    }
}

#[test]
fn masked_bridge_tables_fit_each_admitted_binding_point() {
    check_bridge_tables::<MlDsa44>();
    check_bridge_tables::<MlDsa65>();
    check_bridge_tables::<MlDsa87>();
}

fn check_bridge_tables<P: ParamSet>() {
    use crate::bit_table::claims::BRIDGE_LOW_RECORD_BITS;
    use dovetail_tables::profile::LaneProfile;

    let layout = &P::LAYOUT;
    for records in LaneProfile::BATCH_SIZES {
        let log_records = records.ilog2() as usize;
        let binding = vec![Ext2::zero(); layout.log_n(log_records)];
        let (slices, record, coeff) = split_binding_point(layout, log_records, &binding);
        let h_vars = coeff.len() + record.len() + layout.h_cube_slice_bits;
        let shape = LinearPoints::bridge_shape(layout, log_records).unwrap();
        let h_point = vec![Gf128::ZERO; h_vars];
        assert!(BridgeWeight::new(shape, &h_point[1..], Ext2::one()).is_err());
        let bridge = BridgeWeight::new(shape, &h_point, Ext2::one()).unwrap();
        let (low, high) = record.split_at(BRIDGE_LOW_RECORD_BITS);
        assert_eq!(bridge.first().len(), 1 << (coeff.len() + low.len()));
        assert_eq!(bridge.second().len(), 1 << high.len());
        assert_eq!(bridge.third().len(), 1 << layout.h_cube_slice_bits);
        assert!(bridge.third().len() >= layout.h_slices);
        assert!(slices.len() >= layout.h_cube_slice_bits);
    }
}

#[test]
fn residue_tie_diagonal_form_matches_factor_lifts_on_random_and_extremal_inputs() {
    check_diagonal_form::<MlDsa44>();
    check_diagonal_form::<MlDsa65>();
    check_diagonal_form::<MlDsa87>();
}

#[test]
fn wide_fold_residue_targets_and_weight_match_factor_lifts() {
    check_wide_fold::<MlDsa44>();
    check_wide_fold::<MlDsa65>();
    check_wide_fold::<MlDsa87>();
}

#[test]
fn single_pass_h_masked_linear_weight_matches_difference_reference() {
    check_masked_weight::<MlDsa44>();
    check_masked_weight::<MlDsa65>();
    check_masked_weight::<MlDsa87>();
}

fn check_masked_weight<P: ParamSet>() {
    let layout = &P::LAYOUT;
    let log_records = 8_usize;
    let log_n = layout.log_n(log_records);
    let mut rng = 0xfeed_face_cafe_beef_u64;
    fn next_ext2(rng: &mut u64) -> Ext2 {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let a = *rng;
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        Ext2::new(Fp::from_u64(a), Fp::from_u64(*rng))
    }
    fn next_gf(rng: &mut u64) -> Gf128 {
        let e = next_ext2(rng);
        Gf128::new(e.c0().to_canonical_u64(), e.c1().to_canonical_u64())
    }
    let points = LinearPoints {
        r_i: (0..8).map(|_| next_ext2(&mut rng)).collect(),
        r_j: (0..P::BLOCK_VARIABLES)
            .map(|_| next_ext2(&mut rng))
            .collect(),
        r_t: (0..log_records).map(|_| next_ext2(&mut rng)).collect(),
        r_s_tau: (0..P::SAMPLER_SLOT_BITS)
            .map(|_| next_ext2(&mut rng))
            .collect(),
        r_s_t: (0..log_records).map(|_| next_ext2(&mut rng)).collect(),
        rho: (0..log_records).map(|_| next_ext2(&mut rng)).collect(),
        rho_r: core::array::from_fn(|_| next_ext2(&mut rng)),
        r_e: (0..6).map(|_| next_ext2(&mut rng)).collect(),
        r_h: (0..P::HASH_RECORD_VARIABLES + log_records)
            .map(|_| next_gf(&mut rng))
            .collect(),
        xi: next_ext2(&mut rng),
    };
    let mut beta = P::linear_array(Ext2::zero());
    for slot in beta.as_mut() {
        *slot = next_ext2(&mut rng);
    }
    let binding_point: Vec<Ext2> = (0..log_n).map(|_| next_ext2(&mut rng)).collect();

    let actual =
        eval_linear_weight_at_point_h_masked(layout, log_records, &points, &beta, &binding_point)
            .unwrap();

    let mut short_point = points.clone();
    short_point.r_h.pop();
    assert!(eval_linear_weight_at_point_h_masked(
        layout,
        log_records,
        &short_point,
        &beta,
        &binding_point,
    )
    .is_err());

    // Reference: previous two-pass difference formula.
    let unmasked_total =
        eval_linear_weight_at_point(layout, log_records, &points, &beta, &binding_point).unwrap();
    let (r_slice, r_t, r_i) = split_binding_point(layout, log_records, &binding_point);
    let eq_slice = eq_table_lsb(&r_slice);
    let shape = LinearPoints::bridge_shape(layout, log_records).unwrap();
    let bridge = BridgeWeight::new(shape, &points.r_h, points.xi).unwrap();
    let mut point_h = Vec::with_capacity(8 + log_records + layout.h_cube_slice_bits);
    point_h.extend_from_slice(&r_i);
    point_h.extend_from_slice(&r_t);
    point_h.extend_from_slice(&r_slice[..layout.h_cube_slice_bits]);
    let unmasked_f8 = bridge
        .extension(&point_h, &r_slice[layout.h_cube_slice_bits..])
        .unwrap();
    let mut r_lo = Vec::with_capacity(14);
    r_lo.extend_from_slice(&r_i);
    r_lo.extend_from_slice(&r_t[..6]);
    let v1: Ext2 = eq_table_lsb(&r_lo)
        .iter()
        .zip(bridge.first())
        .map(|(&a, &b)| a * b)
        .sum();
    let v2: Ext2 = eq_table_lsb(&r_t[6..])
        .iter()
        .zip(bridge.second())
        .map(|(&a, &b)| a * b)
        .sum();
    let v3: Ext2 = eq_slice[..layout.h_slices]
        .iter()
        .zip(bridge.third().iter().take(layout.h_slices))
        .map(|(&a, &b)| a * b)
        .sum();
    let expected = unmasked_total + beta.as_ref()[P::F8_INDEX] * (v1 * v2 * v3 - unmasked_f8);
    assert_eq!(actual, expected);
}

#[cfg(feature = "parallel-verifier")]
#[test]
fn parallel_residue_tie_weight_matches_serial_at_4096_records() {
    check_parallel_weight::<MlDsa44>();
    check_parallel_weight::<MlDsa65>();
    check_parallel_weight::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn mixed_width_bit_test_offsets_track_two_byte_seed_nonce_and_mutation_targets() {
    // Direct mixed-width walk: 2-byte seed nonce, 1-byte + 2-byte weight
    //    nonces, and alternating 1-byte / 2-byte round nonces.
    let base = 17_usize;
    let synth_log_n = 4_usize;
    let mut synth = vec![0_u8; base];
    synth.extend_from_slice(&[0x80, 0x01]);
    let expected_proj = synth.len();
    synth.resize(expected_proj + OUTPUTS * 4, 0_u8);
    synth[expected_proj] = 0xAA;
    synth.push(0x05);
    synth.extend_from_slice(&[0x81, 0x01]);
    let expected_round0 = synth.len();
    for round in 0..synth_log_n {
        let start = synth.len();
        synth.resize(start + 32, 0_u8);
        if round == 0 {
            synth[start] = 0xBB;
        }
        if (round & 1) == 0 {
            synth.extend_from_slice(&[0x82, 0x01]);
        } else {
            synth.push(0x03);
        }
    }
    let expected_term = synth.len();
    synth.resize(expected_term + 32, 0_u8);
    synth[expected_term] = 0xCC;
    record_bit_test_offsets(base, &synth, synth_log_n);
    assert_eq!(
        last_bit_test_offsets(),
        [expected_proj, expected_round0, expected_term]
    );

    check_two_byte_seed::<MlDsa44, 5>();
    check_two_byte_seed::<MlDsa65, 6>();
    check_two_byte_seed::<MlDsa87, 6>();
}
