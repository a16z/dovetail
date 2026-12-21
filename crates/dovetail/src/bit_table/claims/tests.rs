use super::*;
use crate::bit_table::layout::mldsa44::LAYOUT_ROUNDS_12;
use crate::params::{MlDsa65, MlDsa87};
use dovetail_bit_test::simd_contract;
use dovetail_proof::field::Fp;

pub(in crate::bit_table) fn scatter_for_support_test<P: ParamSet>(
    points: &LinearPoints,
    layout: &TableLayout<P>,
    claim: usize,
) -> [Vec<Ext2>; 3] {
    let mut beta = P::linear_array(Ext2::zero());
    beta.as_mut()[claim] = Ext2::one();
    build_group_slice_weights(layout, points, beta.as_ref())
}

fn sample_ext2(seed: u64) -> Ext2 {
    let a = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_9abc_def0;
    let b = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0xfedc_ba98_7654_3210;
    Ext2::new(
        Fp::from_u64(a % (u64::MAX - 58)),
        Fp::from_u64(b % (u64::MAX - 58)),
    )
}

fn sample_points<P: ParamSet>(layout: &TableLayout<P>, log_records: usize) -> LinearPoints {
    let bridge_vars =
        BRIDGE_FIRST_BITS + (log_records - BRIDGE_LOW_RECORD_BITS) + layout.h_cube_slice_bits;
    let (module_bits, slot_bits) = crate::bit_table::test_layout::point_widths::<P>();
    LinearPoints {
        r_i: (0..COEFF_BITS)
            .map(|i| sample_ext2(10 + i as u64))
            .collect(),
        r_j: (0..module_bits)
            .map(|i| sample_ext2(30 + i as u64))
            .collect(),
        r_t: (0..log_records)
            .map(|i| sample_ext2(50 + i as u64))
            .collect(),
        r_s_tau: (0..slot_bits).map(|i| sample_ext2(90 + i as u64)).collect(),
        r_s_t: (0..log_records)
            .map(|i| sample_ext2(120 + i as u64))
            .collect(),
        rho: (0..log_records)
            .map(|i| sample_ext2(160 + i as u64))
            .collect(),
        rho_r: std::array::from_fn(|i| sample_ext2(200 + i as u64)),
        r_e: (0..SIGN_INDEX_BITS)
            .map(|i| sample_ext2(220 + i as u64))
            .collect(),
        r_h: (0..bridge_vars)
            .map(|i| {
                let lo = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let hi = (i as u64 + 7).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                Gf128::new(lo, hi)
            })
            .collect(),
        xi: sample_ext2(300),
    }
}
fn boolean_bits(value: usize, width: usize) -> Vec<Ext2> {
    (0..width)
        .rev()
        .map(|bit| Ext2::from_u64(((value >> bit) & 1) as u64))
        .collect()
}
/// The masked F8 weight at a cell of the two slices of the late group is
/// zero; at a cell of a hash slice it is the bridge weight of that cell.
#[test]
fn masked_bridge_weight_is_zero_on_the_late_slices() {
    check_bridge(&LAYOUT_ROUNDS_12, 128);
    check_bridge(&MlDsa65::LAYOUT, 256);
    check_bridge(&MlDsa87::LAYOUT, 256);
}

fn check_bridge<P: ParamSet>(layout: &TableLayout<P>, third_table_slices: usize) {
    let log_records = 6_usize;
    let points = sample_points(layout, log_records);
    let mut beta = P::linear_array(Ext2::zero());
    beta.as_mut()[P::F8_INDEX] = Ext2::from_u64(1);
    let weight_at = |slice: usize, t: usize, i: usize| {
        let mut point = boolean_bits(slice, layout.slice_bits);
        point.extend(boolean_bits(t, log_records));
        point.extend(boolean_bits(i, COEFF_BITS));
        eval_linear_weight_at_point_h_masked(layout, log_records, &points, &beta, &point).unwrap()
    };
    for slice in [layout.v_slice, layout.v_res_slice()] {
        for (t, i) in [(0, 0), (3, 5), (63, 255)] {
            assert_eq!(weight_at(slice, t, i), Ext2::zero(), "slice {slice}");
        }
    }
    let shape = LinearPoints::bridge_shape(layout, log_records).unwrap();
    let bridge = BridgeWeight::new(shape, &points.r_h, points.xi)
        .unwrap_or_else(|e| panic!("bridge weight: {e}"));
    let mut nonzero = 0_usize;
    for (slice, t, i) in [(0, 0, 0), (5, 3, 5), (layout.h_slices - 1, 63, 255)] {
        let index = (((slice << log_records) | t) << COEFF_BITS) | i;
        let weight = weight_at(slice, t, i);
        assert_eq!(weight, bridge.at(index), "slice {slice}");
        nonzero += usize::from(weight != Ext2::zero());
    }
    assert!(nonzero > 0);

    // Between the last hash slice and the end of the bridge's third table
    // the bridge weight itself is not zero: there the mask is what makes
    // the F8 weight zero, and the weight without the mask is the bridge's.
    assert!(layout.h_slices < third_table_slices - 1);
    let mut unmasked_nonzero = 0_usize;
    for slice in [layout.h_slices, third_table_slices - 1] {
        for (t, i) in [(0, 0), (3, 5), (63, 255)] {
            assert_eq!(weight_at(slice, t, i), Ext2::zero(), "slice {slice}");
            let mut point = boolean_bits(slice, layout.slice_bits);
            point.extend(boolean_bits(t, log_records));
            point.extend(boolean_bits(i, COEFF_BITS));
            let unmasked =
                eval_linear_weight_at_point(layout, log_records, &points, &beta, &point).unwrap();
            let index = (((slice << log_records) | t) << COEFF_BITS) | i;
            assert_eq!(unmasked, bridge.at(index), "slice {slice}");
            unmasked_nonzero += usize::from(unmasked != Ext2::zero());
        }
    }
    assert!(unmasked_nonzero > 0);
}

#[test]
fn fused_slice_summaries_match_separate_portable_and_require_all_live_bridge_slices() {
    check_summaries(&LAYOUT_ROUNDS_12);
    check_summaries(&MlDsa65::LAYOUT);
    check_summaries(&MlDsa87::LAYOUT);
}

fn check_summaries<P: ParamSet>(layout: &TableLayout<P>) {
    let records = 64_usize;
    let log_records = records.ilog2() as usize;
    let slice_words = records * simd_contract::SLICE_RECORD_WORDS;
    let mut words = vec![0_u64; layout.cube_slices * slice_words];
    for s in 0..layout.live_slices {
        for w in 0..slice_words {
            words[s * slice_words + w] = ((s as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                ^ ((w as u64 + 3).wrapping_mul(0xbf58_476d_1ce4_e5b9));
        }
    }
    let points = sample_points(layout, log_records);
    let mut beta = P::linear_array(Ext2::zero());
    for (i, entry) in beta.as_mut().iter_mut().enumerate() {
        *entry = sample_ext2(400 + i as u64);
    }
    dovetail_prover::linear::test_support::check_summaries(layout, records, &words, &points, &beta);
}
