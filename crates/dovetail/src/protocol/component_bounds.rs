//! Parameters used in the three component arguments in section 7.
use super::native_sumcheck::WIDE_FOLD_LOG;
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
use dovetail_bit_test::engine::{Parameters, GROUPS, OUTPUTS, WIDTHS};
use dovetail_mldsa::ParameterSet;
use dovetail_mldsa_arith::quotient_native::draw_blocks;
use dovetail_proof::work::WorkClass;

#[test]
fn dovetail_component_bounds() {
    check_component_bounds::<MlDsa44>();
    check_component_bounds::<MlDsa65>();
    check_component_bounds::<MlDsa87>();
}

fn check_component_bounds<P: ParamSet>() {
    let (live, cell_bits, requests, first_v, linear) = match P::SET {
        ParameterSet::MlDsa44 => (1024, 10, 27, 282, 52),
        ParameterSet::MlDsa65 => (1536, 11, 39, 382, 50),
        ParameterSet::MlDsa87 => (2048, 11, 51, 498, 50),
    };
    assert_eq!(P::LIVE_ROW_CELLS, live);
    assert_eq!(P::CELL_VARIABLES, cell_bits);
    assert_eq!(P::QUOTIENT_SLICE, first_v);
    assert_eq!(P::CUBE_SLICES, 512);
    assert_eq!(WIDE_FOLD_LOG, 2);
    assert_eq!(WorkClass::NativeRound.bits(), 2);
    assert_eq!(P::TOTAL_CLAIMS, linear + 160);
    assert_eq!((GROUPS, WIDTHS, OUTPUTS), (4, [43, 43, 43, 43, 40], 160));
    assert_eq!(WorkClass::ProjectionSeed.bits(), 1);
    assert_eq!(WorkClass::BitTestWeight.bits(), 1);
    assert_eq!(WorkClass::ArithmeticAndBitTestRound.bits(), 3);

    let thresholds = [
        (256_usize, 1_098_573_558_509_u128),
        (512, 2_197_147_117_018),
        (1_024, 4_394_294_234_036),
        (2_048, 8_788_588_468_071),
        (4_096, 17_577_176_936_142),
        (8_192, 35_154_353_872_283),
        (16_384, 70_308_707_744_565),
        (32_768, 140_617_415_489_129),
        (65_536, 281_234_830_978_258),
    ];
    assert_eq!(
        P::installed_record_counts(),
        thresholds.map(|(records, _)| records)
    );
    for (records, threshold) in thresholds {
        let b = records.ilog2() as usize;
        assert_eq!(draw_blocks(live + b - WIDE_FOLD_LOG), requests);
        let params = Parameters::new(b + 17).unwrap();
        let q0 = ((params.cap + 1) << 45).div_ceil(114_569_963_854_888_960);
        assert_eq!(q0, threshold);
        // A nonzero integer defect below 2 Q₀ must stay nonzero in the field.
        // Check the actual inequality as well as the table's size bounds.
        let p = u128::from(dovetail_bit_test::field::MODULUS);
        assert!(2 * q0 < p);
        assert!((1_u128 << params.log_n) * q0 < (p - q0).pow(2));
        assert!(q0 < 1 << if records <= 32_768 { 47 } else { 48 });
    }
}
