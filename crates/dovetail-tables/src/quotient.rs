//! Integer bounds for the ML-DSA module congruence.
use crate::batch_layout::RING;
use dovetail_mldsa::{params::Q, ParameterSet, Params};
mod bounds;
pub use bounds::{max_prover_cell_bound, quotient_bounds, QuotientBounds};
const HALF: u32 = (Q - 1) / 2;
/// Target strict upper bound `2^62` for 64-bit prover integer sums.
const PROVER_SUM_LIMIT: u128 = 1_u128 << 62;
/// Reference cell bound for ML-DSA-44.
pub(crate) const INSTALLED_CELL_BOUND: u64 = 1_u64 << 28;

const _: () = {
    use dovetail_commitment::mldsa::aggregate::range_bits::{
        QUOTIENT_BITS, QUOTIENT_DIGITS, QUOTIENT_DIGIT_BASE, QUOTIENT_SHIFT_SUM,
    };
    assert!(QUOTIENT_DIGITS == 12 && QUOTIENT_DIGIT_BASE == 8 && QUOTIENT_BITS == 3);
    assert!(QUOTIENT_SHIFT_SUM == 4 * ((1_u64 << (3 * QUOTIENT_DIGITS)) - 1) / 7);
    assert!(max_prover_cell_bound(ParameterSet::MlDsa44) == INSTALLED_CELL_BOUND);
    assert!(max_prover_cell_bound(ParameterSet::MlDsa65) == INSTALLED_CELL_BOUND >> 1);
    assert!(max_prover_cell_bound(ParameterSet::MlDsa87) == INSTALLED_CELL_BOUND >> 1);
    let bounds44 = quotient_bounds(ParameterSet::MlDsa44);
    assert!(bounds44.padded_row_sum_max() == bounds44.row_sum_max_ternary());
    // Kept though it follows from the line above (equal row sums give equal quotients and
    // equal widths): with the `== 34` below it is the only compile-time pin of the live-cell
    // function `quotient_signed_bits`, whose body the line above does not read.
    assert!(bounds44.padded_quotient_signed_bits() == bounds44.quotient_signed_bits());
    assert!(quotient_bounds(ParameterSet::MlDsa44).padded_quotient_signed_bits() == 34);
    assert!(quotient_bounds(ParameterSet::MlDsa65).padded_quotient_signed_bits() == 35);
    assert!(quotient_bounds(ParameterSet::MlDsa87).padded_quotient_signed_bits() == 35);
    let mut i = 0;
    while i < ParameterSet::ALL.len() {
        let set = ParameterSet::ALL[i];
        let bounds = quotient_bounds(set);
        let max_bound = max_prover_cell_bound(set);
        let padded_bits = bounds.padded_quotient_signed_bits();
        assert!(bounds.balanced_base8_digits() == QUOTIENT_DIGITS);
        assert!(bounds.fits_existing_digit_layout());
        assert!(bounds.no_wrap_bound_for_digits(QUOTIENT_DIGITS) < crate::relation::P64 / 2);
        assert!(bounds.padded_row_sum_max() >= bounds.row_sum_max_ternary());
        // Width convention: a signed width `w` holds `[-2^(w - 1), 2^(w - 1) - 1]`, and
        // `[-b, b]` lies in it exactly when `b < 2^(w - 1)`. The second line below is that
        // inequality for `b = padded_quotient_max` (the width is enough); the first says that
        // `w - 1` is not enough. They are statements on that bound, and say nothing of `V`
        // beyond the premise of the bound.
        assert!(bounds.padded_quotient_max() >= (1_u128 << (padded_bits - 2)));
        assert!(bounds.padded_quotient_max() < (1_u128 << (padded_bits - 1)));
        assert!(bounds.padded_balanced_base8_digits() == QUOTIENT_DIGITS);
        assert!(bounds.padded_no_wrap_bound_for_digits(QUOTIENT_DIGITS) < crate::relation::P64 / 2);
        assert!(bounds.prover_pair_diff_max(INSTALLED_CELL_BOUND) < i64::MAX as u128);
        assert!(bounds.prover_max_sum(INSTALLED_CELL_BOUND) < i64::MAX as u128);
        assert!(max_bound.is_power_of_two());
        assert!(bounds.prover_max_sum(max_bound) < PROVER_SUM_LIMIT);
        assert!(bounds.prover_max_sum(max_bound << 1) >= PROVER_SUM_LIMIT);
        i += 1;
    }
};

#[cfg(test)]
mod quotient_bound_tests;

#[cfg(test)]
use dovetail_proof::field::Ext2;

/// Variable part of the signed `UseHint` lift, in field arithmetic.
#[cfg(test)]
pub(crate) fn lifted(params: &Params, [high, sign, low, step, wrap]: [Ext2; 5]) -> Ext2 {
    use jolt_field::Ring;
    let gamma2 = Ext2::from_u64(u64::from(params.gamma2()));
    (gamma2 + gamma2) * (high - step) + gamma2 * sign + low - wrap
}
