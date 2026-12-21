use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
use dovetail_mldsa::params::RING_DEGREE;
use dovetail_mldsa::ParameterSet;
use dovetail_mldsa_arith::quotient_bridge::{native_bounds_hold, record_cell_limits};

const RAW_LOW: u128 = (1 << 22) - 1;
const TILE_RECORDS: u128 = 256;

/// Conservative budget for sums of 32-bit limbs times small scalars.
/// The bound assumes the Solinas backend splits products at bit 64,
/// accumulates each half in a `u128` slot and accepts the full input
/// domain of both reductions.
const ASSUMED_SMALL_PRODUCT_LANE_MAX: u128 = u64::MAX as u128;

const fn limb_sum(terms: u128, scalar: u128) -> u128 {
    terms * (u32::MAX as u128) * scalar
}

const fn bias_limbs_fit(bias: u128, cells: u128, records: u128) -> bool {
    let scalar = 2 * bias;
    scalar <= i32::MAX as u128
        && limb_sum(cells, scalar) <= u64::MAX as u128
        && limb_sum(records, scalar) <= ASSUMED_SMALL_PRODUCT_LANE_MAX
}

const fn strict_bias_fits(shift: u128, bias: u128, cells: u128, records: u128) -> bool {
    bias > shift + 1 && 2 * bias < 1 << 20 && bias_limbs_fit(bias, cells, records)
}

const fn power_bias_fits(shift: u128, bias: u128, cells: u128, records: u128) -> bool {
    bias.is_power_of_two()
        && bias > shift + 1
        && 2 * bias <= 1 << 20
        && bias_limbs_fit(bias, cells, records)
}

const fn raw_y(gamma2: u128, mask: u128) -> u128 {
    (2 * mask + 1) * gamma2 + RAW_LOW
}

const fn raw_y_scalar_fits(scalar: u128) -> bool {
    scalar < 1 << 24
}

const fn raw_y_tile_fits(scalar: u128, records: u128) -> bool {
    limb_sum(records, scalar) <= ASSUMED_SMALL_PRODUCT_LANE_MAX
}

// A bound on every physical cell, even when the dead cells are charged.
const fn bounded_low_fits(cells: u128, low: u128) -> bool {
    limb_sum(cells, low) <= u64::MAX as u128
}

// Only live rows contribute to a committed-low sum.
const fn committed_low_fits(live: u128, gamma2: u128) -> bool {
    gamma2 > 0 && bounded_low_fits(live, gamma2 - 1)
}

const fn raw_low_chunk_fits(cells_between_reductions: u128) -> bool {
    bounded_low_fits(cells_between_reductions, RAW_LOW)
}

const fn malformed_low_fits(gamma2: i64, limit: i64) -> bool {
    // The triangle bounds every prefix. The two endpoints use the actual
    // asymmetric signed-byte range in the order of y_cell_residue.
    let allowance = 639 * gamma2 + 127;
    let min_corner = 2 * gamma2 * (-128 - 127) - 128 * gamma2 - limit - 127 + (1 - gamma2);
    let max_corner = 2 * gamma2 * (127 + 128) + 127 * gamma2 + limit + 128 + (1 - gamma2);
    limit == i32::MAX as i64 - allowance
        && min_corner >= i32::MIN as i64
        && max_corner <= i32::MAX as i64
}

const fn top_high_matches(modulus: u64, top: i64) -> bool {
    top >= 0 && top.unsigned_abs() + 1 == modulus
}

// All lower planes are binary. A positive last weight no greater than
// the next binary weight leaves no gap between the two intervals.
const fn shortened_range((planes, top, sum): (usize, u64, u64)) -> bool {
    let next = 1_u64 << (planes - 1);
    top > 0 && top <= next && sum == next - 1 + top
}

const fn weights(bits: &[u64]) -> (usize, u64, u64) {
    let mut sum = 0;
    let mut i = 0;
    while i < bits.len() {
        assert!(i + 1 == bits.len() || bits[i] == 1 << i);
        sum += bits[i];
        i += 1;
    }
    (bits.len(), bits[bits.len() - 1], sum)
}

const fn layout_fits(
    set: ParameterSet,
    shift: i64,
    gamma2: u64,
    planes: usize,
    response: (usize, u64, u64),
    low: (usize, u64, u64),
) -> bool {
    let (response_limit, lifted_limit) = record_cell_limits(set);
    let g = gamma2 as u128;
    let lift = 2 * g * (1 << planes) + g + low.2 as u128 + 1 + (g - 1);
    shift >= 0
        && shift.unsigned_abs() as u128 == response_limit
        && shortened_range(response)
        && response.2 as u128 == 2 * response_limit
        && shortened_range(low)
        && low.2 + 1 == gamma2
        && gamma2 == set.params().gamma2() as u64
        && lift <= lifted_limit
        && planes == set.params().w1_bits() as usize
}

const fn check_linear(shift: u128, gamma2: u128, mask: u128, cells: u128, live: u128) {
    let wide = mask == 15;
    let power = if wide { 1 << 19 } else { 1 << 18 };
    assert!(power_bias_fits(shift, power, cells, TILE_RECORDS));
    // Headroom is smallest at the left endpoint. Scalar and limb
    // consumption are largest at the right endpoint.
    assert!(strict_bias_fits(shift, shift + 2, cells, TILE_RECORDS));
    assert!(strict_bias_fits(shift, (1 << 19) - 1, cells, TILE_RECORDS));
    assert!(strict_bias_fits(shift, power, cells, TILE_RECORDS) != wide);

    let scalar = raw_y(gamma2, mask);
    assert!(raw_y_scalar_fits(scalar));
    assert!(raw_y_tile_fits(scalar, TILE_RECORDS));
    assert!(bounded_low_fits(cells, 1 << 21));
    assert!(committed_low_fits(live, gamma2));
    let word = dovetail_mldsa::params::Q as u128 - 1;
    assert!(bounded_low_fits(512, word) && !bounded_low_fits(513, word));
    assert!(raw_low_chunk_fits(1_024));
    assert!(!raw_low_chunk_fits(1_025));
    if wide {
        assert!(scalar == 12_312_831);
        assert!(raw_y_tile_fits(scalar, 348) && !raw_y_tile_fits(scalar, 349));
        assert!(!raw_y_scalar_fits(raw_y(gamma2, 63)));
        assert!(!raw_y_tile_fits(raw_y(gamma2, 63), TILE_RECORDS));
        let six_bit = raw_y(gamma2, 63);
        assert!(raw_y_tile_fits(six_bit, 114) && !raw_y_tile_fits(six_bit, 115));
        assert!(!bounded_low_fits(cells, (1 << 21) + 1));
        assert!(!bounded_low_fits(live, RAW_LOW));
    } else {
        assert!(bounded_low_fits(live, RAW_LOW));
    }
}

const fn check_shape(
    set: ParameterSet,
    [rows, columns, blocks]: [usize; 3],
    physical: usize,
    live: usize,
) {
    assert!(rows == set.params().k() && columns == set.params().l());
    assert!(blocks.is_power_of_two() && rows <= blocks && columns <= blocks);
    assert!(rows > blocks / 2 || columns > blocks / 2);
    assert!(physical == RING_DEGREE * blocks && live == RING_DEGREE * rows);
    assert!(native_bounds_hold(set, rows, columns));
}

const fn check_high(set: ParameterSet, planes: usize, mask: u8, modulus: u64, top: i64) {
    assert!(mask as u64 == (1_u64 << planes) - 1);
    assert!(modulus == set.params().high_bits_modulus() as u64);
    assert!(top_high_matches(modulus, top));
}

const _: () = {
    use ParameterSet::{MlDsa44, MlDsa65, MlDsa87};

    let sets = [
        (MlDsa44, [4, 4, 4], 130_993, 95_232, 6, 63, 44, 43),
        (MlDsa65, [6, 5, 8], 524_091, 261_888, 4, 15, 16, 15),
        (MlDsa87, [8, 7, 8], 524_167, 261_888, 4, 15, 16, 15),
    ];
    let response = [
        (18, 130_915, 261_986),
        (20, 523_895, 1_048_182),
        (20, 524_047, 1_048_334),
    ];
    let lows = [
        (17, 29_696, 95_231),
        (18, 130_816, 261_887),
        (18, 130_816, 261_887),
    ];
    let mut i = 0;
    while i < sets.len() {
        let (set, shape, shift, g, planes, mask, modulus, top) = sets[i];
        let cells = RING_DEGREE * shape[2];
        let live = RING_DEGREE * shape[0];
        check_shape(set, shape, cells, live);
        assert!(layout_fits(set, shift, g, planes, response[i], lows[i]));
        check_high(set, planes, mask, modulus, top);
        check_linear(
            shift.unsigned_abs() as u128,
            g as u128,
            mask as u128,
            cells as u128,
            live as u128,
        );
        let guard = [2_086_630_272, 1_980_137_088, 1_980_137_088][i];
        assert!(malformed_low_fits(g.cast_signed(), guard));
        i += 1;
    }
};

/// The arithmetic kernels shift signed responses into unsigned limbs.
pub(super) const fn record_bias(set: ParameterSet) -> u128 {
    match set {
        ParameterSet::MlDsa44 => 1 << 18,
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => 1 << 19,
    }
}

const fn check_layout<P: ParamSet>() {
    check_shape(
        P::SET,
        [P::K, P::L, P::BLOCKS],
        P::CELLS_PER_RECORD,
        P::LIVE_ROW_CELLS,
    );
    assert!(P::Z_BIT_WEIGHTS.len() == P::RESPONSE_PLANES);
    assert!(P::L_BIT_WEIGHTS.len() == P::LOW_PLANES);
    assert!(layout_fits(
        P::SET,
        P::Z_SHIFT,
        P::GAMMA2,
        P::HIGH_PLANES,
        weights(P::Z_BIT_WEIGHTS),
        weights(P::L_BIT_WEIGHTS),
    ));
    check_high(
        P::SET,
        P::HIGH_PLANES,
        P::HIGH_MASK_U8,
        P::HIGH_PART_MODULUS,
        P::TOP_HIGH_PART,
    );
    let shift = P::Z_SHIFT.unsigned_abs() as u128;
    let gamma2 = P::GAMMA2 as u128;
    let cells = P::CELLS_PER_RECORD as u128;
    check_linear(
        shift,
        gamma2,
        P::HIGH_MASK_U8 as u128,
        cells,
        P::LIVE_ROW_CELLS as u128,
    );
    let bias = record_bias(P::SET);
    assert!(power_bias_fits(shift, bias, cells, TILE_RECORDS));
    let guard = match P::SET {
        ParameterSet::MlDsa44 => {
            assert!(strict_bias_fits(shift, bias, cells, TILE_RECORDS));
            2_086_630_272
        }
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => {
            assert!(bounded_low_fits(cells, gamma2 - 1));
            1_980_137_088
        }
    };
    assert!(malformed_low_fits(P::GAMMA2.cast_signed(), guard));
}

const _: () = {
    check_layout::<MlDsa44>();
    check_layout::<MlDsa65>();
    check_layout::<MlDsa87>();
};

// The pack supplies one physical record. Discard its two dead suffixes before reading.
#[cfg(all(test, feature = "prover"))]
pub(super) fn fold_record_limbs<P: ParamSet>(
    limbs: [&[u32]; 4],
    z: &[i32],
    low: &[i32],
) -> Result<([u64; 4], [u64; 4]), akita_error::AkitaError> {
    if z.len() != P::CELLS_PER_RECORD || low.len() != z.len() {
        return Err(akita_error::AkitaError::InvalidProof);
    }
    let z = &z[..P::L * RING_DEGREE];
    let low = &low[..P::LIVE_ROW_CELLS];
    fold_padded_limbs::<P>(limbs, z, low, P::Z_SHIFT_I32)
}

#[cfg(all(test, feature = "prover"))]
fn fold_padded_limbs<P: ParamSet>(
    limbs: [&[u32]; 4],
    z: &[i32],
    low: &[i32],
    radius: i32,
) -> Result<([u64; 4], [u64; 4]), akita_error::AkitaError> {
    let bias = i32::try_from(record_bias(P::SET)).expect("record bias fits i32");
    // The committed radius is smaller. Direct capacity tests may use the full bias.
    if !(0..=bias).contains(&radius)
        || limbs.iter().any(|words| words.len() != P::CELLS_PER_RECORD)
        || z.len() > P::CELLS_PER_RECORD
        || low.len() > P::CELLS_PER_RECORD
    {
        return Err(akita_error::AkitaError::InvalidProof);
    }
    let mut z_sums = [0; 4];
    let mut low_sums = [0; 4];
    for idx in 0..P::CELLS_PER_RECORD {
        let z = z.get(idx).copied().unwrap_or(0);
        let low = low.get(idx).copied().unwrap_or(0);
        if !(-radius..=radius).contains(&z) || !(0..P::GAMMA2_I32).contains(&low) {
            return Err(akita_error::AkitaError::InvalidProof);
        }
        let biased = u64::try_from(z + bias).expect("biased response is nonnegative");
        let low = u64::try_from(low).expect("committed low is nonnegative");
        for (lane, words) in limbs.iter().enumerate() {
            let weight = u64::from(words[idx]);
            z_sums[lane] += weight * biased;
            low_sums[lane] += weight * low;
        }
    }
    Ok((z_sums, low_sums))
}

#[cfg(test)]
pub(super) fn check_packed_block(terms: usize) {
    let terms = u128::try_from(terms).expect("packed block length fits u128");
    let scalar = u128::from(dovetail_mldsa::params::Q - 1);
    assert!(bounded_low_fits(terms, scalar), "packed block exceeds u64");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_high_plane_exceeds_the_layout_certificate() {
        let response = (20, 523_895, 1_048_182);
        let low = (18, 130_816, 261_887);
        let set = ParameterSet::MlDsa65;
        assert!(!layout_fits(set, 524_091, 261_888, 5, response, low));
    }

    #[test]
    fn malformed_low_allowance_cannot_grow() {
        assert!(!malformed_low_fits(261_888, 1_980_137_089));
    }

    #[test]
    fn legacy_bias_misses_wide_response_headroom() {
        assert!(!power_bias_fits(524_091, 1 << 18, 2_048, 256));
        assert!(!strict_bias_fits(524_091, 1 << 19, 2_048, 256));
    }

    #[test]
    fn six_raw_high_bits_exceed_both_wide_bounds() {
        let scalar = raw_y(261_888, 63);
        assert!(!raw_y_scalar_fits(scalar));
        assert!(!raw_y_tile_fits(scalar, 256));
    }

    #[test]
    fn exceeding_the_low_contract_can_overflow_a_lane() {
        assert!(!bounded_low_fits(2_048, (1 << 21) + 1));
        assert!(!committed_low_fits(2_048, (1 << 21) + 2));
        assert!(!raw_low_chunk_fits(1_025));
    }

    #[test]
    fn the_legacy_top_high_part_exceeds_the_wide_modulus() {
        assert!(!top_high_matches(16, 43));
    }

    #[cfg(feature = "prover")]
    #[test]
    fn maximal_record_limbs_match_full_coordinate_products() {
        check_maximal_record_limbs::<MlDsa65>();
        check_maximal_record_limbs::<MlDsa87>();
    }

    #[cfg(feature = "prover")]
    fn check_maximal_record_limbs<P: ParamSet>() {
        use dovetail_proof::field::MODULUS;

        const N: usize = 2048;
        assert_eq!(P::CELLS_PER_RECORD, N);

        let coord = MODULUS - 1;
        let lower = u32::try_from(coord & u64::from(u32::MAX)).expect("low 32 bits");
        let upper = u32::try_from(coord >> 32).expect("high 32 bits");
        let lo = [lower; N];
        let hi = [upper; N];
        let limbs: [&[u32]; 4] = [&lo, &hi, &lo, &hi];
        let (negative, _) = fold_padded_limbs::<P>(limbs, &[-524_288; N], &[], 524_288)
            .expect("negative arithmetic endpoint");
        assert_eq!(negative, [0; 4]);
        let (zs, ls) = fold_padded_limbs::<P>(limbs, &[524_288; N], &[261_887; N], 524_288)
            .expect("inclusive arithmetic capacity");
        let mass = 2_048 * u128::from(coord);
        for (sums, scalar) in [(zs, 1_048_576), (ls, 261_887)] {
            for [lo, hi] in [[sums[0], sums[1]], [sums[2], sums[3]]] {
                assert_eq!(u128::from(lo) + (u128::from(hi) << 32), mass * scalar);
            }
        }
    }

    #[cfg(feature = "prover")]
    #[test]
    fn record_fold_rejects_out_of_range_backing() {
        check_out_of_range_backing::<MlDsa65>();
        check_out_of_range_backing::<MlDsa87>();
    }

    #[cfg(feature = "prover")]
    fn check_out_of_range_backing<P: ParamSet>() {
        const N: usize = 2048;
        assert_eq!(P::CELLS_PER_RECORD, N);

        let words = [0; N];
        for z in [-524_289, 524_289] {
            assert!(matches!(
                fold_padded_limbs::<P>([&words; 4], &[z], &[], 524_288),
                Err(akita_error::AkitaError::InvalidProof)
            ));
        }
        let radius = P::Z_SHIFT_I32;
        for (z, low) in [(0, -1), (0, 261_888), (-radius - 1, 0), (radius + 1, 0)] {
            let mut zs = [0; N];
            let mut lows = [0; N];
            zs[0] = z;
            lows[0] = low;
            assert!(matches!(
                fold_record_limbs::<P>([&words; 4], &zs, &lows),
                Err(akita_error::AkitaError::InvalidProof)
            ));
        }
    }
}
