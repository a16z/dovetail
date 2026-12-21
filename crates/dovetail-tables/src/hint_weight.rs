//! Hint weight, slack, and padding checks.
use dovetail_mldsa::Params;
pub(crate) const HINT_LISTED_SHARE: usize = 4;
/// Proof-field prime `2^64 - 59` from `dovetail_proof::field::MODULUS`.
const HINT_FIELD_MODULUS: u64 = dovetail_proof::field::MODULUS;

/// Per-set hint-weight geometry and counter bounds for (T9), generic in both
/// the hint budget `omega` and the live hint cell count `k * 256`.
///
/// For every record `i`, (T9) checks `sum_j delta[i][j]^2 + sl[i] = omega`
/// over the padded coefficient cube of `padded_cells = 2^local_variables`
/// cells, where the live hint cells are `0..live_hint_cells` (`k * 256`) and
/// the padding cells `live_hint_cells..padded_cells` are zero in an honest
/// witness. (T9) does not force them to zero: a nonzero padded `delta` cell
/// only spends budget of `omega`, and whether it reaches the quotient
/// relation is the soundness condition of
/// `crate::batch_layout::CubeGeometry`. Both the
/// admitted hint weight `sum_j delta[i][j]^2` and the slack `sl[i]` lie in
/// `[0, omega]`, requiring `weight_bits = ceil(log2(omega + 1))` bits
/// (`7 / 6 / 7` for `MlDsa44 / MlDsa65 / MlDsa87`).
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub struct HintWeightParams {
    omega: u32,
    live_hint_cells: usize,
    padded_cells: usize,
    local_variables: usize,
    weight_bits: u32,
}

impl HintWeightParams {
    /// Construct hint-weight parameters from a hint budget `omega` and a live
    /// hint cell count `live_hint_cells`.
    ///
    /// The padded size is derived from the hint side alone,
    /// `live_hint_cells.next_power_of_two()`. That is the coefficient cube
    /// of `crate::batch_layout::CubeGeometry` only when `k >= l`, on which
    /// the padding rule relies: it holds for the three FIPS 204 sets and is
    /// asserted for them at compile time. For ranks with
    /// `l.next_power_of_two() > k.next_power_of_two()` this constructor
    /// gives a cube that is too small.
    #[inline]
    #[must_use]
    pub const fn from_bounds(omega: u32, live_hint_cells: usize) -> Self {
        assert!(omega >= 1, "hint budget must be positive");
        assert!(
            live_hint_cells >= 1,
            "live hint cell count must be positive"
        );
        assert!(
            (omega as usize) <= live_hint_cells,
            "hint budget exceeds live hint cells"
        );
        let padded_cells = live_hint_cells.next_power_of_two();
        let local_variables = padded_cells.ilog2() as usize;
        let weight_bits = omega.bit_width();
        Self {
            omega,
            live_hint_cells,
            padded_cells,
            local_variables,
            weight_bits,
        }
    }

    /// Hint-weight parameters for a FIPS 204 `ParameterSet`.
    #[inline]
    #[must_use]
    pub const fn for_set(set: dovetail_mldsa::ParameterSet) -> Self {
        let p = set.params();
        let live_hint_cells = crate::batch_layout::cube_geometry(set).w_cells();
        Self::from_bounds(p.omega(), live_hint_cells)
    }

    /// Hint-weight parameters for a FIPS 204 `Params` record.
    #[inline]
    #[must_use]
    pub const fn for_params(params: &Params) -> Self {
        Self::from_bounds(params.omega(), params.k() * crate::batch_layout::RING)
    }

    /// Maximum total hint weight `omega` per record (`80 / 55 / 75`).
    #[inline]
    #[must_use]
    pub const fn omega(self) -> u32 {
        self.omega
    }

    /// Live hint cells `k * 256` per record (`1024 / 1536 / 2048`).
    #[inline]
    #[must_use]
    pub const fn live_hint_cells(self) -> usize {
        self.live_hint_cells
    }

    /// Padded coefficient-cube cells per record (`1024 / 2048 / 2048`).
    #[inline]
    #[must_use]
    pub const fn padded_cells(self) -> usize {
        self.padded_cells
    }

    /// Padding cells on the `w`/hint side per record (`0 / 512 / 0`).
    #[inline]
    #[must_use]
    pub const fn padding_cells(self) -> usize {
        self.padded_cells - self.live_hint_cells
    }

    /// Local coordinate count of the padded coefficient cube (`10 / 11 / 11`).
    #[inline]
    #[must_use]
    pub const fn local_variables(self) -> usize {
        self.local_variables
    }

    /// Bit width of the hint-weight counter and slack in `[0, omega]`
    /// (`7 / 6 / 7`).
    #[inline]
    #[must_use]
    pub const fn weight_bits(self) -> u32 {
        self.weight_bits
    }

    /// Weight of the top bit in the `BitRule` of `[0, omega]` (`17 / 24 / 12`).
    #[inline]
    #[must_use]
    pub const fn slack_top_weight(self) -> i64 {
        (self.omega as i64) + 1 - (1_i64 << (self.weight_bits - 1))
    }

    /// Range-bit rule for the hint slack `sl` in `[0, omega]`.
    #[inline]
    #[must_use]
    pub const fn slack_rule(self) -> dovetail_commitment::mldsa::aggregate::range_bits::BitRule {
        dovetail_commitment::mldsa::aggregate::range_bits::BitRule {
            name: "slack",
            shift: 0,
            top: self.omega as i64,
            bits: self.weight_bits,
        }
    }

    /// Bit width of an unbounded binary sum over the `k * 256` live hint cells
    /// (`11 / 11 / 12`).
    #[inline]
    #[must_use]
    pub const fn live_sum_bits(self) -> u32 {
        (self.live_hint_cells as u64).bit_width()
    }

    /// Bit width of an unbounded binary sum over all `padded_cells` cube cells
    /// (`11 / 12 / 12`).
    #[inline]
    #[must_use]
    pub const fn padded_sum_bits(self) -> u32 {
        (self.padded_cells as u64).bit_width()
    }

    /// Upper bound on the integer `sum_j delta[j]^2 + sl` over the whole
    /// padded cube, padding included, when every `delta[j]` is in
    /// `{-1, 0, 1}` and `sl <= omega`: `padded_cells + omega`
    /// (`1104 / 2103 / 2123`). With zero padding the largest value is
    /// `live_hint_cells + omega`.
    ///
    /// (T9) is an identity of the proof field `2^64 - 59`
    /// (`dovetail_proof::field::MODULUS`) and of no other modulus; the
    /// bound is below that prime, so the identity does not wrap.
    #[inline]
    #[must_use]
    pub const fn max_field_lhs(self) -> u64 {
        (self.padded_cells as u64) + (self.omega as u64)
    }

    /// Maximum nonzero entries per record admitted by the prover's sparse
    /// listed-cell path (`padded_cells / 4 = 256 / 512 / 512`).
    #[inline]
    #[must_use]
    pub const fn listed_cap(self) -> usize {
        self.padded_cells / HINT_LISTED_SHARE
    }

    /// Total sum-check rounds of (T9) for `record_variables` record
    /// coordinates (`local_variables + record_variables`).
    #[inline]
    #[must_use]
    pub const fn rounds(self, record_variables: usize) -> usize {
        self.local_variables + record_variables
    }

    /// Whether every padding cell `live_hint_cells..padded_cells` of one
    /// padded record is zero.
    ///
    /// A predicate on a witness held in the clear: it proves nothing to a
    /// verifier.
    #[inline]
    #[must_use]
    pub fn padding_is_zero(self, record: &[i64]) -> bool {
        record.len() == self.padded_cells
            && record[self.live_hint_cells..].iter().all(|&cell| cell == 0)
    }

    /// Exact-integer check of (T9) and zero padding on one padded `delta`
    /// record and its slack `slack`: every `delta[j]` lies in `{-1, 0, 1}`,
    /// every padding cell is `0`, `0 <= slack <= omega`, and
    /// `sum_j delta[j]^2 + slack == omega`.
    ///
    /// A predicate on a witness held in the clear: it says that an honest
    /// witness is well formed and proves nothing to a verifier.
    #[inline]
    #[must_use]
    pub fn check_record_weight(self, delta: &[i64], slack: i64) -> bool {
        let omega = i64::from(self.omega);
        if delta.len() != self.padded_cells || !(0..=omega).contains(&slack) {
            return false;
        }
        if !self.padding_is_zero(delta) {
            return false;
        }
        let mut weight = 0_i64;
        for &step in &delta[..self.live_hint_cells] {
            if step != -1 && step != 0 && step != 1 {
                return false;
            }
            weight += step * step;
        }
        weight + slack == omega
    }
}

/// Hint-weight parameters for `set`.
#[inline]
#[must_use]
pub const fn hint_weight_params(set: dovetail_mldsa::ParameterSet) -> HintWeightParams {
    HintWeightParams::for_set(set)
}

const _: () = {
    use dovetail_commitment::mldsa::aggregate::range_bits::SLACK;
    use dovetail_mldsa::ParameterSet;

    // Tie the MlDsa44 instance to the installed constants.
    let h44 = hint_weight_params(ParameterSet::MlDsa44);
    assert!(h44.omega() == 80);
    assert!(h44.live_hint_cells() == 1024);
    assert!(h44.padded_cells() == 1024);
    assert!(h44.padding_cells() == 0);
    assert!(h44.local_variables() == 10);
    assert!(h44.weight_bits() == SLACK.bits);
    assert!(h44.slack_top_weight() == SLACK.top + 1 - (1_i64 << (SLACK.bits - 1)));
    let rule44 = h44.slack_rule();
    assert!(rule44.shift == SLACK.shift);
    assert!(rule44.top == SLACK.top);
    assert!(rule44.bits == SLACK.bits);

    // Universal invariants for all three parameter sets.
    assert!(HINT_FIELD_MODULUS as u128 == crate::relation::P64);
    let mut idx = 0;
    while idx < ParameterSet::ALL.len() {
        let set = ParameterSet::ALL[idx];
        let hw = hint_weight_params(set);
        let cube = crate::batch_layout::cube_geometry(set);
        assert!(cube.k() >= cube.l());
        assert!(hw.live_hint_cells() == cube.w_cells());
        assert!(hw.padded_cells() == cube.padded_cells());
        assert!(hw.padding_cells() == cube.w_padding_cells());
        assert!(hw.local_variables() == cube.local_variables());
        assert!((hw.omega() as usize) <= hw.listed_cap());
        assert!(hw.max_field_lhs() < HINT_FIELD_MODULUS);
        assert!((1_u32 << (hw.weight_bits() - 1)) <= hw.omega());
        assert!(hw.omega() < (1_u32 << hw.weight_bits()));
        idx += 1;
    }
};

#[cfg(test)]
mod hint_weight_bound_tests {
    use super::*;
    use dovetail_commitment::mldsa::aggregate::range_bits::SLACK;
    use dovetail_mldsa::ParameterSet;

    #[test]
    fn hint_weight_params_match_independent_fips_204_derivation() {
        // (set, omega, live, padded, padding, local, w_bits, tw, live_bits, pad_bits, max_lhs, cap)
        let cases = [
            (
                ParameterSet::MlDsa44,
                80_u32,
                1024_usize,
                1024_usize,
                0_usize,
                10_usize,
                7_u32,
                17_i64,
                11_u32,
                11_u32,
                1104_u64,
                256_usize,
            ),
            (
                ParameterSet::MlDsa65,
                55,
                1536,
                2048,
                512,
                11,
                6,
                24,
                11,
                12,
                2103,
                512,
            ),
            (
                ParameterSet::MlDsa87,
                75,
                2048,
                2048,
                0,
                11,
                7,
                12,
                12,
                12,
                2123,
                512,
            ),
        ];
        assert_eq!(cases.len(), ParameterSet::ALL.len());
        for (
            set,
            omega,
            live,
            padded,
            padding,
            local,
            w_bits,
            tw,
            live_bits,
            pad_bits,
            max_lhs,
            cap,
        ) in cases
        {
            let hw = hint_weight_params(set);
            assert_eq!(hw, HintWeightParams::for_params(set.params()));
            assert_eq!(hw, HintWeightParams::from_bounds(omega, live));
            assert_eq!(hw.omega(), omega, "{}", set.name());
            assert_eq!(hw.live_hint_cells(), live, "{}", set.name());
            assert_eq!(hw.padded_cells(), padded, "{}", set.name());
            assert_eq!(hw.padding_cells(), padding, "{}", set.name());
            assert_eq!(hw.local_variables(), local, "{}", set.name());
            assert_eq!(hw.weight_bits(), w_bits, "{}", set.name());
            assert_eq!(hw.slack_top_weight(), tw, "{}", set.name());
            assert_eq!(hw.live_sum_bits(), live_bits, "{}", set.name());
            assert_eq!(hw.padded_sum_bits(), pad_bits, "{}", set.name());
            assert_eq!(hw.max_field_lhs(), max_lhs, "{}", set.name());
            assert_eq!(hw.listed_cap(), cap, "{}", set.name());
            assert_eq!(hw.rounds(3), local + 3, "{}", set.name());
        }
        assert_eq!(
            hint_weight_params(ParameterSet::MlDsa44).slack_rule(),
            SLACK
        );
        assert_eq!(
            hint_weight_params(ParameterSet::MlDsa44).slack_top_weight(),
            SLACK.top_weight()
        );

        // The constructor pads from the hint side alone.
        let custom = HintWeightParams::from_bounds(63, 768);
        assert_eq!(custom.padded_cells(), 1024);
        assert_eq!(custom.padding_cells(), 256);
        assert_eq!(custom.weight_bits(), 6);
        assert_eq!(custom.slack_top_weight(), 32);
    }

    #[test]
    fn hint_weight_sum_on_the_padded_cube_is_below_the_proof_field_prime() {
        const EXPECTED_PROOF_MODULUS: u128 = (1_u128 << 64) - 59;
        const COEFFICIENTS: u64 = 256;
        assert_eq!(u128::from(HINT_FIELD_MODULUS), EXPECTED_PROOF_MODULUS);
        assert_eq!(u128::from(HINT_FIELD_MODULUS), crate::relation::P64);
        // (set, padded module blocks, omega) of FIPS 204 Table 1.
        let cases = [
            (ParameterSet::MlDsa44, 4_u64, 80_u64),
            (ParameterSet::MlDsa65, 8, 55),
            (ParameterSet::MlDsa87, 8, 75),
        ];
        assert_eq!(cases.len(), ParameterSet::ALL.len());
        for (set, blocks, omega) in cases {
            let hw = hint_weight_params(set);
            assert_eq!(
                hw.max_field_lhs(),
                blocks * COEFFICIENTS + omega,
                "{}",
                set.name()
            );
            assert!(
                u128::from(hw.max_field_lhs()) < EXPECTED_PROOF_MODULUS,
                "{}",
                set.name()
            );
        }
    }

    #[test]
    fn exhaustive_hint_weights_and_padding_boundaries_for_all_sets() {
        for set in ParameterSet::ALL {
            let hw = hint_weight_params(set);
            let omega = hw.omega() as usize;
            let mut delta = vec![0_i64; hw.padded_cells()];
            // Exhaustively test every weight in 0..=omega.
            for weight in 0..=omega {
                if weight > 0 {
                    // Alternate +1 and -1 on live hint cells, ending at live_hint_cells - 1.
                    let idx = if weight == omega {
                        hw.live_hint_cells() - 1
                    } else {
                        weight - 1
                    };
                    delta[idx] = if weight % 2 == 0 { -1 } else { 1 };
                }
                let slack = i64::try_from(omega - weight).unwrap();
                assert!(hw.check_record_weight(&delta, slack));
                assert!(!hw.check_record_weight(&delta, slack + 1));
                if slack > 0 {
                    assert!(!hw.check_record_weight(&delta, slack - 1));
                }
            }
            // Weight omega + 1 cannot be satisfied by any nonnegative slack.
            delta[omega] = 1;
            assert!(!hw.check_record_weight(&delta, 0));
            assert!(!hw.check_record_weight(&delta, -1));

            // Invalid delta step outside {-1, 0, 1} is rejected even if sum == omega.
            let mut bad_step = vec![0_i64; hw.padded_cells()];
            bad_step[0] = 2;
            assert!(!hw.check_record_weight(&bad_step, i64::try_from(omega - 4).unwrap()));

            // Nonzero padding cell is rejected on sets with padding (MlDsa65).
            if hw.padding_cells() > 0 {
                let mut padded_hit = vec![0_i64; hw.padded_cells()];
                padded_hit[hw.live_hint_cells()] = 1;
                assert!(!hw.padding_is_zero(&padded_hit));
                assert!(!hw.check_record_weight(&padded_hit, i64::try_from(omega - 1).unwrap()));
                let mut last_pad = vec![0_i64; hw.padded_cells()];
                last_pad[hw.padded_cells() - 1] = -1;
                assert!(!hw.padding_is_zero(&last_pad));
                assert!(!hw.check_record_weight(&last_pad, i64::try_from(omega - 1).unwrap()));
            }
        }
    }
}
