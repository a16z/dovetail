//! Range-plane geometry and encoding rules.
use dovetail_commitment::mldsa::aggregate::range_bits::{
    BitRule, FAMILIES, FAMILY_LOW, FAMILY_RESPONSE, QUOTIENT_DIGIT,
};
/// SHAKE-256 rate in bytes for `SampleInBall` output blocks: matches
/// `crate::challenge::derive::layout::OUTPUT_BYTES` (`136`, one block for
/// `MlDsa44`).
const SAMPLER_BLOCK_BYTES: usize = 136;
/// Sign bytes at the start of the `SampleInBall` output stream (`8`, the
/// `u64` sign word; equals `OUTPUT_BYTES - CAP` for `MlDsa44`).
///
/// `challenge/derive/layout.rs` names this length (`SIGN_BYTES = 8`,
/// subtracted in `SamplerLayout::cap`); `challenge/derive/trace.rs` reads
/// the sign word as `bytes[..8]` and the draws as `bytes[8..8 + CAP]` with
/// the bare literal. Compile-time assertions below tie this constant to
/// `SIGN_BYTES` as well as `OUTPUT_BYTES - CAP`; no assertion compares it
/// with the literals of `challenge/derive/trace.rs`.
const SAMPLER_SIGN_BYTES: usize = 8;
/// Largest time key of the sampler: a record has `64` step slots, keyed
/// `0..=63` (`tau <= 60 < 64` for all three sets).
const SAMPLER_TIME_TOP: i64 = 63;
/// Largest byte value for the sampler byte family.
const SAMPLER_BYTE_TOP: i64 = 255;
/// Small-group signed width for `(s, delta, e)` (committed in one digit).
const TUPLE_SIGNED_WIDTH: u32 = 2;

/// Polynomials of the group that hold a plane of `family`.
#[inline]
const fn family_slots(family: dovetail_commitment::mldsa::aggregate::range_bits::Family) -> usize {
    family.rule.bits.div_ceil(family.slot_planes) as usize
}

/// Construct a [`BitRule`] for cells in `-shift..=top - shift` directly
/// through its public fields, bounded by `PLANES` (`32`).
#[inline]
const fn bit_rule_for(name: &'static str, shift: i64, top: i64) -> BitRule {
    assert!(top >= 1, "a range of one value has no bit");
    let bits = top.cast_unsigned().bit_width();
    assert!(
        bits as usize <= dovetail_commitment::mldsa::aggregate::range_bits::PLANES,
        "range exceeds plane capacity"
    );
    BitRule {
        name,
        shift,
        top,
        bits,
    }
}

/// Candidate byte capacity of `SampleInBall` for `set`:
/// `challenge_blocks() * 136 - 8` (`128` for `MlDsa44`, `264` for `MlDsa65`
/// and `MlDsa87`).
///
/// The `MlDsa44` value is held to `crate::challenge::derive::layout::CAP`
/// (`128`) and to the byte family of `range_bits::FAMILIES`, whose `2^free`
/// cells are two per candidate.
#[inline]
#[must_use]
pub const fn sampler_candidate_cap(set: dovetail_mldsa::ParameterSet) -> usize {
    set.challenge_blocks() * SAMPLER_BLOCK_BYTES - SAMPLER_SIGN_BYTES
}

/// The five range-bit families of the group `bits` for `set`, in the order
/// `[response, low, bytes, times, slack]` of `range_bits::FAMILIES`.
///
/// The `MlDsa44` instance is identical to `range_bits::FAMILIES`. For
/// `MlDsa65` and `MlDsa87` (`local = 11`, `2048` cells per record, `264`
/// sampler candidates giving `528` byte cells padded to `1024` with
/// `free = 10`), the byte family packs `slot_planes = 2` planes per polynomial
/// (`4` polynomials), `times` and `slack` continue to share the final
/// polynomial, and the group has `43` polynomials.
#[inline]
#[must_use]
pub const fn range_families_for(
    set: dovetail_mldsa::ParameterSet,
) -> [dovetail_commitment::mldsa::aggregate::range_bits::Family; 5] {
    use dovetail_commitment::mldsa::aggregate::range_bits::Family;
    let p = set.params();
    let local = crate::batch_layout::cube_geometry(set).local_variables() as u32;
    let z_bound = (p.gamma1() - p.beta() - 1) as i64;
    let response = bit_rule_for("z", z_bound, 2 * z_bound);
    let low = bit_rule_for("L", 0, p.gamma2() as i64 - 1);
    let bytes = bit_rule_for("sampler_bytes", 0, SAMPLER_BYTE_TOP);
    let times = bit_rule_for("sampler_times", 0, SAMPLER_TIME_TOP);
    let slack = bit_rule_for("slack", 0, p.omega() as i64);

    let bytes_free = (2 * sampler_candidate_cap(set)).next_power_of_two().ilog2();
    let bytes_slot_planes = 1_u32 << (local - bytes_free);
    let low_first = response.bits as usize;
    let bytes_first = low_first + low.bits as usize;
    let bytes_slots = bytes.bits.div_ceil(bytes_slot_planes) as usize;
    let shared_slot = bytes_first + bytes_slots;

    [
        Family {
            rule: response,
            first_slot: 0,
            slot_planes: 1,
            free: local,
            base: 0,
        },
        Family {
            rule: low,
            first_slot: low_first,
            slot_planes: 1,
            free: local,
            base: 0,
        },
        Family {
            rule: bytes,
            first_slot: bytes_first,
            slot_planes: bytes_slot_planes,
            free: bytes_free,
            base: 0,
        },
        Family {
            rule: times,
            first_slot: shared_slot,
            slot_planes: 8,
            free: 6,
            base: 0,
        },
        Family {
            rule: slack,
            first_slot: shared_slot,
            slot_planes: 8,
            free: 0,
            base: 1 << 9,
        },
    ]
}

/// Per-set range-plane roster and coefficient bit widths for any FIPS 204
/// `ParameterSet`.
///
/// Covers:
/// - `z` shifted by `gamma1 - beta - 1`: `18 / 20 / 20` bits;
/// - `L` in `[0, gamma2 - 1]`: `17 / 18 / 18` bits;
/// - `w1` in `[0, (q - 1) / (2 * gamma2) - 1]`: `44 / 16 / 16` values
///   (`6 / 4 / 4` bits, non-power-of-two top requiring the cubic `(T6)` for
///   `MlDsa44` only; a six-bit reading of the high part of `MlDsa65` or
///   `MlDsa87` needs its two top bits forced to zero, as
///   `crate::tuple_constraints::tuple_terms_for` does);
/// - `t1` in `[0, 1023]`: `10` bits (public verifying key);
/// - hint bit `h`: `1` bit per cell, tuple `(s, delta, e)` in signed width `2`,
///   and hint slack in `[0, omega]`: `7 / 6 / 7` bits;
/// - sampler bytes (`8` bits), sampler times (`6` bits), and quotient digits
///   (`3` bits, `12` digits).
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub struct RangePlanes {
    local_variables: u32,
    families: [dovetail_commitment::mldsa::aggregate::range_bits::Family; 5],
    bits_polynomials: usize,
    w1_values: u32,
    w1_bits: u32,
    w1_non_power_of_two: bool,
    t1_bits: u32,
    hint_bit_width: u32,
    tuple_signed_width: u32,
    quotient_digit: BitRule,
    quotient_digits: u32,
}

impl RangePlanes {
    /// Complete range-plane specification for `set`.
    #[inline]
    #[must_use]
    pub const fn for_set(set: dovetail_mldsa::ParameterSet) -> Self {
        let p = set.params();
        let local_variables = crate::batch_layout::cube_geometry(set).local_variables() as u32;
        let families = range_families_for(set);
        let bits_polynomials = families[4].first_slot + family_slots(families[4]);
        let w1_values = p.high_bits_modulus();
        let w1_bits = p.w1_bits();
        let w1_non_power_of_two = w1_values != (1_u32 << w1_bits);
        Self {
            local_variables,
            families,
            bits_polynomials,
            w1_values,
            w1_bits,
            w1_non_power_of_two,
            t1_bits: crate::profile::t1_bits(),
            hint_bit_width: 1,
            tuple_signed_width: TUPLE_SIGNED_WIDTH,
            quotient_digit: QUOTIENT_DIGIT,
            quotient_digits: dovetail_commitment::mldsa::aggregate::range_bits::QUOTIENT_DIGITS,
        }
    }

    /// Local coordinate count of one record on the coefficient cube (`10 / 11 / 11`).
    #[inline]
    #[must_use]
    pub const fn local_variables(self) -> u32 {
        self.local_variables
    }

    /// The five range-bit families of the group `bits`, in roster order.
    #[inline]
    #[must_use]
    pub const fn families(self) -> [dovetail_commitment::mldsa::aggregate::range_bits::Family; 5] {
        self.families
    }

    /// Bit rule of the shifted response `z + (gamma1 - beta - 1)` (`18 / 20 / 20` bits).
    #[inline]
    #[must_use]
    pub const fn response(self) -> BitRule {
        self.families[FAMILY_RESPONSE].rule
    }

    /// Bit rule of the shifted low part `L` in `[0, gamma2 - 1]` (`17 / 18 / 18` bits).
    #[inline]
    #[must_use]
    pub const fn low(self) -> BitRule {
        self.families[FAMILY_LOW].rule
    }

    /// Bit rule of the sampler byte family (`8` bits, `0..=255`).
    #[inline]
    #[must_use]
    pub const fn bytes(self) -> BitRule {
        self.families[2].rule
    }

    /// Bit rule of the sampler time-key family (`6` bits, `0..=63`).
    #[inline]
    #[must_use]
    pub const fn times(self) -> BitRule {
        self.families[3].rule
    }

    /// Bit rule of the hint slack in `[0, omega]` (`7 / 6 / 7` bits).
    #[inline]
    #[must_use]
    pub const fn slack(self) -> BitRule {
        self.families[4].rule
    }

    /// Polynomials in the group `bits` (`38 / 43 / 43`).
    #[inline]
    #[must_use]
    pub const fn bits_polynomials(self) -> usize {
        self.bits_polynomials
    }

    /// Number of canonical high-part values `(q - 1) / (2 * gamma2)` (`44 / 16 / 16`).
    #[inline]
    #[must_use]
    pub const fn w1_values(self) -> u32 {
        self.w1_values
    }

    /// Bit width of each `w1` coefficient (`6 / 4 / 4`).
    #[inline]
    #[must_use]
    pub const fn w1_bits(self) -> u32 {
        self.w1_bits
    }

    /// Largest canonical `w1` coefficient (`43 / 15 / 15`).
    #[inline]
    #[must_use]
    pub const fn w1_top(self) -> u32 {
        self.w1_values - 1
    }

    /// Whether `w1` has a non-power-of-two domain requiring the cubic `(T6)` (`true` for
    /// `MlDsa44`, `false` for `MlDsa65` and `MlDsa87`).
    #[inline]
    #[must_use]
    pub const fn w1_non_power_of_two(self) -> bool {
        self.w1_non_power_of_two
    }

    /// Bit width of each public-key `t1` coefficient (`10` for all sets).
    #[inline]
    #[must_use]
    pub const fn t1_bits(self) -> u32 {
        self.t1_bits
    }

    /// Bit width of one hint bit `h` (`1`).
    #[inline]
    #[must_use]
    pub const fn hint_bit_width(self) -> u32 {
        self.hint_bit_width
    }

    /// Signed width of the small lane group `(s, delta, e)` (`2`).
    #[inline]
    #[must_use]
    pub const fn tuple_signed_width(self) -> u32 {
        self.tuple_signed_width
    }

    /// Bit rule of one balanced base-8 quotient digit (`3` bits, `-4..=3`).
    #[inline]
    #[must_use]
    pub const fn quotient_digit(self) -> BitRule {
        self.quotient_digit
    }

    /// Number of balanced base-8 digits per row quotient (`12` for all sets).
    #[inline]
    #[must_use]
    pub const fn quotient_digits(self) -> u32 {
        self.quotient_digits
    }

    /// Bit polynomials in the late group `qbits` (`3` for all sets).
    #[inline]
    #[must_use]
    pub const fn quotient_bits_polynomials(self) -> usize {
        self.quotient_digit.bits as usize
    }

    /// Sum of bit counts across all five families of the group `bits`
    /// (`56 / 58 / 59`).
    #[inline]
    #[must_use]
    pub const fn total_range_planes(self) -> u32 {
        self.response().bits
            + self.low().bits
            + self.bytes().bits
            + self.times().bits
            + self.slack().bits
    }
}

/// Complete range-plane roster for `set`.
#[inline]
#[must_use]
pub const fn range_planes_for(set: dovetail_mldsa::ParameterSet) -> RangePlanes {
    RangePlanes::for_set(set)
}

const _: () = {
    use dovetail_commitment::mldsa::aggregate::range_bits::{
        BITS_POLYNOMIALS, BYTES, LOCAL_VARIABLES, LOW, PLANES, QUOTIENT_BITS, QUOTIENT_DIGITS,
        RESPONSE, SLACK, TIMES,
    };
    use dovetail_mldsa::ParameterSet;

    // Tie the MlDsa44 instance to every installed constant of range_bits.
    let p44 = range_planes_for(ParameterSet::MlDsa44);
    assert!(p44.local_variables() == LOCAL_VARIABLES);
    assert!(p44.bits_polynomials() == BITS_POLYNOMIALS);
    assert!(p44.quotient_bits_polynomials() == QUOTIENT_BITS);
    assert!(p44.quotient_digits() == QUOTIENT_DIGITS);
    assert!(p44.w1_non_power_of_two());

    let rules44 = [RESPONSE, LOW, BYTES, TIMES, SLACK];
    let fams44 = p44.families();
    let mut j = 0;
    while j < FAMILIES.len() {
        assert!(fams44[j].rule.shift == rules44[j].shift);
        assert!(fams44[j].rule.top == rules44[j].top);
        assert!(fams44[j].rule.bits == rules44[j].bits);
        assert!(
            fams44[j].rule.top + 1 - (1_i64 << (fams44[j].rule.bits - 1))
                == rules44[j].top + 1 - (1_i64 << (rules44[j].bits - 1))
        );
        assert!(fams44[j].first_slot == FAMILIES[j].first_slot);
        assert!(fams44[j].slot_planes == FAMILIES[j].slot_planes);
        assert!(fams44[j].free == FAMILIES[j].free);
        assert!(fams44[j].base == FAMILIES[j].base);
        j += 1;
    }

    // Packing invariants for all three parameter sets.
    assert!(SAMPLER_BLOCK_BYTES == crate::challenge::derive::layout::OUTPUT_BYTES);
    assert!(sampler_candidate_cap(ParameterSet::MlDsa44) == crate::challenge::derive::layout::CAP);
    // What the next assertion pins: `SAMPLER_SIGN_BYTES == OUTPUT_BYTES - CAP`, that is
    // `8 == 136 - 128`. With the two assertions above it (`SAMPLER_BLOCK_BYTES == OUTPUT_BYTES`
    // and `challenge_blocks * SAMPLER_BLOCK_BYTES - SAMPLER_SIGN_BYTES == CAP` for `MlDsa44`)
    // it holds exactly when `MlDsa44` has one challenge block, so it is not a second source for
    // the `8`: the sign word's length is a bare literal in `challenge/derive/trace.rs`, while a
    // separate `const` assertion below ties `SAMPLER_SIGN_BYTES` directly to `layout::SIGN_BYTES`.
    assert!(
        SAMPLER_SIGN_BYTES
            == crate::challenge::derive::layout::OUTPUT_BYTES
                - crate::challenge::derive::layout::CAP
    );
    assert!(sampler_candidate_cap(ParameterSet::MlDsa44) == 128);
    assert!(
        2 * sampler_candidate_cap(ParameterSet::MlDsa44)
            == 1_usize
                << FAMILIES[dovetail_commitment::mldsa::aggregate::range_bits::FAMILY_BYTES].free
    );
    assert!(sampler_candidate_cap(ParameterSet::MlDsa65) == 264);
    assert!(sampler_candidate_cap(ParameterSet::MlDsa87) == 264);
    let mut s = 0;
    while s < ParameterSet::ALL.len() {
        let set = ParameterSet::ALL[s];
        let planes = range_planes_for(set);
        let [response, low, bytes, times, slack] = planes.families();
        let local = planes.local_variables();
        let cap = sampler_candidate_cap(set);
        assert!(2 * cap <= (1_usize << bytes.free));
        assert!((1_usize << (bytes.free - 1)) < 2 * cap);
        assert!(response.first_slot == 0);
        assert!(low.first_slot == family_slots(response));
        assert!(bytes.first_slot == low.first_slot + family_slots(low));
        assert!(times.first_slot == bytes.first_slot + family_slots(bytes));
        assert!(slack.first_slot == times.first_slot);
        assert!(times.first_slot + 1 == planes.bits_polynomials());
        let times_last = times.base | (((times.rule.bits - 1) % times.slot_planes) << times.free);
        let slack_last = slack.base | (((slack.rule.bits - 1) % slack.slot_planes) << slack.free);
        let bytes_last = bytes.base | (((bytes.rule.bits - 1) % bytes.slot_planes) << bytes.free);
        assert!(times_last + (1 << times.free) <= slack.base);
        assert!(slack_last < (1 << local));
        assert!(bytes_last + (1 << bytes.free) == (1 << local));
        let mut f = 0;
        while f < 5 {
            let fam = planes.families()[f];
            assert!(family_slots(fam) <= PLANES);
            assert!(fam.slot_planes.is_power_of_two());
            assert!(fam.base & ((fam.slot_planes << fam.free) - 1) == 0);
            f += 1;
        }
        s += 1;
    }
};

const _: () = assert!(SAMPLER_SIGN_BYTES == crate::challenge::derive::layout::SIGN_BYTES);

#[cfg(test)]
mod range_plane_tests {
    use super::*;
    use dovetail_commitment::mldsa::aggregate::range_bits::BITS_POLYNOMIALS;
    use dovetail_mldsa::ParameterSet;

    struct ExpectedPlanes {
        set: ParameterSet,
        local: u32,
        z_bound: i64,
        z_bits: u32,
        z_top_weight: i64,
        low_top: i64,
        low_bits: u32,
        low_top_weight: i64,
        sampler_cap: usize,
        bytes_free: u32,
        bytes_slot_planes: u32,
        bytes_slots: usize,
        w1_values: u32,
        w1_bits: u32,
        needs_t6: bool,
        omega: i64,
        slack_bits: u32,
        slack_top_weight: i64,
        bits_polynomials: usize,
    }

    fn assert_expected_planes(e: &ExpectedPlanes) {
        let rp = range_planes_for(e.set);
        let name = e.set.name();
        let bytes = rp.families()[2];
        assert_eq!(rp.local_variables(), e.local, "{name}");
        assert_eq!(rp.response().shift, e.z_bound, "{name}");
        assert_eq!(rp.response().top, 2 * e.z_bound, "{name}");
        assert_eq!(rp.response().bits, e.z_bits, "{name}");
        assert_eq!(rp.response().top_weight(), e.z_top_weight, "{name}");
        assert_eq!(rp.low().shift, 0, "{name}");
        assert_eq!(rp.low().top, e.low_top, "{name}");
        assert_eq!(rp.low().bits, e.low_bits, "{name}");
        assert_eq!(rp.low().top_weight(), e.low_top_weight, "{name}");
        assert_eq!(sampler_candidate_cap(e.set), e.sampler_cap, "{name}");
        assert_eq!(bytes.free, e.bytes_free, "{name}");
        assert_eq!(bytes.slot_planes, e.bytes_slot_planes, "{name}");
        assert_eq!(bytes.slots(), e.bytes_slots, "{name}");
        assert_eq!(rp.w1_values(), e.w1_values, "{name}");
        assert_eq!(rp.w1_bits(), e.w1_bits, "{name}");
        assert_eq!(rp.w1_top(), e.w1_values - 1, "{name}");
        assert_eq!(rp.w1_non_power_of_two(), e.needs_t6, "{name}");
        assert_eq!(rp.t1_bits(), 10, "{name}");
        assert_eq!(rp.hint_bit_width(), 1, "{name}");
        assert_eq!(rp.tuple_signed_width(), 2, "{name}");
        assert_eq!(rp.slack().top, e.omega, "{name}");
        assert_eq!(rp.slack().bits, e.slack_bits, "{name}");
        assert_eq!(rp.slack().top_weight(), e.slack_top_weight, "{name}");
        assert_eq!(rp.bits_polynomials(), e.bits_polynomials, "{name}");
        assert_eq!(
            rp.bits_polynomials(),
            e.z_bits as usize + e.low_bits as usize + e.bytes_slots + 1,
            "{name}"
        );
        assert_eq!(rp.quotient_digits(), 12, "{name}");
        assert_eq!(rp.quotient_bits_polynomials(), 3, "{name}");
        assert_eq!(
            rp.total_range_planes(),
            e.z_bits + e.low_bits + 8 + 6 + e.slack_bits,
            "{name}"
        );
    }

    #[test]
    fn range_planes_and_roster_match_independent_fips_204_derivation() {
        let cases = [
            ExpectedPlanes {
                set: ParameterSet::MlDsa44,
                local: 10,
                z_bound: 130_993,
                z_bits: 18,
                z_top_weight: 130_915,
                low_top: 95_231,
                low_bits: 17,
                low_top_weight: 29_696,
                sampler_cap: 128,
                bytes_free: 8,
                bytes_slot_planes: 4,
                bytes_slots: 2,
                w1_values: 44,
                w1_bits: 6,
                needs_t6: true,
                omega: 80,
                slack_bits: 7,
                slack_top_weight: 17,
                bits_polynomials: 38,
            },
            ExpectedPlanes {
                set: ParameterSet::MlDsa65,
                local: 11,
                z_bound: 524_091,
                z_bits: 20,
                z_top_weight: 523_895,
                low_top: 261_887,
                low_bits: 18,
                low_top_weight: 130_816,
                sampler_cap: 264,
                bytes_free: 10,
                bytes_slot_planes: 2,
                bytes_slots: 4,
                w1_values: 16,
                w1_bits: 4,
                needs_t6: false,
                omega: 55,
                slack_bits: 6,
                slack_top_weight: 24,
                bits_polynomials: 43,
            },
            ExpectedPlanes {
                set: ParameterSet::MlDsa87,
                local: 11,
                z_bound: 524_167,
                z_bits: 20,
                z_top_weight: 524_047,
                low_top: 261_887,
                low_bits: 18,
                low_top_weight: 130_816,
                sampler_cap: 264,
                bytes_free: 10,
                bytes_slot_planes: 2,
                bytes_slots: 4,
                w1_values: 16,
                w1_bits: 4,
                needs_t6: false,
                omega: 75,
                slack_bits: 7,
                slack_top_weight: 12,
                bits_polynomials: 43,
            },
        ];
        assert_eq!(cases.len(), ParameterSet::ALL.len());
        for expected in &cases {
            assert_expected_planes(expected);
        }
        // ML-DSA-44 roster equals range_bits::FAMILIES verbatim.
        assert_eq!(range_families_for(ParameterSet::MlDsa44), FAMILIES);
        assert_eq!(
            range_planes_for(ParameterSet::MlDsa44).bits_polynomials(),
            BITS_POLYNOMIALS
        );
    }

    #[test]
    fn bit_rules_round_trip_exhaustively_on_small_domains_and_at_wide_boundaries() {
        for set in ParameterSet::ALL {
            let rp = range_planes_for(set);
            // Exhaustive check for slack, bytes, times, and quotient_digit.
            for rule in [rp.slack(), rp.bytes(), rp.times(), rp.quotient_digit()] {
                let lo = -rule.shift;
                let hi = rule.top - rule.shift;
                assert_eq!(rule.encode(lo - 1), None);
                assert_eq!(rule.encode(hi + 1), None);
                for value in lo..=hi {
                    let word = rule.encode(value).unwrap();
                    assert_eq!(rule.decode(word), Some(value));
                }
                for word in 0..(1_u32 << rule.bits) {
                    let decoded = rule.decode(word).unwrap();
                    assert!((lo..=hi).contains(&decoded));
                }
                assert_eq!(rule.decode(1_u32 << rule.bits), None);
            }
            // Boundary + strided sample check for response z and low part L.
            for rule in [rp.response(), rp.low()] {
                let lo = -rule.shift;
                let hi = rule.top - rule.shift;
                assert_eq!(rule.encode(lo - 1), None);
                assert_eq!(rule.encode(hi + 1), None);
                let half = rule.half() - rule.shift;
                let tw = rule.top_weight() - rule.shift;
                let probes = [lo, lo + 1, -1, 0, 1, tw - 1, tw, half - 1, half, hi - 1, hi];
                for value in probes {
                    if (lo..=hi).contains(&value) {
                        let word = rule.encode(value).unwrap();
                        assert_eq!(rule.decode(word), Some(value));
                    }
                }
                let step = (rule.top / 257).max(1);
                let mut shifted = 0_i64;
                while shifted <= rule.top {
                    let value = shifted - rule.shift;
                    let word = rule.encode(value).unwrap();
                    assert_eq!(rule.decode(word), Some(value));
                    shifted += step;
                }
                // Extreme bit words: all-zero, max-low, top-bit-only, all-ones.
                let mask = (1_u32 << rule.bits) - 1;
                let half_u = 1_u32 << (rule.bits - 1);
                for word in [0, half_u - 1, half_u, mask] {
                    let decoded = rule.decode(word).unwrap();
                    assert!((lo..=hi).contains(&decoded));
                }
                assert_eq!(rule.decode(1_u32 << rule.bits), None);
            }
        }
    }

    #[test]
    fn plane_addresses_are_disjoint_and_cover_every_polynomial_for_all_sets() {
        for set in ParameterSet::ALL {
            let rp = range_planes_for(set);
            let local_cells = 1_usize << rp.local_variables();
            let mut used = vec![vec![false; local_cells]; rp.bits_polynomials()];
            let mut slot_touched = vec![false; rp.bits_polynomials()];
            for family in rp.families() {
                assert_eq!(family_slots(family), family.slots(), "{}", set.name());
                let span = 1_usize << family.free;
                for plane in 0..family.rule.bits {
                    let addr = family.address(plane);
                    slot_touched[addr.slot] = true;
                    let start = addr.cell as usize;
                    assert!(start + span <= local_cells, "{}", set.name());
                    for cell in &mut used[addr.slot][start..start + span] {
                        assert!(!*cell, "{} overlap at slot {}", set.name(), addr.slot);
                        *cell = true;
                    }
                }
            }
            assert!(slot_touched.iter().all(|&seen| seen), "{}", set.name());
        }
    }

    #[test]
    fn bit_rule_for_satisfies_bit_rule_new_semantics_for_all_sets() {
        use dovetail_commitment::mldsa::aggregate::range_bits::{MAX_BITS, PLANES};

        const INSTALLED_MAX_BITS: usize = 18;
        const WIDE_RESPONSE_BITS: u32 = 20;
        assert_eq!(MAX_BITS, INSTALLED_MAX_BITS);
        assert!(WIDE_RESPONSE_BITS as usize > MAX_BITS);
        assert!(WIDE_RESPONSE_BITS as usize <= PLANES);

        for set in ParameterSet::ALL {
            let rp = range_planes_for(set);
            for family in rp.families() {
                let rule = family.rule;
                let name = format!("{}:{}", set.name(), rule.name);
                // Exact checks of `BitRule::new` besides the `MAX_BITS` cap.
                assert!(rule.top >= 1, "{name}");
                let mut expected_bits = 1_u32;
                while rule.top >> expected_bits != 0 {
                    expected_bits += 1;
                }
                assert_eq!(rule.bits, expected_bits, "{name}");
                assert_eq!(rule.top >> rule.bits, 0, "{name}");
                assert_ne!(rule.top >> (rule.bits - 1), 0, "{name}");
                assert!(rule.bits as usize <= PLANES, "{name}");

                // Only the 20-bit shifted response of MlDsa65/MlDsa87 exceeds `MAX_BITS`.
                let exceeds_cap = matches!(set, ParameterSet::MlDsa65 | ParameterSet::MlDsa87)
                    && rule.name == "z";
                assert_eq!(rule.bits as usize > MAX_BITS, exceeds_cap, "{name}");
                if exceeds_cap {
                    assert_eq!(rule.bits, WIDE_RESPONSE_BITS, "{name}");
                }

                // Weight and interval invariants of `BitRule`.
                let half = 1_i64 << (rule.bits - 1);
                assert_eq!(rule.half(), half, "{name}");
                assert!(half <= rule.top && rule.top < 2 * half, "{name}");
                let top_weight = rule.top + 1 - half;
                assert_eq!(rule.top_weight(), top_weight, "{name}");
                assert!((1..=half).contains(&top_weight), "{name}");
                let weight_sum: u64 = (0..rule.bits).map(|bit| rule.weight(bit)).sum();
                assert_eq!(weight_sum, rule.top.cast_unsigned(), "{name}");
                assert!(rule.contains(-rule.shift), "{name}");
                assert!(rule.contains(rule.top - rule.shift), "{name}");
                assert!(!rule.contains(-rule.shift - 1), "{name}");
                assert!(!rule.contains(rule.top - rule.shift + 1), "{name}");
            }
        }
    }

    #[test]
    fn ml_dsa_44_sampler_constants_match_derive_layout_sources() {
        use crate::challenge::derive::layout::{SamplerLayout, CAP, OUTPUT_BYTES};

        assert_eq!(ParameterSet::MlDsa44.challenge_blocks(), 1);
        assert_eq!(SAMPLER_BLOCK_BYTES, OUTPUT_BYTES);
        assert_eq!(sampler_candidate_cap(ParameterSet::MlDsa44), CAP);
        assert_eq!(
            2 * sampler_candidate_cap(ParameterSet::MlDsa44),
            SamplerLayout::for_set(ParameterSet::MlDsa44).byte_cells_per_record()
        );
        assert_eq!(SAMPLER_SIGN_BYTES, OUTPUT_BYTES - CAP);
        assert_eq!(SAMPLER_SIGN_BYTES, core::mem::size_of::<u64>());
    }
}
