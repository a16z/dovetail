//! The rule of a range as bits on every value and every word of both ranges.
use super::*;
use crate::mldsa::{mldsa44, mldsa65, mldsa87};

/// The weighted sum of the bits of `word` under `weights`.
fn weighted(weights: &[u64], word: u32) -> i64 {
    let sum: u64 = weights
        .iter()
        .enumerate()
        .map(|(bit, weight)| weight * u64::from((word >> bit) & 1))
        .sum();
    i64::try_from(sum).unwrap()
}

/// Every cell of the range has its canonical word, the word recomposes to
/// the cell, and the cells next to the range and far from it have none.
fn every_value_round_trips(rule: BitRule, weights: &[u64]) {
    let (lo, hi) = (-rule.shift, rule.top - rule.shift);
    let mut values = 0_i64;
    for value in lo..=hi {
        assert!(rule.contains(value));
        let word = rule.encode(value).unwrap();
        assert_eq!(word >> rule.bits, 0, "{} at {value}", rule.name);
        let shifted = value + rule.shift;
        let canonical = if shifted < rule.half() {
            shifted
        } else {
            rule.half() + (shifted - rule.top_weight())
        };
        assert_eq!(i64::from(word), canonical, "{} at {value}", rule.name);
        assert_eq!(rule.decode(word), Some(value), "{} at {value}", rule.name);
        assert_eq!(weighted(weights, word) - rule.shift, value);
        values += 1;
    }
    assert_eq!(values, rule.top + 1);
    for outside in [
        lo - 1,
        hi + 1,
        lo - (1 << 18),
        hi + (1 << 18),
        i64::MIN,
        i64::MAX,
    ] {
        assert!(!rule.contains(outside));
        assert_eq!(rule.encode(outside), None, "{} at {outside}", rule.name);
    }
}

/// Every word of the rule's bits stands for a cell of the range, by the
/// weights and by `decode` alike, and a word with a higher bit for none.
fn every_word_decodes_into_the_range(rule: BitRule, weights: &[u64]) {
    let (lo, hi) = (-rule.shift, rule.top - rule.shift);
    let mut reached = vec![false; usize::try_from(rule.top + 1).unwrap()];
    for word in 0..1_u32 << rule.bits {
        let value = rule.decode(word).unwrap();
        assert!((lo..=hi).contains(&value), "{} word {word}", rule.name);
        assert_eq!(weighted(weights, word) - rule.shift, value);
        // The canonical word of the cell stands for the same cell.
        let canonical = rule.encode(value).unwrap();
        assert_eq!(rule.decode(canonical), Some(value));
        reached[usize::try_from(value - lo).unwrap()] = true;
    }
    assert!(reached.iter().all(|&cell| cell));
    for word in [1_u32 << rule.bits, (1 << rule.bits) + 1, u32::MAX] {
        assert_eq!(rule.decode(word), None, "{} word {word}", rule.name);
    }
}

#[test]
fn constants_of_the_response_and_of_the_low_part() {
    assert_eq!(
        (RESPONSE.name, RESPONSE.shift, RESPONSE.top, RESPONSE.bits),
        ("z", 130_993, 261_986, 18)
    );
    assert_eq!(RESPONSE.half(), 131_072);
    assert_eq!(RESPONSE.top_weight(), 130_915);
    assert_eq!(
        (LOW.name, LOW.shift, LOW.top, LOW.bits),
        ("L", 0, 95_231, 17)
    );
    assert_eq!(LOW.half(), 65_536);
    assert_eq!(LOW.top_weight(), 29_696);
    assert_eq!(RESPONSE.bits as usize, RESPONSE_BITS);
    assert_eq!(LOW.bits as usize, LOW_BITS);
    const { assert!(RESPONSE_BITS <= MAX_BITS && LOW_BITS <= MAX_BITS) };
    const { assert!(MAX_BITS <= PLANES) };
    assert_eq!(PLANES, 32);
}

#[test]
fn weights_are_binary_below_the_highest_bit_and_sum_to_the_top_of_the_range() {
    for (rule, weights) in [(RESPONSE, &RESPONSE_WEIGHTS[..]), (LOW, &LOW_WEIGHTS[..])] {
        assert_eq!(weights.len(), rule.bits as usize);
        let (highest, binary) = weights.split_last().unwrap();
        for (bit, &weight) in binary.iter().enumerate() {
            assert_eq!(weight, 1 << bit);
        }
        assert_eq!(i64::try_from(*highest).unwrap(), rule.top_weight());
        assert_eq!(
            i64::try_from(weights.iter().sum::<u64>()).unwrap(),
            rule.top
        );
        assert_eq!(rule.weights().collect::<Vec<_>>(), weights);
        for (bit, &weight) in (0..rule.bits).zip(weights) {
            assert_eq!(rule.weight(bit), weight);
        }
    }
    assert_eq!(RESPONSE_WEIGHTS[17], 130_915);
    assert_eq!(LOW_WEIGHTS[16], 29_696);
}

#[test]
fn every_value_of_the_response_round_trips() {
    every_value_round_trips(RESPONSE, &RESPONSE_WEIGHTS);
}

#[test]
fn every_value_of_the_low_part_round_trips() {
    every_value_round_trips(LOW, &LOW_WEIGHTS);
}

#[test]
fn every_word_of_18_bits_decodes_into_the_range_of_the_response() {
    every_word_decodes_into_the_range(RESPONSE, &RESPONSE_WEIGHTS);
}

#[test]
fn every_word_of_17_bits_decodes_into_the_range_of_the_low_part() {
    every_word_decodes_into_the_range(LOW, &LOW_WEIGHTS);
}

#[test]
fn the_ends_and_the_two_seams_of_each_range_have_the_stated_words() {
    // Shifted values around `half` and around the top weight, and both ends.
    assert_eq!(RESPONSE.encode(-130_993), Some(0));
    assert_eq!(RESPONSE.encode(0), Some(130_993));
    assert_eq!(RESPONSE.encode(131_071 - 130_993), Some(131_071));
    assert_eq!(RESPONSE.encode(131_072 - 130_993), Some(131_072 + 157));
    assert_eq!(RESPONSE.encode(130_993), Some((1 << 18) - 1));
    assert_eq!(LOW.encode(0), Some(0));
    assert_eq!(LOW.encode(65_535), Some(65_535));
    assert_eq!(LOW.encode(65_536), Some(65_536 + 35_840));
    assert_eq!(LOW.encode(95_231), Some((1 << 17) - 1));
    // A value from the top weight to `half - 1` has a second word, with the
    // highest bit set, that stands for the same cell.
    assert_eq!(LOW.decode(1 << 16), Some(29_696));
    assert_eq!(LOW.encode(29_696), Some(29_696));
    assert_eq!(RESPONSE.decode(1 << 17), Some(130_915 - 130_993));
}

#[test]
fn constants_of_the_bytes_the_times_the_slack_and_the_quotient_digit() {
    for (rule, name, shift, top, bits, top_weight) in [
        (BYTES, "sampler_bytes", 0, 255, 8, 128),
        (TIMES, "sampler_times", 0, 63, 6, 32),
        (SLACK, "slack", 0, 80, 7, 17),
        (QUOTIENT_DIGIT, "quotient_digit", 4, 7, 3, 4),
    ] {
        assert_eq!(
            (rule.name, rule.shift, rule.top, rule.bits),
            (name, shift, top, bits)
        );
        assert_eq!(rule.top_weight(), top_weight, "{name}");
    }
    assert_eq!(
        SLACK.weights().collect::<Vec<_>>(),
        [1, 2, 4, 8, 16, 32, 17]
    );
    assert_eq!(QUOTIENT_DIGIT.weights().collect::<Vec<_>>(), [1, 2, 4]);
    assert!(QUOTIENT_DIGIT.contains(-4) && QUOTIENT_DIGIT.contains(3));
    assert!(!QUOTIENT_DIGIT.contains(-5) && !QUOTIENT_DIGIT.contains(4));
    assert_eq!((QUOTIENT_BITS, QUOTIENT_DIGITS), (3, 12));
    assert_eq!((QUOTIENT_DIGIT_VARIABLES, QUOTIENT_DIGIT_BASE), (4, 8));
    assert_eq!(QUOTIENT_SHIFT_SUM, 4 * ((1_u64 << 36) - 1) / 7);
}

#[test]
fn every_value_and_every_word_of_the_four_small_rules_round_trips() {
    for rule in [BYTES, TIMES, SLACK, QUOTIENT_DIGIT] {
        let weights: Vec<u64> = rule.weights().collect();
        every_value_round_trips(rule, &weights);
        every_word_decodes_into_the_range(rule, &weights);
    }
    // The slack alone has a top weight that is not binary: the values 17 to
    // 63 have a second word, and no word stands for 81.
    assert_eq!(SLACK.decode(1 << 6), Some(17));
    assert_eq!(SLACK.encode(80), Some((1 << 7) - 1));
    assert_eq!(SLACK.encode(81), None);
}

const SELECTED: [[BitRule; 3]; 3] = [
    [
        mldsa44::SELECTED_RESPONSE,
        mldsa44::SELECTED_LOW,
        mldsa44::SELECTED_SLACK,
    ],
    [
        mldsa65::SELECTED_RESPONSE,
        mldsa65::SELECTED_LOW,
        mldsa65::SELECTED_SLACK,
    ],
    [
        mldsa87::SELECTED_RESPONSE,
        mldsa87::SELECTED_LOW,
        mldsa87::SELECTED_SLACK,
    ],
];

#[test]
fn selected_range_endpoints() {
    for ([response, low, slack], (bound, low_top, slack_top)) in SELECTED.into_iter().zip([
        (130_993, 95_231, 80),
        (524_091, 261_887, 55),
        (524_167, 261_887, 75),
    ]) {
        for (rule, lo, hi) in [
            (response, -bound, bound),
            (low, 0, low_top),
            (slack, 0, slack_top),
        ] {
            for (value, word) in [(lo, 0), (hi, (1 << rule.bits) - 1)] {
                assert!(rule.contains(value));
                assert_eq!(rule.encode(value), Some(word), "{}", rule.name);
                assert_eq!(rule.decode(word), Some(value), "{}", rule.name);
            }
            for value in [lo - 1, hi + 1] {
                assert!(!rule.contains(value));
                assert_eq!(rule.encode(value), None, "{}", rule.name);
            }
        }
    }
}

#[test]
fn selected_plane_patterns_decode_in_range() {
    for rule in SELECTED.into_iter().flatten() {
        let weights: Vec<_> = rule.weights().collect();
        let low_bits = rule.bits - 4;
        let mask = (1_u32 << low_bits) - 1;
        for prefix in 0_u32..16 {
            for low in [0, mask, mask & 0x5555_5555, mask & 0xaaaa_aaaa] {
                let word = (prefix << low_bits) | low;
                let value = weighted(&weights, word) - rule.shift;
                assert!(rule.contains(value), "{} word {word}", rule.name);
                assert_eq!(rule.decode(word), Some(value));
                let canonical = rule.encode(value).unwrap();
                assert_eq!(rule.decode(canonical), Some(value));
            }
        }
        // At the start of the overlap, the top-only word and the canonical
        // low word decode to the same value.
        let low_word = u32::try_from(rule.top_weight()).unwrap();
        let high_word = 1 << (rule.bits - 1);
        assert!(low_word < high_word);
        let value = rule.top_weight() - rule.shift;
        assert_eq!(rule.decode(high_word), Some(value));
        assert_eq!(rule.encode(value), Some(low_word));
        assert_eq!(rule.decode(low_word), Some(value));
    }
}

#[test]
#[should_panic(expected = "unsupported range")]
fn legacy_constructor_refuses_twenty_planes() {
    BitRule::new("z", 0, (1 << 20) - 1);
}

#[test]
fn wide_constructor_accepts_twenty_planes() {
    let rule = BitRule::new_wide("z", 0, (1 << 20) - 1);
    assert_eq!(rule.bits, 20);
    assert_eq!(rule.encode(rule.top), Some((1 << 20) - 1));
}

#[test]
#[should_panic(expected = "unsupported range")]
fn wide_constructor_refuses_twenty_one_planes() {
    BitRule::new_wide("z", 0, 1 << 20);
}

#[test]
#[should_panic(expected = "shift outside range")]
fn wide_constructor_requires_a_range_containing_zero() {
    BitRule::new_wide("z", 8, 7);
}

#[test]
fn selected_rules_have_the_expected_ranges_and_plane_weights() {
    for (selected, expected) in SELECTED.into_iter().zip([
        [
            ("z", 130_993, 261_986, 18, 130_915),
            ("L", 0, 95_231, 17, 29_696),
            ("slack", 0, 80, 7, 17),
        ],
        [
            ("z", 524_091, 1_048_182, 20, 523_895),
            ("L", 0, 261_887, 18, 130_816),
            ("slack", 0, 55, 6, 24),
        ],
        [
            ("z", 524_167, 1_048_334, 20, 524_047),
            ("L", 0, 261_887, 18, 130_816),
            ("slack", 0, 75, 7, 12),
        ],
    ]) {
        for (rule, (name, shift, top, bits, highest)) in selected.into_iter().zip(expected) {
            assert_eq!(
                (rule.name, rule.shift, rule.top, rule.bits),
                (name, shift, top, bits)
            );
            for bit in 0..bits - 1 {
                assert_eq!(rule.weight(bit), 1 << bit, "{name} bit {bit}");
            }
            assert_eq!(rule.weight(bits - 1), highest, "{name}");
        }
    }
}

/// The families in the order of their polynomials, with the polynomials,
/// the free coordinates and the first and last plane address of each.
#[test]
fn families_have_the_stated_polynomials_and_addresses() {
    assert_eq!((BITS_POLYNOMIALS, LOCAL_VARIABLES), (38, 10));
    let address = |slot, cell| PlaneAddress { slot, cell };
    // Rule, first polynomial, polynomials, free coordinates, the address of
    // the first plane and that of the last.
    let expected = [
        (RESPONSE, 0, 18, 10, address(0, 0), address(17, 0)),
        (LOW, 18, 17, 10, address(18, 0), address(34, 0)),
        (BYTES, 35, 2, 8, address(35, 0), address(36, 768)),
        (TIMES, 37, 1, 6, address(37, 0), address(37, 320)),
        (SLACK, 37, 1, 0, address(37, 512), address(37, 518)),
    ];
    for (family, (rule, first, slots, free, low, high)) in FAMILIES.into_iter().zip(expected) {
        assert_eq!(family.rule, rule);
        assert_eq!(
            (family.first_slot, family.slots(), family.free),
            (first, slots, free),
            "{}",
            rule.name
        );
        assert_eq!(family.address(0), low, "{}", rule.name);
        assert_eq!(family.address(rule.bits - 1), high, "{}", rule.name);
        assert_eq!(family.variables(15), free + 15);
        for plane in 0..rule.bits {
            let PlaneAddress { slot, cell } = family.address(plane);
            assert!(slot < BITS_POLYNOMIALS);
            // The low `free` bits of the cell offset are clear.
            assert_eq!(cell & ((1 << family.free) - 1), 0);
        }
    }
    assert_eq!(FAMILIES[FAMILY_RESPONSE].rule, RESPONSE);
    assert_eq!(FAMILIES[FAMILY_LOW].rule, LOW);
    assert_eq!(FAMILIES[FAMILY_BYTES].rule, BYTES);
    assert_eq!(FAMILIES[FAMILY_TIMES].rule, TIMES);
    assert_eq!(FAMILIES[FAMILY_SLACK].rule, SLACK);
    // Plane 5 of the bytes: the second polynomial, the second quarter.
    assert_eq!(FAMILIES[FAMILY_BYTES].address(5), address(36, 256));
}

/// No local cell of a polynomial belongs to two planes. The polynomials 0
/// to 36 are filled; the polynomial 37 holds 384 cells of the times and 7
/// of the slack, and 633 of its 1,024 local cells belong to no plane: the
/// 128 below 512 at the plane indices 6 and 7 of the times, and the 505
/// from 519 on.
#[test]
fn plane_addresses_are_pairwise_disjoint() {
    let local = 1_usize << LOCAL_VARIABLES;
    let mut owner = vec![None; BITS_POLYNOMIALS * local];
    let mut cells = [0_usize; 5];
    for (index, family) in FAMILIES.into_iter().enumerate() {
        for plane in 0..family.rule.bits {
            let PlaneAddress { slot, cell } = family.address(plane);
            for low in 0..1_usize << family.free {
                let place = &mut owner[slot * local + (cell as usize | low)];
                assert_eq!(*place, None, "{} plane {plane}", family.rule.name);
                *place = Some((index, plane));
                cells[index] += 1;
            }
        }
    }
    assert_eq!(cells, [18 * 1024, 17 * 1024, 2048, 384, 7]);
    let unused: Vec<usize> = (0..BITS_POLYNOMIALS)
        .map(|slot| {
            owner[slot * local..(slot + 1) * local]
                .iter()
                .filter(|place| place.is_none())
                .count()
        })
        .collect();
    assert!(unused[..37].iter().all(|&count| count == 0));
    assert_eq!(unused[37], 633);
    let last = &owner[37 * local..];
    let unused_below = last[..512].iter().filter(|place| place.is_none()).count();
    assert_eq!((unused_below, 633 - unused_below), (128, 505));
    for (cell, place) in last.iter().enumerate().skip(512) {
        assert_eq!(place.is_some(), cell < 519, "{cell}");
    }
}
