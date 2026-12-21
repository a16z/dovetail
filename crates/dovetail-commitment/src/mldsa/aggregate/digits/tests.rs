use super::*;

/// Honest inclusive range and step of each column of small, mid and large, in
/// roster order: the sign bit, the hint step, the wrap; the bytes of sampler
/// A; the bytes of sampler B.
const HONEST: [(i64, i64, i64); 5] = [(0, 1, 1), (-1, 1, 1), (-1, 1, 1), (0, 255, 1), (0, 255, 1)];

fn recompose(column: ColumnDigits, value: i64) -> i64 {
    let digits: Vec<_> = (0..column.depth)
        .map(|digit| column.digit(value, digit))
        .collect();
    assert!(digits.iter().all(|digit| (-4..=3).contains(digit)));
    let sum = digits
        .iter()
        .rev()
        .fold(0_i64, |sum, &digit| 8 * sum + i64::from(digit));
    column.scale * sum + column.offset
}

/// The division rule: round `(value - offset) / scale` at position `digit`,
/// then take the balanced residue modulo eight.
fn division_digit(column: ColumnDigits, value: i64, digit: u32) -> i8 {
    let radix = 1_i64 << (3 * digit);
    let bias = 4 * (radix - 1) / 7;
    let shifted = value - column.offset;
    let reduced = if column.scale == 1 {
        shifted
    } else {
        shifted / column.scale
    };
    let quotient = (reduced + bias).div_euclid(radix);
    ((quotient + 4).rem_euclid(8) - 4) as i8
}

#[test]
fn shift_and_mask_digits_equal_the_division_rule_on_every_column_kind() {
    for size in [
        AggregateSize::N256,
        AggregateSize::N1024,
        AggregateSize::N32768,
    ] {
        // The bit groups share the unit-depth, zero-offset rule of the sign column.
        for group in ordinary_digits(size) {
            for column in group.columns {
                let (lo, hi) = column.committed_interval();
                let margin = 64 * column.scale + 7;
                // Every integer up to depth six; above it a stride, longer
                // past depth nine, and both ends.
                let stride = match column.depth {
                    0..=6 => 1,
                    7..=9 => 4099,
                    _ => 4099 * 513,
                };
                let ends = (lo - margin..=lo + margin).chain(hi - margin..=hi + margin);
                let values: Vec<i64> = (lo - margin..=hi + margin)
                    .step_by(stride)
                    .chain(ends)
                    .collect();
                let mut storage = vec![vec![0_i8; values.len()]; column.depth as usize];
                let mut planes: Vec<_> = storage.iter_mut().map(Vec::as_mut_slice).collect();
                column.digit_planes(&values, &mut planes);
                for (digit, plane) in (0..column.depth).zip(&storage) {
                    for (cell, value) in plane.iter().zip(&values) {
                        let expected = division_digit(*column, *value, digit);
                        assert_eq!(column.digit(*value, digit), expected, "{value}");
                        assert_eq!(*cell, expected, "{value}");
                    }
                }
            }
        }
    }
}

#[test]
#[should_panic(expected = "assertion failed")]
fn roster_constructor_rejects_an_interval_outside_its_group() {
    let columns = &[ColumnDigits {
        name: "sampler_A",
        depth: 5,
        scale: 1,
        offset: 0,
    }];
    OrdinaryDigits::new(columns, Some(9), 4);
}

#[test]
#[should_panic(expected = "unsupported ordinary digit depth")]
fn roster_constructor_rejects_an_unsupported_depth() {
    let columns = &[ColumnDigits {
        name: "sampler_A",
        depth: 13,
        scale: 1,
        offset: 0,
    }];
    OrdinaryDigits::new(columns, Some(9), 12);
}

#[test]
fn committed_intervals_hold_the_honest_ranges_inside_the_group_intervals() {
    let containing = [(-4, 3), (-2340, 1755), (-1_198_372, 898_779)];
    let envelopes = [(-2, 1), (-256, 255), (-131_072, 131_071)];
    let groups = ordinary_digits(AggregateSize::N256);
    let columns = groups[..3].iter().flat_map(|group| group.columns);
    for (column, (lo, hi, step)) in columns.zip(HONEST) {
        for value in [lo, hi, lo + step] {
            assert!(column.contains(value), "{}", column.name);
            assert_eq!(recompose(*column, value), value, "{}", column.name);
        }
        // One digit fewer cannot hold the honest values under any offset.
        let fewer = 1_i64 << (3 * (column.depth - 1));
        assert!((hi - lo) / step >= fewer, "{}", column.name);
        let (low, high) = column.committed_interval();
        assert_eq!(recompose(*column, low), low, "{}", column.name);
        assert_eq!(recompose(*column, high), high, "{}", column.name);
        assert!(!column.contains(low - column.scale) && !column.contains(high + column.scale));
        if column.scale > 1 {
            assert!(!column.contains(low + 1), "{}", column.name);
        }
    }
    for ((group, interval), envelope) in groups.into_iter().zip(containing).zip(envelopes) {
        assert_eq!(group.envelope(), envelope);
        for column in group.columns {
            let (low, high) = column.committed_interval();
            assert!(interval.0 <= low && high <= interval.1, "{}", column.name);
        }
    }
    assert_eq!(digit_interval(0), Some((0, 0)));
    assert_eq!(digit_interval(13), None);
    assert_eq!(digit_interval(u32::MAX), None);
}

#[test]
fn zero_cells_commit_the_digits_of_the_negated_offset() {
    let groups = ordinary_digits(AggregateSize::N256);
    let digits = |column: ColumnDigits| -> Vec<i8> {
        (0..column.depth)
            .map(|digit| column.digit(0, digit))
            .collect()
    };
    assert_eq!(digits(groups[0].columns[1]), [0]);
    assert_eq!(digits(groups[1].columns[0]), [-4, -4, 0]);
    assert_eq!(groups[2].columns.len(), 1);
    assert_eq!(SAMPLER_B_SLOT, 0);
    assert_eq!(groups[2].columns[SAMPLER_B_SLOT].name, "sampler_B");
    assert_eq!(digits(groups[2].columns[SAMPLER_B_SLOT]), [-4, -4, 0]);
    assert_eq!(recompose(groups[2].columns[0], 0), 0);
}

#[test]
fn roster_keeps_the_lane_windows_and_has_9_ordered_slots() {
    let expected: [&[&str]; 3] = [&["s", "delta", "e"], &["sampler_A"], &["sampler_B"]];
    let depths: [&[u32]; 3] = [&[1, 1, 1], &[3], &[3]];
    let starts: [&[usize]; 3] = [&[0, 1, 2], &[0], &[0]];
    let mut total = 0;
    for (index, group) in ordinary_digits(AggregateSize::N256).into_iter().enumerate() {
        let names: Vec<_> = group.columns.iter().map(|column| column.name).collect();
        assert_eq!(names, expected[index]);
        assert_eq!(group.signed_width, Some([2, 9, 18][index]));
        let slots: Vec<_> = group.slots().collect();
        assert_eq!(slots.len(), 3);
        assert_eq!(slots.len(), group.polynomials());
        for (column, (&depth, &start)) in depths[index].iter().zip(starts[index]).enumerate() {
            assert_eq!(group.columns[column].depth, depth);
            assert_eq!(group.start(column), start);
            for digit in 0..depth {
                let slot = slots[start + digit as usize];
                assert_eq!((slot.original_slot, slot.digit), (column, digit));
            }
        }
        total += slots.len();
    }
    assert_eq!(total, 9);
}

/// The depth of a column of counts is the least whose digit interval holds
/// the largest count, `1024 * records`.
#[test]
fn count_depth_is_the_least_that_holds_the_largest_count() {
    for (size, depth) in [
        (AggregateSize::N256, 7),
        (AggregateSize::N1024, 8),
        (AggregateSize::N32768, 9),
    ] {
        assert_eq!(count_depth(size), depth);
        let n = 1024 * i64::try_from(size.records()).unwrap();
        assert!(digit_interval(depth).unwrap().1 >= n);
        assert!(digit_interval(depth - 1).unwrap().1 < n);
    }
}

#[test]
fn candidate_cell_counts_and_preallocation_rejection() {
    for (size, expected) in [
        (AggregateSize::N256, 2_359_296),
        (AggregateSize::N1024, 9_437_184),
        (AggregateSize::N32768, 301_989_888),
    ] {
        let slots: usize = ordinary_digits(size)
            .iter()
            .map(|group| group.slots().count())
            .sum();
        assert_eq!(slots, 9);
        assert_eq!(ordinary_input_cells(size), expected);
        // Four polynomials of 256 coefficients per record and digit slot.
        let from_roster = (4 * 256 * size.records() * slots) as u64;
        assert_eq!(from_roster, expected);
        let result = check_digit_capacity(size);
        if size == AggregateSize::N32768 {
            assert_eq!(result, Err(DigitCapacityError::InputCells(expected)));
        } else {
            assert_eq!(result, Ok(expected));
        }
    }
}

#[test]
fn inclusive_cell_and_variable_caps_reject_their_successors() {
    assert_eq!(MAX_ORDINARY_INPUT_CELLS, 268_435_456);
    assert_eq!(MAX_ORDINARY_VARIABLES, 25);
    assert_eq!(check_limits(268_435_456, 25), Ok(()));
    assert_eq!(
        check_limits(268_435_457, 25),
        Err(DigitCapacityError::InputCells(268_435_457))
    );
    assert_eq!(
        check_limits(268_435_456, 26),
        Err(DigitCapacityError::Variables(26))
    );
    assert_eq!(
        check_limits(u64::MAX, 25),
        Err(DigitCapacityError::InputCells(u64::MAX))
    );
    assert_eq!(
        check_limits(0, u32::MAX),
        Err(DigitCapacityError::Variables(u32::MAX))
    );
}

#[test]
fn semantic_widths_cover_every_committed_interval_without_assuming_producer_envelopes() {
    for (size, widths) in [
        (AggregateSize::N256, [3, 9, 9]),
        (AggregateSize::N1024, [3, 9, 9]),
        (AggregateSize::N32768, [3, 9, 9]),
    ] {
        let roster = ordinary_digits(size);
        assert_eq!(roster.map(OrdinaryDigits::semantic_width), widths);
        assert_eq!(roster.map(|r| r.columns.len()), SEMANTIC_SLOTS);
        for r in roster {
            let bound = 1_i64 << (r.semantic_width() - 1);
            let mut tight = false;
            for column in r.columns {
                let (lo, hi) = column.committed_interval();
                assert!(lo >= -bound && hi < bound);
                tight |= lo < -(bound / 2) || hi >= bound / 2;
            }
            assert!(tight);
        }
    }
}
