//! Per-set source coordinates for the F4 and F5 claims.

use super::set_roster::source_layout;
use crate::hash::layout::{BITS_PER_BYTE, LANE_BITS};
use crate::params::{ParamSet, FIRST_DRAW_COUNT};
use dovetail_mldsa::ParameterSet;

/// First hash-source bit of the 64-bit sign word.
///
/// The descriptor places block zero at the final stream for one block and in
/// sampler cut 1 for two blocks (dovetail-hash/src/layout.rs:752-762,784-793).
#[must_use]
pub const fn sign_word_base(set: ParameterSet) -> usize {
    source_layout(set).sign_word_offset()
}

/// Hash-source coordinate for bit `h` of live draw byte `t`, low bit first.
///
/// Stream order runs across the block boundary at draw 128. The descriptor
/// translates this to source order (dovetail-hash/src/layout.rs:764-782).
///
/// # Panics
/// Panics if `t` exceeds the last live draw or `h` exceeds 7.
#[must_use]
pub const fn draw_byte_bit(set: ParameterSet, t: usize, h: usize) -> usize {
    assert!(t < crate::live_draws(set), "draw slot out of range");
    assert!(h < BITS_PER_BYTE, "draw bit out of range");
    source_layout(set).stream_bit_offset(LANE_BITS + BITS_PER_BYTE * t + h)
}

/// The first squeeze reserves its first lane for signs. Each draw byte
/// lies entirely in one squeeze, even at the split between source intervals.
#[must_use]
pub const fn draw_byte_start<P: ParamSet>(slot: usize) -> usize {
    assert!(slot < P::LIVE_DRAWS, "draw slot out of range");
    if slot < FIRST_DRAW_COUNT {
        P::DRAW_BYTES_OFFSET + slot * BITS_PER_BYTE
    } else {
        P::SECOND_DRAW_OFFSET + (slot - FIRST_DRAW_COUNT) * BITS_PER_BYTE
    }
}

#[cfg(test)]
mod tests {
    use super::{draw_byte_bit, sign_word_base, ParameterSet};
    use crate::bit_table::set_roster::set_roster;
    use crate::bit_table::HashSchedule;
    use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
    use std::collections::{BTreeMap, BTreeSet};
    use std::ops::Range;

    #[test]
    fn marker_offsets_match_source_order() {
        fn check<P: ParamSet>() {
            for slot in 0..P::LIVE_DRAWS {
                for bit in 0..8 {
                    assert_eq!(
                        super::draw_byte_start::<P>(slot) + bit,
                        draw_byte_bit(P::SET, slot, bit)
                    );
                }
            }
        }
        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    // Half-open hash-source intervals in sampler consumption order.
    struct Intervals {
        set: ParameterSet,
        signs: Range<usize>,
        first_draws: Range<usize>,
        second_draws: Range<usize>,
    }

    const TWO_BLOCK: [Intervals; 2] = [
        Intervals {
            set: ParameterSet::MlDsa65,
            signs: 30_016..30_080,
            first_draws: 30_080..31_104,
            second_draws: 6144..7232,
        },
        Intervals {
            set: ParameterSet::MlDsa87,
            signs: 38_592..38_656,
            first_draws: 38_656..39_680,
            second_draws: 8192..9280,
        },
    ];

    #[test]
    fn single_block_matches_f4_and_f5() {
        let set = ParameterSet::MlDsa44;

        // claims.rs:243-247,544-551,741-748 read the first 39 sign bits.
        assert_eq!(MlDsa44::TAU, 39);
        assert_eq!(MlDsa44::SIGN_BITS_OFFSET, 6144);
        for u in 0..MlDsa44::TAU {
            assert_eq!(sign_word_base(set) + u, MlDsa44::SIGN_BITS_OFFSET + u);
        }

        // claims.rs:235-241,536-542,725-735 scatter these 128 bytes.
        assert_eq!(MlDsa44::DRAW_BYTES_OFFSET, 6208);
        for t in 0..128 {
            for h in 0..8 {
                assert_eq!(
                    draw_byte_bit(set, t, h),
                    MlDsa44::DRAW_BYTES_OFFSET + 8 * t + h
                );
            }
        }
    }

    #[test]
    fn single_block_matches_column_pairs() {
        // Read the first 23 half-slices in physical order. The unused high
        // half of the twelfth slice has no column (claims.rs:224-232).
        let rounds = HashSchedule::Rounds12;
        let roster = set_roster(ParameterSet::MlDsa44, rounds);
        let origin = rounds.layout_for::<MlDsa44>().off_sampler;
        for flat in 0..23 * 128 {
            let column = flat / 128;
            let slot = flat % 128;
            let expected = (origin + flat / 256, flat % 256);
            assert_eq!(roster.sampler_cell(column, slot), expected);
        }
    }

    #[test]
    fn two_block_addresses_follow_the_reported_stream_order() {
        for case in &TWO_BLOCK {
            for (u, address) in case.signs.clone().enumerate() {
                assert_eq!(sign_word_base(case.set) + u, address);
            }
            let draws = case.first_draws.clone().chain(case.second_draws.clone());
            for (stream_bit, address) in draws.enumerate() {
                let (t, h) = (stream_bit / 8, stream_bit % 8);
                assert_eq!(draw_byte_bit(case.set, t, h), address, "slot {t}, bit {h}");
            }
        }
    }

    // Check the unordered image separately from byte order so the shifted-base
    // control exercises the same containment and exact-coverage checks.
    fn check_draw_image(
        case: &Intervals,
        map: impl Fn(ParameterSet, usize, usize) -> usize,
    ) -> Result<(), &'static str> {
        let mut image = BTreeSet::new();
        for t in 0..264 {
            for h in 0..8 {
                let address = map(case.set, t, h);
                if case.signs.contains(&address) {
                    return Err("draw overlaps sign word");
                }
                if !case.first_draws.contains(&address) && !case.second_draws.contains(&address) {
                    return Err("draw outside squeeze blocks");
                }
                if !image.insert(address) {
                    return Err("duplicate draw address");
                }
            }
        }

        let expected: BTreeSet<_> = case
            .first_draws
            .clone()
            .chain(case.second_draws.clone())
            .collect();
        if image != expected {
            return Err("incomplete draw image");
        }
        Ok(())
    }

    #[test]
    fn all_draw_bits_cover_exactly_the_two_draw_intervals() {
        for case in &TWO_BLOCK {
            assert_eq!(
                check_draw_image(case, draw_byte_bit),
                Ok(()),
                "{:?}",
                case.set
            );
        }
    }

    #[test]
    fn image_check_rejects_a_second_base_shifted_by_one_byte() {
        for case in &TWO_BLOCK {
            let shifted = |set, t, h| {
                let address = draw_byte_bit(set, t, h);
                if t < 128 {
                    address
                } else {
                    address + 8
                }
            };
            assert_eq!(
                check_draw_image(case, shifted),
                Err("draw outside squeeze blocks")
            );
        }
    }

    #[test]
    fn split_packing_fills_each_column_and_the_live_tail() {
        // Enumerate the writers, then inspect the owner of each physical cell.
        // In the tail, consecutive columns own groups of eight bits
        // starting at logical slot 256.
        for (set, origin) in [(ParameterSet::MlDsa65, 356), (ParameterSet::MlDsa87, 472)] {
            let roster = set_roster(set, HashSchedule::Rounds12);
            let mut owners = BTreeMap::new();
            for column in 0..23 {
                for slot in 0..264 {
                    let address = roster.sampler_cell(column, slot);
                    assert_eq!(owners.insert(address, (column, slot)), None);
                }
            }

            for slice in origin..origin + 23 {
                for bit in 0..256 {
                    assert_eq!(owners.remove(&(slice, bit)), Some((slice - origin, bit)));
                }
            }
            let last_slice = origin + 23;
            for bit in 0..184 {
                let expected = (bit / 8, 256 + bit % 8);
                assert_eq!(owners.remove(&(last_slice, bit)), Some(expected));
            }
            for bit in 184..256 {
                assert!(!owners.contains_key(&(last_slice, bit)));
            }
            assert!(owners.is_empty());
        }
    }

    #[test]
    #[should_panic(expected = "draw slot out of range")]
    fn one_block_has_no_draw_128() {
        let _ = draw_byte_bit(ParameterSet::MlDsa44, 128, 0);
    }

    #[test]
    #[should_panic(expected = "draw slot out of range")]
    fn two_blocks_have_no_draw_264() {
        let _ = draw_byte_bit(ParameterSet::MlDsa65, 264, 0);
    }

    #[test]
    #[should_panic(expected = "draw bit out of range")]
    fn bit_eight_cannot_alias_the_next_byte() {
        let _ = draw_byte_bit(ParameterSet::MlDsa87, 0, 8);
    }

    #[test]
    #[should_panic(expected = "sampler slot out of range")]
    fn split_packing_has_no_slot_264() {
        let roster = set_roster(ParameterSet::MlDsa87, HashSchedule::Rounds12);
        let _ = roster.sampler_cell(0, 264);
    }

    #[test]
    #[should_panic(expected = "sampler column out of range")]
    fn column_23_cannot_alias_the_tail_slice() {
        let roster = set_roster(ParameterSet::MlDsa65, HashSchedule::Rounds12);
        let _ = roster.sampler_cell(23, 0);
    }
}
