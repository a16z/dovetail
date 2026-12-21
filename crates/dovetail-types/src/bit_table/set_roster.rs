//! Slice boundaries for one parameter set and one supported hash schedule.

use super::layout::{HashSchedule, RING_COEFFICIENTS, SAMPLER_COLUMNS};
use crate::hash::layout::SourceLayout;
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
use dovetail_mldsa::ParameterSet;

/// Each field from `hash` through `residue` starts a half-open interval.
/// Its end is the next field. The residue ends at `used`, and `used..cube`
/// is absent. An empty `alignment..quotient` means there is no filler slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetRoster {
    pub hash: usize,
    pub response: usize,
    pub low: usize,
    pub sign: usize,
    pub hint: usize,
    pub wrap: usize,
    pub sampler: usize,
    pub slack: usize,
    pub alignment: usize,
    pub quotient: usize,
    pub residue: usize,
    pub used: usize,
    pub cube: usize,
    pub k: usize,
    pub l: usize,
    pub padded_blocks: usize,
    pub response_planes: usize,
    pub low_planes: usize,
    pub high_planes: usize,
    pub hash_bits: usize,
    pub squeeze_blocks: usize,
    pub sampler_slices: usize,
    pub live_draws: usize,
}

#[must_use]
pub const fn source_layout(set: ParameterSet) -> SourceLayout {
    let p = set.params();
    SourceLayout::new(
        p.k(),
        RING_COEFFICIENTS,
        p.w1_bits() as usize,
        set.challenge_blocks(),
        p.c_tilde_bytes(),
    )
}

/// Build the slice intervals from live polynomial counts and the packed source.
#[must_use]
pub const fn set_roster(set: ParameterSet, rounds: HashSchedule) -> SetRoster {
    set_roster_from_source(set, rounds, source_layout(set))
}

const fn set_roster_from_source(
    set: ParameterSet,
    _: HashSchedule,
    source: SourceLayout,
) -> SetRoster {
    let p = set.params();
    let k = p.k();
    let l = p.l();
    let padded_blocks = (if k > l { k } else { l }).next_power_of_two();
    let response_planes = (2 * (p.gamma1() - p.beta() - 1)).ilog2() as usize + 1;
    let low_planes = (p.gamma2() - 1).ilog2() as usize + 1;
    let hash_bits = source.useful_bits();
    let squeeze_blocks = source.chain().sampler_blocks();
    let live_draws = crate::live_draws(set);
    let sampler_slices = (SAMPLER_COLUMNS * live_draws).div_ceil(RING_COEFFICIENTS);

    let response = hash_bits.div_ceil(RING_COEFFICIENTS);
    let low = response + l * response_planes;
    let sign = low + k * low_planes;
    let hint = sign + k;
    let wrap = hint + k;
    let sampler = wrap + k;
    let slack = sampler + sampler_slices;
    let alignment = slack + 1;
    // The quotient starts the aligned pair of late slices.
    let quotient = alignment.next_multiple_of(2);
    let residue = quotient + 1;
    let used = residue + 1;
    SetRoster {
        hash: 0,
        response,
        low,
        sign,
        hint,
        wrap,
        sampler,
        slack,
        alignment,
        quotient,
        residue,
        used,
        cube: used.next_power_of_two(),
        k,
        l,
        padded_blocks,
        response_planes,
        low_planes,
        high_planes: p.w1_bits() as usize,
        hash_bits,
        squeeze_blocks,
        sampler_slices,
        live_draws,
    }
}

impl SetRoster {
    /// Return the slice and intra-slice bit of a live sampler cell.
    ///
    /// # Panics
    /// Panics if the column or draw is outside the live sampler.
    #[must_use]
    pub const fn sampler_cell(&self, column: usize, draw: usize) -> (usize, usize) {
        assert!(column < SAMPLER_COLUMNS, "sampler column out of range");
        assert!(draw < self.live_draws, "sampler slot out of range");
        if self.squeeze_blocks == 1 {
            (
                self.sampler + column / 2,
                (column % 2) * self.live_draws + draw,
            )
        } else if draw < RING_COEFFICIENTS {
            (self.sampler + column, draw)
        } else {
            let tail = self.live_draws - RING_COEFFICIENTS;
            (
                self.sampler + SAMPLER_COLUMNS,
                column * tail + (draw - RING_COEFFICIENTS),
            )
        }
    }
}

const fn check_geometry(set: ParameterSet, r: &SetRoster) {
    let h_slices = r.response - r.hash;
    let v_slice = r.quotient;
    assert!(r.hash == 0 && h_slices == r.hash_bits.div_ceil(RING_COEFFICIENTS));
    assert!(h_slices <= v_slice); // F8 has support on 0..h_slices.
    assert!(r.hash < r.response && r.response < r.low && r.low < r.sign);
    assert!(r.sign < r.hint && r.hint < r.wrap && r.wrap < r.sampler && r.sampler < r.slack);
    // Last legal F1 addresses include only live rows or columns.
    let last_z = r.response + (r.l - 1) * r.response_planes + (r.response_planes - 1);
    let last_low = r.low + (r.k - 1) * r.low_planes + (r.low_planes - 1);
    assert!(last_z == r.low - 1 && last_low == r.sign - 1);
    assert!(r.sign + r.k == r.hint && r.hint + r.k == r.wrap && r.wrap + r.k == r.sampler);
    assert!(r.sampler + r.sampler_slices == r.slack && r.slack + 1 == r.alignment);
    assert!(r.alignment <= v_slice && v_slice - r.alignment <= 1);
    assert!(v_slice.is_multiple_of(2) && r.residue == v_slice + 1 && r.used == r.residue + 1);
    assert!(r.used <= r.cube && r.cube == r.used.next_power_of_two());

    let source = source_layout(set);
    let p = set.params();
    assert!(r.k * RING_COEFFICIENTS * r.high_planes <= r.hash_bits); // F2
    let mut block = 0;
    while block < r.squeeze_blocks {
        // F4 can read draws from either the final block or a sampler cut.
        assert!(source.squeeze_block_offset(block) + source.final_stream_bits() <= r.hash_bits);
        block += 1;
    }
    assert!(source.sign_bit_offset(p.tau() as usize - 1) < r.hash_bits); // F5

    // F6: the hint weight fits the cells of the one slack slice, which is early.
    assert!((p.omega().ilog2() as usize) < RING_COEFFICIENTS && r.slack < v_slice);
}

const fn check_wide<P: ParamSet>(expected_hash_bits: usize, expected_used: usize) {
    let r = P::ROSTER;
    check_geometry(P::SET, &r);
    assert!(r.hash_bits == expected_hash_bits && r.squeeze_blocks == 2);
    assert!(r.response_planes == 20 && r.low_planes == 18 && r.high_planes == 4);
    assert!(r.padded_blocks == 8 && r.used == expected_used && r.cube == 512);
    assert!(r.live_draws == 264 && r.live_draws.next_power_of_two().ilog2() == 9);
    assert!(SAMPLER_COLUMNS == 23 && r.sampler_slices == 24 && r.quotient == r.alignment + 1);
    // Each column fills one slice, then eight consecutive bits in the common tail.
    let mut col = 0;
    while col < SAMPLER_COLUMNS {
        let mut draw = 0;
        while draw < r.live_draws {
            let (slice, bit) = r.sampler_cell(col, draw);
            if draw < 256 {
                assert!(slice == r.sampler + col && bit == draw);
            } else {
                assert!(slice == r.slack - 1 && bit == 8 * col + (draw - 256) && bit < 184);
            }
            draw += 1;
        }
        col += 1;
    }
    let (_, last_bit) = r.sampler_cell(22, 263);
    assert!(last_bit == 183 && RING_COEFFICIENTS == 256);
}

const _: () = {
    use super::layout::{self, mldsa44, SamplerColumn};

    // Derived PartialEq is unavailable in const evaluation. Compare sampler
    // identities including their bit/chunk ordinals and the empty half-pair.
    const fn same_column(a: Option<SamplerColumn>, b: Option<SamplerColumn>) -> bool {
        use layout::SamplerColumn as C;

        let (Some(a), Some(b)) = (a, b) else {
            return a.is_none() && b.is_none();
        };
        match (a, b) {
            (C::CounterBit(i), C::CounterBit(j))
            | (C::SlackBit(i), C::SlackBit(j))
            | (C::DrawChunkProduct(i), C::DrawChunkProduct(j))
            | (C::CounterChunkProduct(i), C::CounterChunkProduct(j)) => i == j,
            (C::Accept, C::Accept)
            | (C::ReadPlus, C::ReadPlus)
            | (C::ReadMinus, C::ReadMinus)
            | (C::Sign, C::Sign) => true,
            _ => false,
        }
    }

    const fn same_source(a: layout::SliceSource, b: layout::SliceSource) -> bool {
        use layout::SliceSource as S;

        match a {
            S::HashBits { h_index } => matches!(b, S::HashBits { h_index: i } if i == h_index),
            S::ResponseBit { module, bit } => {
                matches!(b, S::ResponseBit { module: m, bit: p } if m == module && p == bit)
            }
            S::LowPartBit { module, bit } => {
                matches!(b, S::LowPartBit { module: m, bit: p } if m == module && p == bit)
            }
            S::UseHintSign { module } => matches!(b, S::UseHintSign { module: m } if m == module),
            S::UseHintHint { module } => matches!(b, S::UseHintHint { module: m } if m == module),
            S::UseHintWrap { module } => matches!(b, S::UseHintWrap { module: m } if m == module),
            S::SamplerPair { even, odd } => {
                let S::SamplerPair { even: e, odd: o } = b else {
                    return false;
                };
                same_column(Some(even), Some(e)) && same_column(odd, o)
            }
            S::HintSlack => matches!(b, S::HintSlack),
            S::QuotientBits => matches!(b, S::QuotientBits),
            S::ResidueBits => matches!(b, S::ResidueBits),
            S::SamplerPrefix { .. } | S::SamplerTail { .. } | S::Alignment => false,
            S::Absent => matches!(b, S::Absent),
        }
    }

    let source = source_layout(MlDsa44::SET);
    let old: &layout::TableLayout<MlDsa44> = &mldsa44::LAYOUT_ROUNDS_12;
    assert!(source.useful_bits() == old.h_bits);
    let r = MlDsa44::ROSTER;
    assert!(HashSchedule::Rounds12.tag() == old.schedule.tag());

    assert!(r.hash_bits == old.h_bits);
    assert!(r.hash == old.class_range(layout::SliceClass::Hash).0);
    assert!(r.response - r.hash == old.h_slices);
    assert!(r.response == old.off_z && r.low == old.off_l);
    assert!(r.sign == old.off_s() && r.hint == old.off_h() && r.wrap == old.off_e());
    // The historical stride is independent of the marker-based accessors.
    assert!(r.hint == old.off_uh + mldsa44::MODULE_K);
    assert!(r.wrap == old.off_uh + 2 * mldsa44::MODULE_K);
    assert!(r.sampler == old.off_sampler && r.slack == old.off_misc);
    assert!(r.alignment == old.v_slice && r.quotient == old.v_slice);
    assert!(r.residue == old.v_res_slice());
    assert!(r.used == old.live_slices && r.cube == old.cube_slices);
    assert!(r.k == mldsa44::MODULE_K && r.l == mldsa44::MODULE_L);
    assert!(r.padded_blocks == 1 << mldsa44::MODULE_BITS);
    assert!(r.response_planes == mldsa44::Z_BITS && r.low_planes == mldsa44::L_BITS);
    assert!(r.high_planes == mldsa44::W1_BITS_PER_COEFF && r.squeeze_blocks == 1);
    assert!(r.live_draws == mldsa44::SAMPLER_SLOTS && r.sampler_slices == mldsa44::SAMPLER_SLICES);

    let mut col = 0;
    while col < SAMPLER_COLUMNS {
        let (slice, bit) = r.sampler_cell(col, r.live_draws - 1);
        assert!(slice == old.off_sampler + col / 2 && slice < r.slack);
        assert!(bit == (col % 2 + 1) * mldsa44::SAMPLER_SLOTS - 1 && bit < RING_COEFFICIENTS);
        col += 1;
    }

    let t = &MlDsa44::LAYOUT;
    assert!(t.schedule.tag() == old.schedule.tag());
    assert!(t.h_bits == old.h_bits && t.h_slices == old.h_slices);
    assert!(t.h_cube_slice_bits == old.h_cube_slice_bits);
    assert!(t.off_z == old.off_z && t.off_l == old.off_l && t.off_uh == old.off_uh);
    assert!(t.off_sampler == old.off_sampler && t.off_misc == old.off_misc);
    assert!(t.v_slice == old.v_slice && t.live_slices == old.live_slices);
    assert!(t.slice_bits == old.slice_bits && t.cube_slices == old.cube_slices);
    assert!(t.roster.len() == old.roster.len());
    let mut i = 0;
    while i < t.roster.len() {
        let a = &t.roster[i];
        let b = &old.roster[i];
        assert!(a.index == b.index && a.class as usize == b.class as usize);
        assert!(a.payload_bits_per_record == b.payload_bits_per_record);
        assert!(same_source(a.source, b.source));
        i += 1;
    }
};

const _: () = {
    let r = MlDsa44::ROSTER;
    check_geometry(MlDsa44::SET, &r);
    assert!(r.k == 4 && r.l == 4 && r.padded_blocks == 4);
    assert!(r.hash_bits == 29_888 && r.squeeze_blocks == 1);
    assert!(r.response_planes == 18 && r.low_planes == 17 && r.high_planes == 6);
    assert!(r.alignment == r.quotient && r.used == 284 && r.cube == 512);
    assert!(r.live_draws == 128 && r.sampler_slices == 12 && r.sampler == 269);
    let mut col = 0;
    while col < SAMPLER_COLUMNS {
        let (slice, bit) = r.sampler_cell(col, r.live_draws - 1);
        assert!(slice == 269 + col / 2 && slice < r.slack);
        assert!(bit == (col % 2 + 1) * 128 - 1 && bit < RING_COEFFICIENTS);
        col += 1;
    }

    check_wide::<MlDsa65>(33_216, 384);
    check_wide::<MlDsa87>(41_792, 500);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bit_table::test_layout::{LAYOUT_65, LAYOUT_87};
    use core::ops::Range;

    // From hash through absent. The wide intervals follow PLAN-r4 lines 83-92.
    type Intervals = [Range<usize>; 12];
    const CASES: [(ParameterSet, Intervals); 3] = [
        (
            MlDsa44::SET,
            [
                0..117,
                117..189,
                189..257,
                257..261,
                261..265,
                265..269,
                269..281,
                281..282,
                282..282,
                282..283,
                283..284,
                284..512,
            ],
        ),
        (
            MlDsa65::SET,
            [
                0..130,
                130..230,
                230..338,
                338..344,
                344..350,
                350..356,
                356..380,
                380..381,
                381..382,
                382..383,
                383..384,
                384..512,
            ],
        ),
        (
            MlDsa87::SET,
            [
                0..164,
                164..304,
                304..448,
                448..456,
                456..464,
                464..472,
                472..496,
                496..497,
                497..498,
                498..499,
                499..500,
                500..512,
            ],
        ),
    ];

    fn intervals(r: &SetRoster) -> Intervals {
        [
            r.hash..r.response,
            r.response..r.low,
            r.low..r.sign,
            r.sign..r.hint,
            r.hint..r.wrap,
            r.wrap..r.sampler,
            r.sampler..r.slack,
            r.slack..r.alignment,
            r.alignment..r.quotient,
            r.quotient..r.residue,
            r.residue..r.used,
            r.used..r.cube,
        ]
    }

    #[test]
    fn roster_agrees_with_independent_intervals() {
        for (set, expected) in CASES {
            let r = set_roster(set, HashSchedule::Rounds12);
            for (index, (actual, want)) in intervals(&r).iter().zip(expected).enumerate() {
                assert_eq!(actual, &want, "{set:?} interval {index}");
            }
        }
    }

    #[test]
    fn shared_geometry_matches_44_layout() {
        let r = set_roster(MlDsa44::SET, HashSchedule::Rounds12);
        let lengths = intervals(&r).map(|span| span.len());
        assert_eq!(&lengths[1..11], &[72, 68, 4, 4, 4, 12, 1, 0, 1, 1]);
    }

    fn classify(actual: &Intervals, slice: usize) -> Option<usize> {
        actual.iter().position(|span| span.contains(&slice))
    }

    fn first_mismatch(r: &SetRoster, table: &Intervals) -> Option<usize> {
        let actual = intervals(r);
        for (class, span) in table.iter().enumerate() {
            for slice in span.clone() {
                if classify(&actual, slice) != Some(class) {
                    return Some(slice);
                }
            }
        }
        (r.cube != table[11].end).then_some(r.cube.min(table[11].end))
    }

    #[test]
    fn walk_every_slice() {
        for (set, table) in CASES {
            let r = set_roster(set, HashSchedule::Rounds12);
            assert_eq!(first_mismatch(&r, &table), None, "{set:?}");
        }
    }

    #[test]
    fn both_sides_of_each_boundary() {
        for (set, table) in CASES {
            let actual = intervals(&set_roster(set, HashSchedule::Rounds12));
            for (class, span) in table.iter().enumerate() {
                // ML-DSA-44 has no alignment slice between slack and quotient.
                if span.is_empty() {
                    assert!(actual[class].is_empty());
                } else {
                    assert_eq!(classify(&actual, span.start), Some(class));
                    assert_eq!(classify(&actual, span.end - 1), Some(class));
                }
                let next = classify(&table, span.end);
                assert_eq!(classify(&actual, span.end), next);
            }
        }
    }

    #[test]
    fn walk_detects_one_shifted_boundary() {
        for (set, table) in CASES {
            let original = set_roster(set, HashSchedule::Rounds12);
            let mut shifted = original;
            shifted.sampler += 1;
            assert_eq!(first_mismatch(&shifted, &table), Some(table[6].start));
        }
    }

    #[test]
    fn roster_hash_extent_follows_the_source_descriptor() {
        for (set, bits, slices) in [
            (ParameterSet::MlDsa44, 29_888, 117),
            (ParameterSet::MlDsa65, LAYOUT_65.hash_bits, 130),
            (ParameterSet::MlDsa87, LAYOUT_87.hash_bits, 164),
        ] {
            let r = set_roster(set, HashSchedule::Rounds12);
            let extent = (r.hash_bits, r.response - r.hash);
            assert_eq!(source_layout(set).useful_bits(), bits, "{set:?}");
            assert_eq!(extent, (bits, slices), "{set:?}");
        }

        let set = MlDsa44::SET;
        let mut anchor = MlDsa44::LAYOUT;
        let original = set_roster(set, anchor.schedule);
        anchor.h_bits += RING_COEFFICIENTS;
        let r = set_roster_from_source(set, anchor.schedule, source_layout(set));
        assert_eq!(r, original);
        assert_ne!(r.hash_bits, anchor.h_bits);

        // Hold the set and schedule fixed. Only replace the source descriptor.
        let source = source_layout(MlDsa65::SET);
        let r = set_roster_from_source(set, anchor.schedule, source);
        assert_eq!((r.hash_bits, r.response - r.hash), (33_216, 130));
    }
}
