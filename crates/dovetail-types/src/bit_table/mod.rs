//! Slice layouts and source addresses shared by the parameter markers.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::large_const_arrays,
    clippy::many_single_char_names,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::redundant_closure,
    clippy::similar_names,
    clippy::too_many_lines
)]

pub mod draw_addresses;
pub mod layout;
pub mod live_support;
pub mod set_roster;

pub use layout::HashSchedule;

/// F2 follows the five arithmetic F1 claims.
pub const F2_OFFSET: usize = 5;

#[cfg(any(test, feature = "test-layout"))]
pub mod test_layout {
    use crate::params::ParamSet;
    use crate::params::{MlDsa65, MlDsa87};
    use dovetail_mldsa::ParameterSet;

    // Independent point widths for the module and sampler cubes.
    pub fn point_widths<P: ParamSet>() -> (usize, usize) {
        use super::layout::mldsa44::{MODULE_BITS, SAMPLER_SLOT_BITS};
        match P::SET {
            ParameterSet::MlDsa44 => (MODULE_BITS, SAMPLER_SLOT_BITS),
            ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => (3, 9),
        }
    }

    // Independent of the generated roster. Each end is the first slice
    // after a class, in physical order from the hash through the padding.
    pub struct Layout {
        pub ends: [usize; 12],
        pub counts: [usize; 12],
        pub hash_bits: usize,
        pub seed_bits: usize,
        pub stream_lanes: [usize; 2],
        pub fillers: [(usize, usize); 6],
        pub k: usize,
        pub l: usize,
    }

    impl Layout {
        pub const fn sampler_start(&self) -> usize {
            self.ends[5]
        }

        pub const fn stream_bits(&self) -> [usize; 2] {
            let [first, second] = self.stream_lanes;
            [64 * first, 64 * second]
        }
    }

    pub const LAYOUT_65: Layout = wide_layout::<MlDsa65>();
    pub const LAYOUT_87: Layout = wide_layout::<MlDsa87>();

    pub const fn wide_layout<P: ParamSet>() -> Layout {
        match P::SET {
            ParameterSet::MlDsa65 => Layout {
                ends: [130, 230, 338, 344, 350, 356, 380, 381, 382, 383, 384, 512],
                counts: [130, 100, 108, 6, 6, 6, 24, 1, 1, 1, 1, 128],
                hash_bits: 33_216,
                seed_bits: 384,
                stream_lanes: [469, 96],
                fillers: [
                    (129, 192),
                    (379, 184),
                    (380, 6),
                    (381, 0),
                    (382, 210),
                    (383, 138),
                ],
                k: 6,
                l: 5,
            },
            ParameterSet::MlDsa87 => Layout {
                ends: [164, 304, 448, 456, 464, 472, 496, 497, 498, 499, 500, 512],
                counts: [164, 140, 144, 8, 8, 8, 24, 1, 1, 1, 1, 12],
                hash_bits: 41_792,
                seed_bits: 512,
                stream_lanes: [603, 128],
                fillers: [
                    (163, 64),
                    (495, 184),
                    (496, 7),
                    (497, 0),
                    (498, 210),
                    (499, 138),
                ],
                k: 8,
                l: 7,
            },
            ParameterSet::MlDsa44 => panic!("expected a wide layout"),
        }
    }

    #[test]
    fn layouts_match_all_markers() {
        use super::{set_roster::set_roster, HashSchedule};
        use crate::params::MlDsa44;

        fn check<P: ParamSet>(
            (k, l, hash_bits): (usize, usize, usize),
            expected_ends: [usize; 12],
            counts: [usize; 12],
            fillers: &[(usize, usize)],
        ) {
            let r = P::ROSTER;
            assert_eq!(set_roster(P::SET, HashSchedule::Rounds12), r);
            assert_eq!((P::K, P::L), (k, l));
            assert_eq!(P::LAYOUT.h_bits, hash_bits);
            assert_eq!((r.k, r.l, r.hash_bits), (k, l, hash_bits));
            let (blocks, planes, sampler) = match P::SET {
                ParameterSet::MlDsa44 => (4, (18, 17, 6), (1, 12, 128)),
                ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => (8, (20, 18, 4), (2, 24, 264)),
            };
            assert_eq!(r.padded_blocks, blocks);
            assert_eq!((r.response_planes, r.low_planes, r.high_planes), planes);
            assert_eq!((r.squeeze_blocks, r.sampler_slices, r.live_draws), sampler);

            let ends = [
                r.response,
                r.low,
                r.sign,
                r.hint,
                r.wrap,
                r.sampler,
                r.slack,
                r.alignment,
                r.quotient,
                r.residue,
                r.used,
                r.cube,
            ];
            assert_eq!(ends, expected_ends);
            let mut start = r.hash;
            for (end, count) in ends.into_iter().zip(counts) {
                assert_eq!(end - start, count);
                start = end;
            }
            for &(slice, first) in fillers {
                assert_eq!(P::LAYOUT.filler_window(slice), Some((slice, first)));
            }
            assert_eq!(P::FILLER_SLICES, fillers.len());
        }
        check::<MlDsa44>(
            (4, 4, 29_888),
            [117, 189, 257, 261, 265, 269, 281, 282, 282, 283, 284, 512],
            [117, 72, 68, 4, 4, 4, 12, 1, 0, 1, 1, 228],
            &[(116, 192), (280, 128), (281, 7), (282, 210), (283, 138)],
        );
        let expected = LAYOUT_65;
        check::<MlDsa65>(
            (expected.k, expected.l, expected.hash_bits),
            expected.ends,
            expected.counts,
            &expected.fillers,
        );
        let expected = LAYOUT_87;
        check::<MlDsa87>(
            (expected.k, expected.l, expected.hash_bits),
            expected.ends,
            expected.counts,
            &expected.fillers,
        );
    }
}
