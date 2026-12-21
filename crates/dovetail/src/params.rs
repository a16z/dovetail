//! Compile-time dimensions for the three Dovetail v1 parameter sets.

pub(crate) use dovetail_types::params::Selected;
pub use dovetail_types::{MlDsa44, MlDsa65, MlDsa87, ParamSet};

#[cfg(test)]
mod tests {
    use super::*;
    use dovetail_mldsa::{params::RING_DEGREE, ParameterSet};
    use dovetail_tables::challenge::derive::layout::SamplerLayout;

    #[test]
    fn marker_dimensions_match_v1() {
        check_shape::<MlDsa44>(dovetail_hash::mldsa44::layout::SELECTED);
        check_shape::<MlDsa65>(dovetail_hash::mldsa65::layout::SELECTED);
        check_shape::<MlDsa87>(dovetail_hash::mldsa87::layout::SELECTED);
    }

    fn check_shape<P: ParamSet>(source: crate::hash::layout::SourceLayout) {
        use dovetail_mldsa::ParameterSet::{MlDsa44, MlDsa65, MlDsa87};

        let params = P::SET.params();
        assert_eq!(P::HASH_RECORD_VARIABLES, source.log_bits());
        assert_eq!(P::HASH_SOURCE_GF128_WORDS, source.words());
        assert_eq!(P::SIGN_BITS_OFFSET, source.sign_word_offset());
        assert_eq!(P::DRAW_BYTES_OFFSET, source.stream_bit_offset(64));
        assert_eq!(
            P::SECOND_DRAW_OFFSET,
            if P::SET == MlDsa44 {
                0
            } else {
                source.stream_bit_offset(1088)
            }
        );
        assert_eq!(P::LIVE_ROW_CELLS, params.k() * RING_DEGREE);
        assert_eq!(
            P::SAMPLER_WORDS_PER_COLUMN,
            if P::SET == MlDsa44 { 2 } else { 5 }
        );
        assert_eq!(
            P::SAMPLER_WORDS_PER_RECORD,
            if P::SET == MlDsa44 { 46 } else { 115 }
        );
        let shape = (
            (
                P::K,
                P::L,
                P::BLOCKS,
                P::CELLS_PER_RECORD,
                P::LIVE_DRAWS,
                P::SAMPLER_SLOT_BITS,
                P::USED_SLICES,
                P::CUBE_SLICES,
            ),
            (
                P::BLOCK_VARIABLES,
                P::CELL_VARIABLES,
                P::MATRIX_POLYS,
                P::SAMPLER_SLOTS_PADDED,
                P::TAU,
                P::RESPONSE_PLANES,
                P::LOW_PLANES,
                P::HIGH_PLANES,
                P::SAMPLER_SLICES,
                P::QUOTIENT_SLICE,
            ),
        );
        let expected = match P::SET {
            MlDsa44 => (
                (4, 4, 4, 1024, 128, 7, 284, 512),
                (2, 10, 16, 128, 39, 18, 17, 6, 12, 282),
            ),
            MlDsa65 => (
                (6, 5, 8, 2048, 264, 9, 384, 512),
                (3, 11, 30, 512, 49, 20, 18, 4, 24, 382),
            ),
            MlDsa87 => (
                (8, 7, 8, 2048, 264, 9, 500, 512),
                (3, 11, 56, 512, 60, 20, 18, 4, 24, 498),
            ),
        };
        assert_eq!(shape, expected);
    }

    #[test]
    fn all_markers_match_their_catalogs() {
        macro_rules! check {
            ($marker:ident, $module:ident) => {{
                use dovetail_commitment::mldsa::$module::protocol;
                assert_eq!($marker::SET, ParameterSet::$marker);
                assert_eq!(std::mem::size_of::<$marker>(), 0);
                assert_eq!($marker::CUBE_SLICES, protocol::CUBE_SLICES);
                assert_eq!($marker::QUOTIENT_SLICE, protocol::V_SLICE);
                assert_eq!(
                    $marker::ROSTER.used,
                    protocol::G_LIVE_SLICES + protocol::V_LIVE_SLICES
                );
                assert_eq!(
                    $marker::LIVE_DRAWS,
                    SamplerLayout::for_set($marker::SET).cap()
                );
            }};
        }
        check!(MlDsa44, mldsa44);
        check!(MlDsa65, mldsa65);
        check!(MlDsa87, mldsa87);
    }
}
