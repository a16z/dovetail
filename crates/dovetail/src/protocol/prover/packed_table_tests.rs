use super::*;
use crate::params::MlDsa44;
use dovetail_commitment::mldsa::aggregate::range_bits;

#[test]
fn range_words_match_canonical_encoding_across_record_tiles() {
    fn check<P: ParamSet, const FAMILY: usize>(rule: range_bits::BitRule, bits: usize) {
        assert_eq!(rule.bits as usize, bits);
        // This case puts the invalid cell at the very end of an unpadded record.
        assert_eq!(P::BLOCKS, P::K);
        assert_eq!(P::K, P::L);
        let records = RANGE_TILE_RECORDS + 1;
        let mut state = 0xa5d3_d47c_1e9c_557f_u64;
        let mut column: Vec<_> = (0..records * P::K * RING_COEFFICIENTS)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state % (rule.top as u64 + 1)) as i64 - rule.shift) as i32
            })
            .collect();
        for (dst, shifted) in column
            .iter_mut()
            .zip([0, rule.half() - 1, rule.half(), rule.top])
        {
            *dst = (shifted - rule.shift) as i32;
        }
        let stride = records * RECORD_WORDS;
        let mut out = vec![0; P::K * bits * stride];
        fill_range_module_slices::<P, FAMILY>(&mut out, &column, records).unwrap();
        for (i, &cell) in column.iter().enumerate() {
            let poly = i / RING_COEFFICIENTS;
            let position = i % RING_COEFFICIENTS;
            let word = poly / P::K * RECORD_WORDS + position / 64;
            let mut got = 0;
            for bit in 0..bits {
                let plane = (poly % P::K * bits + bit) * stride;
                got |= (((out[plane + word] >> (position % 64)) & 1) as u32) << bit;
            }
            assert_eq!(Some(got), rule.encode(i64::from(cell)));
        }
        for bad in [
            i32::MIN,
            (-rule.shift - 1) as i32,
            (rule.top - rule.shift + 1) as i32,
            i32::MAX,
        ] {
            *column.last_mut().unwrap() = bad;
            assert!(fill_range_module_slices::<P, FAMILY>(&mut out, &column, records).is_err());
        }
    }
    check::<MlDsa44, FAMILY_RESPONSE>(range_bits::RESPONSE, MlDsa44::RESPONSE_PLANES);
    check::<MlDsa44, FAMILY_LOW>(range_bits::LOW, MlDsa44::LOW_PLANES);
}

#[test]
fn packed_predicates_match_scalar_for_all_signed_bytes() {
    for seed in 0..256 {
        let cells: [i8; 64] = core::array::from_fn(|i| (seed + 53 * i) as i8);
        let scalar = |test: fn(i8) -> bool| {
            cells
                .iter()
                .enumerate()
                .fold(0_u64, |w, (i, &c)| w | (u64::from(test(c)) << i))
        };
        assert_eq!(pack_predicates::<true>(&cells), scalar(|c| c == 1));
        assert_eq!(pack_predicates::<false>(&cells), scalar(|c| c != 0));
    }
}

#[test]
fn sampler_slices_match_scalar_bit_packing() {
    check_paired_sampler_slices::<MlDsa44>();
}

fn check_paired_sampler_slices<P: ParamSet>() {
    assert_eq!(P::LIVE_DRAWS, 128);
    let records = RANGE_TILE_RECORDS + 1;
    let cols = PieceLayout::two_bit().total_columns();
    let stride = cols + 1;
    let mut state = 0x6cf4_10ac_939f_34d7_u64;
    let words: Vec<_> = (0..records * P::LIVE_DRAWS)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        })
        .collect();
    let mut masks = vec![0; records * 2 * stride];
    for (half, dst) in words
        .as_chunks::<64>()
        .0
        .iter()
        .zip(masks.chunks_exact_mut(stride))
    {
        crate::sampler_memory::slot_check::transpose_half(dst, half);
    }
    let slice_words = records * RECORD_WORDS;
    let mut out = vec![0; SAMPLER_COLUMNS.div_ceil(2) * slice_words];
    fill_sampler_slices::<P>(&mut out, &masks, records);
    let mut expected = vec![0; out.len()];
    for (i, &w) in words.iter().enumerate() {
        for col in 0..SAMPLER_COLUMNS {
            let c = if col < 16 {
                col
            } else {
                COL_PRODUCTS + col - 16
            };
            let index = col / 2 * slice_words
                + i / P::LIVE_DRAWS * RECORD_WORDS
                + col % 2 * 2
                + (i % P::LIVE_DRAWS) / 64;
            expected[index] |= ((w >> c) & 1) << (i % 64);
        }
    }
    assert_eq!(out, expected);
}
