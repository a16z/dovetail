use super::*;
use crate::params::{MlDsa44, MlDsa65, MlDsa87};

fn fill_hash_slices_reference<P: ParamSet>(dst: &mut [u64], hash_words: &[Gf128], records: usize) {
    let slice_words = records * RECORD_WORDS;
    for (h_index, slice_dst) in dst.chunks_exact_mut(slice_words).enumerate() {
        for (record, dst_rec) in slice_dst
            .as_chunks_mut::<RECORD_WORDS>()
            .0
            .iter_mut()
            .enumerate()
        {
            let base = record * P::HASH_SOURCE_GF128_WORDS + 2 * h_index;
            let lo = hash_words[base].limbs();
            let hi = hash_words[base + 1].limbs();
            dst_rec[0] = lo[0];
            dst_rec[1] = lo[1];
            dst_rec[2] = hi[0];
            dst_rec[3] = hi[1];
        }
    }
}

#[test]
fn tiled_fill_hash_slices_matches_reference_across_record_counts() {
    check::<MlDsa44>();
    check::<MlDsa65>();
    check::<MlDsa87>();
}

fn check<P: ParamSet>() {
    let mut state = 0x51a7_c0de_1234_5678_u64;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    for records in [64_usize, 256, 512, 2048] {
        let n_slices = P::LAYOUT.off_z;
        let hash_words: Vec<Gf128> = (0..records * P::HASH_SOURCE_GF128_WORDS)
            .map(|_| {
                let mut bytes = [0_u8; 16];
                bytes[..8].copy_from_slice(&next_u64().to_le_bytes());
                bytes[8..].copy_from_slice(&next_u64().to_le_bytes());
                Gf128::from_le_bytes(bytes)
            })
            .collect();
        let total_words = n_slices * records * RECORD_WORDS;
        let mut expected = vec![u64::MAX; total_words];
        let mut actual = vec![u64::MAX; total_words];
        fill_hash_slices_reference::<P>(&mut expected, &hash_words, records);
        fill_hash_slices::<P>(&mut actual, &hash_words, records);
        assert_eq!(actual, expected, "{:?}, records={records}", P::SET);
    }
}
