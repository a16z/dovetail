//! Branch-free ternary-four selector to active/negative bit-plane conversion.
const fn descriptor(selector: usize) -> u64 {
    let divisors = [27, 9, 3, 1];
    let mut out = 0;
    let mut lane = 0;
    while lane < 4 {
        let digit = selector / divisors[lane] % 3;
        if digit != 1 {
            out |= 1u64 << (8 * lane);
        }
        if digit == 0 {
            out |= 1u64 << (8 * (lane + 4));
        }
        lane += 1;
    }
    out
}
const TABLE: [u64; 81] = {
    let mut table = [0; 81];
    let mut i = 0;
    while i < 81 {
        table[i] = descriptor(i);
        i += 1;
    }
    table
};

fn pack_block(
    selectors: &[u8],
    words: usize,
    lanes: usize,
    active_block: &mut [u64],
    negative_block: &mut [u64],
    counts_block: &mut [u64],
) {
    for (chunk, chunk_selectors) in selectors.chunks(8).enumerate() {
        let mut planes = 0u64;
        // Every descriptor byte contains only its low bit. Shifts
        // 0..7 stay inside that byte and encode eight addresses.
        for (bit, &selector) in chunk_selectors.iter().enumerate() {
            planes |= TABLE[selector as usize] << bit;
        }
        let address = chunk * 8;
        let word_idx = address / 64;
        let bit_shift = address % 64;
        for lane in 0..lanes {
            let index = lane * words + word_idx;
            active_block[index] |= ((planes >> (8 * lane)) & 255) << bit_shift;
            negative_block[index] |= ((planes >> (8 * (lane + 4))) & 255) << bit_shift;
        }
    }
    for lane in 0..lanes {
        counts_block[lane] = negative_block[lane * words..(lane + 1) * words]
            .iter()
            .map(|x| u64::from(x.count_ones()))
            .sum();
    }
}

/// Input layout [group][ceil(output/4)][address]. Returned planes have layout
/// [padded row][ceil(radix/64)], with zero padding and N a subset of A.
pub(crate) fn pack(
    selectors: &[u8],
    radix: usize,
    groups: usize,
    output: usize,
    padded_rows: usize,
) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
    assert!(radix > 0 && output > 0 && padded_rows >= groups * output);
    let blocks_per_group = output.div_ceil(4);
    assert_eq!(selectors.len(), groups * blocks_per_group * radix);
    let words = radix.div_ceil(64);
    let mut active = vec![0u64; padded_rows * words];
    let mut negative = vec![0u64; padded_rows * words];
    let mut counts = vec![0u64; padded_rows];
    #[cfg(feature = "parallel")]
    if groups * blocks_per_group * radix >= (1 << 15) {
        use rayon::prelude::*;
        let live_words = groups * output * words;
        let live_rows = groups * output;
        active[..live_words]
            .par_chunks_mut(output * words)
            .zip(negative[..live_words].par_chunks_mut(output * words))
            .zip(counts[..live_rows].par_chunks_mut(output))
            .enumerate()
            .for_each(|(g, ((act_g, neg_g), cnt_g))| {
                let group_sel =
                    &selectors[g * blocks_per_group * radix..(g + 1) * blocks_per_group * radix];
                act_g
                    .par_chunks_mut(4 * words)
                    .zip(neg_g.par_chunks_mut(4 * words))
                    .zip(cnt_g.par_chunks_mut(4))
                    .enumerate()
                    .for_each(|(block, ((act_b, neg_b), cnt_b))| {
                        let lanes = (output - block * 4).min(4);
                        pack_block(
                            &group_sel[block * radix..(block + 1) * radix],
                            words,
                            lanes,
                            act_b,
                            neg_b,
                            cnt_b,
                        );
                    });
            });
        return (active, negative, counts);
    }
    for g in 0..groups {
        let group_sel =
            &selectors[g * blocks_per_group * radix..(g + 1) * blocks_per_group * radix];
        let act_g = &mut active[g * output * words..(g + 1) * output * words];
        let neg_g = &mut negative[g * output * words..(g + 1) * output * words];
        let cnt_g = &mut counts[g * output..(g + 1) * output];
        for block in 0..blocks_per_group {
            let row_start = block * 4;
            let lanes = (output - row_start).min(4);
            let w0 = row_start * words;
            let w1 = (row_start + lanes) * words;
            pack_block(
                &group_sel[block * radix..(block + 1) * radix],
                words,
                lanes,
                &mut act_g[w0..w1],
                &mut neg_g[w0..w1],
                &mut cnt_g[row_start..row_start + lanes],
            );
        }
    }
    (active, negative, counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use jolt_field::Ring as _;
    #[test]
    fn packed_planes_match_all_selectors_and_padding() {
        for radix in [1usize, 2, 3, 4, 7, 8, 16, 63, 64, 65, 128] {
            for output in [1usize, 3, 4, 5, 9] {
                let groups = 2;
                let padded = (groups * output).div_ceil(4) * 4;
                for offset in 0..81 {
                    let selectors: Vec<_> = (0..groups * output.div_ceil(4) * radix)
                        .map(|i| ((i + offset) % 81) as u8)
                        .collect();
                    let (a, n, count) = pack(&selectors, radix, groups, output, padded);
                    let words = radix.div_ceil(64);
                    for row in 0..padded {
                        let mut negatives = 0;
                        for address in 0..words * 64 {
                            let digit = if row < groups * output && address < radix {
                                let g = row / output;
                                let o = row % output;
                                let selector =
                                    selectors[(g * output.div_ceil(4) + o / 4) * radix + address];
                                (selector / [27, 9, 3, 1][o % 4]) % 3
                            } else {
                                1
                            };
                            assert_eq!(
                                (a[row * words + address / 64] >> (address % 64)) & 1,
                                u64::from(digit != 1)
                            );
                            assert_eq!(
                                (n[row * words + address / 64] >> (address % 64)) & 1,
                                u64::from(digit == 0)
                            );
                            negatives += u64::from(digit == 0);
                        }
                        assert_eq!(count[row], negatives);
                    }
                }
            }
        }
    }

    #[test]
    fn large_packed_planes_match_direct_digits() {
        let radix = 2048usize;
        let groups = 4usize;
        let output = 43usize;
        let padded = (groups * output).div_ceil(4) * 4;
        let blocks = output.div_ceil(4);
        let selectors: Vec<u8> = (0..groups * blocks * radix)
            .map(|i| ((i * 37 + 11) % 81) as u8)
            .collect();
        let (a, n, count) = pack(&selectors, radix, groups, output, padded);
        let words = radix.div_ceil(64);
        assert_eq!(a.len(), padded * words);
        assert_eq!(n.len(), padded * words);
        assert_eq!(count.len(), padded);
        for row in 0..padded {
            let mut negatives = 0u64;
            for address in 0..radix {
                let digit = if row < groups * output {
                    let g = row / output;
                    let o = row % output;
                    let selector = selectors[(g * blocks + o / 4) * radix + address];
                    (selector / [27, 9, 3, 1][o % 4]) % 3
                } else {
                    1
                };
                assert_eq!(
                    (a[row * words + address / 64] >> (address % 64)) & 1,
                    u64::from(digit != 1)
                );
                assert_eq!(
                    (n[row * words + address / 64] >> (address % 64)) & 1,
                    u64::from(digit == 0)
                );
                negatives += u64::from(digit == 0);
            }
            assert_eq!(count[row], negatives);
        }
    }
}
