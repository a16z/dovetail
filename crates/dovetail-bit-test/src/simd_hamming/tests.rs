use super::*;

// Run `check` with every kernel this CPU supports. The flag says whether the
// tile accumulator has a kernel at that level.
fn for_each_level(mut check: impl FnMut(&str, bool)) {
    #[cfg(target_arch = "x86_64")]
    X86_DISPATCH.for_each_level(|level| {
        check(&format!("{level:?}"), level != X86Level::Portable);
    });
    #[cfg(not(target_arch = "x86_64"))]
    check("native", cfg!(target_arch = "aarch64"));
}

fn popcount(words: &[u64]) -> u64 {
    words.iter().map(|w| u64::from(w.count_ones())).sum()
}

fn check_popcounts(src: &[u64], shape: &str) {
    let expected = popcount(src);
    for_each_level(|level, _| {
        let mut dst = vec![0xdead_beef_cafe_babe_u64; src.len()];
        assert_eq!(
            copy_and_popcount(src, &mut dst),
            expected,
            "{level} {shape}"
        );
        assert_eq!(dst, src, "{level} copy {shape}");
        assert_eq!(popcount_words(src), expected, "{level} popcount {shape}");
    });
}

/// Compare all pair distances with scalar counts. Nonzero starting counts
/// check that the kernel adds, and that it leaves the diagonal and the lower
/// triangle alone.
fn check_tile_pairs(buffer: &[u64], blocks: usize, tile: usize, len: usize, shape: &str) {
    let base: Vec<u64> = (0..blocks * blocks).map(|k| k as u64 * 3 + 1).collect();
    let mut expected = base.clone();
    for i in 0..blocks {
        for j in i + 1..blocks {
            expected[i * blocks + j] += (0..len)
                .map(|w| u64::from((buffer[i * tile + w] ^ buffer[j * tile + w]).count_ones()))
                .sum::<u64>();
        }
    }
    for_each_level(|level, has_kernel| {
        let mut actual = base.clone();
        let ran = accumulate_tile_pairs(buffer, blocks, tile, len, &mut actual);
        assert_eq!(ran, has_kernel, "{level} {shape}");
        let expected = if ran { &expected } else { &base };
        assert!(
            actual == *expected,
            "{level} blocks={blocks} len={len} tile={tile} {shape}"
        );
    });
}

#[test]
fn four_distances_match_scalar_at_simd_and_reduction_boundaries() {
    for len in [
        0, 1, 2, 3, 4, 7, 8, 9, 61, 62, 63, 64, 65, 123, 124, 125, 247, 248, 249, 257, 1024, 8193,
    ] {
        for pattern in 0..3 {
            let a: Vec<_> = (0..len)
                .map(|i| match pattern {
                    0 => 0,
                    1 => u64::MAX,
                    _ => (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                })
                .collect();
            let b: [Vec<u64>; 4] = std::array::from_fn(|j| {
                (0..len)
                    .map(|i| {
                        if pattern == 0 {
                            u64::MAX
                        } else {
                            (i as u64 + j as u64 * 17).wrapping_mul(0xd134_2543_de82_ef95)
                        }
                    })
                    .collect()
            });
            let expected: [u64; 4] = std::array::from_fn(|j| {
                a.iter()
                    .zip(&b[j])
                    .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
                    .sum()
            });
            for_each_level(|level, _| {
                let partners = std::array::from_fn(|j| b[j].as_slice());
                assert_eq!(
                    xor_popcount_four(&a, partners),
                    expected,
                    "{level} len={len}"
                );
                #[cfg(target_arch = "x86_64")]
                assert_eq!(
                    xor_popcount_one_x86(&a, &b[1]).unwrap_or(expected[1]),
                    expected[1],
                    "{level} one len={len}"
                );
            });
        }
    }
}

#[test]
fn copy_and_popcount_adversarial_and_boundary_lengths() {
    let lengths = [
        0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 36, 39, 61, 62, 63, 64, 65, 119, 120,
        121, 247, 248, 249, 250, 256, 320, 503,
    ];
    for len in lengths {
        let mut patterns: Vec<Vec<u64>> = vec![
            vec![0u64; len],
            vec![u64::MAX; len],
            (0..len)
                .map(|i| {
                    if i & 1 == 0 {
                        0x5555_5555_5555_5555
                    } else {
                        0xaaaa_aaaa_aaaa_aaaa
                    }
                })
                .collect(),
            (0..len)
                .map(|i| {
                    (i as u64 + 7)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .rotate_left(13)
                })
                .collect(),
        ];
        if len > 0 {
            let mut one_first = vec![0u64; len];
            one_first[0] = 1;
            patterns.push(one_first);
            let mut one_mid = vec![0u64; len];
            one_mid[len / 2] = 1u64 << 37;
            patterns.push(one_mid);
            let mut one_last = vec![0u64; len];
            one_last[len - 1] = 1u64 << 63;
            patterns.push(one_last);
        }
        for (pat_idx, src) in patterns.iter().enumerate() {
            check_popcounts(src, &format!("len={len} pat={pat_idx}"));
        }
    }
}

#[test]
fn copy_and_popcount_worst_case_accumulator_bound() {
    // Exercises exact u8 accumulator bound (31 * 8 = 248 words -> byte lane 248)
    // and exact u16 widening batch bound (32 * 248 = 7,936 words -> u16 lane 63,488)
    // plus immediate neighbors and multi-batch inputs on all-ones data.
    for len in [
        62usize, 63, 247, 248, 249, 250, 7_935, 7_936, 7_937, 7_938, 7_944, 15_872, 16_001,
    ] {
        check_popcounts(&vec![u64::MAX; len], &format!("all ones len={len}"));
    }
}

#[test]
fn tile_pair_accumulator_adversarial_and_panel_boundaries() {
    let block_counts = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 33, 37];
    let lengths = [
        0usize, 1, 2, 3, 7, 8, 9, 23, 61, 62, 63, 64, 65, 119, 120, 121, 187,
    ];
    for blocks in block_counts {
        for len in lengths {
            let tile = len + 3;
            for pat in 0..5 {
                let mut buffer = vec![0x5a5a_5a5a_5a5a_5a5a_u64; blocks * tile];
                for i in 0..blocks {
                    for w in 0..len {
                        buffer[i * tile + w] = match pat {
                            0 => 0,
                            1 => u64::MAX,
                            2 => match i % 4 {
                                0 => 0x5555_5555_5555_5555,
                                1 => 0xaaaa_aaaa_aaaa_aaaa,
                                2 => 0,
                                _ => u64::MAX,
                            },
                            3 => {
                                if w == i % len.max(1) {
                                    1u64 << ((i * 11 + w * 7) % 64)
                                } else {
                                    0
                                }
                            }
                            _ => {
                                ((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                                    ^ ((w as u64 + 5).wrapping_mul(0xd134_2543_de82_ef95))
                                        .rotate_left((i % 63) as u32)
                            }
                        };
                    }
                }
                check_tile_pairs(&buffer, blocks, tile, len, &format!("pat={pat}"));
            }
        }
    }
}

#[test]
fn tile_pair_accumulator_worst_case_accumulator_bound() {
    // 11 blocks = 8 + 3 exercises diag_4, tile_4x4, tile_4x2, tile_4x1, and pair_1x1.
    // Rows {0, 4, 8} are all-zero and all other rows are all-ones, so every helper
    // experiences XOR = u64::MAX on every bit and hits the exact u8 (62 words -> 248)
    // and u16 (132 * 62 = 8,184 words -> 65,472) accumulator bounds.
    let blocks = 11usize;
    for len in [
        62usize, 63, 64, 124, 125, 8_182, 8_183, 8_184, 8_185, 8_186, 8_247, 16_368, 16_369,
    ] {
        let tile = len + 1;
        let mut buffer = vec![0u64; blocks * tile];
        let is_zero = |r: usize| matches!(r, 0 | 4 | 8);
        for r in 0..blocks {
            if !is_zero(r) {
                buffer[r * tile..r * tile + len].fill(u64::MAX);
            }
        }
        check_tile_pairs(&buffer, blocks, tile, len, "worst case");
    }
}

#[test]
fn tile_pair_accumulator_rejects_overflowing_and_short_shapes() {
    let half = 1_usize << (usize::BITS / 2);
    for_each_level(|level, _| {
        for (buffer, blocks, tile, len, counts) in [
            (8, half, half, 1, 4),
            (8, half, 0, 0, 4),
            (7, 2, 4, 4, 4),
            (8, 2, 4, 5, 4),
            (8, 2, 4, 4, 3),
        ] {
            let run = || {
                let (buffer, mut counts) = (vec![0; buffer], vec![0; counts]);
                accumulate_tile_pairs(&buffer, blocks, tile, len, &mut counts)
            };
            assert!(
                std::panic::catch_unwind(run).is_err(),
                "{level} blocks={blocks} tile={tile} len={len}"
            );
        }
    });
}
