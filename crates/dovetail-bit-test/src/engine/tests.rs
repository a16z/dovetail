use super::*;
#[must_use]
fn eval_poly(coeffs: &[E], x: E) -> E {
    coeffs.iter().rev().fold(E::zero(), |v, &c| v * x + c)
}

fn pair_distances(bits: &PackedBits, words: usize, list: &[usize]) -> Vec<u64> {
    pair_distances_and_popcounts(bits, words, list).0
}

fn random_bits(n: usize, seed: u64, zero_top: bool) -> PackedBits {
    let mut state = seed;
    let mut words: Vec<u64> = (0..n / 64)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        })
        .collect();
    if zero_top {
        let half = words.len() / 2;
        words[half..].fill(0);
    }
    PackedBits::from_words(words, n).unwrap()
}

fn challenge(i: usize) -> E {
    E::new(F::from_u64(3 + 7 * i as u64), F::from_u64(11 + i as u64))
}

fn mle(bits: &PackedBits, point: &[E]) -> E {
    let mut xs: Vec<E> = (0..bits.len())
        .map(|i| E::from_u64(u64::from(bits.bit(i))))
        .collect();
    for &r in point {
        fold(&mut xs, r);
    }
    xs[0]
}

// The same evaluation without a dense table of the source: the point is
// split into its top and low parts, and the address of a bit is its top
// index times the low cube's size plus its low index.
fn split_mle(bits: &PackedBits, point: &[E]) -> E {
    let (top, low) = point.split_at(point.len() / 2);
    let (top, low) = (eq_table(top), eq_table(low));
    assert!(low.len() >= 64);
    let words = low.len() / 64;
    bits.words()
        .chunks(words)
        .zip(&top)
        .fold(E::zero(), |total, (block, &weight)| {
            let mut inner = E::zero();
            for (index, &word) in block.iter().enumerate() {
                let mut rest = word;
                while rest != 0 {
                    inner += low[64 * index + rest.trailing_zeros() as usize];
                    rest &= rest - 1;
                }
            }
            total + weight * inner
        })
}

// The engine's rounds satisfy the sumcheck identities and its terminal is
// the source's evaluation; the verifier's weight closes the claim.
fn round_trip(log_n: usize, zero_top: bool) {
    round_trip_with(log_n, zero_top, mle);
}

fn round_trip_with(log_n: usize, zero_top: bool, evaluate: fn(&PackedBits, &[E]) -> E) {
    let parameters = Parameters::new(log_n).unwrap();
    let projection = sample(&parameters, [5; 32]).unwrap();
    let bits = random_bits(1 << log_n, 99 + log_n as u64, zero_top);
    let forward = forward(&projection, &bits).unwrap();
    check_outputs(&parameters, &forward.outputs).unwrap();
    let lambda: Vec<E> = (0..OUTPUTS).map(|i| challenge(1000 + i)).collect();
    let startup = STARTUP.min(parameters.above_first_core()).min(log_n - 6);
    let mut prover = Prover::new(&bits, &projection, &forward, &lambda, startup).unwrap();
    let mut claim = output_claim(&forward.outputs, &lambda).unwrap();
    let mut point = Vec::new();
    for round in 0..log_n {
        let (c0, c2) = prover.coefficients().unwrap();
        let c1 = claim - c0 - c0 - c2;
        let r = challenge(round);
        claim = eval_poly(&[c0, c1, c2], r);
        prover.bind(r).unwrap();
        point.push(r);
    }
    let v = prover.terminal().unwrap();
    assert_eq!(v, evaluate(&bits, &point), "log_n {log_n}");
    let w = projection_weight(&projection, &point, &lambda).unwrap();
    assert_eq!(claim, v * (v - E::one() + w), "log_n {log_n}");
}

#[test]
fn forward_projection_matches_both_tile_shapes() {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    crate::sme2::available_or_skip("forward projection");
    let shape = forward_tile_shape();
    let sha3 = crate::simd_projection::sha3_available();
    let avx512 = crate::simd_projection::avx512_available();
    let backend = FirstLayerKernel::Auto.backend().unwrap();
    println!(
        "forward_tile_shape={shape:?} sha3_available={sha3} avx512_available={avx512} auto_backend={backend}"
    );
    if avx512 || sha3 {
        assert_eq!(shape, (4, 4, 262_144));
    } else {
        assert_eq!(shape, (2, 2, 65_536));
    }
    #[cfg(target_arch = "aarch64")]
    {
        if sha3 {
            assert_eq!(backend, "neon-grid-bcax-one-popcount");
        } else {
            assert_eq!(backend, "neon-grid-one-popcount");
        }
    }
    // Named kernels never enter SME2, so they check the SME2 projection as
    // well as each other.
    let kernels: Vec<_> = [
        FirstLayerKernel::Baseline,
        FirstLayerKernel::Sha3,
        FirstLayerKernel::Avx2,
        FirstLayerKernel::Avx512,
        FirstLayerKernel::Avx512Vl,
    ]
    .into_iter()
    .filter(|kernel| kernel.available())
    .collect();
    for (log_n, zero_top) in [(8, false), (12, false), (15, true), (20, false)] {
        let parameters = Parameters::new(log_n).unwrap();
        let projection = sample(&parameters, [13; 32]).unwrap();
        let bits = random_bits(1 << log_n, 41 + log_n as u64, zero_top);
        let run = || forward(&projection, &bits).unwrap();
        let defaults = [
            ("default", run()),
            #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
            (
                "default without SME2",
                crate::sme2::with_worker_limit(0, run),
            ),
            #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
            ("default with SME2", crate::sme2::with_worker_limit(3, run)),
        ];
        for &kernel in &kernels {
            for (tile, source_block_bytes) in [(2, 65_536), (4, 262_144)] {
                let options = FirstLayerOptions {
                    kernel,
                    source_block_bytes,
                };
                let named = projection
                    .forward_packed_streamed_with_options(&bits, tile, tile, options)
                    .unwrap();
                for (name, default) in &defaults {
                    let case = format!("{name}, {kernel:?} {tile}x{tile}, log_n {log_n}");
                    assert_eq!(default.outputs, named.outputs, "{case}");
                    assert_eq!(default.prefixes.len(), named.prefixes.len(), "{case}");
                    for (level, (a, b)) in default.prefixes.iter().zip(&named.prefixes).enumerate()
                    {
                        assert_eq!(a, b, "{case}, level {level}");
                    }
                }
            }
        }
    }
}

#[test]
fn rounds_close_against_the_verifier_weight() {
    for log_n in [8, 11, 12, 15, 20] {
        round_trip(log_n, false);
        round_trip(log_n, true);
    }
}

#[test]
fn the_split_evaluation_is_the_dense_one() {
    for log_n in [12, 13, 16] {
        let bits = random_bits(1 << log_n, 7 + log_n as u64, false);
        let point: Vec<E> = (0..log_n).map(challenge).collect();
        assert_eq!(
            split_mle(&bits, &point),
            mle(&bits, &point),
            "log_n {log_n}"
        );
    }
}

// The distance between the blocks `u` and `v` of `width` words, one word
// at a time.
fn distance(bits: &PackedBits, width: usize, u: usize, v: usize) -> u64 {
    block(bits, u, width)
        .iter()
        .zip(block(bits, v, width))
        .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
        .sum()
}

// The table of every depth holds the distances between the blocks of that
// depth, each counted block against block. The shapes cover blocks of one
// tile, of several tiles with a shorter last one and of several tasks,
// with zero blocks in the upper half, in the middle, and declared by the
// table.
#[test]
fn hamming_tables_are_the_distances_block_against_block() {
    let shapes: [(usize, usize, Option<usize>); 5] = [
        (10, 4, None),
        (16, 7, None),
        (20, 3, Some(1)),
        (22, 7, Some(5)),
        (25, 7, Some(40)),
    ];
    for (log_n, startup, cleared) in shapes {
        for zero_top in [false, true] {
            let n = 1usize << log_n;
            let drawn = random_bits(n, 31 + log_n as u64, zero_top);
            let mut words = drawn.words().to_vec();
            let block_words = words.len() >> startup;
            if let Some(u) = cleared {
                words[u * block_words..(u + 1) * block_words].fill(0);
            }
            let live = if zero_top {
                words.len() / 2
            } else {
                words.len()
            };
            let bits = PackedBits::from_words_zero_above(words, n, live).unwrap();
            let (tables, zero) = hamming_tables(&bits, startup);
            assert_eq!(tables.len(), startup);
            for (depth, table) in tables.iter().enumerate() {
                let slices = 2usize << depth;
                let width = bits.words().len() / slices;
                assert_eq!(table.len(), slices * slices);
                for u in 0..slices {
                    assert_eq!(table[u * slices + u], 0);
                    for v in u + 1..slices {
                        let expected = distance(&bits, width, u, v);
                        assert_eq!(
                            [table[u * slices + v], table[v * slices + u]],
                            [expected; 2],
                            "log_n {log_n} zero_top {zero_top} depth {depth} blocks {u} {v}"
                        );
                    }
                }
            }
            assert_eq!(zero.len(), 1 << startup);
            for (u, &flag) in zero.iter().enumerate() {
                let empty = block(&bits, u, block_words).iter().all(|&w| w == 0);
                assert_eq!(flag, empty, "log_n {log_n} block {u}");
            }
        }
    }
}

// The pairwise distances of a list that leaves blocks out and of lists of
// fewer than two blocks.
#[test]
fn pair_distances_follow_the_list() {
    let bits = random_bits(1 << 20, 77, false);
    let width = bits.words().len() / 16;
    for list in [vec![], vec![3], vec![0, 15], vec![1, 2, 4, 7, 8, 11, 13]] {
        let found = pair_distances(&bits, width, &list);
        assert_eq!(found.len(), list.len() * list.len());
        for (i, &u) in list.iter().enumerate() {
            for (j, &v) in list.iter().enumerate() {
                let expected = if i < j {
                    distance(&bits, width, u, v)
                } else {
                    0
                };
                assert_eq!(found[i * list.len() + j], expected, "blocks {u} {v}");
            }
        }
    }
}

#[test]
fn pair_distances_and_popcounts_match_scalar_on_adversarial_shapes() {
    // Covers one slice, fewer slices than one 4-row tile, multiple panels, and
    // word lengths not multiples of the vector width or tile size.
    let total_slices = 64usize;
    for words_per_slice in [1usize, 2, 7, 63, 121, 241, 513] {
        let total_words = (total_slices * words_per_slice).next_power_of_two();
        for pat in 0..5 {
            let mut raw = vec![0u64; total_words];
            for s in 0..total_slices {
                for w in 0..words_per_slice {
                    raw[s * words_per_slice + w] = match pat {
                        0 => 0,
                        1 => u64::MAX,
                        2 => {
                            if (s + w) & 1 == 0 {
                                0x5555_5555_5555_5555
                            } else {
                                0xaaaa_aaaa_aaaa_aaaa
                            }
                        }
                        3 => {
                            if s == 5 && w == words_per_slice / 2 {
                                1u64 << 29
                            } else {
                                0
                            }
                        }
                        _ => {
                            ((s as u64 + 3).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                                ^ ((w as u64 + 1).wrapping_mul(0xd134_2543_de82_ef95))
                        }
                    };
                }
            }
            let bits = PackedBits::from_words(raw, total_words * 64).unwrap();
            for list in [
                vec![0usize],
                vec![0, 1],
                vec![0, 2, 5],
                (0..11).collect::<Vec<_>>(),
                (0..37).collect::<Vec<_>>(),
            ] {
                let (pairs, pops) = pair_distances_and_popcounts(&bits, words_per_slice, &list);
                assert_eq!(pops.len(), list.len());
                assert_eq!(pairs.len(), list.len() * list.len());
                for (i, &u) in list.iter().enumerate() {
                    let exp_pop: u64 = block(&bits, u, words_per_slice)
                        .iter()
                        .map(|w| u64::from(w.count_ones()))
                        .sum();
                    assert_eq!(
                        pops[i], exp_pop,
                        "pop mismatch words={words_per_slice} pat={pat} u={u}"
                    );
                    for (j, &v) in list.iter().enumerate() {
                        let exp_dist = if i < j {
                            distance(&bits, words_per_slice, u, v)
                        } else {
                            0
                        };
                        assert_eq!(
                            pairs[i * list.len() + j],
                            exp_dist,
                            "dist mismatch words={words_per_slice} pat={pat} u={u} v={v}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn partial_strip_with_a_short_last_block_matches_scalar() {
    // One block spills into a fifth 16-lane strip. Only the first
    // word of that block is live, so its remaining words must be zero.
    let blocks = 65;
    let words = 129;
    let live = (blocks - 1) * words + 1;
    let mut raw = vec![0; blocks * words];
    for (i, word) in raw[..live].iter_mut().enumerate() {
        *word = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    let bits = PackedBits::from_words_zero_above(raw, blocks * words * 64, live).unwrap();
    let list: Vec<_> = (0..blocks).collect();
    let (pairs, pops) = pair_distances_and_popcounts(&bits, words, &list);
    let tail_block = blocks - 1;
    assert_eq!(
        pops[tail_block],
        u64::from(bits.words()[live - 1].count_ones())
    );
    for i in 0..tail_block {
        assert_eq!(
            pairs[i * blocks + tail_block],
            distance(&bits, words, i, tail_block)
        );
    }
}

#[test]
fn pair_distances_and_popcounts_match_scalar_across_multiple_tasks() {
    // Force at least three parallel tasks whose last task holds a single
    // short odd tile, and verify identical results across thread counts
    // including 1 thread and more threads than tasks.
    let blocks = 64usize;
    let raw_tile = DISTANCE_TILE_WORDS / blocks;
    let tile = if raw_tile >= 8 {
        raw_tile & !7
    } else {
        raw_tile
    };
    let span = tile * DISTANCE_TASK_TILES;
    let last_tile = (tile / 2) | 1;
    let words_per_slice = 2 * span + last_tile;
    let task_count = (0..words_per_slice).step_by(span).count();
    assert_eq!(task_count, 3);
    assert!(last_tile < tile && (last_tile & 1) == 1);

    let total_words = (blocks * words_per_slice).next_power_of_two();
    let mut raw = vec![0u64; total_words];
    for s in 0..blocks {
        for w in 0..words_per_slice {
            raw[s * words_per_slice + w] = ((s as u64 + 7).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                ^ ((w as u64 + 13).wrapping_mul(0xd134_2543_de82_ef95));
        }
    }
    let bits = PackedBits::from_words(raw, total_words * 64).unwrap();
    let list: Vec<usize> = (0..blocks).collect();

    let exp_pops: Vec<u64> = list
        .iter()
        .map(|&u| {
            block(&bits, u, words_per_slice)
                .iter()
                .map(|w| u64::from(w.count_ones()))
                .sum()
        })
        .collect();
    let mut exp_pairs = vec![0u64; blocks * blocks];
    for (i, &u) in list.iter().enumerate() {
        for (j, &v) in list.iter().enumerate().skip(i + 1) {
            exp_pairs[i * blocks + j] = distance(&bits, words_per_slice, u, v);
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    let sme2 = crate::sme2::available_or_skip("pair distances across tasks");
    let check_once = |label: &str| {
        let check = || {
            let (pairs, pops) = pair_distances_and_popcounts(&bits, words_per_slice, &list);
            assert_eq!(pops, exp_pops, "pop mismatch ({label})");
            assert_eq!(pairs, exp_pairs, "pair distance mismatch ({label})");
        };
        // Force the tiled reduction, then allow up to three BMOPA workers.
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            crate::sme2::with_worker_limit(0, check);
            if sme2 {
                crate::sme2::with_worker_limit(3, check);
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
        check();
    };

    #[cfg(feature = "parallel")]
    for threads in [1usize, 2, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("build rayon pool");
        pool.install(|| check_once(&format!("threads={threads}")));
    }
    #[cfg(not(feature = "parallel"))]
    check_once("serial");
}

#[test]
#[ignore = "four runs on sources of 2^32 and 2^33 bits; needs a release build"]
fn rounds_close_at_the_two_largest_checked_sizes() {
    for log_n in [MAX_LOG_N - 1, MAX_LOG_N] {
        if log_n >= usize::BITS as usize {
            assert_eq!(Parameters::new(log_n).unwrap_err(), "source size overflow");
            continue;
        }
        for zero_top in [false, true] {
            let parameters = Parameters::new(log_n).unwrap();
            let projection = sample(&parameters, [5; 32]).unwrap();
            let bits = random_bits(1 << log_n, 99 + log_n as u64, zero_top);
            let forward = forward(&projection, &bits).unwrap();
            check_outputs(&parameters, &forward.outputs).unwrap();
            let lambda: Vec<E> = (0..OUTPUTS).map(|i| challenge(1000 + i)).collect();
            let startup = STARTUP.min(parameters.above_first_core()).min(log_n - 6);
            let mut prover = Prover::new(&bits, &projection, &forward, &lambda, startup).unwrap();
            let mut claim = output_claim(&forward.outputs, &lambda).unwrap();
            let mut point = Vec::new();
            for round in 0..log_n {
                let (c0, c2) = prover.coefficients().unwrap();
                let c1 = claim - c0 - c0 - c2;
                let r = challenge(round);
                claim = eval_poly(&[c0, c1, c2], r);
                prover.bind(r).unwrap();
                point.push(r);
            }
            let v = prover.terminal().unwrap();
            assert_eq!(v, split_mle(&bits, &point), "log_n {log_n}");
            let w = projection_weight(&projection, &point, &lambda).unwrap();
            assert_eq!(claim, v * (v - E::one() + w), "log_n {log_n}");
            let radix = parameters.config.radices[0];
            println!("rounds close: log_n={log_n} first_radix={radix} zero_top={zero_top}");
        }
    }
}

// The rows of the checked range are the stored records: the cap of the
// balanced record of each size, and one of its geometries.
#[test]
fn checked_rows_are_the_stored_records() {
    let stored: serde_json::Value =
        serde_json::from_str(include_str!("../../parameters/sizes.json")).unwrap();
    let stored_max = 20 + BALANCED.len() - 1;
    assert_eq!(CHECKED_MIN_LOG_N, 20);
    assert_eq!(MAX_LOG_N, 33);
    assert_eq!(stored_max, MAX_LOG_N);
    assert_eq!(stored["min_source_log_n"], CHECKED_MIN_LOG_N);
    assert_eq!(stored["max_source_log_n"], stored_max);
    let records = stored["records"].as_array().unwrap();
    for log_n in CHECKED_MIN_LOG_N..=stored_max {
        let (size, cap, exponents) = BALANCED[log_n - 20];
        assert_eq!(size, log_n);
        let record = records
            .iter()
            .find(|record| record["name"] == "balanced" && record["log_n"] == log_n)
            .expect("a balanced record of the size");
        assert_eq!(record["groups"], GROUPS);
        assert_eq!(record["widths"], serde_json::json!(WIDTHS));
        assert_eq!(record["cap_per_group"], cap.to_string(), "log_n {log_n}");
        let exponents = serde_json::json!(exponents);
        let geometries = record["geometries"].as_array().unwrap();
        assert!(
            geometries
                .iter()
                .any(|geometry| geometry["radix_exponents"] == exponents),
            "log_n {log_n}"
        );
    }
}

#[test]
fn every_supported_size_has_a_valid_geometry() {
    for log_n in MIN_LOG_N..=MAX_LOG_N.min(usize::BITS as usize - 1) {
        let parameters = Parameters::new(log_n).unwrap();
        assert_eq!(parameters.config.outputs(), OUTPUTS);
    }
}

#[test]
fn constructor_rejects_dimensions_outside_the_engine_range() {
    assert_eq!(MIN_LOG_N, 8);
    for log_n in [MIN_LOG_N - 1, MAX_LOG_N + 1, usize::MAX] {
        assert!(Parameters::new(log_n).is_err());
    }
}

#[test]
fn rows_32_and_33_require_a_representable_source_length() {
    for (log_n, expected_cap, expected_exponents) in [
        (32usize, 457_888_865_240_573_794u128, [16usize, 6, 4, 3, 3]),
        (33usize, 915_777_730_481_147_587u128, [17usize, 6, 4, 3, 3]),
    ] {
        if log_n >= usize::BITS as usize {
            assert!(Parameters::new(log_n).is_err());
            continue;
        }
        let parameters = Parameters::new(log_n).unwrap();
        assert_eq!(parameters.log_n, log_n);
        assert_eq!(parameters.cap, expected_cap);
        assert_eq!(parameters.config.groups, GROUPS);
        assert_eq!(parameters.config.widths, WIDTHS);
        assert_eq!(
            parameters.config.radices,
            expected_exponents
                .iter()
                .map(|&e| 1usize << e)
                .collect::<Vec<_>>()
        );
        assert_eq!(parameters.config.validate().unwrap(), 1usize << log_n);
        assert_eq!(parameters.config.outputs(), OUTPUTS);
        assert!(parameters.above_first_core() >= STARTUP);
        assert!(i32::try_from(parameters.cap.isqrt()).is_ok());
    }
}

#[test]
fn projection_weight_seeded_matches_materialized_across_sizes_and_mutates() {
    let cases = [12_usize, 20, 25, 27, 32];
    for log_n in cases {
        if log_n >= usize::BITS as usize {
            assert_eq!(Parameters::new(log_n).unwrap_err(), "source size overflow");
            continue;
        }
        let params = Parameters::new(log_n).unwrap();
        let seed: [u8; 32] = core::array::from_fn(|i| ((i * 29 + log_n * 7) & 0xff) as u8);
        let point: Vec<E> = (0..log_n)
            .map(|i| {
                E::new(
                    F::from_u64((i as u64).wrapping_mul(0x9e37_79b9) + 17),
                    F::from_u64((i as u64).wrapping_mul(0x517c_c1b7) + 3),
                )
            })
            .collect();
        let lambda: Vec<E> = (0..OUTPUTS)
            .map(|i| {
                E::new(
                    F::from_u64((i as u64).wrapping_mul(0xbf58_476d) + 5),
                    F::from_u64((i as u64).wrapping_mul(0x94d0_49bb) + 11),
                )
            })
            .collect();

        let materialized = sample(&params, seed).unwrap();
        let expected = projection_weight(&materialized, &point, &lambda).unwrap();
        let actual = projection_weight_seeded(&params, seed, &point, &lambda).unwrap();
        assert_eq!(actual, expected, "log_n={log_n}");

        // Flipping one seed bit must change this fixture's weight.
        let mut bad_seed = seed;
        bad_seed[0] ^= 1;
        let mutated_seed = projection_weight_seeded(&params, bad_seed, &point, &lambda).unwrap();
        assert_ne!(mutated_seed, expected, "mutated seed log_n={log_n}");

        #[cfg(feature = "parallel")]
        if matches!(log_n, 25 | 27 | 32) {
            let run_on = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| projection_weight_seeded(&params, seed, &point, &lambda).unwrap())
            };
            assert_eq!(run_on(1), expected, "1-thread seeded weight");
            assert_eq!(run_on(4), expected, "4-thread tiled seeded weight");
        }
    }
}
