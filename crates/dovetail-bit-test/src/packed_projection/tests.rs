use super::*;
use crate::field::F;
use crate::packed_bits::PackedBits;
use crate::projection::{ForwardStrategy, VerifierStrategy};
#[allow(unused_imports)]
use jolt_field::Ring as _;
#[test]
fn all_selectors_and_neon_tails_match_direct_bits() {
    for len in [0, 1, 15, 16, 17, 255, 256, 257, 513] {
        let mut bytes: Vec<u8> = (0..len).map(|j| j as u8).collect();
        let expected: Vec<_> = bytes.iter().copied().map(decode_byte).collect();
        decode_selectors(&mut bytes);
        assert_eq!(bytes, expected);
    }
    let weights = [
        E::new(
            <F as jolt_field::Ring>::from_u64(2),
            <F as jolt_field::Ring>::from_u64(9),
        ),
        E::new(
            <F as jolt_field::Ring>::from_u64(3),
            <F as jolt_field::Ring>::from_u64(11),
        ),
        E::new(
            <F as jolt_field::Ring>::from_u64(5),
            <F as jolt_field::Ring>::from_u64(13),
        ),
        E::new(
            <F as jolt_field::Ring>::from_u64(7),
            <F as jolt_field::Ring>::from_u64(17),
        ),
    ];
    let table = lut(&weights);
    for byte in 0..=255u8 {
        let mut expected = E::zero();
        for (lane, &w) in weights.iter().enumerate() {
            let pair = (byte >> (2 * lane)) & 3;
            if pair & 1 != 0 {
                expected += w;
            }
            if pair & 2 != 0 {
                expected -= w;
            }
        }
        assert_eq!(table[decode_byte(byte) as usize], expected);
    }
}
#[test]
fn tiled_first_layer_covers_odd_row_counts_and_small_radices() {
    for groups in [1, 3] {
        for width in [1, 3, 5] {
            for radix in [1, 2, 32, 64, 128, 4096] {
                let projection = PackedProjection::sample(
                    Config {
                        groups,
                        widths: vec![width],
                        radices: vec![radix],
                    },
                    [19; 32],
                    Sampler::Aes,
                )
                .unwrap();
                for mode in 0..3 {
                    let bits: Vec<u8> = (0..radix)
                        .map(|i| match mode {
                            0 => 0,
                            1 => 1,
                            _ => ((i * 7 + i / 3) % 2) as u8,
                        })
                        .collect();
                    let packed = PackedBits::from_bytes(&bits).unwrap();
                    let expected = projection
                        .as_eager_reference()
                        .forward_bits(&bits, ForwardStrategy::Scalar)
                        .unwrap();
                    for row_tile in [1, 2, 4] {
                        for source_tile in [1, 2, 4] {
                            assert_eq!(projection.forward_packed_streamed(&packed,row_tile,source_tile).unwrap().prefixes,expected.prefixes,
                                "streamed groups={groups}, width={width}, radix={radix}, mode={mode}, row_tile={row_tile}, source_tile={source_tile}");
                        }
                    }
                    for tile in [1, 2, 4] {
                        assert_eq!(projection.forward_packed_tiled(&packed, tile).unwrap().prefixes, expected.prefixes,
                            "groups={groups}, width={width}, radix={radix}, mode={mode}, tile={tile}");
                    }
                }
            }
        }
    }
}
#[test]
fn first_layer_kernel_and_macroblock_options_preserve_integer_map() {
    for radix in [1, 32, 64, 128, 4096] {
        let p = PackedProjection::sample(
            Config {
                groups: 3,
                widths: vec![5, 2],
                radices: vec![radix, 16],
            },
            [61; 32],
            Sampler::Aes,
        )
        .unwrap();
        for mode in 0..3 {
            let bits: Vec<u8> = (0..p.config.validate().unwrap())
                .map(|i| match mode {
                    0 => 0,
                    1 => 1,
                    _ => ((i * 7 + i / 3) % 2) as u8,
                })
                .collect();
            let source = PackedBits::from_bytes(&bits).unwrap();
            let expected = p
                .as_eager_reference()
                .forward_bits(&bits, ForwardStrategy::Scalar)
                .unwrap();
            for kernel in [
                FirstLayerKernel::Baseline,
                FirstLayerKernel::Sha3,
                FirstLayerKernel::Avx2,
                FirstLayerKernel::Avx512,
                FirstLayerKernel::Avx512Vl,
                FirstLayerKernel::Auto,
            ] {
                if !kernel.available() {
                    assert!(p
                        .forward_packed_streamed_with_options(
                            &source,
                            2,
                            2,
                            FirstLayerOptions {
                                kernel,
                                source_block_bytes: 0
                            }
                        )
                        .is_err());
                    continue;
                }
                for source_block_bytes in [0, 1, 127, 1024, 32768, usize::MAX] {
                    for row_tile in [1, 2, 4] {
                        for source_tile in [1, 2, 4] {
                            let actual = p
                                .forward_packed_streamed_with_options(
                                    &source,
                                    row_tile,
                                    source_tile,
                                    FirstLayerOptions {
                                        kernel,
                                        source_block_bytes,
                                    },
                                )
                                .unwrap();
                            assert_eq!(actual.prefixes, expected.prefixes,
                                "radix={radix}, mode={mode}, kernel={kernel:?}, block={source_block_bytes}, row={row_tile}, source={source_tile}");
                            assert_eq!(actual.outputs, expected.outputs);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        FirstLayerOptions::default(),
        FirstLayerOptions {
            kernel: FirstLayerKernel::Baseline,
            source_block_bytes: 0,
        }
    );
}

#[test]
fn middle_layers_cross_narrowing_widths_and_partial_row_tiles() {
    let mut p = PackedProjection::sample(
        Config {
            groups: 2,
            widths: vec![5, 7, 3],
            radices: vec![4096, 4, 2],
        },
        [43; 32],
        Sampler::Aes,
    )
    .unwrap();
    // Force first outputs to 4096 (i16), then to 81920 (i32).
    // Width seven exercises a four-row tile plus three scalar rows.
    p.cores[0].selectors.fill(80);
    p.cores[1].selectors.fill(80);
    let bits = vec![1; p.config.validate().unwrap()];
    let packed = PackedBits::from_bytes(&bits).unwrap();
    let expected = p
        .as_eager_reference()
        .forward_bits(&bits, ForwardStrategy::Scalar)
        .unwrap();
    assert_eq!(
        p.forward_packed(&packed).unwrap().prefixes,
        expected.prefixes
    );
    assert_eq!(
        p.forward_packed_streamed(&packed, 2, 2).unwrap().prefixes,
        expected.prefixes
    );
}
#[test]
fn packed_matches_independent_expanded_algorithms() {
    for (widths, radices) in [
        (vec![3, 5, 2], vec![8, 2, 4]),
        (vec![5, 1], vec![128, 2]),
        (vec![1, 3, 1], vec![1, 4, 1]),
        (vec![8, 7], vec![64, 4]),
    ] {
        let p = PackedProjection::sample(
            Config {
                groups: 2,
                widths,
                radices,
            },
            [7; 32],
            Sampler::Aes,
        )
        .unwrap();
        let reference = p.as_eager_reference();
        let n = p.config.validate().unwrap();
        let bits: Vec<_> = (0..n).map(|i| ((i * 7 + i / 3) % 2) as u8).collect();
        let packed = PackedBits::from_bytes(&bits).unwrap();
        let actual = p.forward_packed(&packed).unwrap();
        for tile in [1, 2, 4] {
            assert_eq!(
                p.forward_packed_tiled(&packed, tile).unwrap().prefixes,
                actual.prefixes
            );
        }
        assert!(p.forward_packed_tiled(&packed, 3).is_err());
        for row_tile in [1, 2, 4] {
            for source_tile in [1, 2, 4] {
                assert_eq!(
                    p.forward_packed_streamed(&packed, row_tile, source_tile)
                        .unwrap()
                        .prefixes,
                    actual.prefixes
                );
            }
        }
        assert!(p.forward_packed_streamed(&packed, 3, 2).is_err());
        assert!(p.forward_packed_streamed(&packed, 2, 0).is_err());
        assert_eq!(
            actual.prefixes,
            reference
                .forward_bits(&bits, ForwardStrategy::Scalar)
                .unwrap()
                .prefixes
        );
        let point: Vec<_> = (0..n.ilog2())
            .map(|i| {
                E::new(
                    <F as jolt_field::Ring>::from_u64(2 + u64::from(i)),
                    <F as jolt_field::Ring>::from_u64(9),
                )
            })
            .collect();
        let lambda: Vec<_> = (0..p.config.outputs())
            .map(|i| {
                E::new(
                    <F as jolt_field::Ring>::from_u64(3 + i as u64),
                    <F as jolt_field::Ring>::from_u64(11),
                )
            })
            .collect();
        for strategy in [
            VerifierStrategy::Reference,
            VerifierStrategy::Adaptive,
            VerifierStrategy::Subset8,
        ] {
            assert_eq!(
                p.verifier_eval(&point, &lambda).unwrap(),
                reference.verifier_eval(&point, &lambda, strategy).unwrap()
            );
        }
        for level in 0..p.cores.len() {
            let boundary: Vec<_> = (0..p.config.groups * p.config.widths[level])
                .map(|i| {
                    E::new(
                        <F as jolt_field::Ring>::from_u64(i as u64 + 1),
                        <F as jolt_field::Ring>::from_u64(i as u64 + 3),
                    )
                })
                .collect();
            assert_eq!(
                p.contract_boundary(level, &boundary).unwrap(),
                reference.contract_boundary(level, &boundary).unwrap()
            );
        }
        assert!(p.verifier_eval(&[], &lambda).is_err() || n == 1);
        assert!(p.contract_boundary(0, &[]).is_err());
    }
}
// Words below the modulus from a fixed state.
fn words() -> impl FnMut() -> u64 {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % crate::field::MODULUS
    }
}
// The boundary contraction of every core of `p`, on zero and on drawn
// weights, is the sum over the outputs of the weight times the
// coefficient; a boundary of another length and a level past the last
// are refused.
fn contractions_are_sums_over_outputs(p: &PackedProjection, word: &mut impl FnMut() -> u64) {
    for (level, c) in p.cores.iter().enumerate() {
        for zeros in [true, false] {
            let boundary: Vec<E> = (0..c.groups * c.output)
                .map(|_| {
                    if zeros {
                        E::zero()
                    } else {
                        E::new(
                            <F as jolt_field::Ring>::from_u64(word()),
                            <F as jolt_field::Ring>::from_u64(word()),
                        )
                    }
                })
                .collect();
            let mut expected = Vec::with_capacity(c.groups * c.input * c.radix);
            for g in 0..c.groups {
                for i in 0..c.input {
                    for a in 0..c.radix {
                        let mut sum = E::zero();
                        for o in 0..c.output {
                            let weight = boundary[g * c.output + o];
                            match c.at(g, o, i, a) {
                                1 => sum += weight,
                                -1 => sum += E::zero() - weight,
                                _ => {}
                            }
                        }
                        expected.push(sum);
                    }
                }
            }
            assert_eq!(p.contract_boundary(level, &boundary).unwrap(), expected);
            assert!(p.contract_boundary(level, &boundary[1..]).is_err());
        }
    }
    assert!(p.contract_boundary(p.cores.len(), &[]).is_err());
}
// The first configuration has every core below two tasks of cells; the
// other two have a core above, with output widths that are no multiple
// of four.
#[test]
fn boundary_contraction_matches_the_sum_over_outputs() {
    let mut word = words();
    for config in [
        Config {
            groups: 4,
            widths: vec![43, 5, 4],
            radices: vec![32, 8, 2],
        },
        Config {
            groups: 3,
            widths: vec![5],
            radices: vec![8192],
        },
        Config {
            groups: 1,
            widths: vec![5, 3],
            radices: vec![8, 8192],
        },
    ] {
        let p = PackedProjection::sample(config, [77; 32], Sampler::Aes).unwrap();
        contractions_are_sums_over_outputs(&p, &mut word);
    }
}
// A core of at least two tasks of cells whose groups are no whole number
// of tasks. A first core has one input, so a group of it has as many
// cells as its radix, a power of two: a multiple of a task or less than
// one. The first configuration is that of a source of 2^21 bits, whose
// first core has four groups of 2,048 cells, half a task each and two
// tasks together, the least that is split; the second has five such
// groups. In the other two a group of the second core has 6,144 and
// 5,120 cells: one task and a shorter one, the end of the first inside
// the group.
#[cfg(feature = "parallel")]
#[test]
fn boundary_contraction_matches_on_groups_that_are_no_whole_tasks() {
    let mut word = words();
    for (config, level, width) in [
        (crate::engine::Parameters::new(21).unwrap().config, 0, 2048),
        (
            Config {
                groups: 5,
                widths: vec![6],
                radices: vec![2048],
            },
            0,
            2048,
        ),
        (
            Config {
                groups: 2,
                widths: vec![3, 5],
                radices: vec![2, 2048],
            },
            1,
            6144,
        ),
        (
            Config {
                groups: 3,
                widths: vec![5, 2],
                radices: vec![4, 1024],
            },
            1,
            5120,
        ),
    ] {
        let p = PackedProjection::sample(config, [77; 32], Sampler::Aes).unwrap();
        let c = &p.cores[level];
        assert_eq!(c.input * c.radix, width);
        assert_ne!(width % PARALLEL_CELLS, 0);
        assert!(c.groups * width >= 2 * PARALLEL_CELLS);
        contractions_are_sums_over_outputs(&p, &mut word);
    }
}
