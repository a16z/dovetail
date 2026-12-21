use super::*;
use crate::field::F;
#[test]
fn streaming_matches_retained_matrices_and_all_contraction_orders() {
    for config in [
        Config {
            groups: 1,
            widths: vec![1],
            radices: vec![1],
        },
        Config {
            groups: 3,
            widths: vec![5],
            radices: vec![8192],
        },
        Config {
            groups: 4,
            widths: vec![43, 5, 4],
            radices: vec![32, 8, 2],
        },
        Config {
            groups: 3,
            widths: vec![3, 1, 5],
            radices: vec![1, 2, 8],
        },
        Config {
            groups: 1,
            widths: vec![5, 3],
            radices: vec![8, 8192],
        },
    ] {
        let packed = PackedProjection::sample(config.clone(), [219; 32], Sampler::Aes).unwrap();
        let n = config.validate().unwrap();
        for mode in 0..4 {
            let element = |i: usize| match mode {
                0 => E::zero(),
                1 => E::one(),
                2 => E::new(
                    <F as jolt_field::Ring>::from_u64(crate::field::MODULUS - 1 - i as u64),
                    <F as jolt_field::Ring>::from_u64(crate::field::MODULUS - 2),
                ),
                _ => E::new(
                    <F as jolt_field::Ring>::from_u64(2 + i as u64),
                    <F as jolt_field::Ring>::from_u64(17 + i as u64),
                ),
            };
            let point: Vec<_> = (0..n.ilog2() as usize).map(element).collect();
            let lambda: Vec<_> = (0..config.outputs()).map(element).collect();
            assert_eq!(
                verifier_eval_seeded(&config, [219; 32], Sampler::Aes, &point, &lambda).unwrap(),
                packed.verifier_eval(&point, &lambda).unwrap()
            );
        }
        assert!(verifier_eval_seeded(&config, [219; 32], Sampler::Aes, &[], &[]).is_err());
    }
}
#[test]
fn verifier_schedules_and_accumulators_match_retained() {
    for config in [
        Config {
            groups: 1,
            widths: vec![1],
            radices: vec![1],
        },
        Config {
            groups: 3,
            widths: vec![5, 7, 3],
            radices: vec![32, 4, 2],
        },
        Config {
            groups: 2,
            widths: vec![9, 1],
            radices: vec![1, 32],
        },
    ] {
        let retained = PackedProjection::sample(config.clone(), [73; 32], Sampler::Aes).unwrap();
        for mode in 0..4 {
            let value = |i: usize| match mode {
                0 => E::zero(),
                1 => E::one(),
                2 => E::new(
                    <F as jolt_field::Ring>::from_u64(crate::field::MODULUS - 1 - i as u64),
                    <F as jolt_field::Ring>::from_u64(crate::field::MODULUS - 2),
                ),
                _ => E::new(
                    <F as jolt_field::Ring>::from_u64(i as u64 + 17),
                    <F as jolt_field::Ring>::from_u64(3 * i as u64 + 19),
                ),
            };
            let point: Vec<_> = (0..config.validate().unwrap().ilog2() as usize)
                .map(value)
                .collect();
            let lambda: Vec<_> = (0..config.outputs()).map(value).collect();
            let expected = retained.verifier_eval(&point, &lambda).unwrap();
            for accumulation in [
                VerifierAccumulation::Scalar,
                VerifierAccumulation::Simd,
                VerifierAccumulation::Delayed,
                VerifierAccumulation::DelayedSimd,
            ] {
                for schedule in [
                    VerifierSchedule::Stream,
                    VerifierSchedule::Tiled,
                    VerifierSchedule::TiledCursors,
                ] {
                    for tile in [1, 17, 4097, usize::MAX] {
                        let options = VerifierOptions {
                            schedule,
                            accumulation,
                            tile,
                        };
                        let actual = verifier_eval_seeded_with_options(
                            &config,
                            [73; 32],
                            Sampler::Aes,
                            &point,
                            &lambda,
                            options,
                        );
                        assert_eq!(
                            actual.unwrap(),
                            expected,
                            "{options:?} {config:?} mode={mode}"
                        );
                    }
                }
            }
            assert!(verifier_eval_seeded_with_options(
                &config,
                [73; 32],
                Sampler::Aes,
                &point,
                &lambda,
                VerifierOptions {
                    tile: 0,
                    ..VerifierOptions::default()
                }
            )
            .is_err());
        }
    }
}
#[test]
fn tiled_large_non_aligned_tile_matches_retained() {
    let config = Config {
        groups: 3,
        widths: vec![5, 3],
        radices: vec![8192, 2],
    };
    let retained = PackedProjection::sample(config.clone(), [19; 32], Sampler::Aes).unwrap();
    let value = E::new(
        <F as jolt_field::Ring>::from_u64(crate::field::MODULUS - 1),
        <F as jolt_field::Ring>::from_u64(17),
    );
    let point = vec![value; 14];
    let lambda = vec![value; config.outputs()];
    let expected = retained.verifier_eval(&point, &lambda).unwrap();
    for accumulation in [
        VerifierAccumulation::Scalar,
        VerifierAccumulation::Simd,
        VerifierAccumulation::Delayed,
        VerifierAccumulation::DelayedSimd,
    ] {
        for schedule in [VerifierSchedule::Tiled, VerifierSchedule::TiledCursors] {
            assert_eq!(
                verifier_eval_seeded_with_options(
                    &config,
                    [19; 32],
                    Sampler::Aes,
                    &point,
                    &lambda,
                    VerifierOptions {
                        schedule,
                        accumulation,
                        tile: 4097
                    }
                )
                .unwrap(),
                expected
            );
        }
    }
}
#[test]
fn stream_chunk_boundaries_preserve_exact_bytes() {
    let domain = b"stream byte equivalence";
    let expected = crate::aes_expand::expand(domain, 20000).unwrap();
    for chunk in [1, 15, 16, 17, 135, 136, 137, 4096, 4097] {
        let mut actual = vec![0xa5; expected.len()];
        let mut stream = crate::aes_expand::Expansion::new(domain);
        for dst in actual.chunks_mut(chunk) {
            stream.fill(dst).unwrap();
        }
        assert_eq!(actual, expected);
    }
}
// The first configuration has a core of six pieces of the expansion, the
// second a small core and one of two pieces and a half, the third only
// cores below two pieces.
#[test]
fn sampled_cores_are_the_decoded_bytes_of_one_stream() {
    for config in [
        Config {
            groups: 3,
            widths: vec![5],
            radices: vec![65536],
        },
        Config {
            groups: 1,
            widths: vec![5, 3],
            radices: vec![2, 32768],
        },
        Config {
            groups: 2,
            widths: vec![9, 4],
            radices: vec![4096, 8],
        },
    ] {
        let seed = [41; 32];
        let p = PackedProjection::sample(config.clone(), seed, Sampler::Aes).unwrap();
        assert_eq!(p.cores.len(), config.widths.len());
        let mut input = 1;
        for (level, c) in p.cores.iter().enumerate() {
            let output = config.widths[level];
            let len = config.groups * output.div_ceil(4) * input * config.radices[level];
            let domain = core_domain(&config, &seed, Sampler::Aes, level, input);
            let mut expected = vec![0u8; len];
            crate::aes_expand::Expansion::new(&domain)
                .fill(&mut expected)
                .unwrap();
            for byte in &mut expected {
                *byte = decode_byte(*byte);
            }
            assert_eq!(c.selectors, expected);
            input = output;
        }
    }
}
