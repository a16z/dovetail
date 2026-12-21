use super::*;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::field::{F, MODULUS};
#[allow(unused_imports)]
use jolt_field::Ring as _;
use jolt_field::Zero;

#[test]
fn gfni_materialize_matches_independent_source_sum() {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if materialize_selected() {
        for startup in 0..=8 {
            for tail in [64, 128, 192, 512, 576, 1024, 1088] {
                for mode in 0..4 {
                    let weights: Vec<E> = (0..1 << startup)
                        .map(|j| {
                            E::new(
                                F::from_u64(if mode == 0 {
                                    MODULUS - 1
                                } else if mode == 3 {
                                    0
                                } else {
                                    (j as u64 * 7919 + 17) % MODULUS
                                }),
                                F::from_u64(if mode == 1 {
                                    j as u64
                                } else if mode == 3 {
                                    0
                                } else {
                                    MODULUS - 1 - j as u64
                                }),
                            )
                        })
                        .collect();
                    let bytes: Vec<u8> = (0..weights.len() * tail)
                        .map(|i| {
                            if mode == 0 {
                                1
                            } else if mode == 3 {
                                0
                            } else {
                                u8::from((i * 13 + i / 7 + i / 67) % 17 < 8)
                            }
                        })
                        .collect();
                    let bits = PackedBits::from_bytes(&bytes).unwrap();
                    let actual = materialize(&bits, &weights, tail).unwrap();
                    for (i, value) in actual.into_iter().enumerate() {
                        let expected =
                            weights.iter().enumerate().fold(E::zero(), |sum, (j, &w)| {
                                if bytes[j * tail + i] == 1 {
                                    sum + w
                                } else {
                                    sum
                                }
                            });
                        assert_eq!(
                            value, expected,
                            "startup={startup}, tail={tail}, mode={mode}, i={i}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn gfni_materialize_rejects_unsupported_shapes() {
    for tail in [1, 2, 4, 8, 16, 32, 63, 65, 127] {
        let bits = PackedBits::from_bytes(&vec![1; tail]).unwrap();
        assert!(materialize(&bits, &[E::zero()], tail).is_none());
    }
    let bits = PackedBits::from_bytes(&[1; 64]).unwrap();
    assert!(materialize(&bits, &[], 64).is_none());
    assert!(materialize(&bits, &[E::zero(); 3], 64).is_none());
    assert!(materialize(&bits, &[E::zero(); 512], 64).is_none());
    assert!(materialize(&bits, &[E::zero(); 1024], 64).is_none());
    assert!(materialize(&bits, &[E::zero(); 2], 64).is_none());
    assert!(materialize(&bits, &[E::zero(); 2], usize::MAX - 63).is_none());
}

#[test]
fn gfni_transpose_preserves_every_source_bit() {
    #[cfg(target_arch = "x86_64")]
    if available() {
        for row in 0..8 {
            for bit in 0..64 {
                let mut rows = [0; 8];
                rows[row] = 1 << bit;
                // SAFETY: test checks the same full ISA guard as production.
                let masks = unsafe { x86::transpose_for_test(&rows) };
                for (i, &mask) in masks.iter().enumerate() {
                    assert_eq!(mask, if i == bit { 1 << row } else { 0 });
                }
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if available() {
        for row in 0..8 {
            for bit in 0..64 {
                let mut rows = [0; 8];
                rows[row] = 1 << bit;
                // SAFETY: test checks the same NEON guard as production.
                let masks = unsafe { arm::transpose_for_test(&rows) };
                for (i, &mask) in masks.iter().enumerate() {
                    assert_eq!(mask, if i == bit { 1 << row } else { 0 });
                }
            }
        }
    }
}

#[test]
fn gfni_parallel_materialize_skips_zero_blocks_and_matches_serial() {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if materialize_selected() {
        for startup in [0, 1, 2, 3, 7, 8, 9] {
            let blocks = 1_usize << startup;
            let tail = 576;
            let weights: Vec<E> = (0..blocks)
                .map(|j| {
                    E::new(
                        F::from_u64((j as u64 * 123_457 + 19) % MODULUS),
                        F::from_u64((j as u64 * 9187 + 3) % MODULUS),
                    )
                })
                .collect();
            let live_blocks = ((blocks * 3) / 4).max(1);
            let words_per_block = tail / 64;
            let mut words = vec![0_u64; blocks * words_per_block];
            let mut zero = vec![false; blocks];
            for b in 0..blocks {
                if b >= live_blocks || (blocks > 1 && b % 5 == 0) {
                    zero[b] = true;
                } else {
                    for w in 0..words_per_block {
                        words[b * words_per_block + w] = ((b as u64)
                            .wrapping_mul(0x9e37_79b9_7f4a_7c15))
                            ^ ((w as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                            ^ 0xa5a5_5a5a_f0f0_0f0f;
                    }
                }
            }
            let bits = PackedBits::from_words_zero_above(
                words,
                blocks * tail,
                live_blocks * words_per_block,
            )
            .unwrap();
            let expected = materialize(&bits, &weights, tail).unwrap();
            let actual = materialize_parallel(&bits, &weights, &zero).unwrap();
            assert_eq!(actual, expected, "startup={startup}");
        }
        // All-zero blocks edge case (active.is_empty()).
        let bits = PackedBits::from_words_zero_above(vec![0_u64; 16], 1024, 0).unwrap();
        let weights = vec![E::new(F::from_u64(MODULUS - 1), F::from_u64(1)); 16];
        let zero = vec![true; 16];
        assert_eq!(
            materialize_parallel(&bits, &weights, &zero).unwrap(),
            vec![E::zero(); 64]
        );
    }
}

#[test]
fn materialize_parallel_matches_portable_on_macro_tile_edges() {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if materialize_selected() {
        let portable_ref = |bits: &PackedBits, weights: &[E], zero: &[bool], tail: usize| {
            let words = bits.words();
            let live = bits.live_words();
            let block_words = tail / 64;
            let mut out = vec![E::zero(); tail];
            for (b, &w) in weights.iter().enumerate() {
                if zero[b] {
                    continue;
                }
                let base = b * block_words;
                if base >= live {
                    continue;
                }
                for lw in 0..block_words {
                    let idx = base + lw;
                    if idx >= live {
                        break;
                    }
                    let mut word = words[idx];
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        out[lw * 64 + bit] += w;
                        word &= word - 1;
                    }
                }
            }
            out
        };

        let blocks = 512_usize;
        let weights: Vec<E> = (0..blocks)
            .map(|j| {
                let c0 = if j % 17 == 0 {
                    MODULUS - 1
                } else {
                    ((j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678) % MODULUS
                };
                let c1 = if j % 19 == 0 {
                    MODULUS - 2
                } else {
                    ((j as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x8765_4321) % MODULUS
                };
                E::new(F::from_u64(c0), F::from_u64(c1))
            })
            .collect();

        // Cover live slice counts 1, 117, 282, 283 and tail lengths both below, equal to,
        // and not a multiple of SUB_TILE (1024) and MACRO_TILE (16384).
        for (live_slices, tail, mid_block_cut) in [
            (1_usize, 17_472_usize, false),
            (117, 16_448, false),
            (282, 1_088, true),
            (283, 16_384, false),
            (283, 17_472, true),
        ] {
            let words_per_block = tail / 64;
            let mut words = vec![0_u64; blocks * words_per_block];
            let mut zero = vec![true; blocks];
            for b in 0..live_slices {
                zero[b] = false;
                if b == 0 {
                    words[b * words_per_block..(b + 1) * words_per_block].fill(u64::MAX);
                } else if b % 23 != 0 {
                    // Leave `b % 23 == 0` slices all-zero while marked non-zero in `zero`.
                    for w in 0..words_per_block {
                        words[b * words_per_block + w] = ((b as u64 + 1)
                            .wrapping_mul(0x9e37_79b9_7f4a_7c15))
                            ^ ((w as u64 + 5).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                            ^ 0xa5a5_5a5a_f0f0_0f0f;
                    }
                }
            }
            let live_words = if mid_block_cut {
                live_slices * words_per_block - (words_per_block / 2).max(1)
            } else {
                live_slices * words_per_block
            };
            words[live_words..].fill(0);
            let bits = PackedBits::from_words_zero_above(words, blocks * tail, live_words).unwrap();
            let expected = portable_ref(&bits, &weights, &zero, tail);
            let actual = materialize_parallel(&bits, &weights, &zero).unwrap();
            assert_eq!(
                actual, expected,
                "live_slices={live_slices} tail={tail} mid_block_cut={mid_block_cut}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn materialize_override_controls_dispatch_and_portable_fallback() {
    let tail = 128_usize;
    let weights = [
        E::new(F::from_u64(11), F::from_u64(13)),
        E::new(F::from_u64(17), F::from_u64(19)),
    ];
    let bytes: Vec<u8> = (0..weights.len() * tail)
        .map(|i| u8::from((i * 7 + 3) % 5 < 2))
        .collect();
    let bits = PackedBits::from_bytes(&bytes).unwrap();
    let zero = [false, false];

    match std::env::var("DOVETAIL_BIT_TEST_MATERIALIZE")
        .ok()
        .as_deref()
    {
        Some("portable") => {
            assert!(
                !materialize_selected(),
                "forced portable should disable SIMD materialization"
            );
            assert!(
                materialize(&bits, &weights, tail).is_none(),
                "forced portable materialize must return None on a valid shape"
            );
            assert!(
                materialize_parallel(&bits, &weights, &zero).is_none(),
                "forced portable materialize_parallel must return None on a valid shape"
            );
            // Verify direct portable weighted bit sum on the same input.
            let direct: Vec<E> = (0..tail)
                .map(|i| {
                    weights.iter().enumerate().fold(E::zero(), |sum, (j, &w)| {
                        if bytes[j * tail + i] == 1 {
                            sum + w
                        } else {
                            sum
                        }
                    })
                })
                .collect();
            let got: Vec<E> = (0..tail)
                .map(|i| {
                    let mut acc = E::zero();
                    for (j, &w) in weights.iter().enumerate() {
                        if (bits.words()[j * (tail / 64) + i / 64] >> (i % 64)) & 1 == 1 {
                            acc += w;
                        }
                    }
                    acc
                })
                .collect();
            assert_eq!(got, direct);
        }
        #[cfg(target_arch = "x86_64")]
        Some("avx2") if std::is_x86_feature_detected!("avx2") => {
            assert!(materialize_selected(), "forced avx2 should select SIMD");
            assert!(materialize(&bits, &weights, tail).is_some());
            assert!(materialize_parallel(&bits, &weights, &zero).is_some());
        }
        _ => {}
    }
}
