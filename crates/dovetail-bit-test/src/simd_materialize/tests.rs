use super::*;
use crate::field::{F, MODULUS};
use jolt_field::{Ring as _, Zero};

/// The sum by definition: visit every set bit, add the canonical weights as
/// integers and reduce each sum once.
fn model(bits: &PackedBits, weights: &[E]) -> Vec<E> {
    let tail = bits.len() / weights.len();
    let mut sums = vec![[0_u128; 2]; tail];
    for (row, &w) in bits.words().chunks_exact(tail / 64).zip(weights) {
        let w = [w.c0(), w.c1()].map(|c| u128::from(c.to_canonical_u64()));
        for (i, sum) in sums.iter_mut().enumerate() {
            if (row[i / 64] >> (i % 64)) & 1 == 1 {
                sum[0] += w[0];
                sum[1] += w[1];
            }
        }
    }
    sums.into_iter()
        .map(|sum| {
            let [c0, c1] = sum.map(|c| F::from_u64((c % u128::from(MODULUS)) as u64));
            E::new(c0, c1)
        })
        .collect()
}

// Run `check` with every kernel this CPU supports.
fn for_each_level(mut check: impl FnMut(&str)) {
    #[cfg(target_arch = "x86_64")]
    X86_DISPATCH.for_each_level(|level| check(&format!("{level:?}")));
    #[cfg(not(target_arch = "x86_64"))]
    check(if available() { "neon" } else { "portable" });
}

/// Check the prover's entry point, which falls back to scalar code, and both
/// vector entry points. The latter must decline exactly when no vector kernel
/// is selected.
fn check(bits: &PackedBits, weights: &[E], zero: &[bool], shape: &str) {
    let tail = bits.len() / weights.len();
    let expected = model(bits, weights);
    for_each_level(|level| {
        let actual = crate::engine::materialize(bits, weights, zero);
        assert!(actual == expected, "{level} engine {shape}");
        for (name, vector) in [
            ("serial", materialize(bits, weights, tail)),
            ("parallel", materialize_parallel(bits, weights, zero)),
        ] {
            assert_eq!(vector.is_some(), available(), "{level} {name} {shape}");
            assert!(
                vector.is_none_or(|v| v == expected),
                "{level} {name} {shape}"
            );
        }
    });
}

fn mix(seed: u64) -> u64 {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xbf58_476d_1ce4_e5b9;
    s ^= s >> 30;
    s = s.wrapping_mul(0x94d0_49bb_1331_11eb);
    s ^ (s >> 31)
}

fn weights(count: usize, mode: usize) -> Vec<E> {
    let near = |low: bool, d: u64| if low { d } else { MODULUS - 1 - d };
    (0..count as u64)
        .map(|j| {
            let s = mix(j + 1);
            let (c0, c1) = match mode {
                0 => (MODULUS - 1, MODULUS - 1),
                // Residues within 64 of zero or the modulus. Their sums reach
                // [MODULUS, 2^64), where a lazy sum needs a final subtraction.
                1 => (
                    near(s & 1 == 0, (s >> 8) % 64),
                    near(s & 2 == 0, (s >> 16) % 64),
                ),
                _ => (s % MODULUS, s.rotate_left(17) % MODULUS),
            };
            E::new(F::from_u64(c0), F::from_u64(c1))
        })
        .collect()
}

#[test]
fn every_level_matches_the_bitwise_model_on_startup_and_tail_edges() {
    for startup in 0..=9 {
        let blocks = 1_usize << startup;
        for tail in [64, 128, 192, 512, 576, 1024, 1088] {
            let block_words = tail / 64;
            for mode in 0..3 {
                let words: Vec<u64> = (0..blocks * block_words)
                    .map(|i| if mode == 0 { u64::MAX } else { mix(i as u64) })
                    .collect();
                let bits =
                    PackedBits::from_words_zero_above(words, blocks * tail, blocks * block_words)
                        .unwrap();
                check(
                    &bits,
                    &weights(blocks, mode),
                    &vec![false; blocks],
                    &format!("startup={startup} tail={tail} mode={mode}"),
                );
            }
        }
    }
}

#[test]
fn materialize_rejects_unsupported_shapes() {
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
fn vector_transposes_preserve_every_source_bit() {
    let check = |name: &str, transpose: &dyn Fn(&[u64; 8]) -> [u8; 64]| {
        for row in 0..8 {
            for bit in 0..64 {
                let mut rows = [0; 8];
                rows[row] = 1 << bit;
                for (i, &mask) in transpose(&rows).iter().enumerate() {
                    let expected = if i == bit { 1 << row } else { 0 };
                    assert_eq!(mask, expected, "{name} row={row} bit={bit} i={i}");
                }
            }
        }
    };
    #[cfg(target_arch = "x86_64")]
    X86_DISPATCH.for_each_level(|level| match level {
        X86Level::Portable => {}
        X86Level::Avx2 => check("avx2", &|rows| {
            // SAFETY: `for_each_level` runs this level only after detecting AVX2.
            unsafe { crate::simd_contract::avx2::transpose_8x64_avx2(rows) }
        }),
        X86Level::Avx512 => check("avx512", &|rows| {
            // SAFETY: `for_each_level` runs this level only after detecting
            // AVX-512F/BW/VL/VBMI and GFNI.
            unsafe { x86::transpose_for_test(rows) }
        }),
    });
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if available() {
        check("neon", &|rows| {
            // SAFETY: `available` detected NEON.
            unsafe { arm::transpose_for_test(rows) }
        });
    }
}

/// Fill `live_blocks` blocks except those marked `zero`, up to `live_words`.
fn sparse_bits(blocks: usize, tail: usize, live_words: usize, zero: &[bool]) -> PackedBits {
    let block_words = tail / 64;
    let words = (0..blocks * block_words)
        .map(|i| match i / block_words {
            b if i >= live_words || zero[b] => 0,
            0 => u64::MAX,
            _ => mix(i as u64),
        })
        .collect();
    PackedBits::from_words_zero_above(words, blocks * tail, live_words).unwrap()
}

#[test]
fn every_level_skips_zero_blocks() {
    for blocks in [1_usize, 2, 4, 8, 128, 256, 512] {
        let tail = 576;
        let live_blocks = (blocks * 3 / 4).max(1);
        let zero: Vec<bool> = (0..blocks)
            .map(|b| b >= live_blocks || (blocks > 1 && b % 5 == 0))
            .collect();
        let bits = sparse_bits(blocks, tail, live_blocks * tail / 64, &zero);
        for mode in 0..3 {
            check(
                &bits,
                &weights(blocks, mode),
                &zero,
                &format!("blocks={blocks} mode={mode}"),
            );
        }
    }
    let bits = PackedBits::from_words_zero_above(vec![0; 16], 1024, 0).unwrap();
    check(&bits, &weights(16, 0), &[true; 16], "all zero");
}

// Tails lie below, on and past the 1,024-value and 16,384-value tiles. Some
// live ranges end inside a block, and blocks 23, 46, ... are zero without
// being marked.
#[test]
fn every_level_matches_the_bitwise_model_on_macro_tile_edges() {
    let blocks = 512;
    for (live_blocks, tail, cut) in [
        (1_usize, 17_472_usize, false),
        (117, 16_448, false),
        (282, 1_088, true),
        (283, 16_384, false),
        (283, 17_472, true),
    ] {
        let block_words = tail / 64;
        let live_words = live_blocks * block_words - if cut { block_words / 2 } else { 0 };
        let empty: Vec<bool> = (0..blocks)
            .map(|b| b >= live_blocks || (b > 0 && b % 23 == 0))
            .collect();
        let bits = sparse_bits(blocks, tail, live_words, &empty);
        let marked: Vec<bool> = (0..blocks).map(|b| b >= live_blocks).collect();
        for mode in [1, 2] {
            check(
                &bits,
                &weights(blocks, mode),
                &marked,
                &format!("live_blocks={live_blocks} tail={tail} mode={mode}"),
            );
        }
    }
}
