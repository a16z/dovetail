#![deny(clippy::undocumented_unsafe_blocks)]

use dovetail_bit_test::field::{E, F, MODULUS};
use dovetail_bit_test::packed_bits::PackedBits;
use dovetail_bit_test::simd_contract::{
    contract_slices_bridge, contract_slices_bridge_portable, contract_slices_groups,
    contract_slices_groups_portable, BRIDGE_LOW_RECORDS, SLICE_RECORD_BITS, SLICE_RECORD_WORDS,
};
use dovetail_bit_test::simd_materialize::{available, materialize, materialize_parallel};
use jolt_field::{Ring as _, Zero};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_e(&mut self) -> E {
        let a = self.next_u64();
        let b = self.next_u64();
        let c0 = match a & 15 {
            0 => 0,
            1 => 1,
            2 => MODULUS - 1,
            3 => MODULUS - 2,
            _ => a % MODULUS,
        };
        let c1 = match b & 15 {
            0 => 0,
            1 => 1,
            2 => MODULUS - 1,
            3 => MODULUS - 2,
            _ => b % MODULUS,
        };
        E::new(F::from_u64(c0), F::from_u64(c1))
    }
}

fn portable_materialize(
    bits: &PackedBits,
    weights: &[E],
    zero: Option<&[bool]>,
    tail: usize,
) -> Vec<E> {
    let mut out = vec![E::zero(); tail];
    let block_words = tail / 64;
    let words = bits.words();
    let live = bits.live_words();
    for (j, &w) in weights.iter().enumerate() {
        if zero.is_some_and(|z| z[j]) {
            continue;
        }
        for local_w in 0..block_words {
            let idx = j * block_words + local_w;
            if idx >= live {
                continue;
            }
            let mut word = words[idx];
            while word != 0 {
                let b = word.trailing_zeros() as usize;
                out[64 * local_w + b] += w;
                word &= word - 1;
            }
        }
    }
    out
}

#[test]
fn simd_contract_groups_matches_portable_random_and_edge() {
    let mut rng = Rng(0x243f_6a88_85a3_08d3);

    // 1. Edge: single-bit placement across all 8 rows x 64 bits.
    {
        let records = 8_usize;
        let slice_words = records * SLICE_RECORD_WORDS;
        let w: Vec<E> = (0..records).map(|_| rng.next_e()).collect();
        for row in 0..8 {
            for bit in 0..64 {
                let mut words = vec![0_u64; slice_words];
                words[row * SLICE_RECORD_WORDS + (row % SLICE_RECORD_WORDS)] = 1_u64 << bit;
                let got = contract_slices_groups(&words, records, &[0], &[&w]).unwrap();
                let exp = contract_slices_groups_portable(&words, records, &[0], &[&w]).unwrap();
                assert_eq!(got, exp, "single-bit row={row} bit={bit}");
            }
        }
    }

    // 2. Edge: all-zero and all-ones with maximal residues (MODULUS - 1).
    {
        let records = 256_usize;
        let max_e = E::new(F::from_u64(MODULUS - 1), F::from_u64(MODULUS - 1));
        let w = vec![max_e; records];
        let zeros = vec![0_u64; 2 * records * SLICE_RECORD_WORDS];
        let ones = vec![u64::MAX; 2 * records * SLICE_RECORD_WORDS];
        assert_eq!(
            contract_slices_groups(&zeros, records, &[0, 1], &[&w, &w]).unwrap(),
            contract_slices_groups_portable(&zeros, records, &[0, 1], &[&w, &w]).unwrap(),
            "all-zero"
        );
        assert_eq!(
            contract_slices_groups(&ones, records, &[0, 1], &[&w, &w, &w, &w]).unwrap(),
            contract_slices_groups_portable(&ones, records, &[0, 1], &[&w, &w, &w, &w]).unwrap(),
            "all-ones maximal residue"
        );
    }

    // 3. Random inputs across multiple record counts and slice subsets.
    for records in [8_usize, 16, 64, 256] {
        let slices = 14_usize;
        let words: Vec<u64> = (0..slices * records * SLICE_RECORD_WORDS)
            .map(|i| if i % 17 == 0 { 0 } else { rng.next_u64() })
            .collect();
        let w0: Vec<E> = (0..records).map(|_| rng.next_e()).collect();
        let w1: Vec<E> = (0..records).map(|_| rng.next_e()).collect();
        let w2: Vec<E> = (0..records).map(|_| rng.next_e()).collect();
        let w3: Vec<E> = (0..records).map(|_| rng.next_e()).collect();
        let subset = [0_usize, 1, 4, 7, 10, 13];
        let got = contract_slices_groups(&words, records, &subset, &[&w0, &w1, &w2, &w3]).unwrap();
        let exp = contract_slices_groups_portable(&words, records, &subset, &[&w0, &w1, &w2, &w3])
            .unwrap();
        assert_eq!(got, exp, "random groups records={records}");
    }
}

#[test]
fn simd_contract_bridge_matches_portable_random_and_edge() {
    let mut rng = Rng(0x1319_8a2e_0370_7344);
    let max_e = E::new(F::from_u64(MODULUS - 1), F::from_u64(MODULUS - 1));

    // Edge: all-zero and all-ones with maximal residues across partial and full octets of e2.
    for records in [64_usize, 128, 512, 640] {
        let e1_max = vec![max_e; BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS];
        let e2_max = vec![max_e; records / BRIDGE_LOW_RECORDS];
        let zeros = vec![0_u64; 2 * records * SLICE_RECORD_WORDS];
        let ones = vec![u64::MAX; 2 * records * SLICE_RECORD_WORDS];
        assert_eq!(
            contract_slices_bridge(&zeros, records, &[0, 1], &e1_max, &e2_max).unwrap(),
            contract_slices_bridge_portable(&zeros, records, &[0, 1], &e1_max, &e2_max).unwrap(),
            "bridge zeros records={records}"
        );
        assert_eq!(
            contract_slices_bridge(&ones, records, &[0, 1], &e1_max, &e2_max).unwrap(),
            contract_slices_bridge_portable(&ones, records, &[0, 1], &e1_max, &e2_max).unwrap(),
            "bridge ones records={records}"
        );
    }

    // Random inputs across partial (1, 2, 3, 10) and full (8) e2 octets.
    let e1: Vec<E> = (0..BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS)
        .map(|_| rng.next_e())
        .collect();
    for records in [64_usize, 128, 192, 512, 640] {
        let slices = 6_usize;
        let words: Vec<u64> = (0..slices * records * SLICE_RECORD_WORDS)
            .map(|i| if i % 11 == 0 { 0 } else { rng.next_u64() })
            .collect();
        let e2: Vec<E> = (0..records / BRIDGE_LOW_RECORDS)
            .map(|_| rng.next_e())
            .collect();
        let subset = [0_usize, 2, 3, 5];
        let got = contract_slices_bridge(&words, records, &subset, &e1, &e2).unwrap();
        let exp = contract_slices_bridge_portable(&words, records, &subset, &e1, &e2).unwrap();
        assert_eq!(got, exp, "random bridge records={records}");
    }
}

#[test]
fn simd_materialize_matches_portable_random_and_edge() {
    #[cfg(target_arch = "aarch64")]
    assert!(available(), "NEON materialize must be active on aarch64");

    if !available() {
        return;
    }

    let mut rng = Rng(0xa409_3822_299f_31d0);
    let max_e = E::new(F::from_u64(MODULUS - 1), F::from_u64(MODULUS - 1));

    // 1. Edge: single-bit placement across all 8 rows x 64 bits.
    {
        let weights: Vec<E> = (0..8).map(|_| rng.next_e()).collect();
        let zero = [false; 8];
        for row in 0..8 {
            for bit in 0..64 {
                let mut words = vec![0_u64; 8];
                words[row] = 1_u64 << bit;
                let bits = PackedBits::from_words(words, 8 * 64).unwrap();
                let exp = portable_materialize(&bits, &weights, None, 64);
                let got_s = materialize(&bits, &weights, 64).unwrap();
                let got_p = materialize_parallel(&bits, &weights, &zero).unwrap();
                assert_eq!(got_s, exp, "materialize single-bit row={row} bit={bit}");
                assert_eq!(
                    got_p, exp,
                    "materialize_parallel single-bit row={row} bit={bit}"
                );
            }
        }
    }

    // 2. Edge: all-zero, all-ones maximal residue, non-tile-aligned tails, zero masks, live_words cutoff.
    for startup in [0_usize, 1, 2, 3, 4, 8, 9] {
        let blocks = 1_usize << startup;
        for tail in [64_usize, 192, 1024, 1088] {
            let words_per_block = tail / 64;
            let weights: Vec<E> = (0..blocks)
                .map(|j| if j % 7 == 0 { max_e } else { rng.next_e() })
                .collect();
            let live_blocks = (blocks * 3).div_ceil(4);
            let mut words = vec![0_u64; blocks * words_per_block];
            let mut zero = vec![false; blocks];
            for b in 0..blocks {
                if b >= live_blocks || b % 5 == 2 {
                    zero[b] = true;
                } else {
                    for w in 0..words_per_block {
                        words[b * words_per_block + w] =
                            if b == 0 { u64::MAX } else { rng.next_u64() };
                    }
                }
            }
            let bits = PackedBits::from_words_zero_above(
                words,
                blocks * tail,
                live_blocks * words_per_block,
            )
            .unwrap();
            let exp_full = portable_materialize(&bits, &weights, None, tail);
            let got_full = materialize(&bits, &weights, tail).unwrap();
            assert_eq!(
                got_full, exp_full,
                "materialize startup={startup} tail={tail}"
            );

            let exp_par = portable_materialize(&bits, &weights, Some(&zero), tail);
            let got_par = materialize_parallel(&bits, &weights, &zero).unwrap();
            assert_eq!(
                got_par, exp_par,
                "materialize_parallel startup={startup} tail={tail}"
            );
        }
    }
}
