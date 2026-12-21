use super::*;
use crate::field::MODULUS;

fn pseudo_field(seed: u64) -> E {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xbf58_476d_1ce4_e5b9;
    s ^= s >> 30;
    s = s.wrapping_mul(0x94d0_49bb_1331_11eb);
    let c0 = if seed.is_multiple_of(11) {
        MODULUS - 1
    } else {
        s % MODULUS
    };
    let c1 = if seed.is_multiple_of(13) {
        MODULUS - 2
    } else {
        s.rotate_left(17) % MODULUS
    };
    E::new(F::from_u64(c0), F::from_u64(c1))
}

fn make_slices(slices: usize, records: usize) -> Vec<u64> {
    let slice_words = records * SLICE_RECORD_WORDS;
    let mut out = vec![0_u64; slices * slice_words];
    for s in 0..slices {
        if s % 4 == 3 {
            continue;
        }
        for t in 0..records {
            if (t + s) % 9 == 0 {
                continue;
            }
            for w in 0..SLICE_RECORD_WORDS {
                if s % 4 == 2 && w >= 2 {
                    continue;
                }
                let idx = s * slice_words + t * SLICE_RECORD_WORDS + w;
                out[idx] = ((s as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    ^ ((t as u64 + 3).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                    ^ ((w as u64 + 7).wrapping_mul(0x94d0_49bb_1331_11eb));
            }
        }
    }
    out
}

#[test]
fn vectorized_group_contraction_matches_portable_and_direct() {
    for records in [64_usize, 256, 512] {
        let slices = 15;
        let words = make_slices(slices, records);
        let w0: Vec<E> = (0..records).map(|t| pseudo_field(t as u64 + 1)).collect();
        let w1: Vec<E> = (0..records)
            .map(|t| pseudo_field(t as u64 + 10_000))
            .collect();
        let w2: Vec<E> = (0..records)
            .map(|t| pseudo_field(t as u64 + 20_000))
            .collect();
        let group_weights: [&[E]; 3] = [&w0, &w1, &w2];
        let subset = [0_usize, 2, 3, 5, 11, 14];

        let portable =
            contract_slices_groups_portable(&words, records, &subset, &group_weights).unwrap();
        let actual = contract_slices_groups(&words, records, &subset, &group_weights).unwrap();
        assert_eq!(actual, portable, "records={records}");

        // Check direct bit-by-bit reference on every contracted slice and group.
        let slice_words = records * SLICE_RECORD_WORDS;
        for (pos, &s) in subset.iter().enumerate() {
            for g in 0..3 {
                let mut expected = [E::zero(); SLICE_RECORD_BITS];
                for t in 0..records {
                    let wt = group_weights[g][t];
                    for w in 0..SLICE_RECORD_WORDS {
                        let mut word = words[s * slice_words + t * SLICE_RECORD_WORDS + w];
                        while word != 0 {
                            let b = word.trailing_zeros() as usize;
                            expected[64 * w + b] += wt;
                            word &= word - 1;
                        }
                    }
                }
                assert_eq!(actual[pos][g], expected, "records={records} s={s} g={g}");
            }
        }
    }
}

#[test]
fn vectorized_bridge_contraction_matches_portable_and_direct() {
    let e1: Vec<E> = (0..BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS)
        .map(|i| pseudo_field(i as u64 + 50_000))
        .collect();
    for records in [64_usize, 256, 512, 1024] {
        let slices = 12;
        let words = make_slices(slices, records);
        let e2: Vec<E> = (0..records / BRIDGE_LOW_RECORDS)
            .map(|t_hi| pseudo_field(t_hi as u64 + 90_000))
            .collect();
        let subset = [0_usize, 1, 2, 3, 7, 10];

        let portable = contract_slices_bridge_portable(&words, records, &subset, &e1, &e2).unwrap();
        let actual = contract_slices_bridge(&words, records, &subset, &e1, &e2).unwrap();
        assert_eq!(actual, portable, "records={records}");

        let slice_words = records * SLICE_RECORD_WORDS;
        for (pos, &s) in subset.iter().enumerate() {
            let mut expected = E::zero();
            for t in 0..records {
                let t_hi = t / BRIDGE_LOW_RECORDS;
                let t_lo = t % BRIDGE_LOW_RECORDS;
                let w2 = e2[t_hi];
                let mut inner = E::zero();
                for w in 0..SLICE_RECORD_WORDS {
                    let mut word = words[s * slice_words + t * SLICE_RECORD_WORDS + w];
                    while word != 0 {
                        let b = word.trailing_zeros() as usize;
                        inner += e1[t_lo * SLICE_RECORD_BITS + 64 * w + b];
                        word &= word - 1;
                    }
                }
                expected += w2 * inner;
            }
            assert_eq!(actual[pos], expected, "records={records} s={s}");
        }
    }
}

#[test]
fn lazy_addition_handles_maximal_residues_without_wrap_loss() {
    let records = 256_usize;
    let slices = 2_usize;
    let words = vec![u64::MAX; slices * records * SLICE_RECORD_WORDS];
    let max_val = E::new(F::from_u64(MODULUS - 1), F::from_u64(MODULUS - 1));
    let w = vec![max_val; records];
    let subset = [0_usize, 1];

    let p3 = contract_slices_groups_portable(&words, records, &subset, &[&w, &w, &w]).unwrap();
    let a3 = contract_slices_groups(&words, records, &subset, &[&w, &w, &w]).unwrap();
    assert_eq!(a3, p3);

    let p1 = contract_slices_groups_portable(&words, records, &subset, &[&w]).unwrap();
    let a1 = contract_slices_groups(&words, records, &subset, &[&w]).unwrap();
    assert_eq!(a1, p1);

    let e1 = vec![max_val; BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS];
    let e2 = vec![max_val; records / BRIDGE_LOW_RECORDS];
    let pb = contract_slices_bridge_portable(&words, records, &subset, &e1, &e2).unwrap();
    let ab = contract_slices_bridge(&words, records, &subset, &e1, &e2).unwrap();
    assert_eq!(ab, pb);
}

#[test]
fn contraction_edge_cases_match_portable() {
    // Group contraction: smallest size (8), non-multiples of OCT_BLOCK*8 (16, 24, 56, 72),
    // group counts 0..=4, empty subset, all-zero and all-ones bit slices.
    for records in [8_usize, 16, 24, 56, 64, 72] {
        let slices = 5;
        let slice_words = records * SLICE_RECORD_WORDS;
        let mut words = make_slices(slices, records);
        // Force slice 0 all-zero, slice 1 all-ones.
        words[..slice_words].fill(0);
        words[slice_words..2 * slice_words].fill(u64::MAX);

        let ws: Vec<Vec<E>> = (0..4)
            .map(|g| {
                (0..records)
                    .map(|t| pseudo_field((g as u64) * 100_000 + t as u64 + 7))
                    .collect()
            })
            .collect();
        let subset = [0_usize, 1, 2, 4];
        for num_groups in 0..=4 {
            let refs: Vec<&[E]> = ws[..num_groups].iter().map(Vec::as_slice).collect();
            let portable =
                contract_slices_groups_portable(&words, records, &subset, &refs).unwrap();
            let actual = contract_slices_groups(&words, records, &subset, &refs).unwrap();
            assert_eq!(actual, portable, "records={records} groups={num_groups}");

            let empty_p = contract_slices_groups_portable(&words, records, &[], &refs).unwrap();
            let empty_a = contract_slices_groups(&words, records, &[], &refs).unwrap();
            assert_eq!(empty_a, empty_p);
        }
    }

    // Bridge contraction: smallest size (64 -> 1 e2 weight), partial octet (128, 192),
    // and multi-octet with trailing partial octet (576 -> 9 e2 weights), plus all-zero/all-ones.
    let e1: Vec<E> = (0..BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS)
        .map(|i| pseudo_field(i as u64 + 77_000))
        .collect();
    for records in [64_usize, 128, 192, 576] {
        let slices = 4;
        let slice_words = records * SLICE_RECORD_WORDS;
        let mut words = make_slices(slices, records);
        words[..slice_words].fill(0);
        words[slice_words..2 * slice_words].fill(u64::MAX);
        let e2: Vec<E> = (0..records / BRIDGE_LOW_RECORDS)
            .map(|t_hi| pseudo_field(t_hi as u64 + 33_000))
            .collect();
        let subset = [0_usize, 1, 2, 3];
        let portable = contract_slices_bridge_portable(&words, records, &subset, &e1, &e2).unwrap();
        let actual = contract_slices_bridge(&words, records, &subset, &e1, &e2).unwrap();
        assert_eq!(actual, portable, "bridge records={records}");

        let empty_p = contract_slices_bridge_portable(&words, records, &[], &e1, &e2).unwrap();
        let empty_a = contract_slices_bridge(&words, records, &[], &e1, &e2).unwrap();
        assert_eq!(empty_a, empty_p);
    }
}

#[test]
fn fused_and_standalone_contraction_match_portable_on_slice_and_record_edges() {
    let e1: Vec<E> = (0..BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS)
        .map(|i| pseudo_field(i as u64 + 120_000))
        .collect();

    // Cover slice counts 1, 117, 282, 283 at records = 64 (1 e2 weight) and 192 (3 e2 weights).
    for records in [64_usize, 192] {
        let total_slices = 283_usize;
        let words = make_slices(total_slices, records);
        let ws: Vec<Vec<E>> = (0..3)
            .map(|g| {
                (0..records)
                    .map(|t| pseudo_field((g as u64) * 50_000 + t as u64 + 13))
                    .collect()
            })
            .collect();
        let group_refs: [&[E]; 3] = [&ws[0], &ws[1], &ws[2]];
        let e2: Vec<E> = (0..records / BRIDGE_LOW_RECORDS)
            .map(|t_hi| pseudo_field(t_hi as u64 + 210_000))
            .collect();

        for count in [1_usize, 117, 282, 283] {
            let subset: Vec<usize> = (0..count).collect();
            let (exp_g, exp_b) = contract_slices_groups_and_bridge_portable(
                &words,
                records,
                &subset,
                &group_refs,
                &e1,
                &e2,
            )
            .unwrap();
            let (act_g, act_b) =
                contract_slices_groups_and_bridge(&words, records, &subset, &group_refs, &e1, &e2)
                    .unwrap();
            assert_eq!(act_g, exp_g, "fused groups count={count} records={records}");
            assert_eq!(act_b, exp_b, "fused bridge count={count} records={records}");

            let solo_g = contract_slices_groups(&words, records, &subset, &group_refs).unwrap();
            let solo_b = contract_slices_bridge(&words, records, &subset, &e1, &e2).unwrap();
            assert_eq!(solo_g, exp_g, "solo groups count={count} records={records}");
            assert_eq!(solo_b, exp_b, "solo bridge count={count} records={records}");
        }
    }

    // Cross OCT_BATCH (128 octets = 1024 records -> test 1032 = 129 octets) for groups.
    {
        let records = 1032_usize;
        let words = make_slices(6, records);
        let ws: Vec<Vec<E>> = (0..4)
            .map(|g| {
                (0..records)
                    .map(|t| pseudo_field((g as u64) * 70_000 + t as u64 + 3))
                    .collect()
            })
            .collect();
        let subset = [5_usize, 0, 3, 5, 1];
        for num_groups in [1_usize, 2, 3, 4] {
            let refs: Vec<&[E]> = ws[..num_groups].iter().map(Vec::as_slice).collect();
            let exp = contract_slices_groups_portable(&words, records, &subset, &refs).unwrap();
            let act = contract_slices_groups(&words, records, &subset, &refs).unwrap();
            assert_eq!(act, exp, "records={records} num_groups={num_groups}");
        }
    }

    // Cover partial bridge tiles and a full group tile followed by a tail.
    // Include duplicate and reordered slices, maximal residues and empty groups.
    for records in [576_usize, 1088, 8704] {
        let slices = 5_usize;
        let slice_words = records * SLICE_RECORD_WORDS;
        let mut words = make_slices(slices, records);
        words[..slice_words].fill(0);
        words[slice_words..2 * slice_words].fill(u64::MAX);
        let ws: Vec<Vec<E>> = (0..4)
            .map(|g| {
                (0..records)
                    .map(|t| pseudo_field((g as u64) * 90_000 + t as u64 + 19))
                    .collect()
            })
            .collect();
        let e2: Vec<E> = (0..records / BRIDGE_LOW_RECORDS)
            .map(|t_hi| pseudo_field(t_hi as u64 + 310_000))
            .collect();
        let subset = [4_usize, 0, 1, 2, 1];
        for num_groups in [0_usize, 1, 3, 4] {
            let refs: Vec<&[E]> = ws[..num_groups].iter().map(Vec::as_slice).collect();
            let (exp_g, exp_b) = contract_slices_groups_and_bridge_portable(
                &words, records, &subset, &refs, &e1, &e2,
            )
            .unwrap();
            let (act_g, act_b) =
                contract_slices_groups_and_bridge(&words, records, &subset, &refs, &e1, &e2)
                    .unwrap();
            assert_eq!(
                act_g, exp_g,
                "fused groups records={records} g={num_groups}"
            );
            assert_eq!(
                act_b, exp_b,
                "fused bridge records={records} g={num_groups}"
            );
        }
        let (empty_g, empty_b) =
            contract_slices_groups_and_bridge(&words, records, &[], &[&ws[0]], &e1, &e2).unwrap();
        assert!(empty_g.is_empty() && empty_b.is_empty());
    }
}

#[test]
fn fused_limb_carries_across_full_tiles_and_a_tail() {
    let records = 32 * 8 * BRIDGE_LOW_RECORDS + BRIDGE_LOW_RECORDS;
    let words = vec![u64::MAX; records * SLICE_RECORD_WORDS];
    let weight = E::new(F::from_u64(MODULUS - 1), F::from_u64(MODULUS - 2));
    let weights = vec![weight; records];
    let mut e1 = vec![E::zero(); BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS];
    e1[0] = E::new(F::from_u64(1), F::from_u64(0));
    let e2 = vec![weight; records / BRIDGE_LOW_RECORDS];
    let (groups, bridge) =
        contract_slices_groups_and_bridge(&words, records, &[0], &[&weights], &e1, &e2).unwrap();
    let sum = |w: &[E]| w.iter().copied().fold(E::zero(), |a, b| a + b);
    assert_eq!(groups[0][0], [sum(&weights); SLICE_RECORD_BITS]);
    assert_eq!(bridge, [sum(&e2)]);
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    feature = "parallel"
))]
#[test]
fn shared_group_tables_match_portable_across_panels_and_octet_tails() {
    assert!(aarch64_available());
    let records = 576;
    let words = make_slices(7, records);
    let indices = [5, 0, 2, 4, 1, 3, 6, 5, 2, 1, 0, 6, 4, 3, 1, 0, 4];
    let groups: [Vec<_>; 3] = std::array::from_fn(|g| {
        (0..records)
            .map(|i| pseudo_field((g * records + i) as u64))
            .collect()
    });
    let refs = groups.each_ref().map(Vec::as_slice);
    let e1: Vec<_> = (0..BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS)
        .map(|i| pseudo_field(i as u64 + 25_000))
        .collect();
    let e2: Vec<_> = (0..records / BRIDGE_LOW_RECORDS)
        .map(|i| pseudo_field(i as u64 + 50_000))
        .collect();
    let expected =
        contract_slices_groups_and_bridge_portable(&words, records, &indices, &refs, &e1, &e2)
            .unwrap();
    // One worker uses per-tile scratch. Two workers share read-only tables.
    for workers in [1, 2] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let actual = pool.install(|| {
            assert_eq!(
                arm::shared_table_count(3, records / 8, indices.len().div_ceil(4)).is_some(),
                workers > 1,
            );
            contract_slices_groups_and_bridge(&words, records, &indices, &refs, &e1, &e2).unwrap()
        });
        assert_eq!(actual, expected, "workers={workers}");
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    feature = "parallel"
))]
#[test]
fn shared_group_tables_cross_bridge_batches_and_respect_memory_cap() {
    assert!(aarch64_available());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        // Check the cutoff without materializing 48 MiB of tables.
        let octets = 32_768 / 8;
        assert_eq!(arm::shared_table_count(3, octets, 4), Some(3 * octets));
        assert_eq!(arm::shared_table_count(3, octets + 8, 4), None);
        assert_eq!(arm::shared_table_count(3, octets, 3), None);

        // Only the first block of the second batch has set bits. Distinct
        // group sums expose any mix-up in table offsets across batches.
        let base = 16_384;
        let records = base + BRIDGE_LOW_RECORDS;
        let mut words = vec![0; records * SLICE_RECORD_WORDS];
        words[base * SLICE_RECORD_WORDS..].fill(u64::MAX);
        let weights: [Vec<_>; 2] = std::array::from_fn(|g| {
            (0..records)
                .map(|i| pseudo_field((g * records + i) as u64))
                .collect()
        });
        let refs = weights.each_ref().map(Vec::as_slice);
        let mut e1 = vec![E::zero(); BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS];
        e1[0] = E::new(F::from_u64(1), F::from_u64(0));
        let mut e2 = vec![E::zero(); records / BRIDGE_LOW_RECORDS];
        e2[base / BRIDGE_LOW_RECORDS] = pseudo_field(91);
        let indices = [0; 13];
        let (groups, bridge) =
            contract_slices_groups_and_bridge(&words, records, &indices, &refs, &e1, &e2).unwrap();
        let expected = refs.map(|group| {
            let sum = group[base..].iter().copied().fold(E::zero(), |a, b| a + b);
            [sum; SLICE_RECORD_BITS]
        });
        assert_ne!(expected[0], expected[1]);
        assert_eq!(groups, vec![expected.to_vec(); indices.len()]);
        assert_eq!(bridge, vec![pseudo_field(91); indices.len()]);
    });
}
