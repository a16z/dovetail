use super::*;
use crate::field::MODULUS;

fn field(c0: u64, c1: u64) -> E {
    E::new(F::from_u64(c0), F::from_u64(c1))
}

fn mix(seed: u64) -> u64 {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xbf58_476d_1ce4_e5b9;
    s ^= s >> 30;
    s = s.wrapping_mul(0x94d0_49bb_1331_11eb);
    s ^ (s >> 31)
}

fn pseudo_field(seed: u64) -> E {
    let s = mix(seed);
    field(s % MODULUS, s.rotate_left(17) % MODULUS)
}

/// Residues within 64 of zero or of the modulus. Their sums reach
/// `[MODULUS, 2^64)`, where a lazy sum needs a final subtraction.
fn edge_field(seed: u64) -> E {
    let s = mix(seed);
    let near = |low: bool, d: u64| if low { d } else { MODULUS - 1 - d };
    field(
        near(s & 1 == 0, (s >> 8) % 64),
        near(s & 2 == 0, (s >> 16) % 64),
    )
}

fn maximal(_: u64) -> E {
    field(MODULUS - 1, MODULUS - 1)
}

const WEIGHTS: [fn(u64) -> E; 3] = [pseudo_field, edge_field, maximal];

// Slices 0 and 1 are all zero and all one. Every fourth slice from 3 on is
// zero, and every fourth from 2 on fills only half of each record.
fn make_slices(slices: usize, records: usize) -> Vec<u64> {
    let slice_words = records * SLICE_RECORD_WORDS;
    let mut out = vec![0_u64; slices * slice_words];
    for s in 1..slices {
        if s == 1 {
            out[slice_words..2 * slice_words].fill(u64::MAX);
            continue;
        }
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

/// Both contractions by definition: visit every set bit, add the canonical
/// weights as integers and reduce each sum once.
fn model(
    words: &[u64],
    records: usize,
    indices: &[usize],
    groups: &[&[E]],
    lift: Option<(&[E], &[E])>,
) -> GroupsAndBridge {
    fn add(sum: &mut [u128; 2], w: E) {
        sum[0] += u128::from(w.c0().to_canonical_u64());
        sum[1] += u128::from(w.c1().to_canonical_u64());
    }
    let reduce = |sum: [u128; 2]| {
        let [c0, c1] = sum.map(|c| (c % u128::from(MODULUS)) as u64);
        field(c0, c1)
    };
    let one_slice = |s: usize| {
        let rows = &words[s * records * SLICE_RECORD_WORDS..][..records * SLICE_RECORD_WORDS];
        let mut sums = vec![[[0_u128; 2]; SLICE_RECORD_BITS]; groups.len()];
        let mut bridge = E::zero();
        for (t, row) in rows.as_chunks::<SLICE_RECORD_WORDS>().0.iter().enumerate() {
            let mut inner = [0_u128; 2];
            for i in (0..SLICE_RECORD_BITS).filter(|i| (row[i / 64] >> (i % 64)) & 1 == 1) {
                for (sum, weights) in sums.iter_mut().zip(groups) {
                    add(&mut sum[i], weights[t]);
                }
                if let Some((e1, _)) = lift {
                    let low = t % BRIDGE_LOW_RECORDS;
                    add(&mut inner, e1[low * SLICE_RECORD_BITS + i]);
                }
            }
            if let Some((_, e2)) = lift {
                bridge += e2[t / BRIDGE_LOW_RECORDS] * reduce(inner);
            }
        }
        (
            sums.iter().map(|sum| sum.map(reduce)).collect::<Vec<_>>(),
            bridge,
        )
    };
    let mut seen = std::collections::BTreeMap::new();
    indices
        .iter()
        .map(|&s| seen.entry(s).or_insert_with(|| one_slice(s)).clone())
        .unzip()
}

// Run `check` with every kernel this CPU supports.
fn for_each_level(mut check: impl FnMut(&str)) {
    #[cfg(target_arch = "x86_64")]
    X86_DISPATCH.for_each_level(|level| check(&format!("{level:?}")));
    #[cfg(not(target_arch = "x86_64"))]
    check(if cfg!(target_arch = "aarch64") {
        "neon"
    } else {
        "portable"
    });
}

fn check(
    words: &[u64],
    records: usize,
    indices: &[usize],
    groups: &[&[E]],
    lift: Option<(&[E], &[E])>,
) {
    let shape = format!(
        "records={records} slices={} groups={}",
        indices.len(),
        groups.len()
    );
    let (sums, bridge) = model(words, records, indices, groups, lift);
    let portable = contract_slices_groups_portable(words, records, indices, groups).unwrap();
    assert!(portable == sums, "portable groups {shape}");
    if let Some((e1, e2)) = lift {
        let portable = contract_slices_bridge_portable(words, records, indices, e1, e2).unwrap();
        assert!(portable == bridge, "portable bridge {shape}");
    }
    for_each_level(|level| {
        let actual = contract_slices_groups(words, records, indices, groups).unwrap();
        assert!(actual == sums, "{level} groups {shape}");
        let Some((e1, e2)) = lift else { return };
        let actual = contract_slices_bridge(words, records, indices, e1, e2).unwrap();
        assert!(actual == bridge, "{level} bridge {shape}");
        let (fused_sums, fused_bridge) =
            contract_slices_groups_and_bridge(words, records, indices, groups, e1, e2).unwrap();
        assert!(fused_sums == sums, "{level} fused groups {shape}");
        assert!(fused_bridge == bridge, "{level} fused bridge {shape}");
    });
}

struct Weights {
    groups: Vec<Vec<E>>,
    e1: Vec<E>,
    e2: Vec<E>,
}

impl Weights {
    fn new(records: usize, groups: usize, sample: fn(u64) -> E) -> Self {
        let mut seed = 0;
        let mut draw = |len: usize| -> Vec<E> {
            (0..len)
                .map(|_| {
                    seed += 1;
                    sample(seed)
                })
                .collect()
        };
        Self {
            groups: (0..groups).map(|_| draw(records)).collect(),
            e1: draw(BRIDGE_LOW_RECORDS * SLICE_RECORD_BITS),
            e2: draw(records / BRIDGE_LOW_RECORDS),
        }
    }

    fn check(&self, words: &[u64], indices: &[usize], groups: usize) {
        let records = self.groups[0].len();
        let groups: Vec<&[E]> = self.groups[..groups].iter().map(Vec::as_slice).collect();
        let lift = records
            .is_multiple_of(BRIDGE_LOW_RECORDS)
            .then_some((self.e1.as_slice(), self.e2.as_slice()));
        check(words, records, indices, &groups, lift);
    }
}

#[test]
fn every_level_matches_the_bitwise_model_on_partial_record_blocks() {
    for records in [8_usize, 16, 24, 56, 64, 72, 128, 192, 256, 512, 576] {
        let words = make_slices(7, records);
        for sample in WEIGHTS {
            let weights = Weights::new(records, 4, sample);
            for groups in 0..=4 {
                weights.check(&words, &[6, 0, 1, 2, 5, 1, 3], groups);
            }
            weights.check(&words, &[], 3);
        }
    }
}

#[test]
fn every_level_matches_the_bitwise_model_on_slice_count_edges() {
    for records in [64_usize, 192] {
        let words = make_slices(283, records);
        let weights = Weights::new(records, 3, edge_field);
        for count in [1_usize, 7, 8, 9, 117, 282, 283] {
            weights.check(&words, &(0..count).collect::<Vec<_>>(), 3);
        }
    }
}

// 1,032 records are 129 octets. 1,088 and 8,704 end inside a bridge octet.
// 16,448 records are 32 full bridge octets and one block.
#[test]
fn every_level_matches_the_bitwise_model_across_long_tiles() {
    for (records, sample) in [
        (1_032_usize, pseudo_field as fn(u64) -> E),
        (1_088, edge_field),
        (8_704, pseudo_field),
        (16_448, maximal),
    ] {
        let words = make_slices(5, records);
        let weights = Weights::new(records, 4, sample);
        for groups in [1, 3, 4] {
            weights.check(&words, &[4, 0, 1, 2, 1], groups);
        }
    }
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
