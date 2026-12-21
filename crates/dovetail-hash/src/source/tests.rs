use super::super::layout::{self, CUT, CUTS, SAMPLER_CUT, SEED, STATE_BITS, STREAM};
use super::super::testing;
use super::*;
use dovetail_keccak_gkr::chain::{SEED_LANES, STREAM_LANES};

impl PreparedSource {
    pub(crate) fn flip_bit(&mut self, bit: usize) {
        let mask = 1_u128 << (bit % 128);
        self.words[bit / 128] += F::new(mask as u64, (mask >> 64) as u64);
    }
}

#[test]
fn the_source_is_the_layout_row_of_every_record() {
    let records = testing::records(64, 21);
    let inputs: Vec<RecordInput> = records.iter().map(testing::Record::input).collect();
    let source = PreparedSource::new(Profile::new(64).unwrap(), &inputs).unwrap();
    for (r, record) in records.iter().enumerate() {
        let row = record.row();
        for bit in 0..BITS {
            assert_eq!(
                source.bit(r, bit),
                row[bit / 64] >> (bit % 64) & 1 == 1,
                "record {r} bit {bit}"
            );
        }
    }
    assert_eq!(
        PreparedSource::new(Profile::new(64).unwrap(), &inputs[..63]).err(),
        Some(Error::PublicShape)
    );
}

/// The pool's copy of the permutation inputs against the gathering on one thread that
/// it replaced: no record, one record and counts around 64, at several thread counts,
/// and records behind their own owners.
#[test]
fn pooled_permutation_inputs_are_the_states_in_record_order() {
    let records = testing::records(65, 31);
    let all: Vec<RecordInput> = records.iter().map(testing::Record::input).collect();
    for count in [0, 1, 2, 31, 32, 33, 63, 64, 65] {
        let inputs = &all[..count];
        let expected: Vec<[u64; LANES]> = inputs
            .iter()
            .flat_map(|record| record.inputs.iter().copied())
            .collect();
        assert_eq!(expected.len(), PERMUTATIONS * count);
        for workers in [1, 3, 14] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let pooled = pool.install(|| permutation_inputs(inputs));
            assert_eq!(pooled, expected, "{count} records, {workers} workers");
        }
    }
    let boxed: Vec<Box<RecordInput>> = all.iter().cloned().map(Box::new).collect();
    assert_eq!(permutation_inputs(&boxed), permutation_inputs(&all));
}

/// The packing as it was before the rows were collected from the pool: a zeroed table
/// of words, and each record's row written into its place.
fn packed_in_place(records: &[RecordInput], states: &[(usize, &[u64], usize)]) -> Vec<F> {
    let n = records.len();
    let mut words = vec![F::ZERO; n * WORDS];
    for (r, (packed, record)) in words.chunks_mut(WORDS).zip(records).enumerate() {
        let mut row = [0_u64; BITS / 64];
        record.write(&mut row);
        for &(base, lanes, held) in states {
            for lane in 0..held {
                row[base + lane] = lanes[lane * n + r];
            }
        }
        for (word, pair) in packed.iter_mut().zip(row.as_chunks::<2>().0) {
            *word = F::new(pair[0], pair[1]);
        }
    }
    words
}

/// The rows collected from the pool against the packing in place that they replaced,
/// with random lanes at the places of the committed states: no record, one record and
/// counts around 64, at several thread counts.
#[test]
fn pooled_packing_is_the_packing_in_place() {
    let mut state = 0x9ac4_ed00;
    let records = testing::records(65, 32);
    let all: Vec<RecordInput> = records.iter().map(testing::Record::input).collect();
    for count in [0, 1, 2, 31, 32, 33, 63, 64, 65] {
        let inputs = &all[..count];
        let tables: Vec<Vec<u64>> = (0..CUTS + 3)
            .map(|_| {
                (0..LANES * count)
                    .map(|_| crate::reference::splitmix(&mut state))
                    .collect()
            })
            .collect();
        let mut states: Vec<(usize, &[u64], usize)> = (0..CUTS)
            .map(|cut| {
                let base = (CUT + cut * STATE_BITS) / 64;
                (base, tables[cut].as_slice(), LANES)
            })
            .collect();
        states.push((SEED / 64, tables[CUTS].as_slice(), SEED_LANES));
        states.push((STREAM / 64, tables[CUTS + 1].as_slice(), STREAM_LANES));
        states.push((SAMPLER_CUT / 64, tables[CUTS + 2].as_slice(), LANES));
        let expected = packed_in_place(inputs, &states);
        assert_eq!(expected.len(), count * WORDS);
        for workers in [1, 3, 14] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let packed = pool.install(|| packed_words(inputs, &states));
            assert_eq!(packed, expected, "{count} records, {workers} workers");
        }
    }
}

#[test]
fn a_fold_is_the_weighted_sum_of_the_record_bits() {
    let records = testing::records(64, 22);
    let inputs: Vec<RecordInput> = records.iter().map(testing::Record::input).collect();
    let source = PreparedSource::new(Profile::new(64).unwrap(), &inputs).unwrap();
    let outer: Vec<F> = (0..6).map(|i| F::new(3 * i + 5, i + 1)).collect();
    let eq = crate::equality::eq_table(&outer);
    let folded = source.fold(&[outer.as_slice()]).unwrap();
    assert_eq!(folded.len(), 1);
    assert_eq!(folded[0].len(), BITS);
    for bit in (0..BITS).step_by(37) {
        let expected = (0..64)
            .filter(|&r| source.bit(r, bit))
            .fold(F::ZERO, |sum, r| sum + eq[r]);
        assert_eq!(folded[0][bit], expected, "bit {bit}");
    }
    assert!(folded[0][layout::USEFUL..].iter().all(|&x| x == F::ZERO));
    assert_eq!(source.fold(&[]).unwrap(), Vec::<Vec<F>>::new());
    // One short point among good ones refuses the whole batch.
    assert_eq!(
        source.fold(&[outer.as_slice(), &outer[..5]]).err(),
        Some(Error::PointLength)
    );
    assert_eq!(
        fold_words(*source.profile(), &source.words()[1..], &[outer.as_slice()]).err(),
        Some(Error::WitnessShape)
    );
}

fn random_elements(state: &mut u64, len: usize) -> Vec<F> {
    (0..len)
        .map(|_| {
            F::new(
                crate::reference::splitmix(state),
                crate::reference::splitmix(state),
            )
        })
        .collect()
}

/// The fold against the sum it replaces, read bit by bit: nine points at the two
/// smallest sizes, and two at a size of 32 groups of packs. Every word is random,
/// so the unused tail is nonzero and must fold as stored. No two points share their
/// pack coordinates.
#[test]
fn random_sources_fold_like_the_bitwise_sum_for_every_point_and_pool() {
    let mut state = 0x5eed_f01d;
    for (records, count) in [(64, 9), (256, 9), (4096, 2)] {
        let profile = Profile::new(records).unwrap();
        let words = random_elements(&mut state, profile.words());
        let outers: Vec<Vec<F>> = (0..count)
            .map(|_| random_elements(&mut state, profile.log_records()))
            .collect();
        let points: Vec<&[F]> = outers.iter().map(Vec::as_slice).collect();
        let expected: Vec<Vec<F>> = points
            .iter()
            .map(|outer| testing::reference_fold(&words, outer))
            .collect();
        for workers in [1, 3, 14] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let all = pool.install(|| fold_words(profile, &words, &points).unwrap());
            assert_eq!(all, expected, "{records} records, {workers} workers");
            let one = pool.install(|| fold_words(profile, &words, &points[..1]).unwrap());
            assert_eq!(one, expected[..1], "{records} records, one point");
        }
    }
}

/// Points that share their pack coordinates against the sum read bit by bit from the
/// whole point of each. As in a chain reduction, the first point stands alone and
/// seven share a pack point; their low coordinates are random, all zero, all one, a
/// corner between, twice the same, and the first point's own. A ninth point shares
/// the first point's pack coordinates. Every word is random, so no row is a Keccak
/// witness and the unused tail is nonzero.
#[test]
fn points_of_one_pack_point_fold_like_the_bitwise_sum_of_each() {
    let mut state = 0x9ac4_10e5;
    let (zero, one) = (F::ZERO, F::ONE);
    for records in [64, 256, 1024] {
        let profile = Profile::new(records).unwrap();
        let words = random_elements(&mut state, profile.words());
        let alone = random_elements(&mut state, profile.log_records());
        let shared = random_elements(&mut state, profile.log_records() - LOW_VARS);
        let repeated = random_elements(&mut state, LOW_VARS);
        let lows = [
            random_elements(&mut state, LOW_VARS),
            vec![zero; LOW_VARS],
            vec![one; LOW_VARS],
            vec![one, zero, zero, one],
            repeated.clone(),
            repeated,
            alone[..LOW_VARS].to_vec(),
        ];
        let mut outers = vec![alone.clone()];
        outers.extend(lows.iter().map(|low| [&low[..], &shared[..]].concat()));
        let other = random_elements(&mut state, LOW_VARS);
        outers.push([&other[..], &alone[LOW_VARS..]].concat());
        let points: Vec<&[F]> = outers.iter().map(Vec::as_slice).collect();
        let expected: Vec<Vec<F>> = points
            .iter()
            .map(|outer| testing::reference_fold(&words, outer))
            .collect();
        for workers in [1, 3, 14] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let all = pool.install(|| fold_words(profile, &words, &points).unwrap());
            assert_eq!(all, expected, "{records} records, {workers} workers");
        }
        // The corners read single places: the table of the all-zero low point is the
        // fold of the records at place 0 over the packs, and so on.
        let packs = crate::equality::eq_table(&shared);
        for (query, place) in [(2, 0), (3, LOWS - 1), (4, 0b1001)] {
            let bit = 37 * (query + records) % BITS;
            let sum = (0..records / LOWS)
                .filter(|&pack| {
                    let limbs = words[(pack * LOWS + place) * WORDS + bit / 128].limbs();
                    limbs[bit % 128 / 64] >> (bit % 64) & 1 == 1
                })
                .fold(F::ZERO, |sum, pack| sum + packs[pack]);
            assert_eq!(
                expected[query][bit], sum,
                "{records} records, place {place}"
            );
        }
    }
}

/// One place of every pack, with pack counts that end in a short group and a source
/// whose last pack is cut short, on the first, second and last tile, against the sum
/// written out pack by pack.
#[test]
fn short_groups_and_absent_records_fold_like_the_bitwise_sum_on_every_tile() {
    let mut state = 0x0bad_5eed;
    for (packs, absent) in [
        (1, 0),
        (3, 0),
        (8, 0),
        (9, 0),
        (17, 0),
        (3, 2),
        (9, LOWS - 1),
    ] {
        let records = packs * LOWS - absent;
        let rows = random_elements(&mut state, records * WORDS);
        let weights: Vec<Vec<F>> = (0..3).map(|_| random_elements(&mut state, packs)).collect();
        let sums: Vec<Vec<[F; SUBSETS]>> = weights.iter().map(|w| group_sums(w)).collect();
        assert!(sums
            .iter()
            .all(|tables| tables.len() == packs.div_ceil(GROUP)));
        for tile_index in [0, 1, BITS / FOLD_TILE_BITS - 1] {
            let first_word = tile_index * (FOLD_TILE_BITS / 128);
            for low in [0, 1, LOWS - 2, LOWS - 1] {
                let mut tile = vec![F::ZERO; sums.len() * FOLD_TILE_BITS];
                fold_place(&rows, low, first_word, &sums, &mut tile);
                for (weight, cells) in weights.iter().zip(tile.as_chunks::<FOLD_TILE_BITS>().0) {
                    for (offset, &cell) in cells.iter().enumerate() {
                        let bit = tile_index * FOLD_TILE_BITS + offset;
                        let expected = (0..packs)
                            .filter(|&pack| {
                                let r = pack * LOWS + low;
                                r < records && {
                                    let limbs = rows[r * WORDS + bit / 128].limbs();
                                    limbs[bit % 128 / 64] >> (bit % 64) & 1 == 1
                                }
                            })
                            .fold(F::ZERO, |sum, pack| sum + weight[pack]);
                        assert_eq!(cell, expected, "{packs} packs, place {low}, bit {bit}");
                    }
                }
            }
        }
    }
}

#[test]
fn transpose8_moves_every_bit_to_its_transposed_position() {
    for k in 0..64 {
        let (row, column) = (k / 8, k % 8);
        assert_eq!(transpose8(1 << k), 1 << (8 * column + row));
    }
    let x = 0x0123_4567_89ab_cdef;
    assert_eq!(transpose8(transpose8(x)), x);
}

#[test]
fn subset_sums_add_the_weights_of_the_set_bits() {
    let mut state = 0x05ab_5e75;
    let weights: [F; GROUP] = random_elements(&mut state, GROUP).try_into().unwrap();
    let mut table = [F::ONE; SUBSETS];
    subset_sums(&weights, &mut table);
    for (b, &value) in table.iter().enumerate() {
        let expected = (0..GROUP)
            .filter(|r| b >> r & 1 == 1)
            .fold(F::ZERO, |sum, r| sum + weights[r]);
        assert_eq!(value, expected, "subset {b}");
    }
}
