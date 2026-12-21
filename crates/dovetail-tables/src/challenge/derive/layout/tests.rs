use super::*;
use crate::batch_layout::{padded_dimension, BatchLayout, RING};
use crate::profile::LaneProfile;
use dovetail_mldsa::{public, ParameterSet};
use jolt_field::{One, Ring, Zero};
use num_bigint::BigUint;
use sha3_legacy::digest::{ExtendableOutput, Update, XofReader};

fn shake256(seed: &[u8]) -> impl XofReader {
    let mut hasher = sha3_legacy::Shake256::default();
    hasher.update(seed);
    hasher.finalize_xof()
}

/// Result of FIPS 204 Algorithm 29 (`SampleInBall`) with resource counts.
struct RefSample {
    c: [i32; 256],
    sign_bits_used: usize,
    candidates_used: usize,
    squeeze_blocks_used: usize,
    max_draw_end: usize,
    max_time_read: usize,
    max_last_time: usize,
}

/// Independent FIPS 204 Algorithm 29 (`SampleInBall`) over `SHAKE-256`.
fn sample_in_ball_reference(tau: usize, seed: &[u8]) -> RefSample {
    let mut xof = shake256(seed);
    let mut sign_bytes = [0_u8; 8];
    xof.read(&mut sign_bytes);
    let mut sign_word = u64::from_le_bytes(sign_bytes);
    let mut c = [0_i32; 256];
    let mut last_time = [0_usize; 256];
    let mut candidates_used = 0_usize;
    let mut max_time_read = 0_usize;
    let first = 256 - tau;
    for step in 0..tau {
        let target = first + step;
        let j = loop {
            let mut byte = [0_u8; 1];
            xof.read(&mut byte);
            let candidate = usize::from(byte[0]);
            candidates_used += 1;
            if candidate <= target {
                break candidate;
            }
        };
        last_time[target] = step;
        max_time_read = max_time_read.max(last_time[j]);
        last_time[j] = step + 1;
        c[target] = c[j];
        c[j] = 1 - 2 * i32::from((sign_word & 1) as u8);
        sign_word >>= 1;
    }
    let max_last_time = last_time.into_iter().max().unwrap_or(0);
    RefSample {
        c,
        sign_bits_used: tau,
        candidates_used,
        squeeze_blocks_used: (sign_bytes.len() + candidates_used).div_ceil(136),
        max_draw_end: 8 + candidates_used,
        max_time_read,
        max_last_time,
    }
}

/// Exact integer numerator `N` of `Pr[draws > cap] = N / 2^(8 * cap)` under
/// independent uniform candidate bytes, together with the denominator exponent
/// `8 * cap`. Also verifies the exact partition of unity `N + surviving = 2^(8 * cap)`.
fn tail_exact_rational(tau: usize, cap: usize) -> (BigUint, usize) {
    let mut dist = vec![BigUint::default(); cap + 1];
    dist[0] = BigUint::from(1_u8);
    let mut overflow = BigUint::default();
    for target in (RING - tau)..RING {
        let accept = (target + 1) as u64;
        let reject = (RING - 1 - target) as u64;
        let mut next = vec![BigUint::default(); cap + 1];
        for draws in 1..=cap {
            next[draws] = &next[draws - 1] * reject + &dist[draws - 1] * accept;
        }
        let mut step_overflow = BigUint::default();
        for mass in &dist {
            step_overflow *= reject;
            step_overflow += mass;
        }
        overflow += step_overflow;
        dist = next;
    }
    let denom_bits = 8 * cap;
    let mut total = overflow.clone();
    for (draws, mass) in dist.iter().enumerate() {
        total += mass << (8 * (cap - draws));
    }
    assert_eq!(total, BigUint::from(1_u8) << denom_bits);
    (overflow, denom_bits)
}

fn next_seed(state: &mut u64, len: usize) -> Vec<u8> {
    (0..len)
        .map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            (*state & 0xff) as u8
        })
        .collect()
}

#[test]
fn mldsa44_layout_matches_single_block_windows() {
    let layout = SamplerLayout::for_set(ParameterSet::MlDsa44);
    assert_eq!(layout.parameter_set(), ParameterSet::MlDsa44);
    assert_eq!(layout.squeeze_blocks(), 1);
    assert_eq!(layout.byte_cells_per_record(), 256);
    assert_eq!(layout.time_cells_per_record(), 64);

    assert_eq!(
        [A_CHALLENGE, A_LAST, A_ACCEPT, A_AUX, A_DRAW],
        [0, 256, 512, 640, 896]
    );
    assert_eq!([B_SIGN, B_V, B_TIME, B_POSITION], [0, 64, 128, 192]);
}

struct ExpectedLayout {
    set: ParameterSet,
    squeeze_blocks: usize,
    tau: usize,
    first: i64,
    output_bytes: usize,
    cap: usize,
    candidate_slots: usize,
    steps: usize,
    seed_bytes: usize,
    seed_lanes: usize,
    pad_start_bit: usize,
    pad_end_bit: usize,
    padded_dim: usize,
    cells_per_table: usize,
    table_vars: usize,
    a_aux: usize,
    a_draw: usize,
}

const EXPECTED_LAYOUTS: [ExpectedLayout; 3] = [
    ExpectedLayout {
        set: ParameterSet::MlDsa44,
        squeeze_blocks: 1,
        tau: 39,
        first: 217,
        output_bytes: 136,
        cap: 128,
        candidate_slots: 128,
        steps: 64,
        seed_bytes: 32,
        seed_lanes: 4,
        pad_start_bit: 256,
        pad_end_bit: 261,
        padded_dim: 4,
        cells_per_table: 1024,
        table_vars: 10,
        a_aux: 640,
        a_draw: 896,
    },
    ExpectedLayout {
        set: ParameterSet::MlDsa65,
        squeeze_blocks: 2,
        tau: 49,
        first: 207,
        output_bytes: 272,
        cap: 264,
        candidate_slots: 512,
        steps: 64,
        seed_bytes: 48,
        seed_lanes: 6,
        pad_start_bit: 384,
        pad_end_bit: 389,
        padded_dim: 8,
        cells_per_table: 2048,
        table_vars: 11,
        a_aux: 1024,
        a_draw: 1536,
    },
    ExpectedLayout {
        set: ParameterSet::MlDsa87,
        squeeze_blocks: 2,
        tau: 60,
        first: 196,
        output_bytes: 272,
        cap: 264,
        candidate_slots: 512,
        steps: 64,
        seed_bytes: 64,
        seed_lanes: 8,
        pad_start_bit: 512,
        pad_end_bit: 517,
        padded_dim: 8,
        cells_per_table: 2048,
        table_vars: 11,
        a_aux: 1024,
        a_draw: 1536,
    },
];

struct ExpectedWork {
    set: ParameterSet,
    squeeze_blocks: usize,
    cand_vars: usize,
    draw_end_bits: u32,
    zc_vars: usize,
    slot_vars: usize,
    table_vars: usize,
    byte_plane_vars: usize,
    routing_slots: usize,
    routing_deg: usize,
    routing_unmasked_deg: usize,
    mem_slots: usize,
    mem_deg: usize,
    pair_bits: u32,
}

const EXPECTED_WORK: [ExpectedWork; 3] = [
    ExpectedWork {
        set: ParameterSet::MlDsa44,
        squeeze_blocks: 1,
        cand_vars: 7,
        draw_end_bits: 8,
        zc_vars: 8,
        slot_vars: 9,
        table_vars: 10,
        byte_plane_vars: 8,
        routing_slots: 167,
        routing_deg: 166,
        routing_unmasked_deg: 166,
        mem_slots: 373,
        mem_deg: 961,
        pair_bits: 10,
    },
    ExpectedWork {
        set: ParameterSet::MlDsa65,
        squeeze_blocks: 2,
        cand_vars: 9,
        draw_end_bits: 9,
        zc_vars: 9,
        slot_vars: 10,
        table_vars: 11,
        byte_plane_vars: 10,
        routing_slots: 313,
        routing_deg: 312,
        routing_unmasked_deg: 560,
        mem_slots: 403,
        mem_deg: 1011,
        pair_bits: 10,
    },
    ExpectedWork {
        set: ParameterSet::MlDsa87,
        squeeze_blocks: 2,
        cand_vars: 9,
        draw_end_bits: 9,
        zc_vars: 9,
        slot_vars: 10,
        table_vars: 11,
        byte_plane_vars: 10,
        routing_slots: 324,
        routing_deg: 323,
        routing_unmasked_deg: 571,
        mem_slots: 436,
        mem_deg: 1066,
        pair_bits: 11,
    },
];

fn assert_disjoint_aligned(ranges: &[(usize, usize)], table_cells: usize) {
    for (idx, &(start, width)) in ranges.iter().enumerate() {
        assert!(width.is_power_of_two());
        assert!(start.is_multiple_of(width));
        assert!(start + width <= table_cells);
        for &(other_start, other_width) in &ranges[idx + 1..] {
            assert!(start + width <= other_start || other_start + other_width <= start);
        }
    }
}

#[test]
fn fips_204_layout_values_for_all_sets_and_squeeze_blocks() {
    assert_eq!(EXPECTED_LAYOUTS.len(), ParameterSet::ALL.len());
    for case in EXPECTED_LAYOUTS {
        let name = case.set.name();
        let layout = SamplerLayout::production(case.set, case.squeeze_blocks).unwrap();
        assert_eq!(layout.tau(), case.tau, "{name}");
        assert_eq!(layout.first(), case.first, "{name}");
        assert_eq!(SamplerLayout::SIGN_BYTES, 8, "{name}");
        assert_eq!(layout.sign_bits_used(), case.tau, "{name}");
        assert_eq!(layout.sign_bits_unused(), 64 - case.tau, "{name}");
        assert_eq!(layout.output_bytes(), case.output_bytes, "{name}");
        assert_eq!(layout.cap(), case.cap, "{name}");
        assert_eq!(layout.candidate_slots(), case.candidate_slots, "{name}");
        assert_eq!(layout.candidate_padding(), case.candidate_slots - case.cap);
        assert_eq!(layout.steps(), case.steps, "{name}");
        assert_eq!(layout.padding_steps(), case.steps - case.tau, "{name}");
        assert_eq!(layout.seed_bytes(), case.seed_bytes, "{name}");
        assert_eq!(layout.seed_bits(), case.seed_bytes * 8, "{name}");
        assert_eq!(layout.seed_lanes(), case.seed_lanes, "{name}");
        assert_eq!(layout.absorb_blocks(), 1, "{name}");
        assert_eq!(layout.pad_prefix_start_bit(), case.pad_start_bit, "{name}");
        assert_eq!(layout.pad_prefix_end_bit(), case.pad_end_bit, "{name}");
        assert_eq!(layout.last_pad_bit(), 1087, "{name}");
        assert_eq!(layout.pad_prefix_byte(), case.seed_bytes, "{name}");
        assert_eq!(layout.last_pad_byte(), 135, "{name}");
        assert_eq!(layout.padded_module_dimension(), case.padded_dim, "{name}");
        assert_eq!(
            layout.padded_module_dimension(),
            padded_dimension(case.set.params()),
            "{name}"
        );
        assert_eq!(layout.cells_per_table(), case.cells_per_table, "{name}");
        assert_eq!(layout.table_vars(), case.table_vars, "{name}");
        assert_eq!(SamplerLayout::A_CHALLENGE, 0, "{name}");
        assert_eq!(SamplerLayout::A_LAST, 256, "{name}");
        assert_eq!(SamplerLayout::A_ACCEPT, 512, "{name}");
        assert_eq!(layout.a_aux(), case.a_aux, "{name}");
        assert_eq!(layout.a_draw(), case.a_draw, "{name}");
        assert_eq!(SamplerLayout::B_SIGN, 0, "{name}");
        assert_eq!(layout.b_v(), 64, "{name}");
        assert_eq!(layout.b_time(), 128, "{name}");
        assert_eq!(layout.b_position(), 192, "{name}");
        assert_eq!(layout.byte_cells_per_record(), 2 * case.candidate_slots);
        assert_eq!(layout.time_cells_per_record(), 64);

        let table_a = [
            (SamplerLayout::A_CHALLENGE, 256),
            (SamplerLayout::A_LAST, 256),
            (SamplerLayout::A_ACCEPT, case.candidate_slots),
            (layout.a_aux(), case.candidate_slots),
            (layout.a_draw(), case.candidate_slots),
        ];
        let table_b = [
            (SamplerLayout::B_SIGN, 64),
            (layout.b_v(), 64),
            (layout.b_time(), 64),
            (layout.b_position(), 64),
        ];
        assert_disjoint_aligned(&table_a, layout.cells_per_table());
        assert_disjoint_aligned(&table_b, layout.cells_per_table());
    }
}

#[test]
fn work_widths_and_sampler_pair_exponent_for_all_sets() {
    for case in EXPECTED_WORK {
        let name = case.set.name();
        let layout = SamplerLayout::production(case.set, case.squeeze_blocks).unwrap();
        let work = layout.work();
        assert_eq!(work.layout(), layout, "{name}");
        assert_eq!(SamplerWork::CELL_VARS, 8, "{name}");
        assert_eq!(work.step_vars(), 6, "{name}");
        assert_eq!(work.sign_pair_vars(), 5, "{name}");
        assert_eq!(work.count_bits(), 6, "{name}");
        assert_eq!(work.time_plane_vars(), 6, "{name}");
        assert_eq!(work.candidate_vars(), case.cand_vars, "{name}");
        assert_eq!(work.draw_end_bits(), case.draw_end_bits, "{name}");
        assert_eq!(work.zero_check_cell_vars(), case.zc_vars, "{name}");
        assert_eq!(work.slot_vars(), case.slot_vars, "{name}");
        assert_eq!(work.layout().table_vars(), case.table_vars, "{name}");
        assert_eq!(work.byte_plane_vars(), case.byte_plane_vars, "{name}");
        assert_eq!(work.routing_slots(), case.routing_slots, "{name}");
        assert_eq!(work.routing_degree_bound(), case.routing_deg, "{name}");
        assert_eq!(
            work.routing_unmasked_degree_bound(),
            case.routing_unmasked_deg,
            "{name}"
        );
        assert_eq!(work.memory_slots(), case.mem_slots, "{name}");
        assert_eq!(work.memory_degree_bound(), case.mem_deg, "{name}");
        assert_eq!(work.pair_degree_bound(), case.mem_deg, "{name}");
        assert_eq!(work.sampler_pair_bits(), case.pair_bits, "{name}");

        // For sampler work exponent g, 2^g * |Ext2| >= 2^128 * d
        // holds iff d <= 2^g - 1, since 2^g * (2^128 - |Ext2|) < 118 * 2^(64 + g) < 2^128.
        assert!(case.mem_deg < (1_usize << case.pair_bits), "{name}");
        assert!(case.mem_deg >= (1_usize << (case.pair_bits - 1)), "{name}");
        assert!(
            118_u128 * (1_u128 << case.pair_bits) < (1_u128 << 64),
            "{name}"
        );

        for count in LaneProfile::BATCH_SIZES {
            let rv = count.ilog2() as usize;
            assert_eq!(work.zero_check_point_draws(rv), case.zc_vars + rv, "{name}");
        }
    }
}

#[test]
fn sampler_absorb_padding_matches_fips_202_sponge_block() {
    for set in ParameterSet::ALL {
        let layout = SamplerLayout::for_set(set);
        let seed_bytes = layout.seed_bytes();
        let mut padded_state = [0_u8; 200];
        padded_state[seed_bytes] ^= 0x1f;
        padded_state[135] ^= 0x80;
        assert_eq!(layout.pad_prefix_byte(), seed_bytes);
        assert_eq!(layout.last_pad_byte(), 135);
        for bit in 0..1600 {
            let actual = (padded_state[bit / 8] >> (bit % 8)) & 1 == 1;
            let expected = (layout.pad_prefix_start_bit()..layout.pad_prefix_end_bit())
                .contains(&bit)
                || bit == layout.last_pad_bit();
            assert_eq!(actual, expected, "{} bit {bit}", set.name());
        }
    }
}

#[test]
fn fips_204_reference_sample_in_ball_matches_native_and_layout_counts() {
    let mut empty = shake256(&[]);
    let mut kat = [0_u8; 32];
    empty.read(&mut kat);
    assert_eq!(
        kat,
        [
            0x46, 0xb9, 0xdd, 0x2b, 0x0b, 0xa8, 0x8d, 0x13, 0x23, 0x3b, 0x3f, 0xeb, 0x74, 0x3e,
            0xeb, 0x24, 0x3f, 0xcd, 0x52, 0xea, 0x62, 0xb8, 0x1b, 0x82, 0xb5, 0x0c, 0x27, 0x64,
            0x6e, 0xd5, 0x76, 0x2f,
        ]
    );

    let mut prng = 0x243f_6a88_85a3_08d3_u64;
    for set in ParameterSet::ALL {
        let default_layout = SamplerLayout::for_set(set);
        let default_work = default_layout.work();
        let seed_len = default_layout.seed_bytes();

        let mut seeds = vec![vec![0x00_u8; seed_len], vec![0xff_u8; seed_len]];
        for _ in 0..64 {
            seeds.push(next_seed(&mut prng, seed_len));
        }

        for (index, seed) in seeds.iter().enumerate() {
            let reference = sample_in_ball_reference(default_layout.tau(), seed);
            let native = public::challenge(set, seed).unwrap();
            assert_eq!(&reference.c, native.coeffs(), "{} seed {index}", set.name());
            let weight = reference.c.iter().filter(|&&coeff| coeff != 0).count();
            assert_eq!(weight, default_layout.tau(), "{} seed {index}", set.name());
            assert!(reference.c.iter().all(|coeff| (-1..=1).contains(coeff)));
            assert_eq!(reference.sign_bits_used, default_layout.sign_bits_used());
            assert!(reference.candidates_used >= default_layout.tau());
            assert!(reference.candidates_used <= default_layout.cap());
            assert_eq!(reference.squeeze_blocks_used, 1);
            assert!(reference.max_draw_end < (1_usize << default_work.draw_end_bits()));
            assert!(reference.max_time_read < (1_usize << default_work.step_vars()));
            assert!(reference.max_last_time < (1_usize << default_work.count_bits()));
        }
    }
}

#[test]
fn cap_tail_probabilities_match_exact_rational_bounds() {
    // Bound log2 Pr[draws > cap] to within 0.005 of centi / 100 by
    // comparing (N / 2^E)^200 with 2^(2 * centi +/- 1).
    for (set, centi) in [
        (ParameterSet::MlDsa44, -20_293_i64),
        (ParameterSet::MlDsa65, -46_358),
        (ParameterSet::MlDsa87, -36_464),
    ] {
        let layout = SamplerLayout::for_set(set);
        let tau = layout.tau();
        let cap = layout.cap();
        let (numerator, denom_bits) = tail_exact_rational(tau, cap);
        let exponent = usize::try_from(2 * centi + 200 * i64::try_from(denom_bits).unwrap())
            .expect("positive exponent");
        let scaled = numerator.pow(200);
        assert!(
            scaled > (BigUint::from(1_u8) << (exponent - 1)),
            "{}",
            set.name()
        );
        assert!(
            scaled < (BigUint::from(1_u8) << (exponent + 1)),
            "{}",
            set.name()
        );
    }
}

#[test]
fn statement_default_cap_matches_default_sampler_layout_for_every_set() {
    for set in ParameterSet::ALL {
        let layout = SamplerLayout::for_set(set);
        let cap = usize::try_from(crate::relation::sampler::default_cap(set)).unwrap();
        assert_eq!(cap, layout.cap(), "{}", set.name());
    }
}

#[test]
fn mldsa65_refuses_one_block_below_the_admission_cap() {
    let set = ParameterSet::MlDsa65;
    let admission_cap = usize::try_from(crate::relation::sampler::default_cap(set)).unwrap();
    assert_eq!(admission_cap, 264);
    assert!(OUTPUT_BYTES - SIGN_BYTES < admission_cap);
    assert_eq!(SamplerLayout::production(set, 1), None);
}

#[test]
fn cells_per_table_matches_batch_layout_record_cells() {
    for selected in ParameterSet::ALL {
        let layout = SamplerLayout::for_set(selected);
        for count in LaneProfile::BATCH_SIZES {
            let profile = LaneProfile::new(selected, count).unwrap();
            let batch = BatchLayout::new(profile);
            assert_eq!(
                layout.cells_per_table(),
                batch.record_cells(Column::SamplerA)
            );
            assert_eq!(
                layout.cells_per_table(),
                batch.record_cells(Column::SamplerB)
            );
        }
    }
    for case in EXPECTED_LAYOUTS {
        let layout = SamplerLayout::production(case.set, case.squeeze_blocks).unwrap();
        assert_eq!(
            layout.cells_per_table(),
            padded_dimension(case.set.params()) * RING,
            "{} blocks={}",
            case.set.name(),
            case.squeeze_blocks
        );
    }
}

fn assert_table_partition(
    table: Column,
    total: usize,
    used: &[(usize, usize)],
    unused: &[(Column, usize, usize)],
) {
    let mut hits = vec![0_usize; total];
    for &(start, width) in used {
        assert!(width.is_power_of_two());
        assert!(start.is_multiple_of(width));
        assert!(start + width <= total);
        for slot in &mut hits[start..start + width] {
            *slot += 1;
        }
    }
    for &(col, start, vars) in unused {
        if col != table {
            continue;
        }
        let width = 1_usize << vars;
        assert!(start.is_multiple_of(width));
        assert!(start + width <= total);
        for slot in &mut hits[start..start + width] {
            *slot += 1;
        }
    }
    assert!(hits.into_iter().all(|count| count == 1));
}

fn covered_cells(table: Column, total: usize, windows: &[(Column, usize, usize)]) -> Vec<bool> {
    let mut covered = vec![false; total];
    for &(col, start, vars) in windows {
        if col != table {
            continue;
        }
        let width = 1_usize << vars;
        for cell in &mut covered[start..start + width] {
            assert!(!*cell);
            *cell = true;
        }
    }
    covered
}

#[test]
fn unused_windows_partition_tables_and_match_mldsa44_tail_cells() {
    const TAIL_WINDOWS: [(Column, usize, usize); 4] = [
        (Column::SamplerB, 256, 8),
        (Column::SamplerB, 512, 8),
        (Column::SamplerB, 768, 8),
        (Column::SamplerA, 768, 7),
    ];

    for case in EXPECTED_LAYOUTS {
        let layout = SamplerLayout::production(case.set, case.squeeze_blocks).unwrap();
        let unused = layout.unused_windows();
        let table_a_ranges = [
            (SamplerLayout::A_CHALLENGE, RING),
            (SamplerLayout::A_LAST, RING),
            (SamplerLayout::A_ACCEPT, layout.candidate_slots()),
            (layout.a_aux(), layout.candidate_slots()),
            (layout.a_draw(), layout.candidate_slots()),
        ];
        let step_ranges = [
            (SamplerLayout::B_SIGN, layout.steps()),
            (layout.b_v(), layout.steps()),
            (layout.b_time(), layout.steps()),
            (layout.b_position(), layout.steps()),
        ];
        assert_table_partition(
            Column::SamplerA,
            layout.cells_per_table(),
            &table_a_ranges,
            &unused,
        );
        assert_table_partition(
            Column::SamplerB,
            layout.cells_per_table(),
            &step_ranges,
            &unused,
        );

        let expected: &[(Column, usize, usize)] = match (case.set, case.squeeze_blocks) {
            (ParameterSet::MlDsa44, 1) => &[
                (Column::SamplerB, 256, 8),
                (Column::SamplerB, 512, 9),
                (Column::SamplerA, 768, 7),
            ],
            (ParameterSet::MlDsa65 | ParameterSet::MlDsa87, 2) => &[
                (Column::SamplerB, 256, 8),
                (Column::SamplerB, 512, 9),
                (Column::SamplerB, 1024, 10),
            ],
            _ => unreachable!("all EXPECTED_LAYOUTS cases covered"),
        };
        assert_eq!(
            unused.as_slice(),
            expected,
            "{} blocks={}",
            case.set.name(),
            case.squeeze_blocks
        );
    }

    // Independently enumerate the single-block unused windows at ring granularity.
    // Both cover the exact same unused cells; `TAIL_WINDOWS` splits `(SamplerB, 512, 9)`
    // into `(SamplerB, 512, 8)` and `(SamplerB, 768, 8)` so every window has `free <= 8`.
    let ml44 = SamplerLayout::for_set(ParameterSet::MlDsa44);
    let generic = ml44.unused_windows();
    for table in [Column::SamplerA, Column::SamplerB] {
        assert_eq!(
            covered_cells(table, ml44.cells_per_table(), &generic),
            covered_cells(table, ml44.cells_per_table(), &TAIL_WINDOWS),
            "{table:?}"
        );
    }
    let mut split_to_ring: Vec<(usize, usize, usize)> = Vec::new();
    for (col, start, vars) in generic {
        if vars > 8 {
            let chunks = 1_usize << (vars - 8);
            for idx in 0..chunks {
                split_to_ring.push((col.index(), start + idx * RING, 8));
            }
        } else {
            split_to_ring.push((col.index(), start, vars));
        }
    }
    let mut tail_sorted: Vec<(usize, usize, usize)> = TAIL_WINDOWS
        .into_iter()
        .map(|(col, start, vars)| (col.index(), start, vars))
        .collect();
    split_to_ring.sort_unstable();
    tail_sorted.sort_unstable();
    assert_eq!(split_to_ring, tail_sorted);
}

#[test]
fn candidate_selectors_classify_every_slot_and_match_weights() {
    for case in EXPECTED_LAYOUTS {
        let layout = SamplerLayout::production(case.set, case.squeeze_blocks).unwrap();
        let work = layout.work();
        let vars = work.candidate_vars();
        let expected_terms = if case.squeeze_blocks == 1 { 8 } else { 9 };
        assert_eq!(work.zero_check_terms(), expected_terms);

        for slot in 0..layout.candidate_slots() {
            let point: Vec<Ext2> = (0..vars)
                .map(|bit| {
                    if (slot >> bit) & 1 == 1 {
                        Ext2::one()
                    } else {
                        Ext2::zero()
                    }
                })
                .collect();
            let live = layout.candidate_live_selector(&point).unwrap();
            let padding = layout.candidate_padding_selector(&point).unwrap();
            if slot < layout.cap() {
                assert_eq!(live, Ext2::one(), "slot {slot}");
                assert_eq!(padding, Ext2::zero(), "slot {slot}");
            } else {
                assert_eq!(live, Ext2::zero(), "slot {slot}");
                assert_eq!(padding, Ext2::one(), "slot {slot}");
            }
        }

        let off_grid: Vec<Ext2> = (0..vars)
            .map(|i| Ext2::from_u64(3 + 7 * i as u64))
            .collect();
        let expected_live: Ext2 = (0..layout.cap())
            .map(|slot| {
                off_grid
                    .iter()
                    .enumerate()
                    .fold(Ext2::one(), |weight, (bit, &x)| {
                        weight
                            * if slot >> bit & 1 == 1 {
                                x
                            } else {
                                Ext2::one() - x
                            }
                    })
            })
            .sum();
        assert_eq!(
            layout.candidate_live_selector(&off_grid).unwrap(),
            expected_live
        );
        assert_eq!(
            layout.candidate_padding_selector(&off_grid).unwrap(),
            Ext2::one() - expected_live
        );

        assert!(layout.candidate_live_selector(&[]).is_err());
        assert!(layout
            .candidate_live_selector(&vec![Ext2::zero(); vars - 1])
            .is_err());
        assert!(layout
            .candidate_live_selector(&vec![Ext2::zero(); vars + 1])
            .is_err());
        assert!(layout
            .candidate_padding_selector(&vec![Ext2::zero(); vars + 1])
            .is_err());
    }
}

#[test]
fn production_squeeze_count_matches_only_the_frozen_pairs() {
    for (set, expected) in [
        (ParameterSet::MlDsa44, 1),
        (ParameterSet::MlDsa65, 2),
        (ParameterSet::MlDsa87, 2),
    ] {
        for blocks in [0, 1, 2, 3, usize::MAX] {
            assert_eq!(
                SamplerLayout::production(set, blocks),
                (blocks == expected).then_some(SamplerLayout::for_set(set))
            );
        }
    }
}

// Scalar Algorithm 29 loops over targets, consuming candidates until each
// insertion succeeds. Use literal physical addresses independent of the writer.
#[cfg(feature = "prover")]
fn reference_wide_row(bytes: &[u8; 272], tau: usize) -> ([i16; 2048], [i16; 2048]) {
    let mut a = [0; 2048];
    let mut b = [0; 2048];
    let mut c = [0_i16; 256];
    let mut last = [0_i16; 256];
    let mut k = 0;
    for (t, sign) in b[..64].iter_mut().enumerate() {
        *sign = i16::from((bytes[t / 8] >> (t % 8)) & 1);
    }
    b[64..128].fill(1);
    for (step, target) in (256 - tau..256).enumerate() {
        let bound = i16::try_from(target).expect("target is at most 255");
        let j = loop {
            let d = i16::from(bytes[8 + k]);
            k += 1;
            if d <= bound {
                a[512 + k - 1] = 1;
                a[1024 + k - 1] = bound - d;
                break usize::from(bytes[8 + k - 1]);
            }
            a[1024 + k - 1] = d - bound - 1;
        };
        let stamp = i16::try_from(step).expect("step is below 60");
        b[64 + step] = c[j] + 1;
        b[128 + step] = if j == target { stamp } else { last[j] };
        b[192 + step] = i16::try_from(j).expect("accepted position is a byte");
        last[target] = stamp;
        last[j] = stamp + 1;
        c[target] = c[j];
        c[j] = 1 - 2 * b[step];
    }
    a[..256].copy_from_slice(&c.map(|v| v + 1));
    a[256..512].copy_from_slice(&last);
    for (slot, &byte) in bytes[8..].iter().enumerate() {
        a[1536 + slot] = i16::from(byte);
    }
    (a, b)
}

#[cfg(feature = "prover")]
#[test]
fn paired_records_replay_both_squeeze_blocks() {
    use crate::challenge::derive::prover::SamplerTables;

    for (set, seed_len, tau) in [
        (ParameterSet::MlDsa65, 48, 49),
        (ParameterSet::MlDsa87, 64, 60),
    ] {
        let profile = LaneProfile::new(set, 256).unwrap();
        let seeds = [vec![0; seed_len], vec![0xff; seed_len]];
        let streams = seeds.each_ref().map(|seed| {
            let mut bytes = [0; 272];
            shake256(seed).read(&mut bytes);
            bytes
        });
        let outputs: Vec<_> = streams.iter().cycle().take(256).collect();
        let tables = SamplerTables::from_selected_outputs(profile, 2, &outputs).unwrap();
        assert_eq!(tables.a().len(), 256 * 2048);
        assert_eq!(tables.b().len(), 256 * 2048);
        for (record, bytes) in streams.iter().enumerate() {
            let (expected_a, expected_b) = reference_wide_row(bytes, tau);
            let start = 2048 * record;
            assert_eq!(&tables.a()[start..start + 2048], &expected_a);
            assert_eq!(&tables.b()[start..start + 2048], &expected_b);
            let native = public::challenge(set, &seeds[record]).unwrap();
            assert!(expected_a[..256]
                .iter()
                .map(|&v| i32::from(v) - 1)
                .eq(native.coeffs().iter().copied()));
        }
        assert!(SamplerTables::from_selected_outputs(profile, 1, &outputs).is_err());
        assert!(SamplerTables::from_selected_outputs(profile, 2, &outputs[1..]).is_err());
    }
}

#[cfg(feature = "prover")]
#[test]
fn last_accept_is_draw_263() {
    use crate::challenge::derive::prover::SamplerTables;

    for (set, tau) in [(ParameterSet::MlDsa65, 49), (ParameterSet::MlDsa87, 60)] {
        let profile = LaneProfile::new(set, 256).unwrap();
        let first = [0; 272];
        let mut late = [255; 272];
        late[..8].copy_from_slice(&0x159a_03e4_75bc_26df_u64.to_le_bytes());
        // Draws 126 and 127 precede the squeeze boundary. The next draw
        // must continue with the third sign and the same polynomial.
        for step in 0..tau - 2 {
            late[8 + 126 + step] = u8::try_from(step % 5).expect("position is below five");
        }
        late[270] = 254;
        let mut outputs = vec![first.as_slice(); 256];
        outputs[1] = &late;
        let tables = SamplerTables::from_selected_outputs(profile, 2, &outputs).unwrap();
        let (a, b) = reference_wide_row(&late, tau);
        assert_eq!(&tables.a()[2048..4096], &a);
        assert_eq!(&tables.b()[2048..4096], &b);
        assert_eq!(&a[512 + 125..512 + 129], &[0, 1, 1, 1]);
        assert_eq!(&a[512 + 261..512 + 264], &[0, 1, 1]);
        let mut exhausted = late;
        exhausted[270] = 255;
        for bad in [&exhausted[..], &late[..271], &[0; 273][..]] {
            outputs[1] = bad;
            assert!(SamplerTables::from_selected_outputs(profile, 2, &outputs).is_err());
        }
    }
}
