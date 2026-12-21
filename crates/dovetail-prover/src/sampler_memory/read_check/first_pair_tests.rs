use super::super::PackedWitness;
use super::*;
use crate::sampler::slot_masks;
use dovetail_types::{MlDsa44, MlDsa65};

#[test]
#[allow(
    clippy::verbose_bit_mask,
    reason = "the mask states the one-in-four rate directly"
)]
fn integer_first_pair_matches_dense_endpoints_and_leading_term() {
    let mut seed = 0xa2b9_09ac_5d68_3803_u64;
    let mut draw = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..256 {
        let mut memory = core::array::from_fn(|_| (draw() % 7) as i16 - 3);
        let mut dense = memory;
        for pair in 0..MlDsa44::SAMPLER_SLOTS_PADDED / 2 {
            let mut steps = Vec::new();
            let mut r = [[0_i16; COEFFICIENTS]; 2];
            let mut before = [[0_i16; COEFFICIENTS]; 2];
            for h in 0..2 {
                before[h] = dense;
                if draw() & 3 == 0 {
                    continue;
                }
                let read = (draw() % 3) as i8 - 1;
                let step = TraceStep {
                    slot: (2 * pair + h) as u16,
                    // A small address set deliberately produces coincident writes and reads.
                    byte: (draw() % 5) as u8,
                    target: (draw() % 5) as u8,
                    read,
                    rest: if draw() & 1 == 0 { 1 - read } else { -1 - read },
                };
                r[h][usize::from(step.byte)] = 1;
                dense[usize::from(step.target)] += i16::from(step.read);
                dense[usize::from(step.byte)] += i16::from(step.rest);
                steps.push(step);
            }
            if steps.is_empty() {
                continue;
            }
            let mut expected = [0; 3];
            for a in 0..COEFFICIENTS {
                expected[0] += r[0][a] * before[0][a];
                expected[1] += r[1][a] * before[1][a];
                expected[2] += (r[1][a] - r[0][a]) * (before[1][a] - before[0][a]);
            }
            assert_eq!(first_pair_terms(&mut memory, &steps), expected);
            assert_eq!(memory, dense);
        }
    }
}

fn first_pair_reads<P: ParamSet>(signs: &[i8]) -> Vec<[i16; 2]> {
    assert_eq!(signs.len(), P::LIVE_DRAWS);
    // Every accept reads byte 3 and replaces its value with the supplied sign.
    let mut steps = Vec::new();
    let mut value = 0;
    for (slot, &signed) in signs.iter().enumerate() {
        if signed != 0 {
            steps.push(TraceStep {
                slot: trace_slot(slot),
                byte: 3,
                target: 255,
                read: value,
                rest: signed - value,
            });
            value = signed;
        }
    }

    let mut memory = [0; COEFFICIENTS];
    let mut reads = vec![[0; 2]; P::SAMPLER_SLOTS_PADDED / 2];
    for pair in steps.chunk_by(|a, b| a.slot / 2 == b.slot / 2) {
        let [left, right, _] = first_pair_terms(&mut memory, pair);
        reads[usize::from(pair[0].slot) / 2] = [left, right];
    }
    reads
}

#[test]
fn accepted_slots_255_256_and_263_reach_their_reads() {
    check_accepted_slots::<MlDsa65>();
    check_accepted_slots::<MlDsa87>();
}

fn check_accepted_slots<P: ParamSet>() {
    let mut signs = vec![0; P::LIVE_DRAWS];
    signs[1] = 1;
    signs[255] = -1;
    signs[256] = 1;
    signs[263] = -1;

    for (pair, actual) in first_pair_reads::<P>(&signs).into_iter().enumerate() {
        let expected = match pair {
            127 | 131 => [0, 1],
            128 => [-1, 0],
            _ => [0, 0],
        };
        assert_eq!(actual, expected, "read pair {pair}");
    }
}

#[test]
fn slots_256_and_263_have_distinct_reads_from_0_and_7() {
    check_distinct_reads::<MlDsa65>();
    check_distinct_reads::<MlDsa87>();
}

fn check_distinct_reads<P: ParamSet>() {
    let mut signs = vec![0; P::LIVE_DRAWS];
    signs[0] = 1;
    signs[7] = -1;
    signs[256] = -1;
    signs[263] = 1;

    let reads = first_pair_reads::<P>(&signs);
    assert_eq!(reads[0], [0, 0]);
    assert_eq!(reads[3], [0, 1]);
    assert_eq!(reads[128], [-1, 0]);
    assert_eq!(reads[131], [0, -1]);
}

fn slot_basis(point: &[Ext2], slot: usize) -> Ext2 {
    let one = ext_i64(1);
    point.iter().enumerate().fold(one, |mass, (bit, &x)| {
        mass * if slot & (1 << bit) == 0 { one - x } else { x }
    })
}

fn slot_fixture<P: ParamSet>() -> PackedWitness<P> {
    let mut packed = PackedWitness::<P> {
        marker: core::marker::PhantomData,
        slots: vec![0; 528],
        masks: Vec::new(),
        signs: Vec::new(),
    };
    // Prepared read-check inputs. The even slot 2 has coincident destinations.
    for (cell, byte, target, read, negative) in [
        (0, 200_u8, 250_u8, 0, false),
        (2, 200, 200, 1, true),
        (263, 33, 251, 0, true),
        (264, 33, 249, 0, false),
        (264 + 1, 33, 250, 1, true),
        (264 + 256, 33, 250, -1, false),
        (264 + 263, 33, 251, 1, true),
    ] {
        packed.slots[cell] = u64::from(255 - target)
            | (1 << COL_ACCEPT)
            | (u64::from(read == 1) << COL_V_PLUS)
            | (u64::from(read == -1) << COL_V_MINUS)
            | (u64::from(negative) << COL_SIGN)
            | (u64::from(byte) << COL_BYTE);
    }
    packed.masks = slot_masks::<P>(&packed.slots, PieceLayout::TWO_BIT_MASK_STRIDE - 1);
    packed
}

fn chronological_column(record: usize, address: u8) -> Vec<(Ext2, Ext2)> {
    // Dense read indicator and memory *before* each of the 512 slots.
    let mut value = 0;
    (0..512)
        .map(|s| {
            let reads = matches!(
                (record, s, address),
                (0, 0 | 2, 200) | (0, 263, 33) | (1, 0 | 1 | 256 | 263, 33)
            );
            let before = ext_i64(value);
            value += match (record, s, address) {
                (0, 0, 200) | (1, 0, 33) | (1, 1, 250) | (1, 263, 251) => 1,
                (0, 2, 200) | (0, 263, 33) | (1, 256, 250) => -1,
                (1, 256, 33) => 2,
                (1, 1 | 263, 33) => -2,
                _ => 0,
            };
            (ext_i64(i64::from(reads)), before)
        })
        .collect()
}

#[test]
fn stage1c_slot_coefficients_and_full_memory_prefix() {
    check_slot_coefficients::<MlDsa65>();
    check_slot_coefficients::<MlDsa87>();
}

fn check_slot_coefficients<P: ParamSet>() {
    use dovetail_proof::field::Fp;
    use jolt_field::Ring;

    let packed = slot_fixture::<P>();
    let record_weights = [ext_i64(2), ext_i64(-1)];
    let weights: [Ext2; 512] = core::array::from_fn(|s| slot_basis(&[ext_i64(2); 9], s));
    let off_cube = core::array::from_fn(|i| {
        let k = i64::try_from(i).expect("nine slot coordinates indexed 0 to 8");
        Ext2::new(Fp::from_i64(2 + k), Fp::from_i64(1 + k))
    });
    let points: [[Ext2; 9]; 4] = [vertex(263), vertex(264), vertex(511), off_cube];
    let (slots, masks) = (&packed.slots, &packed.masks);
    let shape = validate_shape::<P>(slots, masks, record_weights.len());
    assert_eq!(shape.ok(), Some(2));
    for point in points {
        let mut kernel =
            ReadCheckKernelFor::<P>::from_packed(slots, masks, &[ext_i64(2); 9], &[ext_i64(-1)]);
        let mut claim = kernel.input_claim();
        assert_eq!(claim, ext_i64(20));
        // All other addresses have identically zero read and write columns in both records.
        let mut columns = Vec::new();
        for t in 0..2 {
            for a in [33, 200, 250, 251] {
                columns.push((t, a, chronological_column(t, a)));
            }
        }
        for (round, &challenge) in point.iter().enumerate() {
            let group = 1 << round;
            let folded: Vec<_> = weights
                .chunks_exact(group)
                .map(|block| {
                    let mut total = Ext2::zero();
                    for (i, &w) in block.iter().enumerate() {
                        total += w * slot_basis(&point[..round], i);
                    }
                    total
                })
                .collect();
            assert_eq!(&kernel.slot_weight[..kernel.slot_weight_len], &folded[..]);
            let mut expected = [Ext2::zero(); 4];
            for (t, _, column) in &mut columns {
                for (i, pair) in column.as_chunks::<2>().0.iter().enumerate() {
                    let left = [folded[2 * i], pair[0].0, pair[0].1];
                    let right = [folded[2 * i + 1], pair[1].0, pair[1].1];
                    for (sum, c) in expected.iter_mut().zip(pair_coefficients(left, right)) {
                        *sum += record_weights[*t] * c;
                    }
                }
                let half = column.len() / 2;
                for i in 0..half {
                    let (r, v) = column[2 * i];
                    let (right, after) = column[2 * i + 1];
                    column[i] = (r + challenge * (right - r), v + challenge * (after - v));
                }
                column.truncate(half);
            }
            let poly = kernel.round_polynomial(round, claim).expect("slot round");
            assert_eq!(poly.coefficients(), &expected[..], "slot round {round}");
            claim = poly.evaluate(challenge);
            kernel.bind_challenge(round, challenge).expect("slot bind");
            assert_eq!(kernel.bound_slot_len, round + 1);
            assert_eq!(
                &kernel.bound_slot[..kernel.bound_slot_len],
                &point[..=round]
            );
        }
        kernel.prepare_slot_tables();
        let mass: [Ext2; 512] = core::array::from_fn(|s| slot_basis(&point, s));
        for (s, &actual) in kernel.slot_lt.iter().enumerate() {
            let lt = mass[s + 1..].iter().fold(Ext2::zero(), |sum, &x| sum + x);
            assert_eq!(actual, lt, "strict memory prefix at source {s}");
        }
        assert_eq!(kernel.slot_eq, mass);
        let weight = weights
            .iter()
            .zip(mass)
            .fold(Ext2::zero(), |sum, (&w, m)| sum + w * m);
        assert_eq!(kernel.slot_weight_len, 1);
        assert_eq!(kernel.slot_weight[0], weight);
        assert_eq!(kernel.record_weight, record_weights.map(|rw| rw * weight));
        let mut expected_memory = [[Ext2::zero(); 256]; 2];
        for (t, address, column) in columns {
            expected_memory[t][usize::from(address)] = column[0].1;
        }
        for (t, expected) in expected_memory.iter().enumerate() {
            let mut prefix = [Ext2::zero(); 256];
            for step in kernel.trace.of(t) {
                let after = kernel.slot_lt[usize::from(step.slot)];
                prefix[usize::from(step.byte)] += after * ext_i64(i64::from(step.rest));
                prefix[usize::from(step.target)] += after * ext_i64(i64::from(step.read));
            }
            assert_eq!(&prefix, expected, "full memory prefix of record {t}");
        }
    }
}

fn vertex<const N: usize>(index: usize) -> [Ext2; N] {
    core::array::from_fn(|i| ext_i64(i64::from(index & (1 << i) != 0)))
}

fn pair_coefficients([w, r, v]: [Ext2; 3], right: [Ext2; 3]) -> [Ext2; 4] {
    let [dw, dr, dv] = [right[0] - w, right[1] - r, right[2] - v];
    let linear = r * dv + dr * v;
    let quad = dr * dv;
    [
        w * r * v,
        dw * r * v + w * linear,
        dw * linear + w * quad,
        dw * quad,
    ]
}

fn signed_raw(kind: usize, address: u8) -> i64 {
    match (kind, address) {
        (_, 33) => -1,
        (1, 251) => 1,
        _ => 0,
    }
}

fn signed_raw_eval(kinds: &[usize], address_point: &[Ext2], record_point: &[Ext2]) -> Ext2 {
    let mut total = Ext2::zero();
    for (t, &kind) in kinds.iter().enumerate() {
        let mut value = Ext2::zero();
        for address in 0..=u8::MAX {
            let raw = signed_raw(kind, address);
            value += slot_basis(address_point, usize::from(address)) * ext_i64(raw);
        }
        total += slot_basis(record_point, t) * value;
    }
    total
}

#[test]
fn read_kernel_matches_dense_at_every_bind() {
    check_dense_binds::<MlDsa65>();
    check_dense_binds::<MlDsa87>();
}

fn check_dense_binds<P: ParamSet>() {
    let packed = slot_fixture::<P>();
    let weights: [Ext2; 512] = core::array::from_fn(|s| slot_basis(&[ext_i64(2); 9], s));
    let batches: [&[usize]; 3] = [&[0], &[0, 1], &[0, 1, 1, 0]];
    for kinds in batches {
        let (slot_point, address_point, record_bits) = match kinds.len() {
            1 => (vertex(2), [ext_i64(3); 8], 0),
            2 => (vertex(264), vertex(33), 1),
            _ => ([ext_i64(3); 9], [ext_i64(2); 8], 2),
        };
        let record_point = &[ext_i64(2), ext_i64(3)][..record_bits];
        let mut slots = Vec::new();
        let mut masks = Vec::new();
        let read_record = &[ext_i64(2); 2][..record_bits];
        let mut cells = Vec::new();
        for (t, &kind) in kinds.iter().enumerate() {
            slots.extend_from_slice(&packed.slots[264 * kind..264 * (kind + 1)]);
            masks.extend_from_slice(&packed.masks[160 * kind..160 * (kind + 1)]);
            let rw = slot_basis(read_record, t);
            for address in 0..=u8::MAX {
                for (&w, (r, v)) in weights.iter().zip(chronological_column(kind, address)) {
                    cells.push([rw * w, r, v]);
                }
            }
        }

        let mut kernel =
            ReadCheckKernelFor::<P>::from_packed(&slots, &masks, &[ext_i64(2); 9], read_record);
        let point = slot_point.iter().chain(&address_point).chain(record_point);
        assert_eq!(kernel.num_rounds(), 17 + record_point.len());
        assert_eq!(kernel.degree_bound(), 3);
        let product = |[w, r, v]: [Ext2; 3]| w * r * v;
        let mut claim = cells.iter().fold(Ext2::zero(), |sum, &c| sum + product(c));
        assert_eq!(kernel.input_claim(), claim);
        for (round, &x) in point.enumerate() {
            assert!(kernel.leaves().is_none());
            let poly = kernel.round_polynomial(round, claim).expect("read round");
            let mut expected = [Ext2::zero(); 4];
            let mut endpoints = [Ext2::zero(); 2];
            let mut bound = Ext2::zero();
            let half = cells.len() / 2;
            for i in 0..half {
                let left = cells[2 * i];
                let right = cells[2 * i + 1];
                for (sum, c) in expected.iter_mut().zip(pair_coefficients(left, right)) {
                    *sum += c;
                }
                endpoints[0] += product(left);
                endpoints[1] += product(right);
                cells[i] = core::array::from_fn(|j| left[j] + x * (right[j] - left[j]));
                bound += product(cells[i]);
            }
            cells.truncate(half);
            assert_eq!(poly.coefficients(), &expected[..], "read round {round}");
            assert_eq!(poly.evaluate(Ext2::zero()), endpoints[0]);
            assert_eq!(poly.evaluate(ext_i64(1)), endpoints[1]);
            assert_eq!(endpoints[0] + endpoints[1], claim);
            assert_eq!(poly.evaluate(x), bound, "folded claim at round {round}");
            kernel.bind_challenge(round, x).expect("read bind");
            claim = bound;
        }
        kernel.finish().expect("all read coordinates bound");
        let [w, r, v] = cells[0];
        assert_eq!(kernel.leaves(), Some([r, v]));
        assert_eq!(claim, w * r * v);
        if kinds.len() == 2 {
            assert_eq!([r, v], [Ext2::zero(), ext_i64(-1)]);
        }
        assert_eq!(
            kernel.final_memory_eval(&address_point, record_point),
            signed_raw_eval(kinds, &address_point, record_point)
        );
    }
}
