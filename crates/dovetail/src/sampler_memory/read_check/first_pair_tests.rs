use super::test_support::PreparedRowsFor;
use super::*;

use crate::params::{MlDsa44, MlDsa65, MlDsa87};
use crate::sampler_memory::{
    field_ops::ext_i64,
    layout::{PieceLayout, COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_SIGN},
    live_weights::tests::{basis as slot_basis, vertex},
    slot_check::pack_witness,
    witness::{compact_records, PackedWitness, RefreshSlotMasks},
};
use dovetail_prover::sampler_memory::test_support::{SparseTrace, TraceStep};

fn dense_steps<P: ParamSet, const SEED: usize>(
    witness: &DenseWitness<P, SEED>,
) -> Vec<Vec<TraceStep>> {
    let records = witness.records;
    let acc_col = &witness.bits[COL_ACCEPT];
    let vp_col = &witness.bits[COL_V_PLUS];
    let vm_col = &witness.bits[COL_V_MINUS];
    let sign_col = &witness.bits[COL_SIGN];
    let byte_cols: [&[u8]; 8] = core::array::from_fn(|k| witness.bits[COL_BYTE + k].as_slice());
    let cnt_cols: [&[u8]; 6] = core::array::from_fn(|h| witness.bits[COL_COUNTER + h].as_slice());

    (0..records)
        .map(|t| {
            let mut local = Vec::new();
            let base = P::LIVE_DRAWS * t;
            for s in 0..P::LIVE_DRAWS {
                let cell = base + s;
                if acc_col[cell] == 0 {
                    continue;
                }
                let mut byte = 0_u8;
                for (k, col) in byte_cols.iter().enumerate() {
                    byte |= u8::from(col[cell] != 0) << k;
                }
                let mut counter = 0_u8;
                for (h, col) in cnt_cols.iter().enumerate() {
                    counter |= u8::from(col[cell] != 0) << h;
                }
                let target = 255 - counter;
                let read = vp_col[cell] as i8 - vm_col[cell] as i8;
                let signed = 1_i8 - 2 * sign_col[cell] as i8;
                local.push(TraceStep {
                    slot: u16::try_from(s).expect("live draw index"),
                    byte,
                    target,
                    read,
                    rest: signed - read,
                });
            }
            local
        })
        .collect()
}

impl<P: ParamSet> PreparedRowsFor<P> {
    fn witnesses<const SEED: usize>(&self) -> (DenseWitness<P, SEED>, PackedWitness<P>) {
        let tables = (self.a(), self.b());
        let seeds = vec![[1; SEED], [2; SEED]];
        let dense = DenseWitness::from_sampler_tables(tables, seeds, PieceLayout::two_bit())
            .expect("two complete lane rows");
        let packed =
            PackedWitness::from_sampler_tables(&tables, 2).expect("two complete lane rows");
        (dense, packed)
    }
}

#[test]
fn paired_records_replay_both_squeeze_blocks() {
    check_paired_records::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_paired_records::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_paired_records<P: ParamSet, const SEED: usize>() {
    let rows = PreparedRowsFor::<P>::new();
    let (mut dense, mut packed) = rows.witnesses::<SEED>();
    assert_eq!(dense.records, 2);
    assert_eq!(dense.bits.len(), 31);
    assert!(dense.bits.iter().all(|col| col.len() == 528));
    assert_eq!(packed.slots, rows.words());
    assert_eq!(packed.masks.len(), 320);
    assert_eq!(packed.signs().len(), 2);
    assert_eq!(dense.sign_bits.len(), 2 * P::TAU);
    assert_eq!(dense.challenge_seeds[0], [1; SEED]);
    assert_eq!(dense.challenge_seeds[1], [2; SEED]);
    assert_eq!(dense.challenge_seeds.len(), 2);
    for t in 0..2 {
        let mut signs = 0;
        for j in 0..P::TAU {
            let sign = u8::try_from(rows.b()[2048 * t + j]).expect("binary sign");
            assert_eq!(dense.sign_bits[t * P::TAU + j], sign);
            signs |= u64::from(sign) << j;
        }
        assert_eq!(packed.signs()[t], signs);
        for s in 0..320 {
            for c in 0..32 {
                let expected = if s < 264 {
                    let bit = if c == 31 { 62 } else { c };
                    (rows.words()[t * 264 + s] >> bit) & 1
                } else {
                    0
                };
                if s < 264 && c < 31 {
                    assert_eq!(u64::from(dense.bits[c][264 * t + s]), expected);
                }
                let mask = packed.masks[(5 * t + s / 64) * 32 + c];
                let actual = (mask >> (s % 64)) & 1;
                assert_eq!(actual, expected, "record {t} slot {s} col {c}");
            }
        }
    }
    dense.bits[30][263] = 0;
    dense.recompute_products();
    let (slots, masks) = pack_witness(&dense);
    assert_eq!(slots, packed.slots);
    assert_eq!(masks, packed.masks);
    for t in 0..2 {
        let tail = (5 * t + 4) * 32;
        packed.masks[tail..tail + 32].fill(u64::MAX);
        packed.refresh_slot_masks(264 * t + 263);
        assert_eq!(packed.masks, masks);
    }
}

#[test]
fn compact_rows_have_exact_record_counts() {
    check_compact_rows::<MlDsa65>();
    check_compact_rows::<MlDsa87>();
}

fn check_compact_rows<P: ParamSet>() {
    let rows = PreparedRowsFor::<P>::new();
    let tables = (&rows.a()[..2048], &rows.b()[..2048]);
    let single = PackedWitness::<P>::from_sampler_tables(&tables, 1).expect("one lane row");
    assert_eq!(compact_records::<P>(&[]), Some(0));
    assert_eq!(compact_records::<P>(&single.slots), Some(1));
    assert_eq!(single.masks.len(), 160);
    assert_eq!(single.slots, rows.words()[..264]);
    assert_eq!(compact_records::<P>(&rows.words()[..263]), None);
    assert_eq!(compact_records::<P>(&rows.words()[..265]), None);
    assert_eq!(compact_records::<P>(rows.words()), Some(2));
    assert!(PackedWitness::<P>::from_sampler_tables(&tables, 2).is_err());
}

#[test]
fn packed_last_accept_carries_the_last_sign() {
    check_last_sign::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_last_sign::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_last_sign<P: ParamSet, const SEED: usize>() {
    let (dense, packed) = PreparedRowsFor::<P>::new().witnesses::<SEED>();
    for (record, slot) in [(0, P::TAU - 1), (1, 263)] {
        let word = packed.slots[264 * record + slot];
        assert_ne!(word & (1 << COL_ACCEPT), 0);
        assert!((word >> COL_COUNTER).trailing_zeros() >= 6);
        let sign = dense.sign_bits[(record + 1) * P::TAU - 1];
        assert_eq!((word >> COL_SIGN) & 1, u64::from(sign));
    }
}

#[test]
fn second_record_collectors_keep_the_high_draw_indices() {
    check_collectors::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_collectors::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_collectors<P: ParamSet, const SEED: usize>() {
    let rows = PreparedRowsFor::<P>::new();
    let (dense, packed) = rows.witnesses::<SEED>();
    let from_bits = dense_steps(&dense);
    let (from_masks, _) = SparseTrace::collect_packed::<P>(
        &packed.slots,
        &packed.masks,
        &[Ext2::zero(); 512],
        &[Ext2::zero(); 2],
    );
    for t in 0..2 {
        let steps = &from_bits[t];
        assert_eq!(steps.len(), P::TAU);
        assert_eq!(from_masks.of(t).len(), steps.len());
        let mut memory = [0_i16; 256];
        for (j, (left, right)) in steps.iter().zip(from_masks.of(t)).enumerate() {
            let slot = if t == 1 && j >= steps.len() - 4 {
                [255, 256, 262, 263][j - (steps.len() - 4)]
            } else {
                j
            };
            let target = 256 - P::TAU + j;
            for step in [left, right] {
                assert_eq!(usize::from(step.slot), slot);
                assert_eq!(usize::from(step.target), target);
                assert_eq!(i16::from(step.byte), rows.b()[2048 * t + 192 + j]);
                assert_eq!(i16::from(step.read), rows.b()[2048 * t + 64 + j] - 1);
                let signed = 1 - 2 * rows.b()[2048 * t + j];
                assert_eq!(i16::from(step.rest), signed - i16::from(step.read));
            }
            assert_eq!(memory[usize::from(right.byte)], i16::from(right.read));
            right.write(&mut memory);
        }
        for (i, value) in memory.into_iter().enumerate() {
            assert_eq!(value + 1, rows.a()[2048 * t + i]);
        }
    }
}

#[test]
fn all_512_read_weights_use_each_records_264_cells() {
    check_read_weights::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_read_weights::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_read_weights<P: ParamSet, const SEED: usize>() {
    let rows = PreparedRowsFor::<P>::new();
    let (mut dense, _) = rows.witnesses::<SEED>();
    // Make every real slot observable, including rejected and inactive slots.
    dense.bits[COL_V_PLUS][..264].fill(1);
    dense.bits[COL_V_PLUS][264..].fill(0);
    dense.bits[COL_V_MINUS][..264].fill(0);
    dense.bits[COL_V_MINUS][264..].fill(1);
    let (slots, masks) = pack_witness(&dense);
    assert_eq!(slots.len(), 528);
    let record_weights = [ext_i64(-2), ext_i64(3)];
    let mut weights = [Ext2::zero(); 512];
    for s in 0..512 {
        weights[s] = ext_i64(1);
        let expected = if s < 264 { ext_i64(-5) } else { Ext2::zero() };
        let (_, claim) =
            SparseTrace::collect_packed::<P>(&slots, &masks, &weights, &record_weights);
        assert_eq!(claim, expected, "packed slot {s}");
        assert_eq!(
            read_value_claim(&dense, &weights, &record_weights),
            expected
        );
        weights[s] = Ext2::zero();
    }
}

#[test]
fn rejected_draw_changes_packed_read_value_without_adding_a_step() {
    check_rejected_draw::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_rejected_draw::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_rejected_draw<P: ParamSet, const SEED: usize>() {
    let (dense, mut packed) = PreparedRowsFor::<P>::new().witnesses::<SEED>();
    let mut weights = [Ext2::zero(); 512];
    // Slots 261 and 263 differ only in bit one. Set that coordinate to two.
    weights[261] = ext_i64(-1);
    weights[263] = ext_i64(2);
    let record = [Ext2::zero(), ext_i64(1)];
    // Open the two Stage 2 columns from the slot-check packer.
    let (stage2_slots, _) = pack_witness(&dense);
    let cell = 264 + 261;
    let opening = |c: usize| {
        let bit = |s: usize| ext_i64(i64::from((stage2_slots[264 + s] >> c) & 1 != 0));
        weights[261] * bit(261) + weights[263] * bit(263)
    };
    let expected = opening(COL_V_PLUS) - opening(COL_V_MINUS);
    let (before, honest) =
        SparseTrace::collect_packed::<P>(&packed.slots, &packed.masks, &weights, &record);
    assert_eq!(honest, expected);
    assert_ne!(honest, Ext2::zero());
    // Change only the Stage 1c handoff. At this rejected draw the accepted trace is unchanged.
    packed.slots[cell] ^= 1 << COL_V_MINUS;
    packed.refresh_slot_masks(cell);
    let (after, forged) =
        SparseTrace::collect_packed::<P>(&packed.slots, &packed.masks, &weights, &record);
    assert_eq!(before.of(1).len(), after.of(1).len());
    assert!(after.of(1).iter().all(|step| step.slot != 261));
    assert_eq!(forged - honest, ext_i64(1));
    assert_ne!(forged, expected);
}

#[test]
fn last_mask_word_uses_the_markers_live_draw_count() {
    fn check<P: ParamSet>() {
        let slots = vec![0; P::LIVE_DRAWS];
        let stride = PieceLayout::two_bit().total_columns() + 1;
        let mut masks = vec![0; P::GROUPS * stride];
        let last = (P::LIVE_DRAWS - 1) % 64;
        masks[(P::GROUPS - 1) * stride + COL_ACCEPT] = 1 << last;
        assert_eq!(validate_shape::<P>(&slots, &masks, 1).unwrap(), 1);
        if last < 63 {
            masks[(P::GROUPS - 1) * stride + COL_ACCEPT] |= 1 << (last + 1);
            assert!(validate_shape::<P>(&slots, &masks, 1).is_err());
        }
    }
    check::<MlDsa44>();
    check::<MlDsa65>();
    check::<MlDsa87>();
}

#[test]
fn packed_stage_shape_rejects_empty_remainder_and_bad_planes() {
    check_packed_shape::<MlDsa65>();
    check_packed_shape::<MlDsa87>();
}

fn check_packed_shape<P: ParamSet>() {
    let slots = [0; 792];
    let mut masks = [u64::MAX; 480];
    for record in masks.as_chunks_mut::<160>().0 {
        record[128..].fill(0xff);
    }
    let invalid = |slots: &[u64], masks: &[u64], weights| {
        matches!(
            validate_shape::<P>(slots, masks, weights),
            Err(akita_error::AkitaError::InvalidProof)
        )
    };
    for count in [1, 2] {
        let actual = validate_shape::<P>(&slots[..264 * count], &masks[..160 * count], count);
        assert_eq!(actual.ok(), Some(count), "valid compact count {count}");
    }
    assert!(invalid(&[], &[], 0));
    for len in [263, 265] {
        assert!(invalid(&slots[..len], &masks[..160], 1));
    }
    assert!(invalid(&slots, &masks, 3));

    let pair = &slots[..528];
    for len in [319, 321] {
        assert!(invalid(pair, &masks[..len], 2));
    }
    for weights in [1, 3] {
        assert!(invalid(pair, &masks[..320], weights));
    }
    for index in (128..160).chain(288..320) {
        for lane in 8..64 {
            masks[index] = 0xff | (1_u64 << lane);
            assert!(invalid(pair, &masks[..320], 2), "mask {index}, lane {lane}");
        }
        masks[index] = 0xff;
    }

    let limit = crate::MAX_RECORDS;
    let above = 2 * limit;
    let slots = vec![0; 264 * above];
    let masks = &slots[..160 * above];
    let actual = validate_shape::<P>(&slots[..264 * limit], &masks[..160 * limit], limit);
    assert_eq!(actual.ok(), Some(limit));
    assert!(invalid(&slots, masks, above));
}

#[test]
fn high_draws_keep_the_second_record_base() {
    check_record_base::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_record_base::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_record_base<P: ParamSet, const SEED: usize>() {
    let rows = PreparedRowsFor::<P>::new();
    let (_, packed) = rows.witnesses::<SEED>();
    let (slots, masks) = (&packed.slots, &packed.masks);
    for (record, words) in rows.words().as_chunks::<264>().0.iter().enumerate() {
        let mut record_weights = [Ext2::zero(); 2];
        record_weights[record] = ext_i64(1);
        let count = validate_shape::<P>(slots, masks, record_weights.len());
        assert_eq!(count.ok(), Some(2));
        for slot in [0, 7, 255, 256, 263, 264, 511] {
            let mut weights = [Ext2::zero(); 512];
            weights[slot] = ext_i64(1);
            let (trace, claim) =
                SparseTrace::collect_packed::<P>(slots, masks, &weights, &record_weights);
            let word = words.get(slot).copied().unwrap_or(0);
            let read = i64::from(word & (1 << 7) != 0) - i64::from(word & (1 << 8) != 0);
            assert_eq!(claim, ext_i64(read), "read at record {record}, slot {slot}");
            let byte = (word >> 16) & 255;
            let target = 255 - (word & 63);
            let expected = (word & (1 << 6) != 0).then_some((byte, target, read));
            let actual = trace
                .of(record)
                .iter()
                .find(|step| usize::from(step.slot) == slot)
                .map(|step| {
                    let byte = u64::from(step.byte);
                    (byte, u64::from(step.target), i64::from(step.read))
                });
            assert_eq!(actual, expected, "trace at record {record}, slot {slot}");
        }
    }
}

#[test]
fn final_memory_matches_signed_raw() {
    check_final_memory::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_final_memory::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_final_memory<P: ParamSet, const SEED: usize>() {
    let rows = PreparedRowsFor::<P>::new();
    let (_, packed) = rows.witnesses::<SEED>();
    let kernel = ReadCheckKernelFor::<P>::from_packed(
        &packed.slots,
        &packed.masks,
        &[ext_i64(2); 9],
        &[ext_i64(-1)],
    );
    let address_point = [ext_i64(2); 8];
    let record_point = [ext_i64(3)];
    let mut expected = Ext2::zero();
    for t in 0..2 {
        let rt = vertex(1, t);
        for a in 0..256 {
            let raw = ext_i64(i64::from(rows.a()[2048 * t + a]) - 1);
            assert_eq!(
                kernel.final_memory_eval(&vertex(8, a), &rt),
                raw,
                "raw record {t}, address {a}"
            );
            expected += slot_basis(&record_point, t) * slot_basis(&address_point, a) * raw;
        }
    }
    assert_eq!(
        kernel.final_memory_eval(&address_point, &record_point),
        expected
    );
}
