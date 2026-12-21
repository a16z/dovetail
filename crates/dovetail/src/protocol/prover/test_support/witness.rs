use super::super::{fill_sampler_slices, Column, PieceLayout, RECORD_WORDS, RING_COEFFICIENTS};
use super::ProverAttack;
use crate::params::ParamSet;
use crate::sampler_memory::witness::{PackedWitness, RefreshSlotMasks};
use dovetail_commitment::mldsa::aggregate::range_bits::{FAMILY_RESPONSE, FAMILY_SLACK};
use dovetail_mldsa::ParameterSet;
use dovetail_tables::prime_sources::range::range_families_for;
use dovetail_tables::prover::batch::Batch;

#[derive(Default)]
pub(in super::super) struct WitnessOverrides {
    pub(in super::super) z: Option<Vec<i32>>,
    pub(in super::super) step: Option<Vec<i8>>,
    pub(in super::super) high: Option<Vec<i8>>,
}

pub(in super::super) fn alter_witness<P: ParamSet>(
    attack: &ProverAttack,
    batch: &Batch,
    records: usize,
    sampler_witness: &mut PackedWitness<P>,
    table_words: &mut [u64],
) -> WitnessOverrides {
    let qw = batch.quotient_witness();
    match *attack {
        ProverAttack::FalseZCoefficient
        | ProverAttack::FalseZAtRecord(_)
        | ProverAttack::FalseZAtColumn(_) => {
            let (rec, col) = match *attack {
                ProverAttack::FalseZAtRecord(r) => (r, 0),
                ProverAttack::FalseZAtColumn(c) => (0, c),
                _ => (0, 0),
            };
            assert!(col < P::L, "response column out of range");
            let mut z = qw.response.to_vec();
            let z_idx = rec * P::CELLS_PER_RECORD + col * RING_COEFFICIENTS;
            z[z_idx] = if z[z_idx] < P::Z_SHIFT_I32 {
                z[z_idx] + 1
            } else {
                z[z_idx] - 1
            };
            let enc = const { range_families_for(P::SET)[FAMILY_RESPONSE].rule }
                .encode(i64::from(z[z_idx]))
                .expect("perturbed z in range");
            let slice_words = records * RECORD_WORDS;
            for bit in 0..P::RESPONSE_PLANES {
                let s = P::LAYOUT.z_slice(col, bit);
                let w_idx = s * slice_words + rec * RECORD_WORDS;
                if ((enc >> bit) & 1) != 0 {
                    table_words[w_idx] |= 1;
                } else {
                    table_words[w_idx] &= !1;
                }
            }
            WitnessOverrides {
                z: Some(z),
                ..WitnessOverrides::default()
            }
        }
        ProverAttack::FalseUseHintBit
        | ProverAttack::FalseUseHintBitAtRow(_)
        | ProverAttack::FalseUseHintStepAgainstSign
        | ProverAttack::FalseUseHintStepAgainstSignAtRow(_) => {
            let sign_wanted = i8::from(!matches!(
                attack,
                ProverAttack::FalseUseHintStepAgainstSign
                    | ProverAttack::FalseUseHintStepAgainstSignAtRow(_)
            ));
            let (search_start, search_end) = match *attack {
                ProverAttack::FalseUseHintBitAtRow(row)
                | ProverAttack::FalseUseHintStepAgainstSignAtRow(row) => {
                    assert!(row < P::K, "hint row out of range");
                    let start = row * RING_COEFFICIENTS;
                    (start, start + RING_COEFFICIENTS)
                }
                _ => (0, P::K * RING_COEFFICIENTS),
            };
            let mut step = qw.step.to_vec();
            let orig_slack = batch.column(Column::Slack)[0];
            let (idx, new_val, new_slack) = if orig_slack == 0 {
                let pos = (search_start..search_end)
                    .find(|&i| step[i] != 0)
                    .expect("zero slack implies nonzero hints in target row range");
                (pos, 0_i8, 1_i64)
            } else {
                // A cell of record 0 with no hint and no wrap. With sign bit one the
                // hint bit set there gives the step `+1` and changes no other term of
                // the cell, so the committed cells and the witness of the later stages
                // agree and only the module congruence fails. With sign bit zero the
                // committed cells give the step `-1` and the native stage is run with
                // `+1`: the two disagree.
                let pos = (search_start..search_end)
                    .find(|&i| step[i] == 0 && qw.sign[i] == sign_wanted && qw.wrap[i] == 0)
                    .expect("record 0 has a cell with no hint, the wanted sign bit and no wrap");
                (pos, 1_i8, orig_slack - 1)
            };
            step[idx] = new_val;
            let slice_words = records * RECORD_WORDS;
            let module = idx / RING_COEFFICIENTS;
            let coeff = idx % RING_COEFFICIENTS;
            let w_idx = (P::LAYOUT.off_h() + module) * slice_words + (coeff / 64);
            let mask = 1_u64 << (coeff % 64);
            if new_val != 0 {
                table_words[w_idx] |= mask;
            } else {
                table_words[w_idx] &= !mask;
            }
            let enc_slack = const { range_families_for(P::SET)[FAMILY_SLACK].rule }
                .encode(new_slack)
                .expect("adjusted slack in range");
            let misc = P::LAYOUT.off_misc * slice_words;
            table_words[misc] = u64::from(enc_slack);
            WitnessOverrides {
                step: Some(step),
                ..WitnessOverrides::default()
            }
        }
        ProverAttack::FalseHighPartW1Bit | ProverAttack::FalseHighPartW1BitAtRow(_)
            if P::SET == ParameterSet::MlDsa44 =>
        {
            let row = match *attack {
                ProverAttack::FalseHighPartW1BitAtRow(r) => {
                    assert!(r < P::K, "high-part row out of range");
                    r
                }
                _ => 0,
            };
            let mut high = qw.high.to_vec();
            let idx = row * RING_COEFFICIENTS;
            high[idx] = 44;
            // Write `high[idx] = 44` (`0b101100`) into bits `0..6` of the first `H`
            // slice of `row` (record 0) BEFORE committing `G`, so F2 and F8 both
            // observe the committed forged bits.
            let bit_base = idx * P::HIGH_PLANES;
            assert_eq!(bit_base % RING_COEFFICIENTS, 0);
            let slice_words = records * RECORD_WORDS;
            let w_idx = (bit_base / RING_COEFFICIENTS) * slice_words;
            table_words[w_idx] = (table_words[w_idx] & !0x3f_u64) | 0b10_1100_u64;
            WitnessOverrides {
                high: Some(high),
                ..WitnessOverrides::default()
            }
        }
        ProverAttack::FalseHighPartW1Bit | ProverAttack::FalseHighPartW1BitAtRow(_) => {
            let (search_start, search_end) = match *attack {
                ProverAttack::FalseHighPartW1BitAtRow(row) => {
                    assert!(row < P::K, "high-part row out of range");
                    let start = row * RING_COEFFICIENTS;
                    (start, start + RING_COEFFICIENTS)
                }
                _ => (0, P::K * RING_COEFFICIENTS),
            };
            // Flip plane 0 of the high part at a live cell of record 0 with no
            // hint and no wrap, in the witness and in its `H` bit, BEFORE
            // committing `G`. Every four-bit value is a legal high part here, so
            // the tuple stays in range and the arithmetic stage holds for it; the
            // hash relation and the module congruence are false.
            let mut high = qw.high.to_vec();
            let idx = (search_start..search_end)
                .find(|&i| qw.step[i] == 0 && qw.wrap[i] == 0)
                .expect("record 0 has a cell with no hint and no wrap");
            high[idx] ^= 1;
            let bit = idx * P::HIGH_PLANES;
            let in_slice = bit % RING_COEFFICIENTS;
            let slice_words = records * RECORD_WORDS;
            table_words[(bit / RING_COEFFICIENTS) * slice_words + in_slice / 64] ^=
                1_u64 << (in_slice % 64);
            WitnessOverrides {
                high: Some(high),
                ..WitnessOverrides::default()
            }
        }
        ProverAttack::FalseSamplerDrawByte | ProverAttack::FalseSamplerDrawByteMismatchH => {
            use crate::sampler_memory::layout::{COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_SLACK};
            // Pick an active rejected slot with counter >= 2 (so another rejected byte
            // exists in [256 - counter, 255]), falling back to the last inactive slot.
            let mut target_slot = P::LIVE_DRAWS - 1;
            let mut new_byte = 0_usize;
            let mut new_slack = 0_usize;
            let mut found_rejected = false;
            for slot in 0..P::LIVE_DRAWS {
                let word = sampler_witness.slots[slot];
                let counter = ((word >> COL_COUNTER) & 63) as usize;
                let active = counter < 63;
                let accept = word & (1 << COL_ACCEPT) != 0;
                if active && !accept && counter >= 2 {
                    let byte = ((word >> COL_BYTE) & 255) as usize;
                    let b_new = if byte == 255 { 254 } else { byte + 1 };
                    let s_new = 127 - (b_new & 63) - counter;
                    target_slot = slot;
                    new_byte = b_new;
                    new_slack = s_new;
                    found_rejected = true;
                    break;
                }
            }
            if !found_rejected {
                let byte = ((sampler_witness.slots[target_slot] >> COL_BYTE) & 255) as usize;
                new_byte = byte ^ 1;
                new_slack = 0;
            }
            let word = &mut sampler_witness.slots[target_slot];
            *word &= !((255 << COL_BYTE) | (63 << COL_SLACK));
            *word |= ((new_byte as u64) << COL_BYTE) | ((new_slack as u64) << COL_SLACK);
            for rule in PieceLayout::two_bit().product_rules() {
                let bit = ((*word >> rule.left) & (*word >> rule.right)) & 1;
                *word = (*word & !(1 << rule.product)) | (bit << rule.product);
            }
            let slice_words = records * RECORD_WORDS;
            sampler_witness.refresh_slot_masks(target_slot);
            let sam_start = P::LAYOUT.off_sampler * slice_words;
            let sam_end = P::LAYOUT.off_misc * slice_words;
            fill_sampler_slices::<P>(
                &mut table_words[sam_start..sam_end],
                &sampler_witness.masks,
                records,
            );
            if matches!(attack, ProverAttack::FalseSamplerDrawByte) {
                let base = crate::bit_table::draw_addresses::draw_byte_bit(P::SET, target_slot, 0);
                for b in 0..8 {
                    let h_bit = base + b;
                    let h_slice = h_bit / RING_COEFFICIENTS;
                    let bit_in_slice = h_bit % RING_COEFFICIENTS;
                    let cell = h_slice * records * RING_COEFFICIENTS + bit_in_slice;
                    let mask = 1_u64 << (cell % 64);
                    if ((new_byte >> b) & 1) != 0 {
                        table_words[cell / 64] |= mask;
                    } else {
                        table_words[cell / 64] &= !mask;
                    }
                }
            }
            WitnessOverrides::default()
        }
        ProverAttack::FalseSamplerColumnCommitted => {
            let col_accept = crate::sampler_memory::layout::COL_ACCEPT;
            sampler_witness.slots[0] ^= 1 << col_accept;
            sampler_witness.refresh_slot_masks(0);
            let (accept_slice, bit) = P::ROSTER.sampler_cell(col_accept, 0);
            let slice_words = records * RECORD_WORDS;
            table_words[accept_slice * slice_words + bit / 64] ^= 1 << (bit % 64);
            WitnessOverrides::default()
        }
        ProverAttack::FalseSamplerDrawByteFromSlot(start_slot)
        | ProverAttack::FalseSamplerDrawByteMismatchHFromSlot(start_slot) => {
            use crate::sampler_memory::layout::{COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_SLACK};
            assert!(start_slot < P::LIVE_DRAWS, "sampler slot out of range");
            // Search `start_slot..P::LIVE_DRAWS` for an active rejected slot
            // with `counter >= 2`, falling back to `start_slot` (an inactive slot in
            // the second squeeze block when no draw there is active).
            let mut target_slot = start_slot;
            let mut new_byte = 0_usize;
            let mut new_slack = 0_usize;
            let mut found_rejected = false;
            for slot in start_slot..P::LIVE_DRAWS {
                let word = sampler_witness.slots[slot];
                let counter = ((word >> COL_COUNTER) & 63) as usize;
                let active = counter < 63;
                let accept = word & (1 << COL_ACCEPT) != 0;
                if active && !accept && counter >= 2 {
                    let byte = ((word >> COL_BYTE) & 255) as usize;
                    let b_new = if byte == 255 { 254 } else { byte + 1 };
                    let s_new = 127 - (b_new & 63) - counter;
                    target_slot = slot;
                    new_byte = b_new;
                    new_slack = s_new;
                    found_rejected = true;
                    break;
                }
            }
            if !found_rejected {
                let word = sampler_witness.slots[target_slot];
                let counter = ((word >> COL_COUNTER) & 63) as usize;
                assert_eq!(counter, 63, "fallback slot must be inactive");
                let byte = ((word >> COL_BYTE) & 255) as usize;
                // Toggle the low two bits between 3 and != 3 so both the byte and
                // its first product bit `b_0 & b_1` change in `G`.
                new_byte = if (byte & 3) == 3 { byte ^ 1 } else { byte | 3 };
                new_slack = 0;
            }
            let word = &mut sampler_witness.slots[target_slot];
            *word &= !((255 << COL_BYTE) | (63 << COL_SLACK));
            *word |= ((new_byte as u64) << COL_BYTE) | ((new_slack as u64) << COL_SLACK);
            for rule in PieceLayout::two_bit().product_rules() {
                let bit = ((*word >> rule.left) & (*word >> rule.right)) & 1;
                *word = (*word & !(1 << rule.product)) | (bit << rule.product);
            }
            let slice_words = records * RECORD_WORDS;
            sampler_witness.refresh_slot_masks(target_slot);
            let sam_start = P::LAYOUT.off_sampler * slice_words;
            let sam_end = P::LAYOUT.off_misc * slice_words;
            fill_sampler_slices::<P>(
                &mut table_words[sam_start..sam_end],
                &sampler_witness.masks,
                records,
            );
            if matches!(attack, ProverAttack::FalseSamplerDrawByteFromSlot(_)) {
                let base = crate::bit_table::draw_addresses::draw_byte_bit(P::SET, target_slot, 0);
                for b in 0..8 {
                    let h_bit = base + b;
                    let h_slice = h_bit / RING_COEFFICIENTS;
                    let bit_in_slice = h_bit % RING_COEFFICIENTS;
                    let cell = h_slice * records * RING_COEFFICIENTS + bit_in_slice;
                    let mask = 1_u64 << (cell % 64);
                    if ((new_byte >> b) & 1) != 0 {
                        table_words[cell / 64] |= mask;
                    } else {
                        table_words[cell / 64] &= !mask;
                    }
                }
            }
            WitnessOverrides::default()
        }
        ProverAttack::FalseSamplerColumnCommittedAtSlot(slot) => {
            assert!(slot < P::LIVE_DRAWS, "sampler slot out of range");
            let col_accept = crate::sampler_memory::layout::COL_ACCEPT;
            sampler_witness.slots[slot] ^= 1 << col_accept;
            sampler_witness.slots[slot] &= !crate::sampler_memory::slot_check::FLAG_INACTIVE;
            sampler_witness.refresh_slot_masks(slot);
            let (accept_slice, bit) = P::ROSTER.sampler_cell(col_accept, slot);
            let slice_words = records * RECORD_WORDS;
            table_words[accept_slice * slice_words + bit / 64] ^= 1 << (bit % 64);
            WitnessOverrides::default()
        }
        _ => WitnessOverrides::default(),
    }
}
