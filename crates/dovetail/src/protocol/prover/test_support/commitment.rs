use super::super::{
    arithmetic_stage, map_akita, Error, QUOTIENT_ROWS, RECORD_WORDS, RING_COEFFICIENTS,
};
use super::ProverAttack;
use crate::params::ParamSet;

#[derive(Default)]
pub(in super::super) struct Overrides {
    pub(in super::super) cells: Vec<(usize, i8)>,
    pub(in super::super) delta: Option<(usize, i64)>,
    #[cfg(feature = "test-hooks")]
    pub(in super::super) relaxed: bool,
}

impl Overrides {
    fn flipped(words: &[u64], idx: usize, flip: bool) -> Self {
        let cur_bit = (words[idx / 64] >> (idx % 64)) & 1;
        let orig_c = if cur_bit == 0 { 0_i8 } else { -1_i8 };
        let target_c = if flip {
            if cur_bit == 0 {
                -1_i8
            } else {
                0_i8
            }
        } else {
            orig_c
        };
        let delta_c = i64::from(target_c) - i64::from(orig_c);
        let ov = if flip {
            vec![(idx, target_c)]
        } else {
            Vec::new()
        };

        Self {
            cells: ov,
            delta: Some((idx, delta_c)),
            #[cfg(feature = "test-hooks")]
            relaxed: false,
        }
    }
}

impl ProverAttack {
    pub(in super::super) fn alter_g<P: ParamSet>(
        &self,
        records: usize,
        table_words: &mut [u64],
    ) -> i64 {
        match *self {
            ProverAttack::FlipHashSourceBitCommitted => {
                // Flip bit 0 of slice 0 (w1 bit 0 of record 0) BEFORE committing G.
                table_words[0] ^= 1;
                0
            }
            ProverAttack::FlipFillerBitCommitted { slice, bit } if slice < P::LAYOUT.v_slice => {
                let (_, first) = P::LAYOUT
                    .filler_window(slice)
                    .expect("target G slice must have a filler window");
                assert!(
                    (first..RING_COEFFICIENTS).contains(&bit),
                    "bit outside G filler window"
                );
                let slice_words = records * RECORD_WORDS;
                let word_idx = slice * slice_words + bit / 64;
                let mask = 1_u64 << (bit % 64);
                assert_eq!(
                    table_words[word_idx] & mask,
                    0,
                    "G filler bit must start zero"
                );
                table_words[word_idx] |= mask;
                0
            }
            ProverAttack::TamperHintWeight => {
                let off = P::LAYOUT.off_misc * records * RECORD_WORDS;
                let was_one = (table_words[off] & 1) != 0;
                table_words[off] ^= 1;
                if was_one {
                    -1
                } else {
                    1
                }
            }
            _ => 0,
        }
    }

    pub(in super::super) fn g_overrides(&self, g_arc: &[u64]) -> Overrides {
        match *self {
            ProverAttack::CommitFlippedBitInG { idx, flip } => Overrides::flipped(g_arc, idx, flip),
            #[cfg(feature = "test-hooks")]
            ProverAttack::NonBitCellInG { idx, committed_val } => {
                let cur_bit = (g_arc[idx / 64] >> (idx % 64)) & 1;
                let orig_c = if cur_bit == 0 { 0_i8 } else { -1_i8 };
                let ov = if committed_val == orig_c {
                    Vec::new()
                } else {
                    vec![(idx, committed_val)]
                };

                Overrides {
                    cells: ov,
                    delta: None,
                    relaxed: true,
                }
            }
            _ => Overrides::default(),
        }
    }

    pub(in super::super) fn v_overrides(&self, v_arc: &[u64]) -> Overrides {
        match *self {
            ProverAttack::CommitFlippedBitInV { idx, flip } => Overrides::flipped(v_arc, idx, flip),
            _ => Overrides::default(),
        }
    }

    pub(in super::super) fn alter_v<P: ParamSet>(
        &self,
        records: usize,
        v_quots: &mut [i64],
        v_res: &mut [i32],
        v_words_vec: &mut [u64],
    ) -> Result<i64, Error> {
        let slice_words = records * RECORD_WORDS;
        match *self {
            ProverAttack::FalseVValueConsistent => {
                v_quots[0] += 1;
                let row: [i64; QUOTIENT_ROWS] = v_quots[..QUOTIENT_ROWS].try_into().expect("6");
                let words = arithmetic_stage::pack_v_quot_record(&row).map_err(map_akita)?;
                v_words_vec[..RECORD_WORDS].copy_from_slice(&words);
            }
            ProverAttack::FlipResidueBitConsistent => {
                v_res[0] ^= 1;
                let row: [i32; QUOTIENT_ROWS] = v_res[..QUOTIENT_ROWS].try_into().expect("6");
                let words = arithmetic_stage::pack_v_res_record(&row).map_err(map_akita)?;
                v_words_vec[slice_words..slice_words + RECORD_WORDS].copy_from_slice(&words);
            }
            ProverAttack::ShiftResidueByQ => {
                let q_i32 = dovetail_mldsa::params::Q as i32;
                let half = crate::bit_table::layout::V_RESIDUE_HALF_SHIFT as i32;
                // The first residue `v` for which `v + q` or `v - q` stays in
                // `[-2^22, 2^22 - 1]` is moved there and its quotient moved by one the other
                // way, so that `v + q V` is unchanged.
                let mut shifted = false;
                for rec in 0..records {
                    for coord in 0..QUOTIENT_ROWS {
                        let idx = rec * QUOTIENT_ROWS + coord;
                        let v = v_res[idx];
                        if v + q_i32 < half {
                            v_res[idx] = v + q_i32;
                            v_quots[idx] -= 1;
                        } else if v - q_i32 >= -half {
                            v_res[idx] = v - q_i32;
                            v_quots[idx] += 1;
                        } else {
                            continue;
                        }
                        let q_row: [i64; QUOTIENT_ROWS] = v_quots
                            [rec * QUOTIENT_ROWS..(rec + 1) * QUOTIENT_ROWS]
                            .try_into()
                            .expect("6");
                        let r_row: [i32; QUOTIENT_ROWS] = v_res
                            [rec * QUOTIENT_ROWS..(rec + 1) * QUOTIENT_ROWS]
                            .try_into()
                            .expect("6");
                        let qw = arithmetic_stage::pack_v_quot_record(&q_row).map_err(map_akita)?;
                        let rw = arithmetic_stage::pack_v_res_record(&r_row).map_err(map_akita)?;
                        v_words_vec[rec * RECORD_WORDS..(rec + 1) * RECORD_WORDS]
                            .copy_from_slice(&qw);
                        v_words_vec[slice_words + rec * RECORD_WORDS
                            ..slice_words + (rec + 1) * RECORD_WORDS]
                            .copy_from_slice(&rw);
                        shifted = true;
                        break;
                    }
                    if shifted {
                        break;
                    }
                }
                if !shifted {
                    // No residue of this batch can be moved inside its bits: the row
                    // cannot be built and the test that asks for it fails.
                    return Err(Error::InvalidProof);
                }
            }
            _ => {}
        }
        Ok(match *self {
            ProverAttack::TamperVRange => {
                let was_one = (v_words_vec[0] & 1) != 0;
                v_words_vec[0] ^= 1;
                if was_one {
                    -1
                } else {
                    1
                }
            }
            ProverAttack::FlipFillerBitCommitted { slice, bit } if slice >= P::LAYOUT.v_slice => {
                let (_, first) = P::LAYOUT
                    .filler_window(slice)
                    .expect("target V slice must have a filler window");
                assert!(
                    (first..RING_COEFFICIENTS).contains(&bit),
                    "bit outside V filler window"
                );
                let v_rel = slice - P::LAYOUT.v_slice;
                assert!(v_rel < 2, "V slice index out of range");
                let slice_words = records * RECORD_WORDS;
                let word_idx = v_rel * slice_words + bit / 64;
                let mask = 1_u64 << (bit % 64);
                assert_eq!(
                    v_words_vec[word_idx] & mask,
                    0,
                    "V filler bit must start zero"
                );
                v_words_vec[word_idx] |= mask;
                0
            }
            _ => 0,
        })
    }
}
