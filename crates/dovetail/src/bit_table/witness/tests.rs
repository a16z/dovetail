use super::{verify_hash_w1_matches_high_for, verify_usehint_cells};
use crate::bit_table::test_layout::{wide_layout, Layout};
use crate::params::{MlDsa65, MlDsa87, ParamSet};

trait Wide: ParamSet {
    const EXPECTED: Layout = wide_layout::<Self>();
    const STREAM_BASES: [usize; 2] = Self::EXPECTED.stream_lanes;
    const SAMPLER_START: usize = Self::EXPECTED.sampler_start();
}
impl Wide for MlDsa65 {}
impl Wide for MlDsa87 {}

#[test]
fn signed_wrap_matches_the_four_bit_tuple_relation() {
    check_signed_wrap::<MlDsa65>();
    check_signed_wrap::<MlDsa87>();
}

fn check_signed_wrap<P: Wide>() {
    let mut sign = [0_i8; 2048];
    let mut step = sign;
    let mut wrap = sign;
    let mut high = sign;
    for s in -1..=2 {
        sign[0] = s;
        for d in -2..=2 {
            step[0] = d;
            for e in -2..=2 {
                wrap[0] = e;
                for w in [i8::MIN, -1, 0, 1, 2, 14, 15, 16, i8::MAX] {
                    high[0] = w;
                    let wrap_ok = match e {
                        0 => true,
                        1 => w == 0,
                        -1 => d == -1 && w == 15,
                        _ => false,
                    };
                    let admitted = matches!(s, 0 | 1)
                        && (d == 0 || d == 2 * s - 1)
                        && (0..16).contains(&w)
                        && wrap_ok;
                    assert_eq!(
                        verify_usehint_cells::<P>(&sign, &step, &wrap, &high).is_ok(),
                        admitted,
                        "(s,d,e,W) = ({s},{d},{e},{w})"
                    );
                }
            }
        }
    }
}

#[test]
fn four_hash_planes_match_the_scalar_high_at_the_last_live_cell() {
    check_last_high::<MlDsa65>();
    check_last_high::<MlDsa87>();
}

fn check_last_high<P: Wide>() {
    // Two records. Each row occupies sixteen u64s per record in H.
    // The final word of the final slice ends with the selected coefficient.
    let mut storage = [0_u64; 2 * 16 * 8];
    let words = &mut storage[..2 * 16 * P::K];
    let last_word = words.len() - 1;
    let zeros = [0_i8; 2 * 2048];
    let mut high = zeros;
    let cell = 2048 + 256 * P::K - 1;
    for w in 0_i8..16 {
        high[cell] = w;
        words[last_word] = u64::try_from(w).expect("four-bit high is in 0..16") << 60;
        assert!(verify_usehint_cells::<P>(&zeros, &zeros, &zeros, &high).is_ok());
        assert!(verify_hash_w1_matches_high_for::<P>(words, &high, 2).is_ok());
        for plane in 0..4 {
            let flipped = 1_u64 << (60 + plane);
            words[last_word] ^= flipped;
            assert!(verify_hash_w1_matches_high_for::<P>(words, &high, 2).is_err());
            words[last_word] ^= flipped;
        }
    }
    words[last_word] = 0;
    for invalid in [-1, 16] {
        high[cell] = invalid;
        assert!(verify_usehint_cells::<P>(&zeros, &zeros, &zeros, &high).is_err());
        assert!(verify_hash_w1_matches_high_for::<P>(words, &high, 2).is_err());
    }
}

#[test]
fn sixth_high_row_is_live_and_zero_dead_high_rows_are_accepted() {
    let zeros = [0_i8; 4096];
    let mut high = zeros;
    let mut words = [0_u64; 192]; // 24 high slices, eight words per slice
                                  // Record 1, row 5, coefficient 0. Its nibble starts slice 20.
    high[3328] = 15;
    words[164] = 15;
    assert!(verify_hash_w1_matches_high_for::<MlDsa65>(&words, &high, 2).is_ok());
    assert!(verify_usehint_cells::<MlDsa65>(&zeros, &zeros, &zeros, &high).is_ok());
    words[164] = 0;
    assert!(verify_hash_w1_matches_high_for::<MlDsa65>(&words, &high, 2).is_err());
    high[3328] = 16;
    assert!(verify_usehint_cells::<MlDsa65>(&zeros, &zeros, &zeros, &high).is_err());
}

#[test]
fn both_checks_refuse_each_nonzero_dead_high() {
    let zeros = [0_i8; 4096];
    let mut high = zeros;
    let words = [0_u64; 192];
    for base in [0, 2048] {
        // First and last coefficients of rows 6 and 7.
        for offset in [1536, 1791, 1792, 2047] {
            for poison in [-1, 16, 5] {
                high[base + offset] = poison;
                assert!(verify_usehint_cells::<MlDsa65>(&zeros, &zeros, &zeros, &high).is_err());
                assert!(verify_hash_w1_matches_high_for::<MlDsa65>(&words, &high, 2).is_err());
            }
            high[base + offset] = 0;
        }
    }
}

#[test]
fn tuple_columns_must_cover_equal_whole_records() {
    check_tuple_extents::<MlDsa65>();
    check_tuple_extents::<MlDsa87>();
}

fn check_tuple_extents<P: Wide>() {
    let zeros = [0_i8; 2048];
    let short = &zeros[..2047];
    assert!(verify_usehint_cells::<P>(short, short, short, short).is_err());
    assert!(verify_usehint_cells::<P>(short, &zeros, &zeros, &zeros).is_err());
    assert!(verify_usehint_cells::<P>(&zeros, short, &zeros, &zeros).is_err());
    assert!(verify_usehint_cells::<P>(&zeros, &zeros, short, &zeros).is_err());
    assert!(verify_usehint_cells::<P>(&zeros, &zeros, &zeros, &zeros).is_ok());
}

struct SamplerFixture {
    a: Vec<i16>,
    b: Vec<i16>,
    hash: Vec<dovetail_proof::field::Gf128>,
    table: Vec<u64>,
}

fn table_bit<P: Wide>(record: usize, column: usize, draw: usize) -> (usize, u64) {
    let (slice, bit) = if draw < 256 {
        (P::SAMPLER_START + column, draw)
    } else {
        (P::SAMPLER_START + 23, 8 * column + (draw - 256))
    };
    (8 * slice + 4 * record + bit / 64, 1_u64 << (bit % 64))
}

fn fixture_byte<P: Wide>(record: usize, draw: usize) -> u8 {
    if record == 0 {
        if draw < 32 {
            192
        } else if draw < P::TAU {
            12
        } else {
            255 - u8::try_from(draw % 256).expect("draw residue is at most 255")
        }
    } else if (P::TAU - 2..262).contains(&draw) {
        255
    } else {
        3
    }
}

// Construct the lane rows, hash words and scalar table independently of the
// packed writer. Repeated positions exercise both signs of a displaced value.
fn sampler_fixture<P: Wide>(byte_at: fn(usize, usize) -> u8) -> SamplerFixture {
    use dovetail_proof::field::Gf128;

    let mut a = vec![0_i16; 4096];
    let mut b = vec![0_i16; 4096];
    let mut lanes = vec![0_u64; 2048];
    let mut table = vec![0_u64; 512 * 8];
    for record in 0..2 {
        let base = 2048 * record;
        let mut memory = [0_i16; 256];
        let mut accepted = 0;
        for draw in 0..264 {
            let byte = byte_at(record, draw);
            a[base + 1536 + draw] = i16::from(byte);
            let stream = 8 + draw;
            let lane = P::STREAM_BASES[stream / 136] + stream % 136 / 8;
            lanes[1024 * record + lane] |= u64::from(byte) << (8 * (stream % 8));

            let remaining = P::TAU - accepted;
            let counter = if remaining == 0 {
                63
            } else {
                u8::try_from(remaining - 1).expect("active counter is at most 59")
            };
            let take = remaining > 0 && usize::from(byte) <= 256 - remaining;
            let slack = if remaining > 0 && byte >= 192 {
                (u16::from(255 - byte) + 64 - u16::from(counter)) % 64
            } else {
                0
            };
            a[base + 512 + draw] = i16::from(take);
            let position = usize::from(byte);
            let old = memory[position];
            let negative = !accepted.is_multiple_of(2);
            if take {
                b[base + accepted] = i16::from(negative);
                b[base + 64 + accepted] = old + 1;
                b[base + 192 + accepted] = i16::from(byte);
                memory[256 - remaining] = old;
                memory[position] = if negative { -1 } else { 1 };
                accepted += 1;
            }
            for column in 0..23 {
                let set = match column {
                    0..=5 => counter & (1 << column) != 0,
                    6 => take,
                    7 => take && old == 1,
                    8 => take && old == -1,
                    9 => take && negative,
                    10..=15 => slack & (1 << (column - 10)) != 0,
                    16..=19 => (byte >> (2 * (column - 16))) & 3 == 3,
                    20..=22 => (counter >> (2 * (column - 20))) & 3 == 3,
                    _ => unreachable!(),
                };
                if set {
                    let (word, mask) = table_bit::<P>(record, column, draw);
                    table[word] |= mask;
                }
            }
        }
        assert_eq!(accepted, P::TAU);
        for (dst, value) in a[base..base + 256].iter_mut().zip(memory) {
            *dst = value + 1;
        }
    }
    let hash = lanes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word_limbs| Gf128::new(word_limbs[0], word_limbs[1]))
        .collect();
    SamplerFixture { a, b, hash, table }
}

#[test]
fn paired_records_replay_both_squeeze_blocks() {
    check_paired_replay::<MlDsa65>();
    check_paired_replay::<MlDsa87>();
}

fn check_paired_replay<P: Wide>() {
    let SamplerFixture { a, b, hash, table } = sampler_fixture::<P>(fixture_byte::<P>);
    let packed = super::build_sampler_columns_for::<P>(&a, &b, &hash, 2).unwrap();
    assert_eq!(packed.len(), 230);
    for record in 0..2 {
        for column in 0..23 {
            let base = 115 * record + 5 * column;
            for draw in 0..264 {
                let (word, mask) = table_bit::<P>(record, column, draw);
                assert_eq!(
                    packed[base + draw / 64] >> (draw % 64) & 1,
                    u64::from(table[word] & mask != 0),
                    "record {record}, column {column}, draw {draw}"
                );
            }
            assert_eq!(packed[base + 4] >> 8, 0);
        }
    }

    let mut bad_record = hash.clone();
    bad_record.copy_within(..512, 512);
    let mut bad_block = hash;
    // Substitute the first 128 draw bytes for block one's first 128 bytes
    // in record 1. Both draw intervals begin on a Gf128 word boundary.
    let first = 512 + P::STREAM_BASES[0].div_ceil(2);
    let second = 512 + P::STREAM_BASES[1] / 2;
    bad_block.copy_within(first..first + 8, second);
    let controls = [(&bad_record, 263), (&bad_block, P::TAU - 2)];
    for (wrong, mismatches) in controls {
        let error = super::build_sampler_columns_for::<P>(&a, &b, wrong, 2).unwrap_err();
        let expected = format!("incomplete=0 challenge=0 draw_mismatch={mismatches}");
        assert!(error.ends_with(&expected), "{error}");
    }
}

#[test]
fn sampler_prefixes_and_tail_match_two_complete_scalar_tables() {
    check_scalar_tables::<MlDsa65>();
    check_scalar_tables::<MlDsa87>();
}

fn check_scalar_tables<P: Wide>() {
    let SamplerFixture { a, b, hash, table } = sampler_fixture::<P>(fixture_byte::<P>);
    let mut packed = super::build_sampler_columns_for::<P>(&a, &b, &hash, 2).unwrap();
    // Scatter owns only the low byte even if scratch padding is poisoned.
    for words in packed.as_chunks_mut::<5>().0 {
        words[4] |= !0xff_u64;
    }
    let mut actual = vec![0_u64; 512 * 8];
    let tail = P::SAMPLER_START + 23;
    actual[tail * 8..(tail + 1) * 8].fill(u64::MAX);
    for (slice, dst) in actual.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        super::fill_sampler_slice_for::<P>(slice, dst, &packed);
    }
    for record in 0..2 {
        for column in 0..23 {
            for draw in [127, 128, 255, 256, 263] {
                let (word, mask) = table_bit::<P>(record, column, draw);
                assert_eq!(
                    actual[word] & mask,
                    table[word] & mask,
                    "record {record}, column {column}, draw {draw}"
                );
            }
        }
    }
    assert_eq!(actual, table);
}

#[test]
fn sampler_inputs_cover_exactly_the_requested_records() {
    check_sampler_extents::<MlDsa65>();
    check_sampler_extents::<MlDsa87>();
}

fn check_sampler_extents<P: Wide>() {
    let SamplerFixture { a, b, hash, .. } = sampler_fixture::<P>(fixture_byte::<P>);
    for (a, b, hash) in [
        (&a[..4095], &b[..], &hash[..]),
        (&a[..], &b[..4095], &hash[..]),
        (&a[..], &b[..], &hash[..1023]),
        (&a[..2048], &b[..2048], &hash[..512]),
    ] {
        assert!(super::build_sampler_columns_for::<P>(a, b, hash, 2).is_err());
    }
    assert!(super::build_sampler_columns_for::<P>(&a, &b, &hash, 1).is_err());
}

#[test]
fn prepared_hash_slices_match_the_two_block_map() {
    check_hash_mapping::<MlDsa65>();
    check_hash_mapping::<MlDsa87>();
}

fn check_hash_mapping<P: Wide>() {
    use super::super::layout::SliceSource;
    use super::super::set_roster::source_layout;
    use dovetail_proof::field::Gf128;

    let hash_bits = P::EXPECTED.hash_bits;
    let seed_bits = P::EXPECTED.seed_bits;
    let [first, second] = P::EXPECTED.stream_bits();
    let byte_at = |record: usize, draw| {
        let marker = match draw {
            0 => 0x11,
            127 => 0x22,
            128 => 0x01,
            255 => 0x34,
            256 => 0x45,
            263 => 0x56,
            _ => return 0,
        };
        marker + [0, 0x80][record]
    };
    let SamplerFixture {
        a,
        b,
        mut hash,
        table: mut expected,
    } = sampler_fixture::<P>(byte_at);
    let source = source_layout(P::SET);
    for (record, words) in hash.as_chunks_mut::<512>().0.iter_mut().enumerate() {
        let mut expect_bit = |q: usize| {
            let bit = q % 256;
            expected[8 * (q / 256) + 4 * record + bit / 64] |= 1_u64 << (bit % 64);
        };
        for draw in [0, 127, 128, 255, 256, 263] {
            let base = if draw < 128 {
                first + 64 + 8 * draw
            } else {
                second + 8 * (draw - 128)
            };
            let byte = byte_at(record, draw);
            for h in 0..8 {
                if byte & (1 << h) != 0 {
                    expect_bit(base + h);
                }
            }
        }

        // Prepare through the chain descriptor. Locate expected bits from the fixed map.
        let mut mark = |src: usize, q: usize| {
            let word = &mut words[src / 128];
            let mut limbs = word.limbs();
            limbs[src % 128 / 64] |= 1_u64 << (src % 64);
            *word = Gf128::new(limbs[0], limbs[1]);
            expect_bit(q);
        };
        let signs = [0xaaaa_aaaa_aaaa_aaaa_u64, 0x6aaa_aaaa_aaaa_aaaa][record];
        for h in 0..64 {
            if signs & (1_u64 << h) != 0 {
                mark(source.sign_word_offset() + h, first + h);
            }
        }
        let seed = second + 1088;
        mark(source.seed_offset() + record, seed + record);
        mark(
            source.seed_offset() + source.seed_bits() - 1 - record,
            seed + seed_bits - 1 - record,
        );
        mark(source.useful_bits() - 1 - record, hash_bits - 1 - record);
    }

    let packed = super::build_sampler_columns_for::<P>(&a, &b, &hash, 2).unwrap();
    let hash_slices = hash_bits.div_ceil(256);
    assert!(hash_slices <= P::SAMPLER_START);
    let mut actual = vec![0_u64; 512 * 8];
    actual[..8 * hash_slices].fill(u64::MAX);
    let slices = actual
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(expected.as_chunks::<8>().0.iter());
    for (slice, (dst, want)) in slices.enumerate() {
        if let SliceSource::HashBits { h_index } = P::LAYOUT.roster[slice].source {
            super::fill_hash_slice_for::<P>(dst, h_index, &hash);
        }
        if slice < hash_slices {
            assert_eq!(dst, want, "hash slice {slice}");
        } else {
            assert_eq!(dst, &[0_u64; 8], "hash write outside its slices at {slice}");
        }
        super::fill_sampler_slice_for::<P>(slice, dst, &packed);
    }
    assert_eq!(actual, expected);
}

#[test]
fn sampler_tail_writer_clears_all_72_filler_bits() {
    check_tail_fillers::<MlDsa65>();
    check_tail_fillers::<MlDsa87>();
}

fn check_tail_fillers<P: Wide>() {
    let mut packed = [0_u64; 2 * 115];
    for record in packed.as_chunks_mut::<115>().0 {
        // Column 22, draw 263: lane 7 of the fifth word maps to tail bit 8 * 22 + 7.
        record[22 * 5 + 4] = 1_u64 << 7;
    }
    let mut tail = [u64::MAX; 8];
    super::fill_sampler_slice_for::<P>(P::SAMPLER_START + 23, &mut tail, &packed);

    for (record, row) in tail.as_chunks::<4>().0.iter().enumerate() {
        let payload = (row[183 / 64] >> (183 % 64)) & 1;
        assert_eq!(payload, 1, "record {record}, payload bit 183");
        for bit in 184_usize..256 {
            let filler = (row[bit / 64] >> (bit % 64)) & 1;
            assert_eq!(filler, 0, "record {record}, filler bit {bit}");
        }
    }
}

#[test]
fn f3_accept_zero_at_264_and_511() {
    check_accept_padding::<MlDsa65>();
    check_accept_padding::<MlDsa87>();
}

fn check_accept_padding<P: Wide>() {
    use super::super::claims::projection::{
        add_projected_targets, scatter_projected_weights, visit_f3_weights_for,
    };
    use super::super::claims::{eq_at_index_lsb, eq_table_lsb};
    use dovetail_proof::field::Ext2;
    use jolt_field::{One, Ring, Zero};

    let zero = Ext2::zero();
    let one = Ext2::one();
    let mut packed = [0_u64; 230];
    for (record, live_draw) in [263, 37].into_iter().enumerate() {
        for (column, draw) in [(6, live_draw), (7, 256), (11, 260)] {
            packed[115 * record + 5 * column + draw / 64] |= 1_u64 << (draw % 64);
        }
    }
    let mut table = vec![0_u64; 512 * 8];
    for (slice, dst) in table.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        super::fill_sampler_slice_for::<P>(slice, dst, &packed);
    }

    let contract = |record_weights: [Ext2; 2]| {
        let mut plane = vec![zero; 512 * 256];
        for (slice, cells) in plane.as_chunks_mut::<256>().0.iter_mut().enumerate() {
            let words = &table[8 * slice..][..8];
            for (i, cell) in cells.iter_mut().enumerate() {
                for (record, weight) in record_weights.into_iter().enumerate() {
                    if words[4 * record + i / 64] & (1_u64 << (i % 64)) != 0 {
                        *cell += weight;
                    }
                }
            }
        }
        plane
    };
    let targets_at = |slots: &[Ext2], plane: &[Ext2]| {
        let mut targets = P::linear_array(zero);
        add_projected_targets(
            visit_f3_weights_for::<P>(slots),
            P::F3_OFFSET,
            plane,
            targets.as_mut(),
        );
        targets
    };

    // The fabricated leaf at draw 300 restates the preceding zero-target check.
    let mut compact = [[0_u8; 264]; 2];
    compact[0][263] = 1;
    compact[1][37] = 1;
    let accept = 15;
    for (record, row) in compact.iter().enumerate() {
        let mut weights = [zero; 2];
        weights[record] = one;
        let plane = contract(weights);
        let mut extended = [[0_u8; 512]; 2];
        for (dst, src) in extended.iter_mut().zip(&compact) {
            dst[..264].copy_from_slice(src);
        }
        extended[record][300] = 1;
        let mut slots = [zero; 512];
        for draw in [264, 300, 511, 263, 37].into_iter().chain(264..512) {
            slots[draw] = one;
            let projected = targets_at(&slots, &plane).as_ref()[accept];
            let mut expected = zero;
            for (&bit, &mass) in row.iter().zip(&slots) {
                expected += Ext2::from_u64(u64::from(bit)) * mass;
            }
            assert_eq!(projected, expected, "record {record}, draw {draw}");
            if draw == 300 {
                let leaf = Ext2::from_u64(u64::from(extended[record][draw]));
                assert_eq!(leaf - projected, one, "extended leaf at record {record}");
            }
            slots[draw] = zero;
        }
    }

    let point = [2, 3, 4, 5, 6, 7, 8, 9, 10].map(Ext2::from_u64);
    let slots = eq_table_lsb(&point);
    let z = Ext2::from_u64(3);
    let weights = [one - z, z];
    let plane = contract(weights);
    let targets = targets_at(&slots, &plane);
    let mut expected = zero;
    for (row, weight) in compact.iter().zip(weights) {
        for (draw, &bit) in row.iter().enumerate() {
            expected += weight * Ext2::from_u64(u64::from(bit)) * eq_at_index_lsb(&point, draw);
        }
    }
    assert_eq!(
        targets.as_ref()[accept],
        expected,
        "off-cube compact accept"
    );
    let mut beta = P::linear_array(zero);
    beta.as_mut()[accept] = Ext2::from_u64(2);
    beta.as_mut()[16] = Ext2::from_u64(3);
    beta.as_mut()[20] = Ext2::from_u64(5);
    let mut scatter = vec![zero; plane.len()];
    scatter_projected_weights(
        visit_f3_weights_for::<P>(&slots),
        P::F3_OFFSET,
        beta.as_ref(),
        &mut scatter,
    );
    let dot = |a: &[Ext2], b: &[Ext2]| a.iter().zip(b).fold(zero, |sum, (&x, &y)| sum + x * y);
    assert_eq!(dot(&scatter, &plane), dot(beta.as_ref(), targets.as_ref()));
}

use super::super::claims::{eq_at_index_lsb, eq_table_lsb};
use dovetail_proof::field::{Ext2, Fp};
use jolt_field::{Ring, Zero};

fn sampler_projection_cell<P: Wide>(column: usize, draw: usize) -> usize {
    if draw < 256 {
        256 * (P::SAMPLER_START + column) + draw
    } else {
        256 * (P::SAMPLER_START + 23) + 8 * column + (draw - 256)
    }
}

fn draw_projection_cell<P: Wide>(draw: usize) -> usize {
    let [first, second] = P::STREAM_BASES;
    if draw < 128 {
        64 * first + 64 + 8 * draw
    } else {
        64 * second + 8 * (draw - 128)
    }
}

struct PreparedProjectionTable {
    words: Vec<u64>,
    // Literal (flat physical cell, record) for each set bit, before either writer.
    marks: Vec<(usize, usize)>,
}

impl PreparedProjectionTable {
    fn new<P: Wide>() -> Self {
        use super::super::layout::SliceSource;
        use dovetail_proof::field::Gf128;

        let mut marks = Vec::new();
        let mut packed = vec![0_u64; 8 * 115];
        for column in 0..23 {
            let record = column % 8;
            let next = (column + 1) % 8;
            for (record, draw) in [(record, 255), (next, 255), (next, 256 + record)] {
                packed[115 * record + 5 * column + draw / 64] |= 1_u64 << (draw % 64);
                marks.push((sampler_projection_cell::<P>(column, draw), record));
            }
        }

        let mut lanes = vec![0_u64; 8 * 1024];
        for (record, draw, byte) in [
            (1, 0, 0x11_u8),
            (2, 127, 0x80),
            (5, 128, 0x01),
            (7, 255, 0x22),
            (3, 256, 0x44),
            (6, 263, 0x88),
        ] {
            let stream = 8 + draw;
            let lane = P::STREAM_BASES[stream / 136] + stream % 136 / 8;
            lanes[1024 * record + lane] |= u64::from(byte) << (8 * (stream % 8));
            let base = draw_projection_cell::<P>(draw);
            for bit in 0..8 {
                if byte & (1 << bit) != 0 {
                    marks.push((base + bit, record));
                }
            }
        }
        let last = P::TAU - 1;
        for (record, bit) in [(2, 0), (2, 5), (5, 3), (5, last), (5, 63)] {
            lanes[1024 * record + P::STREAM_BASES[0]] |= 1_u64 << bit;
            marks.push((64 * P::STREAM_BASES[0] + bit, record));
        }
        let hash: Vec<_> = lanes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| Gf128::new(pair[0], pair[1]))
            .collect();
        let mut words = vec![0_u64; 512 * 32];
        let clear_slices = P::STREAM_BASES.map(|lane| lane / 4);
        for (slice, dst) in words.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            if let SliceSource::HashBits { h_index } = P::LAYOUT.roster[slice].source {
                if !clear_slices.contains(&slice) {
                    dst.fill(u64::MAX);
                }
                super::fill_hash_slice_for::<P>(dst, h_index, &hash);
            }
            super::fill_sampler_slice_for::<P>(slice, dst, &packed);
        }
        Self { words, marks }
    }

    fn contracted(&self, record_basis: &[Ext2]) -> Vec<Ext2> {
        use dovetail_bit_test::simd_contract::contract_slices_groups;

        let slices: Vec<_> = (0..512).collect();
        contract_slices_groups(&self.words, 8, &slices, &[record_basis])
            .unwrap()
            .into_iter()
            .flatten()
            .flatten()
            .collect()
    }

    fn marked_mass(&self, cell: usize, z: &[Ext2]) -> Ext2 {
        let mut mass = Ext2::zero();
        for &(marked, record) in &self.marks {
            if marked == cell {
                mass += eq_at_index_lsb(z, record);
            }
        }
        mass
    }

    fn scatter_dot(&self, scatter: &[Ext2], record_basis: &[Ext2]) -> Ext2 {
        let mut dot = Ext2::zero();
        for (cell, &weight) in scatter.iter().enumerate() {
            if weight != Ext2::zero() {
                let bit = cell % 256;
                for (record, &mass) in record_basis.iter().enumerate() {
                    let word = self.words[32 * (cell / 256) + 4 * record + bit / 64];
                    if word & (1_u64 << (bit % 64)) != 0 {
                        dot += weight * mass;
                    }
                }
            }
        }
        dot
    }
}

fn check_prepared_views<P: Wide, I>(
    table: &PreparedProjectionTable,
    contracted: &[Ext2],
    z: &[Ext2],
    claims: std::ops::Range<usize>,
    entries: impl Fn() -> I,
    oracle: impl Iterator<Item = (usize, usize, Ext2)>,
) where
    I: Iterator<Item = (usize, usize, Ext2)>,
{
    use super::super::claims::projection::{
        add_projected_targets, eval_projected_weight, scatter_projected_weights,
    };
    use super::super::claims::{eq_eval, split_binding_point};

    let zero = Ext2::zero();
    let mut beta = P::linear_array(zero);
    for (entry, value) in beta.as_mut()[claims.clone()].iter_mut().zip(1..) {
        *entry = Ext2::from_u64(value);
    }
    let slice = [3, 5, 7, 11, 13, 17, 19, 23, 29].map(Ext2::from_u64);
    let coeff = [4, 6, 8, 10, 12, 14, 16, 18].map(Ext2::from_u64);
    let record = [7, 11, 13].map(Ext2::from_u64);
    let mut expected = P::linear_array(zero);
    let mut physical = zero;
    for (column, cell, weight) in oracle {
        let claim = claims.start + column;
        expected.as_mut()[claim] += weight * table.marked_mass(cell, z);
        let at_cell = eq_at_index_lsb(&slice, cell / 256) * eq_at_index_lsb(&coeff, cell % 256);
        physical += beta.as_ref()[claim] * weight * at_cell;
    }
    let mut targets = P::linear_array(zero);
    add_projected_targets(entries(), claims.start, contracted, targets.as_mut());
    let mut batched = zero;
    for claim in claims.clone() {
        assert_eq!(
            targets.as_ref()[claim],
            expected.as_ref()[claim],
            "prepared target {claim}"
        );
        batched += beta.as_ref()[claim] * expected.as_ref()[claim];
    }
    let mut scatter = vec![zero; contracted.len()];
    scatter_projected_weights(entries(), claims.start, beta.as_ref(), &mut scatter);
    assert_eq!(table.scatter_dot(&scatter, &eq_table_lsb(z)), batched);

    let binding: Vec<_> = slice
        .iter()
        .rev()
        .chain(record.iter().rev())
        .chain(coeff.iter().rev())
        .copied()
        .collect();
    let (p, v, x) = split_binding_point(&P::LAYOUT, z.len(), &binding);
    let terminal = eval_projected_weight(
        entries(),
        claims.start,
        beta.as_ref(),
        &eq_table_lsb(&p),
        &eq_table_lsb(&x),
        eq_eval(z, &v),
    );
    let record_eq = (0..8).fold(zero, |sum, t| {
        sum + eq_at_index_lsb(z, t) * eq_at_index_lsb(&record, t)
    });
    assert_eq!(terminal, physical * record_eq, "terminal for {claims:?}");
}

fn vertex<const N: usize>(index: usize) -> [Ext2; N] {
    std::array::from_fn(|bit| Ext2::from_u64(u64::from((index >> bit) & 1 != 0)))
}

#[test]
fn prepared_sampler_and_draw_targets_match_scatter_and_terminal() {
    check_sampler_and_draw_targets::<MlDsa65>();
    check_sampler_and_draw_targets::<MlDsa87>();
}

fn check_sampler_and_draw_targets<P: Wide>() {
    use super::super::claims::projection::{visit_f3_weights_for, visit_f4_weights_for};

    let table = PreparedProjectionTable::new::<P>();
    let z = [2, 3, 5].map(Ext2::from_u64);
    let contracted = table.contracted(&eq_table_lsb(&z));
    let mut interior = [2, 3, 4, 5, 6, 7, 8, 9, 10].map(Ext2::from_u64);
    interior[8] = Ext2::new(Fp::from_u64(10), Fp::from_u64(1));
    let edges = [128, 127, 255, 256, 263].map(vertex);
    for point in edges.into_iter().chain([interior]) {
        let basis = eq_table_lsb(&point);
        let live: Vec<_> = (0..264).map(|t| eq_at_index_lsb(&point, t)).collect();
        let sampler = (0..23).flat_map(|column| {
            live.iter()
                .enumerate()
                .map(move |(t, &weight)| (column, sampler_projection_cell::<P>(column, t), weight))
        });
        check_prepared_views::<P, _>(
            &table,
            &contracted,
            &z,
            P::F3_OFFSET..P::F4_OFFSET,
            || visit_f3_weights_for::<P>(&basis),
            sampler,
        );
        let draws = live.iter().enumerate().flat_map(|(t, &weight)| {
            let base = draw_projection_cell::<P>(t);
            (0..8).map(move |bit| (bit, base + bit, weight))
        });
        check_prepared_views::<P, _>(
            &table,
            &contracted,
            &z,
            P::F4_OFFSET..P::F5_INDEX,
            || visit_f4_weights_for::<P>(&basis),
            draws,
        );
    }
}

#[test]
fn prepared_sign_target_matches_asymmetric_records() {
    check_sign_target::<MlDsa65>();
    check_sign_target::<MlDsa87>();
}

fn check_sign_target<P: Wide>() {
    use super::super::claims::projection::{add_projected_targets, visit_f5_weights_for};

    let table = PreparedProjectionTable::new::<P>();
    let start = 64 * P::STREAM_BASES[0];
    let mut interior = [2, 3, 4, 5, 6, 7].map(Ext2::from_u64);
    interior[0] = Ext2::new(Fp::from_u64(2), Fp::from_u64(1));
    for z in [vertex(2), vertex(5), [2, 3, 5].map(Ext2::from_u64)] {
        let contracted = table.contracted(&eq_table_lsb(&z));
        for e in [vertex(P::TAU - 1), vertex(0), interior] {
            let mut targets = P::linear_array(Ext2::zero());
            add_projected_targets(
                visit_f5_weights_for::<P>(&eq_table_lsb(&e)),
                P::F5_INDEX,
                &contracted,
                targets.as_mut(),
            );
            let mut expected = Ext2::zero();
            for (label, bit) in (0..P::TAU).rev().enumerate() {
                let mass = table.marked_mass(start + bit, &z);
                expected -= Ext2::from_u64(2) * eq_at_index_lsb(&e, label) * mass;
            }
            assert_eq!(
                targets.as_ref()[40],
                expected,
                "signed correction at {z:?}, {e:?}"
            );
        }
    }
}
