//! Check the challenge hash block map against byte-oriented SHAKE-256 and native digests.

use crate::layout::{
    self, SourceLayout, BITS_PER_BYTE, LANE_BITS, MU_BITS, MU_BYTES, RATE_BITS, STATE_BITS,
};
use crate::reference::{layout_for, layout_for_set, pad_shake256, shake256, splitmix};
use dovetail_keccak_gkr::chain::{self, RATE_LANES, STATE_LANES};
use dovetail_mldsa::params::{ParameterSet, RING_DEGREE};

const LANE_BYTES: usize = LANE_BITS / BITS_PER_BYTE;
const RATE_BYTES: usize = RATE_BITS / BITS_PER_BYTE;
const SHAKE_DOMAIN_LANE: u64 = 0x1f;
const SHAKE_FINAL_PAD_LANE: u64 = 1 << 63;
/// `w1` bits carried in block 0 after the 512-bit `mu` prefix (`1,088 - 512 = 576`).
const BLOCK0_W1_BITS: usize = RATE_BITS - MU_BITS;
/// FIPS 202 SHAKE `1111` suffix plus opening `1` of `pad10*1`.
const FIPS_DOMAIN_PREFIX_BITS: usize = 5;
/// Minimum FIPS 202 SHAKE padding bits (`1111` suffix + `1..1` of `pad10*1`).
const FIPS_MIN_PAD_BITS: usize = 6;

/// Independent FIPS 204 `w1Encode` for 6-bit (ML-DSA-44) and 4-bit (ML-DSA-65/87).
fn encode_w1_independent(bits_per_word: usize, coeffs: &[[i32; RING_DEGREE]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(coeffs.len() * RING_DEGREE * bits_per_word / 8);
    match bits_per_word {
        6 => {
            for poly in coeffs {
                for chunk in poly.as_chunks::<4>().0 {
                    let c0 = u8::try_from(chunk[0]).unwrap();
                    let c1 = u8::try_from(chunk[1]).unwrap();
                    let c2 = u8::try_from(chunk[2]).unwrap();
                    let c3 = u8::try_from(chunk[3]).unwrap();
                    out.push((c0 & 0x3f) | ((c1 & 0x03) << 6));
                    out.push(((c1 >> 2) & 0x0f) | ((c2 & 0x0f) << 4));
                    out.push(((c2 >> 4) & 0x03) | ((c3 & 0x3f) << 2));
                }
            }
        }
        4 => {
            for poly in coeffs {
                for pair in poly.as_chunks::<2>().0 {
                    let c0 = u8::try_from(pair[0]).unwrap();
                    let c1 = u8::try_from(pair[1]).unwrap();
                    out.push((c0 & 0x0f) | ((c1 & 0x0f) << 4));
                }
            }
        }
        other => panic!("unsupported FIPS 204 w1 bit width {other}"),
    }
    out
}

/// Materialize the live block map one bit at a time, independently of the byte encoder.
fn run_schedule(
    layout: SourceLayout,
    mu: &[u8; MU_BYTES],
    coeffs: &[[i32; RING_DEGREE]],
) -> (Vec<[u64; STATE_LANES]>, Vec<u8>) {
    let chain = layout.chain();
    let width = layout.w1_bits_per_word();
    let mut absorbed = Vec::with_capacity(chain.hash_blocks());
    let mut state = [0_u64; STATE_LANES];
    for blk in 0..chain.hash_blocks() {
        let mut block_state = [0_u64; STATE_LANES];
        for bit in 0..STATE_BITS {
            let terms = layout.block_map(blk, bit);
            let mut value = u64::from(terms.constant);
            if let Some(m) = terms.mu {
                value ^= u64::from((mu[m / 8] >> (m % 8)) & 1);
            }
            if let Some(wire) = terms.wire {
                let word = wire / width;
                let c = u32::try_from(coeffs[word / RING_DEGREE][word % RING_DEGREE]).unwrap();
                value ^= u64::from((c >> (wire % width)) & 1);
            }
            block_state[bit / LANE_BITS] |= value << (bit % LANE_BITS);
        }
        absorbed.push(block_state);
        for (st, &word) in state.iter_mut().zip(&block_state) {
            *st ^= word;
        }
        state = chain::reference::permute(&state);
    }
    let seed = state[..chain.seed_lanes()]
        .iter()
        .flat_map(|lane| lane.to_le_bytes())
        .collect();
    (absorbed, seed)
}

type ChallengeCase = (&'static str, [u8; MU_BYTES], Vec<[i32; RING_DEGREE]>);

fn edge_and_random_cases(set: ParameterSet, layout: SourceLayout) -> Vec<ChallengeCase> {
    let p = set.params();
    let max_coeff = i32::try_from(p.high_bits_modulus()).unwrap() - 1;
    let k = p.k();
    let mut cases: Vec<ChallengeCase> = vec![
        ("all-zero", [0u8; MU_BYTES], vec![[0i32; RING_DEGREE]; k]),
        (
            "all-max",
            [0xffu8; MU_BYTES],
            vec![[max_coeff; RING_DEGREE]; k],
        ),
        (
            "alternating",
            std::array::from_fn(|i| if i.is_multiple_of(2) { 0xaa } else { 0x55 }),
            (0..k)
                .map(|poly| {
                    std::array::from_fn(|c| {
                        if (poly + c).is_multiple_of(2) {
                            max_coeff
                        } else {
                            0
                        }
                    })
                })
                .collect(),
        ),
    ];
    let seam_word = BLOCK0_W1_BITS / layout.w1_bits_per_word();
    for (label, word) in [
        ("first-coeff", 0),
        ("block0-last-coeff", seam_word - 1),
        ("block1-first-coeff", seam_word),
        ("last-coeff", k * RING_DEGREE - 1),
    ] {
        let mut coeffs = vec![[0i32; RING_DEGREE]; k];
        coeffs[word / RING_DEGREE][word % RING_DEGREE] = max_coeff;
        cases.push((label, [0u8; MU_BYTES], coeffs));
    }
    let mut prng = 0x52_u64 ^ (u64::try_from(k).unwrap() << 16);
    for _ in 0..8 {
        let mu: [u8; MU_BYTES] = std::array::from_fn(|_| splitmix(&mut prng) as u8);
        let coeffs: Vec<[i32; RING_DEGREE]> = (0..k)
            .map(|_| {
                std::array::from_fn(|_| {
                    i32::try_from(splitmix(&mut prng) % u64::from(p.high_bits_modulus())).unwrap()
                })
            })
            .collect();
        cases.push(("random", mu, coeffs));
    }
    cases
}

#[test]
fn padding_lane_constants_match_fips_202_bytes() {
    fn fips202_shake_pad_block(remainder_bytes: usize) -> [u8; RATE_BYTES] {
        assert!(remainder_bytes < RATE_BYTES);
        let mut bits = [0u8; RATE_BITS];
        let start = remainder_bytes * BITS_PER_BYTE;
        for slot in &mut bits[start..start + FIPS_DOMAIN_PREFIX_BITS] {
            *slot = 1;
        }
        bits[RATE_BITS - 1] = 1;
        let mut bytes = [0u8; RATE_BYTES];
        for (byte_idx, out) in bytes.iter_mut().enumerate() {
            for bit in 0..BITS_PER_BYTE {
                *out |= bits[byte_idx * BITS_PER_BYTE + bit] << bit;
            }
        }
        bytes
    }

    let empty_rem = fips202_shake_pad_block(0);
    assert_eq!(empty_rem[0], 0x1F);
    assert_eq!(empty_rem[RATE_BYTES - 1], 0x80);
    assert_eq!(SHAKE_DOMAIN_LANE.to_le_bytes(), empty_rem[0..LANE_BYTES]);
    assert_eq!(
        SHAKE_FINAL_PAD_LANE.to_le_bytes(),
        empty_rem[RATE_BYTES - LANE_BYTES..RATE_BYTES]
    );

    let shared_lane = fips202_shake_pad_block(128);
    assert_eq!(shared_lane[128..RATE_BYTES], [0x1F, 0, 0, 0, 0, 0, 0, 0x80]);
    assert_eq!(
        (SHAKE_DOMAIN_LANE | SHAKE_FINAL_PAD_LANE).to_le_bytes(),
        shared_lane[128..RATE_BYTES]
    );

    let single_byte = fips202_shake_pad_block(RATE_BYTES - 1);
    assert_eq!(single_byte[RATE_BYTES - 1], 0x9F);
    for remainder in 0..RATE_BYTES {
        let padded = pad_shake256(&vec![0; remainder]);
        assert_eq!(padded.as_slice(), &fips202_shake_pad_block(remainder));
    }
}

#[test]
fn absorb_lanes_match_message_and_padding_for_all_sets() {
    for (set, blocks, domain_byte) in [
        (ParameterSet::MlDsa44, 7, 16),
        (ParameterSet::MlDsa65, 7, 16),
        (ParameterSet::MlDsa87, 9, 0),
    ] {
        let name = set.name();
        let layout = layout_for_set(set);
        assert_eq!(layout.chain().hash_blocks(), blocks, "{name}");
        assert_eq!(
            MU_BYTES + layout.w1_encoded_bytes(),
            (blocks - 1) * RATE_BYTES + domain_byte,
            "{name}"
        );
        let domain_lane = domain_byte / LANE_BYTES;
        for block in 0..blocks {
            for lane in 0..STATE_LANES {
                let global = block * RATE_LANES + lane;
                let mut padding = 0u64;
                for bit in 0..LANE_BITS {
                    let terms = layout.block_map(block, lane * LANE_BITS + bit);
                    let offset = global * LANE_BITS + bit;
                    if lane >= RATE_LANES {
                        assert!(terms.is_empty());
                    } else if global < 8 {
                        assert_eq!(terms.mu, Some(offset));
                    } else if block + 1 < blocks || lane < domain_lane {
                        assert_eq!(terms.wire, Some(offset - MU_BITS));
                    } else {
                        assert_eq!((terms.mu, terms.wire), (None, None));
                    }
                    padding |= u64::from(terms.constant) << bit;
                }
                let expected = if block + 1 == blocks && lane == domain_lane {
                    SHAKE_DOMAIN_LANE
                } else if block + 1 == blocks && lane == RATE_LANES - 1 {
                    SHAKE_FINAL_PAD_LANE
                } else {
                    0
                };
                assert_eq!(padding, expected, "{name} block {block} lane {lane}");
            }
        }
    }
}

#[test]
fn shared_final_lane_contains_both_padding_bytes() {
    let compact = SourceLayout::new(1, 64, 8, 1, 32);
    assert_eq!(MU_BYTES + compact.w1_encoded_bytes(), 128);
    assert_eq!(compact.chain().hash_blocks(), 1);
    for bit in 0..STATE_BITS {
        assert_eq!(
            compact.block_map(0, bit),
            independent_block_map(1, 512, 0, bit)
        );
    }
}

#[test]
fn squeeze_schedule_matches_fips_204_seed_lengths_and_native_digest() {
    for (set, fips_seed_bytes) in [
        (ParameterSet::MlDsa44, 32usize),
        (ParameterSet::MlDsa65, 48),
        (ParameterSet::MlDsa87, 64),
    ] {
        let name = set.name();
        let p = set.params();
        let layout = layout_for_set(set);
        let chain = layout.chain();
        let fips_seed_lanes = fips_seed_bytes / LANE_BYTES;
        assert!(fips_seed_bytes < RATE_BYTES, "{name}");
        assert_eq!(
            layout.seed_bits(),
            fips_seed_bytes * BITS_PER_BYTE,
            "{name}"
        );
        assert_eq!(chain.seed_lanes(), fips_seed_lanes, "{name}");
        assert_eq!(
            chain.hash_blocks(),
            ((MU_BYTES + p.w1_encode_bytes()) * BITS_PER_BYTE + FIPS_MIN_PAD_BITS)
                .div_ceil(RATE_BITS),
            "{name}"
        );
        let output = chain.hash_pieces() - 1;
        assert_eq!(chain.committed_top_lanes(output), fips_seed_lanes, "{name}");

        let mu = [0x42_u8; MU_BYTES];
        let coeffs = vec![[1_i32; RING_DEGREE]; p.k()];
        let (absorbed, squeezed) = run_schedule(layout, &mu, &coeffs);
        assert_eq!(absorbed.len(), chain.hash_blocks(), "{name}");
        let native = dovetail_mldsa::public::w1_challenge(set, &mu, &coeffs).unwrap();
        assert_eq!(native.len(), fips_seed_bytes, "{name}");
        assert_eq!(squeezed, native, "{name}");
    }
}

fn independent_block_map(
    blocks: usize,
    w1_bits: usize,
    blk: usize,
    bit: usize,
) -> layout::InputTerms {
    let mut expected = layout::InputTerms::default();
    if bit >= RATE_BITS {
        return expected;
    }
    let msg_bits = MU_BITS + w1_bits;
    let global = blk * RATE_BITS + bit;
    if global < MU_BITS {
        expected.mu = Some(global);
    } else if global < msg_bits {
        expected.wire = Some(global - MU_BITS);
    } else if (msg_bits..msg_bits + FIPS_DOMAIN_PREFIX_BITS).contains(&global)
        || global == blocks * RATE_BITS - 1
    {
        expected.constant = true;
    }
    expected
}

#[test]
fn lane_bit_maps_every_w1_coefficient_and_matches_block_map_for_all_sets() {
    for (set, expected_pad) in [
        (ParameterSet::MlDsa44, [6656, 6657, 6658, 6659, 6660, 7615]),
        (ParameterSet::MlDsa65, [6656, 6657, 6658, 6659, 6660, 7615]),
        (ParameterSet::MlDsa87, [8704, 8705, 8706, 8707, 8708, 9791]),
    ] {
        let name = set.name();
        let p = set.params();
        let w1_bits_per_word = usize::try_from(p.w1_bits()).unwrap();
        let layouts = [layout_for(set, 1), layout_for(set, 2)];
        let (mut mus, mut w1s, mut pads) = (Vec::new(), Vec::new(), Vec::new());
        let blocks = layouts[0].chain().hash_blocks();
        let w1_bits = p.w1_encode_bytes() * BITS_PER_BYTE;
        for blk in 0..blocks {
            for bit in 0..STATE_BITS {
                let expected = independent_block_map(blocks, w1_bits, blk, bit);
                for layout in layouts {
                    assert_eq!(
                        layout.block_map(blk, bit),
                        expected,
                        "{name} blocks={} block {blk} bit {bit}",
                        layout.chain().sampler_blocks()
                    );
                }
                if set == ParameterSet::MlDsa44 {
                    assert_eq!(
                        layout::block_map(blk, bit),
                        expected,
                        "44 block {blk} bit {bit}"
                    );
                }
                if let Some(m) = expected.mu {
                    mus.push(m);
                }
                if let Some(wire) = expected.wire {
                    w1s.push(wire);
                }
                if expected.constant {
                    pads.push(blk * RATE_BITS + bit);
                }
            }
        }
        assert!(mus.iter().copied().eq(0..MU_BITS), "{name}");
        assert_eq!(w1s.len(), w1_bits, "{name}");
        for poly in 0..p.k() {
            for coeff in 0..RING_DEGREE {
                let word = poly * RING_DEGREE + coeff;
                for bit in 0..w1_bits_per_word {
                    let flat = word * w1_bits_per_word + bit;
                    assert_eq!(
                        w1s[flat],
                        layouts[0].w1_bit_offset(word, bit),
                        "{name} bit {flat}"
                    );
                }
            }
        }
        assert_eq!(pads, expected_pad, "{name}");
    }
}

#[test]
fn schedule_matches_direct_shake256_and_native_challenge_hash_on_edge_and_random_inputs() {
    let mut expected_pad_only_block = [0_u64; STATE_LANES];
    expected_pad_only_block[0] = SHAKE_DOMAIN_LANE;
    expected_pad_only_block[RATE_LANES - 1] = SHAKE_FINAL_PAD_LANE;

    for set in ParameterSet::ALL {
        let name = set.name();
        let p = set.params();
        let layout = layout_for_set(set);
        for (label, mu, coeffs) in edge_and_random_cases(set, layout) {
            let (absorbed, seed_from_schedule) = run_schedule(layout, &mu, &coeffs);
            if set == ParameterSet::MlDsa87 {
                assert_eq!(
                    absorbed[8], expected_pad_only_block,
                    "{name} {label} ninth block"
                );
            }

            let w1_encoded = encode_w1_independent(layout.w1_bits_per_word(), &coeffs);
            assert_eq!(w1_encoded.len(), p.w1_encode_bytes(), "{name} {label}");
            let mut message = Vec::with_capacity(MU_BYTES + w1_encoded.len());
            message.extend_from_slice(&mu);
            message.extend_from_slice(&w1_encoded);
            let seed_direct = shake256(&message, p.c_tilde_bytes());
            let seed_native = dovetail_mldsa::public::w1_challenge(set, &mu, &coeffs).unwrap();

            assert_eq!(
                seed_from_schedule.len(),
                p.c_tilde_bytes(),
                "{name} {label}"
            );
            assert_eq!(seed_from_schedule, seed_direct, "{name} {label} vs direct");
            assert_eq!(seed_from_schedule, seed_native, "{name} {label} vs native");
        }
    }
}

#[test]
fn challenge_dimensions_match_native_for_both_sampler_block_counts() {
    for set in ParameterSet::ALL {
        let p = set.params();
        for sampler_blocks in [1, 2] {
            let layout = layout_for(set, sampler_blocks);
            let chain = layout.chain();
            assert_eq!(layout.k(), p.k());
            assert_eq!(layout.ring_degree(), RING_DEGREE);
            assert_eq!(
                layout.w1_bits_per_word(),
                usize::try_from(p.w1_bits()).unwrap()
            );
            assert_eq!(layout.w1_encoded_bytes(), p.w1_encode_bytes());
            assert_eq!(chain.sampler_blocks(), sampler_blocks);
            assert_eq!(chain.seed_lanes() * LANE_BYTES, p.c_tilde_bytes());
            assert_eq!(
                chain.hash_blocks(),
                (MU_BYTES + p.w1_encode_bytes()) / RATE_BYTES + 1
            );
        }
    }
}

#[test]
fn max_lane_aligned_seed_below_rate_keeps_sampler_padding_in_rate() {
    let src = SourceLayout::new(4, 256, 6, 1, RATE_BYTES - LANE_BYTES);
    assert_eq!(src.seed_bits(), 128 * BITS_PER_BYTE);
    assert_eq!(src.chain().seed_lanes(), RATE_LANES - 1);
    for bit in 0..STATE_BITS {
        let terms = src.sampler_input_map(bit);
        if bit < 128 * BITS_PER_BYTE {
            assert_eq!(terms.wire, Some(src.seed_offset() + bit));
            assert!(!terms.constant);
        } else if bit < RATE_BITS {
            let expected =
                (1024..1024 + FIPS_DOMAIN_PREFIX_BITS).contains(&bit) || bit == RATE_BITS - 1;
            assert_eq!(terms.wire, None);
            assert_eq!(terms.constant, expected, "rate bit {bit}");
        } else {
            assert_eq!(terms.wire, None);
            assert!(!terms.constant, "capacity bit {bit}");
        }
    }
}
