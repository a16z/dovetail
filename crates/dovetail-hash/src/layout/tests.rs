use super::*;
use crate::reference::{layout_for, layout_for_set, pad_shake256, splitmix};
use dovetail_mldsa::params::{ParameterSet, RING_DEGREE};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceRole {
    W1 { word: usize, bit: usize },
    FinalStream { bit: usize },
    Seed { bit: usize },
    Cut { cut: usize, bit: usize },
    SamplerCut { cut: usize, bit: usize },
    Unused,
}

impl SourceRole {
    fn is_live(self) -> bool {
        !matches!(self, Self::Unused)
    }
}

impl SourceLayout {
    fn live_ranges(self) -> [(usize, usize); 1] {
        [(0, self.useful_bits())]
    }

    fn unused_ranges(self) -> [(usize, usize); 1] {
        [(self.useful_bits(), self.bits())]
    }

    fn role(self, bit: usize) -> SourceRole {
        assert!(bit < self.bits(), "source coordinate out of range");
        if bit < self.w1_bits {
            SourceRole::W1 {
                word: bit / self.w1_bits_per_word,
                bit: bit % self.w1_bits_per_word,
            }
        } else if bit < self.seed_offset() {
            SourceRole::FinalStream {
                bit: bit - self.final_stream_offset(),
            }
        } else if bit < self.cut_offset() {
            SourceRole::Seed {
                bit: bit - self.seed_offset(),
            }
        } else if bit < self.sampler_cut_offset() {
            let offset = bit - self.cut_offset();
            SourceRole::Cut {
                cut: offset / STATE_BITS,
                bit: offset % STATE_BITS,
            }
        } else if bit < self.useful_bits() {
            let offset = bit - self.sampler_cut_offset();
            SourceRole::SamplerCut {
                cut: offset / STATE_BITS,
                bit: offset % STATE_BITS,
            }
        } else {
            SourceRole::Unused
        }
    }

    fn bottom_cut_binding(self, piece_slot: usize) -> Option<(usize, usize)> {
        match self.chain.piece_bottom(piece_slot) {
            Some(chain::PieceBottom::HashCut { cut }) => {
                Some((self.cut_offset() + cut * STATE_BITS, chain::STATE_LANES))
            }
            Some(chain::PieceBottom::SamplerCut { cut }) => {
                Some((self.sampler_cut_start(cut), chain::STATE_LANES))
            }
            Some(chain::PieceBottom::InitialBlock | chain::PieceBottom::SamplerInput) | None => {
                None
            }
        }
    }
}

#[test]
fn constants_are_the_layout_of_fourteen_committed_states() {
    assert_eq!((BITS, WORDS), (32768, 256));
    assert_eq!((W1_BITS, STREAM, SEED, CUT), (6144, 6144, 7232, 7488));
    assert_eq!((CUTS, SAMPLER_CUT), (13, 7488 + 13 * 1600));
    assert_eq!((USEFUL, BITS - USEFUL), (29888, 2880));
    // The live prefix ends on a lane boundary, in the middle of packed word 233.
    assert_eq!((USEFUL / 64, USEFUL % 128), (467, 64));
}

#[test]
fn every_coordinate_has_exactly_one_role() {
    let mut counts = [0usize; 6];
    for bit in 0..BITS {
        let index = match role(bit) {
            Role::W1 { word, bit: b } => {
                assert!(word < W1_WORDS && b < 6 && word * 6 + b == bit);
                0
            }
            Role::Stream { bit: b } => {
                assert!(b < STREAM_BITS && STREAM + b == bit);
                1
            }
            Role::Seed { bit: b } => {
                assert!(b < SEED_BITS && SEED + b == bit);
                2
            }
            Role::Cut { cut, bit: b } => {
                assert!(cut < CUTS && b < STATE_BITS && CUT + cut * STATE_BITS + b == bit);
                3
            }
            Role::SamplerCut { bit: b } => {
                assert!(b < STATE_BITS && SAMPLER_CUT + b == bit);
                4
            }
            Role::Unused => 5,
        };
        counts[index] += 1;
    }
    assert_eq!(counts, [6144, 1088, 256, 20800, 1600, 2880]);
}

#[test]
fn live_and_unused_ranges_partition_the_record() {
    let (live_start, live_end) = live_ranges()[0];
    let (unused_start, unused_end) = unused_ranges()[0];
    assert_eq!((live_start, unused_end), (0, BITS));
    assert_eq!(live_end, unused_start);
    for bit in 0..BITS {
        assert_eq!(role(bit).is_live(), bit < live_end);
    }
}

/// The seven blocks read every `w1` coordinate and every `mu` bit exactly once, in
/// message order, and the six padding bits; the capacity reads nothing.
#[test]
fn the_blocks_read_the_padded_message_once() {
    let (mut wires, mut mus, mut constants) = (Vec::new(), Vec::new(), Vec::new());
    let mut held = [0usize; PERMUTATIONS - 1];
    for (k, held) in held.iter_mut().enumerate() {
        for bit in 0..STATE_BITS {
            let terms = block_map(k, bit);
            if bit >= RATE_BITS {
                assert!(terms.is_empty());
            }
            *held += usize::from(terms.wire.is_some());
            wires.extend(terms.wire);
            mus.extend(terms.mu);
            if terms.constant {
                constants.push(k * RATE_BITS + bit);
            }
        }
    }
    assert!(wires.iter().copied().eq(0..W1_BITS));
    assert!(mus.iter().copied().eq(0..MU_BITS));
    assert_eq!(constants, [6656, 6657, 6658, 6659, 6660, 7615]);
    assert_eq!(held, [576, 1088, 1088, 1088, 1088, 1088, 128]);
}

#[test]
fn the_sampler_input_reads_the_seed_and_its_padding() {
    for bit in 0..STATE_BITS {
        let terms = sampler_input_map(bit);
        assert_eq!(terms.wire, (bit < SEED_BITS).then_some(SEED + bit));
        assert_eq!(terms.constant, (256..261).contains(&bit) || bit == 1087);
        assert_eq!(terms.mu, None);
    }
}

#[test]
fn content_view_reindexes_w1_and_the_squeeze_block() {
    let mut seen = 0usize;
    for bit in 0..CONTENT_BITS {
        if let Some(wire) = content_wire(bit) {
            seen += 1;
            if bit % 8 < 6 {
                assert!(matches!(role(wire), Role::W1 { .. }));
            } else {
                assert!(matches!(role(wire), Role::Stream { .. }));
            }
        }
    }
    // 6144 w1 bits plus the 1088 carried sampler positions.
    assert_eq!(seen, W1_BITS + 1088);
}

#[test]
fn mldsa44_layout_constants_are_pinned() {
    let params = ParameterSet::MlDsa44.params();
    assert_eq!(W1_WORDS, 1024);
    assert_eq!(W1_WORDS, w1_words(params.k(), RING_DEGREE));
    assert_eq!(W1_BITS_PER_WORD, 6);
    assert_eq!(W1_BITS, 6144);
    assert_eq!(W1_BITS, w1_bits(W1_WORDS, params.w1_bits() as usize));
    assert_eq!(W1_ENCODED_BYTES, 768);
    assert_eq!(PERMUTATIONS, 8);
    assert_eq!(STREAM_BITS, 1088);
    assert_eq!(SEED_BITS, 256);
    assert_eq!(CUTS, 13);
}

#[test]
fn rate_lanes_matches_rate_bits_and_shake256_rate() {
    // SHAKE-256 rate is 1600 - 2 * 256 = 1,088 bits = 136 bytes = 17 lanes.
    assert_eq!(chain::RATE_LANES * 64, RATE_BITS);
    assert_eq!(chain::RATE_LANES, RATE_BITS / 64);
    assert_eq!(chain::RATE_LANES * 8, 136);
}

#[test]
#[should_panic(expected = "challenge seed byte length must be a multiple of 8")]
fn seed_lanes_rejects_non_lane_aligned_length() {
    let _ = seed_lanes(33);
}

#[test]
fn parameter_set_counts_match_fips_204_and_sponge_derivations() {
    for case in EXPECTED_SOURCE_LAYOUTS {
        let name = case.set.name();
        let params = case.set.params();
        let words = w1_words(params.k(), RING_DEGREE);
        let bits_per_word = params.w1_bits() as usize;
        let encoded_bytes = params.w1_encode_bytes();
        let sampler_blocks = case.set.challenge_blocks();
        let c_tilde_bytes = params.c_tilde_bytes();
        let chain = chain_params(encoded_bytes, sampler_blocks, c_tilde_bytes);

        assert_eq!(words, case.w1_words, "{name}");
        assert_eq!(bits_per_word, case.w1_bits_per_word, "{name}");
        assert_eq!(w1_bits(words, bits_per_word), case.w1_bits, "{name}");
        assert_eq!(encoded_bytes, case.w1_encoded_bytes, "{name}");
        assert_eq!(
            challenge_message_bytes(encoded_bytes),
            case.challenge_message_bytes,
            "{name}"
        );
        assert_eq!(
            challenge_hash_blocks(encoded_bytes),
            case.challenge_hash_blocks,
            "{name}"
        );
        assert_eq!(sampler_blocks, case.sampler_blocks, "{name}");
        assert_eq!(chain.permutations(), case.permutations, "{name}");
        assert_eq!(chain.seed_lanes(), case.seed_lanes, "{name}");
        assert_eq!(seed_lanes(c_tilde_bytes), case.seed_lanes, "{name}");
        assert_eq!(seed_bits(c_tilde_bytes), case.seed_bits, "{name}");
        assert_eq!(chain.boundaries(), case.boundaries, "{name}");
    }
}

#[test]
fn block_map_for_covers_all_three_sets_and_mldsa87_full_padding_block() {
    type Case = (ParameterSet, usize, usize, [usize; 6], &'static [usize]);
    let cases: [Case; 3] = [
        (
            ParameterSet::MlDsa44,
            7,
            6144,
            [6656, 6657, 6658, 6659, 6660, 7615],
            &[576, 1088, 1088, 1088, 1088, 1088, 128],
        ),
        (
            ParameterSet::MlDsa65,
            7,
            6144,
            [6656, 6657, 6658, 6659, 6660, 7615],
            &[576, 1088, 1088, 1088, 1088, 1088, 128],
        ),
        (
            ParameterSet::MlDsa87,
            9,
            8192,
            [8704, 8705, 8706, 8707, 8708, 9791],
            &[576, 1088, 1088, 1088, 1088, 1088, 1088, 1088, 0],
        ),
    ];
    for (set, expected_blocks, expected_w1_bits, expected_pad, expected_held) in cases {
        let encoded_bytes = set.params().w1_encode_bytes();
        let blocks = challenge_hash_blocks(encoded_bytes);
        let message_bits = challenge_message_bits(encoded_bytes);
        let pad_end = message_bits + SHAKE_PAD_PREFIX_BITS;
        let last_pad = challenge_last_pad_bit(encoded_bytes);
        assert_eq!(blocks, expected_blocks, "{}", set.name());
        let (mut wires, mut mus, mut constants) = (Vec::new(), Vec::new(), Vec::new());
        let mut held = vec![0usize; expected_blocks];
        for (k, held_k) in held.iter_mut().enumerate() {
            for bit in 0..STATE_BITS {
                let terms = block_map_for(blocks, message_bits, pad_end, last_pad, k, bit);
                if bit >= RATE_BITS {
                    assert!(terms.is_empty(), "{} block {k} bit {bit}", set.name());
                }
                *held_k += usize::from(terms.wire.is_some());
                wires.extend(terms.wire);
                mus.extend(terms.mu);
                if terms.constant {
                    constants.push(k * RATE_BITS + bit);
                }
            }
        }
        assert!(
            wires.iter().copied().eq(0..expected_w1_bits),
            "{}",
            set.name()
        );
        assert!(mus.iter().copied().eq(0..MU_BITS), "{}", set.name());
        assert_eq!(constants, expected_pad, "{}", set.name());
        assert_eq!(held, expected_held, "{}", set.name());
    }
}

#[test]
fn sampler_input_map_at_offset_zero_checks_seed_width_and_padding() {
    for (set, expected_seed_bits) in [
        (ParameterSet::MlDsa44, 256),
        (ParameterSet::MlDsa65, 384),
        (ParameterSet::MlDsa87, 512),
    ] {
        let label = set.name();
        let seed = seed_bits(set.params().c_tilde_bytes());
        assert_eq!(seed, expected_seed_bits, "{label}");
        let pad_end = seed + SHAKE_PAD_PREFIX_BITS;
        for bit in 0..STATE_BITS {
            let terms = sampler_input_map_for(seed, 0, pad_end, SAMPLER_LAST_PAD_BIT, bit);
            assert_eq!(
                terms.wire,
                (bit < expected_seed_bits).then_some(bit),
                "{label} bit {bit}"
            );
            assert_eq!(
                terms.constant,
                (expected_seed_bits..expected_seed_bits + 5).contains(&bit) || bit == 1087,
                "{label} bit {bit}"
            );
            assert_eq!(terms.mu, None, "{label} bit {bit}");
        }
    }
}

#[test]
fn mldsa44_maps_match_parameterized_forms_on_full_domain() {
    let params = ParameterSet::MlDsa44.params();
    let encoded_bytes = params.w1_encode_bytes();
    let blocks = challenge_hash_blocks(encoded_bytes);
    let message_bits = challenge_message_bits(encoded_bytes);
    let pad_end = message_bits + SHAKE_PAD_PREFIX_BITS;
    let last_pad = challenge_last_pad_bit(encoded_bytes);
    assert_eq!(blocks, PERMUTATIONS - 1);
    for k in 0..blocks {
        for bit in 0..STATE_BITS {
            assert_eq!(
                block_map(k, bit),
                block_map_for(blocks, message_bits, pad_end, last_pad, k, bit),
                "block {k} bit {bit}"
            );
        }
    }
    let seed = seed_bits(params.c_tilde_bytes());
    let sampler_pad_end = seed + SHAKE_PAD_PREFIX_BITS;
    for bit in 0..STATE_BITS {
        assert_eq!(
            sampler_input_map(bit),
            sampler_input_map_for(seed, SEED, sampler_pad_end, SAMPLER_LAST_PAD_BIT, bit),
            "sampler bit {bit}"
        );
    }
}

struct ChallengeHashCase {
    set: ParameterSet,
    k_polys: usize,
    w1_bytes: usize,
    message_bytes: usize,
    blocks: usize,
    digest_bytes: usize,
    prng_seed: u64,
}

const CHALLENGE_HASH_CASES: [ChallengeHashCase; 2] = [
    ChallengeHashCase {
        set: ParameterSet::MlDsa65,
        k_polys: 6,
        w1_bytes: 768,
        message_bytes: 832,
        blocks: 7,
        digest_bytes: 48,
        prng_seed: 0x65,
    },
    ChallengeHashCase {
        set: ParameterSet::MlDsa87,
        k_polys: 8,
        w1_bytes: 1024,
        message_bytes: 1088,
        blocks: 9,
        digest_bytes: 64,
        prng_seed: 0x87,
    },
];

fn unpack_w1_4bit(k: usize, encoded: &[u8]) -> Vec<[i32; RING_DEGREE]> {
    assert_eq!(encoded.len(), k * (RING_DEGREE / 2));
    encoded
        .as_chunks::<{ RING_DEGREE / 2 }>()
        .0
        .iter()
        .map(|poly_bytes| {
            let mut coeffs = [0_i32; RING_DEGREE];
            for (j, &byte) in poly_bytes.iter().enumerate() {
                coeffs[2 * j] = i32::from(byte & 0x0f);
                coeffs[2 * j + 1] = i32::from(byte >> 4);
            }
            coeffs
        })
        .collect()
}

fn layout_challenge_block(
    encoded_bytes: usize,
    k: usize,
    mu: &[u8; MU_BYTES],
    w1_bytes: &[u8],
) -> [u64; 25] {
    let blocks = challenge_hash_blocks(encoded_bytes);
    let message_bits = challenge_message_bits(encoded_bytes);
    let pad_end = message_bits + SHAKE_PAD_PREFIX_BITS;
    let last_pad = challenge_last_pad_bit(encoded_bytes);
    let mut block = [0_u64; 25];
    for bit in 0..STATE_BITS {
        let terms = block_map_for(blocks, message_bits, pad_end, last_pad, k, bit);
        let mut val = u8::from(terms.constant);
        if let Some(m) = terms.mu {
            val ^= (mu[m / 8] >> (m % 8)) & 1;
        }
        if let Some(w) = terms.wire {
            val ^= (w1_bytes[w / 8] >> (w % 8)) & 1;
        }
        block[bit / 64] ^= u64::from(val) << (bit % 64);
    }
    block
}

#[test]
fn block_map_for_matches_shake256_challenge_hash_for_mldsa65_and_mldsa87() {
    const RATE_BYTES: usize = 136;
    let mut full_pad_block = [0_u8; RATE_BYTES];
    full_pad_block[0] = 0x1f;
    full_pad_block[RATE_BYTES - 1] = 0x80;

    for case in CHALLENGE_HASH_CASES {
        let name = case.set.name();
        let params = case.set.params();
        let mut prng = case.prng_seed;
        let mu: [u8; MU_BYTES] = std::array::from_fn(|_| splitmix(&mut prng) as u8);
        let w1_bytes: Vec<u8> = (0..case.w1_bytes)
            .map(|_| splitmix(&mut prng) as u8)
            .collect();
        let mut message = Vec::with_capacity(case.message_bytes);
        message.extend_from_slice(&mu);
        message.extend_from_slice(&w1_bytes);
        assert_eq!(message.len(), case.message_bytes, "{name}");

        let expected_padded = pad_shake256(&message);
        assert_eq!(expected_padded.len(), case.blocks * RATE_BYTES, "{name}");

        let encoded_bytes = params.w1_encode_bytes();
        assert_eq!(encoded_bytes, case.w1_bytes, "{name}");
        let blocks = challenge_hash_blocks(encoded_bytes);
        assert_eq!(blocks, case.blocks, "{name}");
        if case.set == ParameterSet::MlDsa87 {
            assert_eq!(message.len(), 8 * RATE_BYTES, "ML-DSA-87 is rate-aligned");
            assert_eq!(blocks, 9, "ML-DSA-87 adds one full padding block");
            assert_eq!(
                &expected_padded[8 * RATE_BYTES..],
                full_pad_block.as_slice()
            );
        }

        let mut state = [0_u64; 25];
        for k in 0..blocks {
            let block = layout_challenge_block(encoded_bytes, k, &mu, &w1_bytes);
            assert_eq!(
                &block[17..],
                [0_u64; 8].as_slice(),
                "{name} block {k} capacity"
            );
            let block_bytes: Vec<u8> = block[..17]
                .iter()
                .flat_map(|lane| lane.to_le_bytes())
                .collect();
            assert_eq!(
                block_bytes.as_slice(),
                &expected_padded[k * RATE_BYTES..(k + 1) * RATE_BYTES],
                "{name} block {k}"
            );
            if case.set == ParameterSet::MlDsa87 && k == 8 {
                assert_eq!(block_bytes.as_slice(), full_pad_block.as_slice());
            }
            for (lane, &word) in state.iter_mut().zip(&block) {
                *lane ^= word;
            }
            state = chain::reference::permute(&state);
        }

        let squeezed: Vec<u8> = state
            .iter()
            .flat_map(|lane| lane.to_le_bytes())
            .take(case.digest_bytes)
            .collect();
        let coeffs = unpack_w1_4bit(case.k_polys, &w1_bytes);
        let reference = dovetail_mldsa::public::w1_challenge(case.set, &mu, &coeffs).unwrap();
        assert_eq!(reference.len(), case.digest_bytes, "{name}");
        assert_eq!(squeezed, reference, "{name}");
    }
}

struct ExpectedSourceLayout {
    set: ParameterSet,
    w1_words: usize,
    w1_bits_per_word: usize,
    w1_bits: usize,
    w1_encoded_bytes: usize,
    challenge_message_bytes: usize,
    challenge_hash_blocks: usize,
    sampler_blocks: usize,
    seed_lanes: usize,
    boundaries: usize,
    permutations: usize,
    stream_offset: usize,
    final_stream_bits: usize,
    stream_bits: usize,
    seed_offset: usize,
    seed_bits: usize,
    cut_offset: usize,
    cuts: usize,
    sampler_cut_offset: usize,
    sampler_cuts: usize,
    useful_bits: usize,
    log_bits: usize,
    bits: usize,
    words: usize,
    unused_bits: usize,
    max_claims: usize,
}

const EXPECTED_SOURCE_LAYOUTS: [ExpectedSourceLayout; 3] = [
    ExpectedSourceLayout {
        set: ParameterSet::MlDsa44,
        w1_words: 1024,
        w1_bits_per_word: 6,
        w1_bits: 6144,
        w1_encoded_bytes: 768,
        challenge_message_bytes: 832,
        challenge_hash_blocks: 7,
        sampler_blocks: 1,
        seed_lanes: 4,
        boundaries: 6,
        permutations: 8,
        stream_offset: 6144,
        final_stream_bits: 1088,
        stream_bits: 1088,
        seed_offset: 7232,
        seed_bits: 256,
        cut_offset: 7488,
        cuts: 13,
        sampler_cut_offset: 28288,
        sampler_cuts: 1,
        useful_bits: 29888,
        log_bits: 15,
        bits: 32768,
        words: 256,
        unused_bits: 2880,
        max_claims: 8,
    },
    ExpectedSourceLayout {
        set: ParameterSet::MlDsa65,
        w1_words: 1536,
        w1_bits_per_word: 4,
        w1_bits: 6144,
        w1_encoded_bytes: 768,
        challenge_message_bytes: 832,
        challenge_hash_blocks: 7,
        sampler_blocks: 2,
        seed_lanes: 6,
        boundaries: 6,
        permutations: 9,
        stream_offset: 6144,
        final_stream_bits: 1088,
        stream_bits: 2176,
        seed_offset: 7232,
        seed_bits: 384,
        cut_offset: 7616,
        cuts: 13,
        sampler_cut_offset: 28416,
        sampler_cuts: 3,
        useful_bits: 33216,
        log_bits: 16,
        bits: 65536,
        words: 512,
        unused_bits: 32320,
        max_claims: 8,
    },
    ExpectedSourceLayout {
        set: ParameterSet::MlDsa87,
        w1_words: 2048,
        w1_bits_per_word: 4,
        w1_bits: 8192,
        w1_encoded_bytes: 1024,
        challenge_message_bytes: 1088,
        challenge_hash_blocks: 9,
        sampler_blocks: 2,
        seed_lanes: 8,
        boundaries: 8,
        permutations: 11,
        stream_offset: 8192,
        final_stream_bits: 1088,
        stream_bits: 2176,
        seed_offset: 9280,
        seed_bits: 512,
        cut_offset: 9792,
        cuts: 17,
        sampler_cut_offset: 36992,
        sampler_cuts: 3,
        useful_bits: 41792,
        log_bits: 16,
        bits: 65536,
        words: 512,
        unused_bits: 23744,
        max_claims: 10,
    },
];

#[test]
fn source_layout_counts_and_offsets_match_independent_derivation_for_all_sets() {
    assert_eq!(ParameterSet::ALL.len(), EXPECTED_SOURCE_LAYOUTS.len());
    for case in EXPECTED_SOURCE_LAYOUTS {
        let name = case.set.name();
        let p = case.set.params();
        let layout = layout_for_set(case.set);

        // Independent derivation from FIPS 204 parameters and SHAKE-256 rate 136 bytes.
        let indep_w1_words = p.k() * RING_DEGREE;
        let indep_w1_bits = indep_w1_words * usize::try_from(p.w1_bits()).unwrap();
        let indep_encoded = indep_w1_bits / 8;
        let indep_hash_blocks = (64 + indep_encoded) / 136 + 1;
        let indep_sampler_blocks = case.set.challenge_blocks();
        let indep_cuts = 2 * indep_hash_blocks - 1;
        let indep_sampler_cuts = 2 * indep_sampler_blocks - 1;
        let indep_useful = indep_w1_bits
            + 1088
            + 8 * p.c_tilde_bytes()
            + 1600 * indep_cuts
            + 1600 * indep_sampler_cuts;
        let mut indep_log = 0usize;
        while (1usize << indep_log) < indep_useful {
            indep_log += 1;
        }
        assert_eq!(indep_useful, case.useful_bits, "{name}");
        assert_eq!(indep_log, case.log_bits, "{name}");

        assert_eq!(layout.w1_words(), case.w1_words, "{name}");
        assert_eq!(layout.w1_bits_per_word(), case.w1_bits_per_word, "{name}");
        assert_eq!(layout.w1_bits(), case.w1_bits, "{name}");
        assert_eq!(layout.w1_encoded_bytes(), case.w1_encoded_bytes, "{name}");
        assert_eq!(layout.permutations(), case.permutations, "{name}");
        assert_eq!(layout.final_stream_offset(), case.stream_offset, "{name}");
        assert_eq!(layout.final_stream_bits(), case.final_stream_bits, "{name}");
        assert_eq!(layout.stream_bits(), case.stream_bits, "{name}");
        assert_eq!(layout.seed_offset(), case.seed_offset, "{name}");
        assert_eq!(layout.seed_bits(), case.seed_bits, "{name}");
        assert_eq!(layout.cut_offset(), case.cut_offset, "{name}");
        assert_eq!(layout.cuts(), case.cuts, "{name}");
        assert_eq!(
            layout.sampler_cut_offset(),
            case.sampler_cut_offset,
            "{name}"
        );
        assert_eq!(layout.sampler_cuts(), case.sampler_cuts, "{name}");
        assert_eq!(layout.useful_bits(), case.useful_bits, "{name}");
        assert_eq!(layout.log_bits(), case.log_bits, "{name}");
        assert_eq!(layout.bits(), case.bits, "{name}");
        assert_eq!(layout.words(), case.words, "{name}");
        assert_eq!(layout.unused_bits(), case.unused_bits, "{name}");
        assert_eq!(layout.max_claims(), case.max_claims, "{name}");

        // Every committed region is lane-aligned and `bits` is word-aligned.
        assert!(
            layout.final_stream_offset().is_multiple_of(LANE_BITS),
            "{name}"
        );
        assert!(layout.seed_offset().is_multiple_of(LANE_BITS), "{name}");
        assert!(layout.cut_offset().is_multiple_of(LANE_BITS), "{name}");
        assert!(
            layout.sampler_cut_offset().is_multiple_of(LANE_BITS),
            "{name}"
        );
        assert!(layout.useful_bits().is_multiple_of(LANE_BITS), "{name}");
        assert!(layout.bits().is_multiple_of(PACKED_WORD_BITS), "{name}");

        // ML-DSA-65 and ML-DSA-87 both exceed 2^15 live bits and grow to LOG_BITS = 16.
        if case.set == ParameterSet::MlDsa44 {
            assert!(layout.useful_bits() <= (1usize << 15));
            assert_eq!(layout.log_bits(), 15);
        } else {
            assert!(layout.useful_bits() > (1usize << 15), "{name}");
            assert!(layout.useful_bits() <= (1usize << 16), "{name}");
            assert_eq!(layout.log_bits(), 16, "{name}");
        }
    }
}

#[test]
fn source_layout_role_partitions_every_coordinate_for_all_three_sets() {
    for case in EXPECTED_SOURCE_LAYOUTS {
        let name = case.set.name();
        let layout = layout_for_set(case.set);
        let mut counts = [0usize; 6];
        for bit in 0..layout.bits() {
            let r = layout.role(bit);
            assert_eq!(r.is_live(), bit < layout.useful_bits(), "{name} bit {bit}");
            let index = match r {
                SourceRole::W1 { word, bit: b } => {
                    assert!(word < layout.w1_words() && b < layout.w1_bits_per_word());
                    assert_eq!(word * layout.w1_bits_per_word() + b, bit);
                    0
                }
                SourceRole::FinalStream { bit: b } => {
                    assert!(b < layout.final_stream_bits());
                    assert_eq!(layout.final_stream_offset() + b, bit);
                    1
                }
                SourceRole::Seed { bit: b } => {
                    assert!(b < layout.seed_bits());
                    assert_eq!(layout.seed_offset() + b, bit);
                    2
                }
                SourceRole::Cut { cut, bit: b } => {
                    assert!(cut < layout.cuts() && b < STATE_BITS);
                    assert_eq!(layout.cut_offset() + cut * STATE_BITS + b, bit);
                    3
                }
                SourceRole::SamplerCut { cut, bit: b } => {
                    assert!(cut < layout.sampler_cuts() && b < STATE_BITS);
                    assert_eq!(layout.sampler_cut_start(cut) + b, bit);
                    4
                }
                SourceRole::Unused => {
                    assert!(bit >= layout.useful_bits());
                    5
                }
            };
            counts[index] += 1;
        }
        assert_eq!(
            counts,
            [
                case.w1_bits,
                case.final_stream_bits,
                case.seed_bits,
                case.cuts * STATE_BITS,
                case.sampler_cuts * STATE_BITS,
                case.unused_bits,
            ],
            "{name}"
        );
        assert_eq!(layout.live_ranges(), [(0, case.useful_bits)], "{name}");
        assert_eq!(
            layout.unused_ranges(),
            [(case.useful_bits, case.bits)],
            "{name}"
        );
    }
}

#[test]
fn source_layout_top_bindings_and_squeeze_offsets_cover_all_sets() {
    for case in EXPECTED_SOURCE_LAYOUTS {
        let name = case.set.name();
        let layout = layout_for_set(case.set);
        let mut covered = vec![0usize; layout.bits()];
        let slots = 1usize << layout.chain().piece_vars();
        for piece in 0..slots {
            let held = layout.chain().committed_top_lanes(piece);
            if let Some((base, lanes)) = layout.top_piece_binding(piece) {
                assert_eq!(lanes, held, "{name} piece {piece}");
                for slot in &mut covered[base..base + LANE_BITS * lanes] {
                    *slot += 1;
                }
            } else {
                assert_eq!(held, 0, "{name} inactive piece {piece}");
            }
        }
        assert!(covered[..layout.w1_bits()].iter().all(|&c| c == 0));
        assert!(covered[layout.w1_bits()..layout.useful_bits()]
            .iter()
            .all(|&c| c == 1));
        assert!(covered[layout.useful_bits()..].iter().all(|&c| c == 0));

        let sampler_blocks = layout.chain().sampler_blocks();
        for block in 0..sampler_blocks {
            let start = layout.squeeze_block_offset(block);
            assert!(start.is_multiple_of(LANE_BITS), "{name} squeeze {block}");
            for bit in 0..RATE_BITS {
                let expected = if block + 1 == sampler_blocks {
                    SourceRole::FinalStream { bit }
                } else {
                    SourceRole::SamplerCut {
                        cut: 2 * block + 1,
                        bit,
                    }
                };
                assert_eq!(
                    layout.role(start + bit),
                    expected,
                    "{name} squeeze {block} bit {bit}"
                );
            }
        }
    }
}

#[test]
fn mldsa44_source_layout_matches_existing_functions_on_full_domain() {
    let layout = layout_for_set(ParameterSet::MlDsa44);
    assert_eq!(layout.live_ranges(), live_ranges());
    assert_eq!(layout.unused_ranges(), unused_ranges());
    assert_eq!(layout.max_claims(), 8);
    for (selected, claims) in [
        (
            crate::mldsa44::layout::SELECTED,
            crate::mldsa44::claims::MAX_CLAIMS,
        ),
        (
            crate::mldsa65::layout::SELECTED,
            crate::mldsa65::claims::MAX_CLAIMS,
        ),
        (
            crate::mldsa87::layout::SELECTED,
            crate::mldsa87::claims::MAX_CLAIMS,
        ),
    ] {
        assert_eq!(selected.max_claims(), claims);
    }
    for bit in 0..BITS {
        let expected = match role(bit) {
            Role::W1 { word, bit: b } => SourceRole::W1 { word, bit: b },
            Role::Stream { bit: b } => SourceRole::FinalStream { bit: b },
            Role::Seed { bit: b } => SourceRole::Seed { bit: b },
            Role::Cut { cut, bit: b } => SourceRole::Cut { cut, bit: b },
            Role::SamplerCut { bit: b } => SourceRole::SamplerCut { cut: 0, bit: b },
            Role::Unused => SourceRole::Unused,
        };
        assert_eq!(layout.role(bit), expected, "bit {bit}");
    }
    for k in 0..PERMUTATIONS - 1 {
        for bit in 0..STATE_BITS {
            assert_eq!(
                layout.block_map(k, bit),
                block_map(k, bit),
                "k {k} bit {bit}"
            );
        }
    }
    for bit in 0..STATE_BITS {
        assert_eq!(
            layout.sampler_input_map(bit),
            sampler_input_map(bit),
            "sampler bit {bit}"
        );
    }
}

#[test]
fn source_layout_sampler_input_map_wires_seed_and_padding_for_all_three_sets() {
    const FIPS_SHAKE_PAD_PREFIX_BITS: usize = 5;
    const FIPS_SAMPLER_LAST_PAD_BIT: usize = 1087;
    for case in EXPECTED_SOURCE_LAYOUTS {
        let name = case.set.name();
        let layout = layout_for_set(case.set);
        for bit in 0..STATE_BITS {
            let terms = layout.sampler_input_map(bit);
            assert_eq!(terms.mu, None, "{name} bit {bit}");
            if bit < case.seed_bits {
                let wire = terms.wire.expect("seed bit wired");
                assert_eq!(wire, layout.seed_offset() + bit, "{name} bit {bit}");
                assert_eq!(
                    layout.role(wire),
                    SourceRole::Seed { bit },
                    "{name} bit {bit}"
                );
                assert!(!terms.constant, "{name} bit {bit}");
            } else {
                assert_eq!(terms.wire, None, "{name} bit {bit}");
                let expected_pad = (case.seed_bits..case.seed_bits + FIPS_SHAKE_PAD_PREFIX_BITS)
                    .contains(&bit)
                    || bit == FIPS_SAMPLER_LAST_PAD_BIT;
                assert_eq!(terms.constant, expected_pad, "{name} bit {bit}");
            }
        }
    }
}

#[test]
fn log_bits_for_matches_exact_power_of_two_ceiling() {
    for (useful, expected) in [
        (1, 0),
        (2, 1),
        (3, 2),
        (16384, 14),
        (16385, 15),
        (29888, 15),
        (32768, 15),
        (32769, 16),
        (33216, 16),
        (41792, 16),
        (65536, 16),
        (65537, 17),
    ] {
        assert_eq!(log_bits_for(useful), expected, "useful {useful}");
    }
}

mod sampler_stream;

#[test]
fn source_layout_bottom_cut_bindings_match_top_cut_states_including_sampler_continuation() {
    // Generic chain: 1 sampler block at ML-DSA-87 dimensions (lane layout refuses it).
    for set in ParameterSet::ALL {
        let name = set.name();
        for sampler_blocks in [1usize, 2usize] {
            let layout = layout_for(set, sampler_blocks);
            let chain = layout.chain();
            assert_eq!(layout.bottom_cut_binding(0), None, "{name}");
            assert_eq!(
                layout.bottom_cut_binding(chain.sampler_input_piece()),
                None,
                "{name}"
            );
            for cut in 0..layout.cuts() {
                let expected = Some((layout.cut_offset() + cut * STATE_BITS, chain::STATE_LANES));
                assert_eq!(layout.top_piece_binding(cut), expected, "{name} cut {cut}");
                assert_eq!(
                    layout.bottom_cut_binding(cut + 1),
                    expected,
                    "{name} cut {cut}"
                );
            }
            for cut in 0..layout.sampler_cuts() {
                let top_piece = chain.sampler_input_piece() + cut;
                let expected = Some((layout.sampler_cut_start(cut), chain::STATE_LANES));
                assert_eq!(
                    layout.top_piece_binding(top_piece),
                    expected,
                    "{name} sampler cut {cut}"
                );
                assert_eq!(
                    layout.bottom_cut_binding(top_piece + 1),
                    expected,
                    "{name} sampler cut {cut}"
                );
            }
            for slot in chain.pieces()..chain.piece_slots() {
                assert_eq!(
                    layout.bottom_cut_binding(slot),
                    None,
                    "{name} inactive {slot}"
                );
            }
            if sampler_blocks == 2 {
                let perm1_first = chain.sampler_input_piece() + 2;
                assert_eq!(
                    layout.bottom_cut_binding(perm1_first),
                    Some((layout.sampler_cut_start(1), chain::STATE_LANES)),
                    "{name} sampler perm 1 bottom"
                );
            }
        }
    }
}

#[test]
fn source_layout_admits_128_byte_seed_below_rate() {
    let layout = SourceLayout::new(4, 256, 6, 1, 128);
    assert_eq!(layout.seed_bits(), 1024);
    assert_eq!(layout.chain().seed_lanes(), 16);
}

#[test]
#[should_panic(expected = "challenge seed byte length must be a multiple of 8")]
fn source_layout_rejects_unaligned_135_byte_seed() {
    let _ = SourceLayout::new(4, 256, 6, 1, 135);
}

#[test]
#[should_panic(expected = "seed lanes must be strictly below sponge rate")]
fn source_layout_rejects_full_rate_136_byte_seed() {
    let _ = SourceLayout::new(4, 256, 6, 1, 136);
}
