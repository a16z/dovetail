use super::*;

fn write_state_lanes(
    source: &mut [u8],
    base: usize,
    state: &[u64; chain::STATE_LANES],
    lanes: usize,
) {
    for (lane_idx, &word) in state.iter().take(lanes).enumerate() {
        for bit in 0..LANE_BITS {
            source[base + LANE_BITS * lane_idx + bit] = ((word >> bit) & 1) as u8;
        }
    }
}

fn shake256_sampler_states(
    seed: &[u8],
    blocks: usize,
) -> (
    Vec<[u64; chain::STATE_LANES]>,
    Vec<[u64; chain::STATE_LANES]>,
    Vec<u8>,
) {
    const RATE_BYTES: usize = RATE_BITS / BITS_PER_BYTE;
    const LANE_BYTES: usize = LANE_BITS / BITS_PER_BYTE;
    const KECCAK_ROUNDS: usize = 24;
    const MID_CUT_LAST_ROUND: usize = 11;
    assert!(seed.len() < RATE_BYTES);
    let padded = pad_shake256(seed);
    assert_eq!(padded.len(), RATE_BYTES);
    let mut state = [0u64; chain::STATE_LANES];
    for (lane, chunk) in state[..chain::RATE_LANES]
        .iter_mut()
        .zip(padded.as_chunks::<LANE_BYTES>().0)
    {
        *lane = u64::from_le_bytes(*chunk);
    }
    let mut mid_states = Vec::with_capacity(blocks);
    let mut out_states = Vec::with_capacity(blocks);
    let mut stream = Vec::with_capacity(blocks * RATE_BYTES);
    for _ in 0..blocks {
        for round in 0..KECCAK_ROUNDS {
            state = chain::reference::round(&state, round);
            if round == MID_CUT_LAST_ROUND {
                mid_states.push(state);
            }
        }
        out_states.push(state);
        for lane in &state[..chain::RATE_LANES] {
            stream.extend_from_slice(&lane.to_le_bytes());
        }
    }
    (mid_states, out_states, stream)
}

fn build_sampler_source(
    layout: SourceLayout,
    mid_states: &[[u64; chain::STATE_LANES]],
    out_states: &[[u64; chain::STATE_LANES]],
) -> Vec<u8> {
    let mut source = vec![0u8; layout.bits()];
    for blk in 0..layout.chain().sampler_blocks() {
        let mid_piece = layout.chain().sampler_input_piece() + SAMPLER_CUTS_PER_BLOCK * blk;
        let (mid_base, mid_lanes) = layout.top_piece_binding(mid_piece).unwrap();
        assert_eq!(mid_lanes, chain::STATE_LANES);
        write_state_lanes(&mut source, mid_base, &mid_states[blk], mid_lanes);

        let (out_base, out_lanes) = layout.top_piece_binding(mid_piece + 1).unwrap();
        write_state_lanes(&mut source, out_base, &out_states[blk], out_lanes);
    }
    source
}

fn read_stream_byte(layout: SourceLayout, source: &[u8], byte_idx: usize) -> u8 {
    let mut out = 0u8;
    for bit in 0..BITS_PER_BYTE {
        out |= source[layout.stream_bit_offset(byte_idx * BITS_PER_BYTE + bit)] << bit;
    }
    out
}

const SIGN_BYTES: usize = SIGN_WORD_BITS / BITS_PER_BYTE;

fn sample_in_ball(
    mut sign_bits: u64,
    tau: usize,
    read_byte: impl Fn(usize) -> u8,
) -> [i32; RING_DEGREE] {
    let mut coeffs = [0i32; RING_DEGREE];
    let mut byte_idx = SIGN_BYTES;
    for i in (RING_DEGREE - tau)..RING_DEGREE {
        let j = loop {
            let candidate = usize::from(read_byte(byte_idx));
            byte_idx += 1;
            if candidate <= i {
                break candidate;
            }
        };
        coeffs[i] = coeffs[j];
        coeffs[j] = if sign_bits & 1 == 0 { 1 } else { -1 };
        sign_bits >>= 1;
    }
    coeffs
}

fn sample_in_ball_from_source(
    layout: SourceLayout,
    source: &[u8],
    tau: usize,
) -> (u64, [i32; RING_DEGREE]) {
    let mut sign_bits = 0u64;
    for bit in 0..SIGN_WORD_BITS {
        let coord = layout.sign_bit_offset(bit);
        assert_eq!(coord, layout.sign_word_offset() + bit);
        assert_eq!(coord, layout.stream_bit_offset(bit));
        sign_bits |= u64::from(source[coord]) << bit;
    }
    let coeffs = sample_in_ball(sign_bits, tau, |i| read_stream_byte(layout, source, i));
    (sign_bits, coeffs)
}

#[test]
fn source_layout_stream_bits_and_sign_word_match_shake256_and_sample_in_ball() {
    // Generic chain: 1 sampler block at ML-DSA-87 dimensions (lane layout refuses it).
    let cases = [
        (ParameterSet::MlDsa44, 1usize, 0x4401_u64),
        (ParameterSet::MlDsa65, 1, 0x6501_u64),
        (ParameterSet::MlDsa65, 2, 0x6502_u64),
        (ParameterSet::MlDsa87, 1, 0x8701_u64),
        (ParameterSet::MlDsa87, 2, 0x8702_u64),
    ];
    for (set, sampler_blocks, prng_seed) in cases {
        let name = set.name();
        let p = set.params();
        let layout = layout_for(set, sampler_blocks);
        let expected_sign_role = if sampler_blocks == 1 {
            SourceRole::FinalStream { bit: 0 }
        } else {
            SourceRole::SamplerCut { cut: 1, bit: 0 }
        };
        assert_eq!(
            layout.role(layout.sign_word_offset()),
            expected_sign_role,
            "{name} blocks={sampler_blocks}"
        );

        let mut prng = prng_seed;
        let seed: Vec<u8> = (0..p.c_tilde_bytes())
            .map(|_| splitmix(&mut prng) as u8)
            .collect();
        let (mid_states, out_states, ref_stream) = shake256_sampler_states(&seed, sampler_blocks);
        let source = build_sampler_source(layout, &mid_states, &out_states);

        for g in 0..layout.stream_bits() {
            let got = source[layout.stream_bit_offset(g)];
            let expected = (ref_stream[g / BITS_PER_BYTE] >> (g % BITS_PER_BYTE)) & 1;
            assert_eq!(got, expected, "{name} blocks={sampler_blocks} bit {g}");
        }

        let tau = usize::try_from(p.tau()).unwrap();
        let (sign_word, coeffs) = sample_in_ball_from_source(layout, &source, tau);
        assert_eq!(
            sign_word,
            u64::from_le_bytes(ref_stream[..SIGN_BYTES].try_into().unwrap()),
            "{name} blocks={sampler_blocks} sign word"
        );
        let native = dovetail_mldsa::public::challenge(set, &seed).unwrap();
        assert_eq!(
            coeffs,
            *native.coeffs(),
            "{name} blocks={sampler_blocks} SampleInBall"
        );
    }
}

#[test]
fn two_block_sampler_stream_crosses_from_cut_one_into_final_stream() {
    const RATE_BYTES: usize = RATE_BITS / BITS_PER_BYTE;
    const LANE_BYTES: usize = LANE_BITS / BITS_PER_BYTE;
    const DRAW_CANDIDATE_MOD: usize = 128;
    for set in [ParameterSet::MlDsa65, ParameterSet::MlDsa87] {
        let p = set.params();
        let layout = layout_for(set, 2);
        let mut stream = vec![0u8; 2 * RATE_BYTES];
        stream[..SIGN_BYTES].copy_from_slice(&0x5a3c_96a5_0f1e_2d4b_u64.to_le_bytes());
        // Reject all 128 draw bytes of block 0 (0xff > i for i = 256 - tau < 255).
        stream[SIGN_BYTES..RATE_BYTES].fill(0xff);
        for (idx, slot) in stream[RATE_BYTES..].iter_mut().enumerate() {
            *slot = (idx % DRAW_CANDIDATE_MOD) as u8;
        }
        let mut outputs = [[0u64; chain::STATE_LANES]; 2];
        for (state, block) in outputs.iter_mut().zip(stream.as_chunks::<RATE_BYTES>().0) {
            for (lane, chunk) in state[..chain::RATE_LANES]
                .iter_mut()
                .zip(block.as_chunks::<LANE_BYTES>().0)
            {
                *lane = u64::from_le_bytes(*chunk);
            }
        }
        let source = build_sampler_source(layout, &[[0u64; chain::STATE_LANES]; 2], &outputs);
        let tau = usize::try_from(p.tau()).unwrap();
        let (sign_word, got) = sample_in_ball_from_source(layout, &source, tau);
        let signs = u64::from_le_bytes(stream[..SIGN_BYTES].try_into().unwrap());
        assert_eq!(sign_word, signs, "{} sign word", set.name());
        let expected = sample_in_ball(signs, tau, |i| stream[i]);
        assert_eq!(got, expected, "{} two-block seam", set.name());
    }
}
