//! Check the hash source against each parameter set's bit table at compile time.

use super::{ParamSet, COEFF_BITS, SHARED_BIT_VARS};

const _: () =
    check_hash_layout::<dovetail_types::MlDsa44>(dovetail_hash::mldsa44::layout::SELECTED);
const _: () =
    check_hash_layout::<dovetail_types::MlDsa65>(dovetail_hash::mldsa65::layout::SELECTED);
const _: () =
    check_hash_layout::<dovetail_types::MlDsa87>(dovetail_hash::mldsa87::layout::SELECTED);

const fn check_hash_layout<P: ParamSet>(source: dovetail_hash::mldsa44::layout::SourceLayout) {
    use dovetail_hash::mldsa44::layout::{chain_params, BITS_PER_BYTE, LANE_BITS, RATE_BITS};
    use dovetail_types::bit_table::layout::KECCAK_STATE_BITS;

    assert!(source.log_bits() == P::HASH_RECORD_VARIABLES);
    assert!(source.words() == 1 << (P::HASH_RECORD_VARIABLES - SHARED_BIT_VARS));
    assert!(source.words() == P::HASH_SOURCE_GF128_WORDS);
    assert!(source.useful_bits() == P::LAYOUT.h_bits);
    assert!(source.useful_bits().div_ceil(1 << COEFF_BITS) == P::HASH_SLICES);
    assert!(P::HASH_RECORD_VARIABLES == COEFF_BITS + P::HASH_SLICE_VARIABLES);

    // Walk the aggregate record from the end of w1 to the exact live boundary.
    // Rounding to whole slices would hide a shift within the last slice.
    let set = P::SET;
    let params = set.params();
    let blocks = set.challenge_blocks();
    let chain = chain_params(params.w1_encode_bytes(), blocks, P::CHALLENGE_SEED_BYTES);
    let seed = P::W1_TOTAL_BITS + RATE_BITS;
    let seed_bits = BITS_PER_BYTE * P::CHALLENGE_SEED_BYTES;
    assert!(source.final_stream_offset() == P::W1_TOTAL_BITS);
    assert!(source.seed_offset() == seed);
    assert!(source.seed_bits() == seed_bits);
    assert!(source.cuts() == chain.cuts());
    assert!(source.sampler_cuts() == chain.sampler_cuts());
    let mut offset = seed + seed_bits;
    assert!(source.cut_offset() == offset);
    let mut cut = 0;
    while cut < chain.cuts() {
        assert!(source.top_piece_binding(cut).unwrap().0 == offset);
        offset += KECCAK_STATE_BITS;
        cut += 1;
    }
    cut = 0;
    while cut < chain.sampler_cuts() {
        assert!(source.sampler_cut_start(cut) == offset);
        offset += KECCAK_STATE_BITS;
        cut += 1;
    }
    assert!(offset == P::LAYOUT.h_bits);

    // Check the bit table sign and draw addresses, including the jump
    // from sampler cut 1 to the final squeeze block on two-block streams.
    assert!(source.sign_word_offset() == P::SIGN_BITS_OFFSET);
    assert!(source.stream_bits() == LANE_BITS + BITS_PER_BYTE * P::LIVE_DRAWS);
    {
        use dovetail_types::bit_table::draw_addresses::{draw_byte_bit, sign_word_base};

        assert!(source.k() == P::ROSTER.k);
        assert!(source.w1_bits_per_word() == P::ROSTER.high_planes);
        assert!(source.chain().sampler_blocks() == P::ROSTER.squeeze_blocks);
        assert!(source.useful_bits() == P::ROSTER.hash_bits);
        let signs = sign_word_base(set);
        let mut bit = 0;
        while bit < source.stream_bits() {
            let address = if bit < LANE_BITS {
                signs + bit
            } else {
                let draw = bit - LANE_BITS;
                draw_byte_bit(set, draw / BITS_PER_BYTE, draw % BITS_PER_BYTE)
            };
            assert!(source.stream_bit_offset(bit) == address);
            bit += 1;
        }
    }
}

const _: () = {
    use dovetail_hash::mldsa44::layout::LANE_BITS;
    use dovetail_types::bit_table::layout::{DRAW_BYTES_OFFSET, SIGN_BITS_OFFSET};

    let source = dovetail_hash::mldsa44::layout::SELECTED;

    // The ML-DSA-44 bit table also has a fixed, contiguous stream map.
    assert!(DRAW_BYTES_OFFSET == SIGN_BITS_OFFSET + LANE_BITS);
    let mut bit = 0;
    while bit < source.stream_bits() {
        assert!(source.stream_bit_offset(bit) == SIGN_BITS_OFFSET + bit);
        bit += 1;
    }
};
