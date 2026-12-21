//! The dense binary source layout and its exact-bits descriptor.
//!
//! A record owns 2^15 or 2^16 coordinates for `w1`, the final squeeze, the seed,
//! and challenge and sampler cuts. The chain reduction ([`dovetail_keccak_gkr::chain`])
//! proves the twelve rounds between consecutive states.
//!
//! Every coordinate of the source is named: live payload or unused tail. Nothing is
//! implicit. The aggregate discharges the exact-bits precondition from this descriptor
//! alone: a Booleanity obligation on the live coordinates and one zero obligation on the
//! unused tail, covering the whole coefficient domain of every ring element.

use dovetail_keccak_gkr::chain;

/// Base-two logarithm of the per-record source width.
pub const LOG_BITS: usize = 15;
/// Source bits per record.
pub const BITS: usize = 1 << LOG_BITS;
/// Packed 128-bit words per record.
pub const WORDS: usize = BITS / 128;
/// Six-bit `w1` words per record.
pub const W1_WORDS: usize = 1024;
/// Bits of `w1` per record: `W1_WORDS` words of six bits.
pub const W1_BITS: usize = W1_WORDS * 6;
/// Bytes of the `w1` encoding per record, six bits per word, LSB first.
pub const W1_ENCODED_BYTES: usize = W1_BITS / 8;
/// Keccak permutations per record: seven challenge-hash, then one `SampleInBall`.
pub const PERMUTATIONS: usize = chain::PERMUTATIONS;
/// Bits of one Keccak state: 25 lanes of 64 bits.
pub const STATE_BITS: usize = 1600;
/// Bits of the sponge rate.
pub const RATE_BITS: usize = 1088;
/// First coordinate of the sampler's squeeze block: lanes 0 to 16 of the sampler
/// permutation's output state.
pub const STREAM: usize = W1_BITS;
/// Bits of the squeeze block.
pub const STREAM_BITS: usize = 64 * chain::STREAM_LANES;
/// First coordinate of the seed: lanes 0 to 3 of the challenge hash's output state.
pub const SEED: usize = STREAM + STREAM_BITS;
/// Bits of the seed.
pub const SEED_BITS: usize = 64 * chain::SEED_LANES;
/// First coordinate of cut state 0; cut `c` follows at `CUT + c * STATE_BITS`.
pub const CUT: usize = SEED + SEED_BITS;
/// Cut states of the challenge hash: cut `c < CUTS` is the state after round `12 c + 11` of
/// its 168 rounds. An odd cut is a permutation's output, before the next block is absorbed.
pub const CUTS: usize = chain::CUTS;
/// First coordinate of the sampler's cut state: the state before round 12 of the sampler
/// permutation.
pub const SAMPLER_CUT: usize = CUT + CUTS * STATE_BITS;
/// First coordinate past the live payload.
pub const USEFUL: usize = SAMPLER_CUT + STATE_BITS;
/// Bits of the virtual content view per record.
pub const CONTENT_BITS: usize = 8192;
/// Bytes of the message representative `mu`.
pub const MU_BYTES: usize = 64;
/// Bits of `mu`.
pub const MU_BITS: usize = MU_BYTES * 8;

const _: () = assert!(STREAM == 6144 && SEED == 7232 && CUT == 7488);
const _: () = assert!(SAMPLER_CUT == 28288 && USEFUL == 29888);
// Every committed state starts on a lane, and the live prefix ends on one: the 64
// coordinates between it and the next packed word are the first of the unused tail.
const _: () = assert!(USEFUL <= BITS && USEFUL.is_multiple_of(64) && STREAM_BITS == RATE_BITS);
const _: () = assert!(STREAM.is_multiple_of(64) && SEED.is_multiple_of(64));
const _: () = assert!(CUT.is_multiple_of(64) && STATE_BITS.is_multiple_of(64));

/// What a source coordinate carries. Every coordinate has exactly one role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A six-bit `w1` word's bit `b` of word `c`: coordinate `6c + b`.
    W1 {
        /// Word index, `c < W1_WORDS`.
        word: usize,
        /// Bit within the word, `b < 6`.
        bit: usize,
    },
    /// Bit `bit < STREAM_BITS` of the sampler permutation's output state.
    Stream {
        /// Bit within the squeeze block.
        bit: usize,
    },
    /// Bit `bit < SEED_BITS` of the challenge hash's output state.
    Seed {
        /// Bit within the seed.
        bit: usize,
    },
    /// Bit `bit < STATE_BITS` of cut state `cut < CUTS`.
    Cut {
        /// Cut index.
        cut: usize,
        /// Bit within the 1600-bit state.
        bit: usize,
    },
    /// Bit `bit < STATE_BITS` of the sampler's cut state.
    SamplerCut {
        /// Bit within the 1600-bit state.
        bit: usize,
    },
    /// Tail of the power-of-two padding. Never read, and proved zero.
    Unused,
}

impl Role {
    /// Whether the coordinate carries a payload bit the application must prove Boolean.
    #[must_use]
    pub fn is_live(self) -> bool {
        !matches!(self, Role::Unused)
    }
}

/// The role of source coordinate `bit` within a record.
///
/// # Panics
/// Panics when `bit >= BITS`; callers address a fixed-width record.
#[must_use]
pub fn role(bit: usize) -> Role {
    assert!(bit < BITS, "source coordinate out of range");
    if bit < W1_BITS {
        Role::W1 {
            word: bit / 6,
            bit: bit % 6,
        }
    } else if bit < SEED {
        Role::Stream { bit: bit - STREAM }
    } else if bit < CUT {
        Role::Seed { bit: bit - SEED }
    } else if bit < SAMPLER_CUT {
        Role::Cut {
            cut: (bit - CUT) / STATE_BITS,
            bit: (bit - CUT) % STATE_BITS,
        }
    } else if bit < USEFUL {
        Role::SamplerCut {
            bit: bit - SAMPLER_CUT,
        }
    } else {
        Role::Unused
    }
}

/// Half-open coordinate ranges, within one record, whose prime readings the
/// application must prove Boolean before the binary opening.
#[must_use]
pub fn live_ranges() -> [(usize, usize); 1] {
    [(0, USEFUL)]
}

/// Half-open coordinate ranges, within one record, whose prime readings the
/// application must prove zero before the binary opening.
#[must_use]
pub fn unused_ranges() -> [(usize, usize); 1] {
    [(USEFUL, BITS)]
}

/// What one bit of an uncommitted state reads: the fixed Boolean affine image of at most
/// one committed coordinate, one public `mu` bit, and a constant.
///
/// The absorbed blocks and the sampler's input are never committed. A dense query names
/// the wire; the `mu` bit and the constant move to its target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputTerms {
    /// Source coordinate `XORed` into the bit, if any.
    pub wire: Option<usize>,
    /// Public `mu` bit index `XORed` into the bit, if any.
    pub mu: Option<usize>,
    /// Constant one `XORed` into the bit.
    pub constant: bool,
}

impl InputTerms {
    /// Whether the bit reads nothing: it is zero in every record.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.wire.is_none() && self.mu.is_none() && !self.constant
    }
}

/// What position `bit` of the block absorbed before permutation `k < 7` reads. The padded
/// message is `mu`, then the `w1` bit stream, then the SHAKE-256 padding; a block is its
/// 1,088 rate bits and zero in the capacity.
///
/// # Panics
/// Panics when `k >= PERMUTATIONS - 1` or `bit >= STATE_BITS`.
#[must_use]
pub fn block_map(k: usize, bit: usize) -> InputTerms {
    assert!(
        k < PERMUTATIONS - 1 && bit < STATE_BITS,
        "block position out of range"
    );
    let mut terms = InputTerms::default();
    if bit >= RATE_BITS {
        return terms;
    }
    let encoded = k * RATE_BITS + bit;
    if encoded < MU_BITS {
        terms.mu = Some(encoded);
    } else if encoded < MU_BITS + W1_BITS {
        terms.wire = Some(encoded - MU_BITS);
    } else if (6656..6661).contains(&encoded) || encoded == 7615 {
        terms.constant = true;
    }
    terms
}

/// What position `bit` of the sampler permutation's input reads: the committed seed, then
/// the SHAKE-256 padding of a 32-byte message.
///
/// # Panics
/// Panics when `bit >= STATE_BITS`.
#[must_use]
pub fn sampler_input_map(bit: usize) -> InputTerms {
    assert!(bit < STATE_BITS, "sampler input position out of range");
    let mut terms = InputTerms::default();
    if bit < SEED_BITS {
        terms.wire = Some(SEED + bit);
    } else {
        terms.constant = (256..261).contains(&bit) || bit == 1087;
    }
    terms
}

/// The sampler output bit carried at content spare position `position`.
///
/// The 128 draw bytes come first (position `8k + b` is bit `b` of draw `k`,
/// output bit `64 + position`), then the 64-bit sign word (position
/// `1024 + t`, output bit `t`).
///
/// # Panics
/// Panics when `position >= 1088`.
#[must_use]
pub fn sampler_content_source_bit(position: usize) -> usize {
    assert!(position < 1088, "content spare position out of range");
    if position < 1024 {
        64 + position
    } else {
        position - 1024
    }
}

/// The source coordinate carrying virtual content bit `bit` of a record.
///
/// Content is a re-indexing of live coordinates and stores nothing of its own:
/// six bits of each content byte come from a `w1` word, and the two spare bits
/// come from the committed squeeze block.
///
/// # Panics
/// Panics when `bit >= CONTENT_BITS`.
#[must_use]
pub fn content_wire(bit: usize) -> Option<usize> {
    assert!(bit < CONTENT_BITS, "content bit out of range");
    let coefficient = bit / 8;
    let b = bit % 8;
    if b < 6 {
        return Some(coefficient * 6 + b);
    }
    let position = coefficient * 2 + b - 6;
    (position < 1088).then(|| STREAM + sampler_content_source_bit(position))
}

/// Bit width of each `w1` word in ML-DSA-44.
pub const W1_BITS_PER_WORD: usize = 6;
/// Length of the SHAKE-256 `1111` domain suffix plus the first `1` of `pad10*1`.
const SHAKE_PAD_PREFIX_BITS: usize = 5;
/// Absorbing SHAKE-256 blocks of the ML-DSA-44 challenge hash.
const CHALLENGE_HASH_BLOCKS: usize = challenge_hash_blocks(W1_ENCODED_BYTES);
/// Bit length of the ML-DSA-44 challenge hash message `mu || w1Encode(w1)`.
const CHALLENGE_MESSAGE_BITS: usize = challenge_message_bits(W1_ENCODED_BYTES);
/// Exclusive end of the five-bit SHAKE-256 padding prefix of the ML-DSA-44 challenge hash.
const CHALLENGE_PAD_PREFIX_END: usize = CHALLENGE_MESSAGE_BITS + SHAKE_PAD_PREFIX_BITS;
/// Final padding bit position of the ML-DSA-44 challenge hash.
const CHALLENGE_LAST_PAD_BIT: usize = challenge_last_pad_bit(W1_ENCODED_BYTES);
/// Exclusive end of the five-bit SHAKE-256 padding prefix of the ML-DSA-44 sampler input.
const SAMPLER_PAD_PREFIX_END: usize = SEED_BITS + SHAKE_PAD_PREFIX_BITS;
/// Final padding bit position of the sampler input block.
const SAMPLER_LAST_PAD_BIT: usize = RATE_BITS - 1;

/// Number of `w1` coefficients per record for `k` polynomials of degree `ring_degree`.
#[inline]
#[must_use]
pub const fn w1_words(k: usize, ring_degree: usize) -> usize {
    k * ring_degree
}

/// Encoded `w1` bits per record from `words` coefficients of `bits_per_word` bits.
#[inline]
#[must_use]
pub const fn w1_bits(words: usize, bits_per_word: usize) -> usize {
    words * bits_per_word
}

/// Absorbed message bytes of the challenge hash `H(mu || w1Encode(w1))`.
#[inline]
#[must_use]
pub const fn challenge_message_bytes(w1_encoded_bytes: usize) -> usize {
    MU_BYTES + w1_encoded_bytes
}

/// Absorbed message bits of the challenge hash `H(mu || w1Encode(w1))`.
#[inline]
#[must_use]
pub const fn challenge_message_bits(w1_encoded_bytes: usize) -> usize {
    challenge_message_bytes(w1_encoded_bytes) * 8
}

/// Absorbing SHAKE-256 blocks (and permutations) of `H(mu || w1Encode(w1))`.
///
/// Under FIPS 202 `pad10*1`, even a message whose byte length is a multiple of
/// the 136-byte rate (such as ML-DSA-87's 1,088 bytes) appends a full final
/// padding block, so the count is always `bytes / 136 + 1`.
#[inline]
#[must_use]
pub const fn challenge_hash_blocks(w1_encoded_bytes: usize) -> usize {
    challenge_message_bytes(w1_encoded_bytes) / (RATE_BITS / 8) + 1
}

/// Final padding bit position of `H(mu || w1Encode(w1))` across its absorbed blocks.
#[inline]
#[must_use]
pub const fn challenge_last_pad_bit(w1_encoded_bytes: usize) -> usize {
    challenge_hash_blocks(w1_encoded_bytes) * RATE_BITS - 1
}

/// Committed 64-bit lanes of the challenge seed `c_tilde`.
///
/// # Panics
/// Panics when `c_tilde_bytes` is not a multiple of 8.
#[inline]
#[must_use]
pub const fn seed_lanes(c_tilde_bytes: usize) -> usize {
    assert!(
        c_tilde_bytes.is_multiple_of(8),
        "challenge seed byte length must be a multiple of 8"
    );
    c_tilde_bytes / 8
}

/// Bits of the challenge seed `c_tilde`.
#[inline]
#[must_use]
pub const fn seed_bits(c_tilde_bytes: usize) -> usize {
    64 * seed_lanes(c_tilde_bytes)
}

/// Pure Keccak chain counts from `w1Encode(w1)` bytes, sampler squeeze blocks,
/// and challenge seed length in bytes.
#[inline]
#[must_use]
pub const fn chain_params(
    w1_encoded_bytes: usize,
    sampler_blocks: usize,
    c_tilde_bytes: usize,
) -> chain::ChainParams {
    chain::ChainParams::new(
        challenge_hash_blocks(w1_encoded_bytes),
        sampler_blocks,
        seed_lanes(c_tilde_bytes),
    )
}

/// What position `bit` of block `k < blocks` of `H(mu || w1Encode(w1))` reads,
/// given precomputed block count, message bit length, five-bit SHAKE-256 padding
/// prefix end (`message_bits + 5`), and final padding bit position.
///
/// # Panics
/// Panics when `k >= blocks` or `bit >= STATE_BITS`.
#[inline]
#[must_use]
pub const fn block_map_for(
    blocks: usize,
    message_bits: usize,
    pad_prefix_end: usize,
    last_pad_bit: usize,
    k: usize,
    bit: usize,
) -> InputTerms {
    assert!(
        k < blocks && bit < STATE_BITS,
        "block position out of range"
    );
    let mut terms = InputTerms {
        wire: None,
        mu: None,
        constant: false,
    };
    if bit >= RATE_BITS {
        return terms;
    }
    let encoded = k * RATE_BITS + bit;
    if encoded < MU_BITS {
        terms.mu = Some(encoded);
    } else if encoded < message_bits {
        terms.wire = Some(encoded - MU_BITS);
    } else if encoded < pad_prefix_end || encoded == last_pad_bit {
        terms.constant = true;
    }
    terms
}

/// What position `bit` of the sampler absorbing permutation's input reads, given
/// precomputed seed bit length, committed seed start coordinate, five-bit SHAKE-256
/// padding prefix end (`seed_bits + 5`), and final padding bit position.
///
/// # Panics
/// Panics when `bit >= STATE_BITS`.
#[inline]
#[must_use]
pub const fn sampler_input_map_for(
    seed_bits: usize,
    seed_offset: usize,
    pad_prefix_end: usize,
    last_pad_bit: usize,
    bit: usize,
) -> InputTerms {
    assert!(bit < STATE_BITS, "sampler input position out of range");
    let mut terms = InputTerms {
        wire: None,
        mu: None,
        constant: false,
    };
    if bit < seed_bits {
        terms.wire = Some(seed_offset + bit);
    } else {
        terms.constant = bit < pad_prefix_end || bit == last_pad_bit;
    }
    terms
}

const _: () = {
    // ML-DSA-44 challenge seed `c_tilde` is 32 bytes (FIPS 204 Table 1).
    let active = chain_params(W1_ENCODED_BYTES, 1, 32);
    assert!(CHALLENGE_HASH_BLOCKS == PERMUTATIONS - 1);
    assert!(CHALLENGE_MESSAGE_BITS == MU_BITS + W1_BITS);
    assert!(CHALLENGE_PAD_PREFIX_END == 6661 && CHALLENGE_LAST_PAD_BIT == 7615);
    assert!(SAMPLER_PAD_PREFIX_END == 261 && SAMPLER_LAST_PAD_BIT == 1087);
    assert!(W1_ENCODED_BYTES * 8 == W1_BITS);
    assert!(active.seed_lanes() == chain::SEED_LANES);
    assert!(active.boundaries() == chain::BOUNDARIES);
};

// The literals of the ML-DSA-44 `w1` counts above equal the derived counts.
const _: () = {
    assert!(W1_WORDS == w1_words(4, 256));
    assert!(W1_BITS == w1_bits(W1_WORDS, W1_BITS_PER_WORD));
};

/// Width in bits of one `Keccak-f[1600]` lane.
pub const LANE_BITS: usize = 64;
/// Bits per byte.
pub const BITS_PER_BYTE: usize = 8;
/// Width in bits of one packed dense-source word.
pub const PACKED_WORD_BITS: usize = 128;
/// Width in bits of the `SampleInBall` sign word (first 8 bytes of squeeze block 0).
const SIGN_WORD_BITS: usize = LANE_BITS;
/// Sampler cut states between consecutive squeeze blocks (mid-permutation plus output cut).
const SAMPLER_CUTS_PER_BLOCK: usize = 2;
/// Fixed chain claims beyond the sponge boundaries: tops plus bottoms.
const FIXED_CHAIN_CLAIMS: usize = 2;

/// Smallest base-two logarithm `k` such that `2^k >= useful_bits`.
///
/// # Panics
/// Panics when `useful_bits == 0`.
#[inline]
#[must_use]
pub const fn log_bits_for(useful_bits: usize) -> usize {
    assert!(useful_bits > 0, "useful bits must be nonzero");
    (useful_bits - 1).bit_width() as usize
}

/// Parameter-generic dense binary source layout of one ML-DSA record under the
/// 12-layer Keccak chain reduction.
///
/// The committed regions appear in lane-aligned order: `w1`, the final sampler
/// squeeze block (`RATE_BITS`), the challenge seed, the challenge-hash cut
/// states, the sampler cut states (where earlier squeeze blocks for multi-block
/// samplers sit in the rate lanes of odd sampler cuts without duplication), and
/// the zero-padded tail up to `2^log_bits`.
#[derive(Clone, Copy)]
pub struct SourceLayout {
    k: usize,
    ring_degree: usize,
    w1_words: usize,
    w1_bits_per_word: usize,
    w1_bits: usize,
    w1_encoded_bytes: usize,
    chain: chain::ChainParams,
}

impl SourceLayout {
    /// Construct a record layout from `k` polynomials of degree `ring_degree`,
    /// `w1` coefficient bit width `w1_bits_per_word`, `sampler_blocks` squeeze
    /// blocks of `SampleInBall`, and `c_tilde_bytes` challenge seed bytes.
    ///
    /// # Panics
    /// Panics when any count is zero, when the `w1` bit length is not a multiple
    /// of 64, or when `c_tilde_bytes` is not a nonzero multiple of 8 strictly
    /// below the 136-byte SHAKE-256 rate.
    #[inline]
    #[must_use]
    pub const fn new(
        k: usize,
        ring_degree: usize,
        w1_bits_per_word: usize,
        sampler_blocks: usize,
        c_tilde_bytes: usize,
    ) -> Self {
        assert!(
            k > 0 && ring_degree > 0 && w1_bits_per_word > 0,
            "w1 dimensions must be nonzero"
        );
        let words = w1_words(k, ring_degree);
        let bits = w1_bits(words, w1_bits_per_word);
        assert!(
            bits.is_multiple_of(LANE_BITS),
            "w1 bit count must be lane-aligned"
        );
        let encoded_bytes = bits / BITS_PER_BYTE;
        let chain = chain_params(encoded_bytes, sampler_blocks, c_tilde_bytes);
        Self {
            k,
            ring_degree,
            w1_words: words,
            w1_bits_per_word,
            w1_bits: bits,
            w1_encoded_bytes: encoded_bytes,
            chain,
        }
    }

    /// Number of polynomials `k` in `w1`.
    #[inline]
    #[must_use]
    pub const fn k(self) -> usize {
        self.k
    }

    /// Ring degree of each `w1` polynomial (`256` for FIPS 204).
    #[inline]
    #[must_use]
    pub const fn ring_degree(self) -> usize {
        self.ring_degree
    }

    /// Number of `w1` coefficients per record.
    #[inline]
    #[must_use]
    pub const fn w1_words(self) -> usize {
        self.w1_words
    }

    /// Encoded bit width of each `w1` coefficient (`6` for ML-DSA-44, `4` for 65 and 87).
    #[inline]
    #[must_use]
    pub const fn w1_bits_per_word(self) -> usize {
        self.w1_bits_per_word
    }

    /// Total `w1` payload bits per record.
    #[inline]
    #[must_use]
    pub const fn w1_bits(self) -> usize {
        self.w1_bits
    }

    /// Byte length of `w1Encode(w1)` per record.
    #[inline]
    #[must_use]
    pub const fn w1_encoded_bytes(self) -> usize {
        self.w1_encoded_bytes
    }

    /// Underlying Keccak GKR chain parameters.
    #[inline]
    #[must_use]
    pub const fn chain(self) -> chain::ChainParams {
        self.chain
    }

    /// Total Keccak permutations per record: challenge hash plus sampler.
    #[inline]
    #[must_use]
    pub const fn permutations(self) -> usize {
        self.chain.permutations()
    }

    /// First coordinate of the `w1` payload region.
    pub const W1_OFFSET: usize = 0;

    /// Source coordinate of bit `bit < w1_bits_per_word` of `w1` coefficient
    /// `word < w1_words`.
    ///
    /// # Panics
    /// Panics when `word >= w1_words` or `bit >= w1_bits_per_word`.
    #[inline]
    #[must_use]
    pub const fn w1_bit_offset(self, word: usize, bit: usize) -> usize {
        assert!(word < self.w1_words, "w1 word index out of range");
        assert!(bit < self.w1_bits_per_word, "w1 bit index out of range");
        Self::W1_OFFSET + word * self.w1_bits_per_word + bit
    }

    /// First coordinate of the final sampler squeeze block (squeeze block
    /// `sampler_blocks - 1`).
    ///
    /// When `sampler_blocks > 1`, squeeze block 0 (carrying the sign word and
    /// first 128 draw bytes) sits in [`Self::sampler_cut_start`]`(1)` rather than
    /// here; use [`Self::stream_bit_offset`] or [`Self::sign_word_offset`] to
    /// address the sampler stream.
    #[inline]
    #[must_use]
    pub const fn final_stream_offset(self) -> usize {
        Self::W1_OFFSET + self.w1_bits
    }

    /// Bits stored in the dedicated final sampler output region (`RATE_BITS = 1,088`).
    #[inline]
    #[must_use]
    pub const fn final_stream_bits(self) -> usize {
        RATE_BITS
    }

    /// Total sampler output stream bits across all squeeze blocks (`sampler_blocks * 1,088`).
    #[inline]
    #[must_use]
    pub const fn stream_bits(self) -> usize {
        LANE_BITS * self.chain.stream_lanes()
    }

    /// First coordinate of the committed challenge seed.
    #[inline]
    #[must_use]
    pub const fn seed_offset(self) -> usize {
        self.final_stream_offset() + self.final_stream_bits()
    }

    /// Bits of the committed challenge seed (`256`, `384`, or `512`).
    #[inline]
    #[must_use]
    pub const fn seed_bits(self) -> usize {
        LANE_BITS * self.chain.seed_lanes()
    }

    /// First coordinate of challenge-hash cut state 0.
    #[inline]
    #[must_use]
    pub const fn cut_offset(self) -> usize {
        self.seed_offset() + self.seed_bits()
    }

    /// Number of challenge-hash cut states (`13`, `13`, or `17`).
    #[inline]
    #[must_use]
    pub const fn cuts(self) -> usize {
        self.chain.cuts()
    }

    /// First coordinate of sampler cut state 0.
    #[inline]
    #[must_use]
    pub const fn sampler_cut_offset(self) -> usize {
        self.cut_offset() + self.cuts() * STATE_BITS
    }

    /// Number of sampler cut states (`1`, `3`, or `3`).
    #[inline]
    #[must_use]
    pub const fn sampler_cuts(self) -> usize {
        self.chain.sampler_cuts()
    }

    /// First coordinate of sampler cut state `cut < sampler_cuts`.
    ///
    /// # Panics
    /// Panics when `cut >= sampler_cuts`.
    #[inline]
    #[must_use]
    pub const fn sampler_cut_start(self, cut: usize) -> usize {
        assert!(cut < self.sampler_cuts(), "sampler cut index out of range");
        self.sampler_cut_offset() + cut * STATE_BITS
    }

    /// First coordinate of `SampleInBall` squeeze block `block < sampler_blocks`.
    ///
    /// The final squeeze block (`sampler_blocks - 1`) sits at
    /// [`Self::final_stream_offset`]; earlier squeeze blocks occupy the first
    /// `RATE_BITS` coordinates of odd sampler cut `2 * block + 1`.
    ///
    /// # Panics
    /// Panics when `block >= sampler_blocks`.
    #[inline]
    #[must_use]
    pub const fn squeeze_block_offset(self, block: usize) -> usize {
        assert!(
            block < self.chain.sampler_blocks(),
            "squeeze block index out of range"
        );
        if block + 1 == self.chain.sampler_blocks() {
            self.final_stream_offset()
        } else {
            self.sampler_cut_start(SAMPLER_CUTS_PER_BLOCK * block + 1)
        }
    }

    /// Source coordinate carrying bit `stream_bit < stream_bits` of the
    /// `SampleInBall` SHAKE-256 output stream.
    ///
    /// Squeeze block `block = stream_bit / RATE_BITS` sits at
    /// [`Self::squeeze_block_offset`]`(block)` (the rate lanes of odd sampler
    /// cut `2 * block + 1` for earlier blocks and [`Self::final_stream_offset`]
    /// for the final block), at bit `stream_bit % RATE_BITS` within that block.
    ///
    /// # Panics
    /// Panics when `stream_bit >= stream_bits`.
    #[inline]
    #[must_use]
    pub const fn stream_bit_offset(self, stream_bit: usize) -> usize {
        assert!(
            stream_bit < self.stream_bits(),
            "sampler stream bit out of range"
        );
        self.squeeze_block_offset(stream_bit / RATE_BITS) + (stream_bit % RATE_BITS)
    }

    /// First source coordinate of the 64-bit `SampleInBall` sign word
    /// (stream bytes `0..8`, lane 0 of squeeze block 0).
    ///
    /// Equals [`Self::final_stream_offset`] when `sampler_blocks == 1` and
    /// [`Self::sampler_cut_start`]`(1)` when `sampler_blocks > 1`.
    #[inline]
    #[must_use]
    pub const fn sign_word_offset(self) -> usize {
        self.squeeze_block_offset(0)
    }

    /// Source coordinate of bit `sign_bit < 64` of the `SampleInBall` sign word.
    ///
    /// # Panics
    /// Panics when `sign_bit >= 64`.
    #[inline]
    #[must_use]
    pub const fn sign_bit_offset(self, sign_bit: usize) -> usize {
        assert!(sign_bit < SIGN_WORD_BITS, "sign bit index out of range");
        self.sign_word_offset() + sign_bit
    }

    /// First coordinate past the live payload (`29,888`, `33,216`, or `41,792`).
    #[inline]
    #[must_use]
    pub const fn useful_bits(self) -> usize {
        self.sampler_cut_offset() + self.sampler_cuts() * STATE_BITS
    }

    /// Smallest base-two logarithm holding one record's live bits (`15`, `16`, or `16`).
    #[inline]
    #[must_use]
    pub const fn log_bits(self) -> usize {
        log_bits_for(self.useful_bits())
    }

    /// Padded power-of-two source bits per record (`1 << log_bits`).
    #[inline]
    #[must_use]
    pub const fn bits(self) -> usize {
        1usize << self.log_bits()
    }

    /// Packed 128-bit words per record (`bits / PACKED_WORD_BITS`).
    #[inline]
    #[must_use]
    pub const fn words(self) -> usize {
        self.bits() / PACKED_WORD_BITS
    }

    /// Zero-padded unused tail bits per record (`bits - useful_bits`).
    #[inline]
    #[must_use]
    pub const fn unused_bits(self) -> usize {
        self.bits() - self.useful_bits()
    }

    /// Chain claims produced by one record layout: tops, `boundaries`, and bottoms.
    #[inline]
    #[must_use]
    pub const fn max_claims(self) -> usize {
        self.chain.boundaries() + FIXED_CHAIN_CLAIMS
    }

    /// What position `bit < STATE_BITS` of absorbed block `k < hash_blocks` reads.
    ///
    /// # Panics
    /// Panics when `k >= hash_blocks` or `bit >= STATE_BITS`.
    #[inline]
    #[must_use]
    pub const fn block_map(self, k: usize, bit: usize) -> InputTerms {
        let message_bits = challenge_message_bits(self.w1_encoded_bytes);
        block_map_for(
            self.chain.hash_blocks(),
            message_bits,
            message_bits + SHAKE_PAD_PREFIX_BITS,
            challenge_last_pad_bit(self.w1_encoded_bytes),
            k,
            bit,
        )
    }

    /// What position `bit < STATE_BITS` of the sampler absorbing permutation's
    /// input reads: the committed seed at [`Self::seed_offset`] and its SHAKE-256
    /// padding.
    ///
    /// # Panics
    /// Panics when `bit >= STATE_BITS`.
    #[inline]
    #[must_use]
    pub const fn sampler_input_map(self, bit: usize) -> InputTerms {
        let seed = self.seed_bits();
        sampler_input_map_for(
            seed,
            self.seed_offset(),
            seed + SHAKE_PAD_PREFIX_BITS,
            SAMPLER_LAST_PAD_BIT,
            bit,
        )
    }

    /// Start coordinate and committed lane count of the committed top state of
    /// active piece `piece`, or `None` for inactive piece slots.
    #[inline]
    #[must_use]
    pub const fn top_piece_binding(self, piece: usize) -> Option<(usize, usize)> {
        if piece >= self.chain.pieces() {
            return None;
        }
        let held = self.chain.committed_top_lanes(piece);
        let base = if piece < self.cuts() {
            self.cut_offset() + piece * STATE_BITS
        } else if piece + 1 == self.chain.hash_pieces() {
            self.seed_offset()
        } else if piece < self.chain.sampler_output_piece() {
            self.sampler_cut_start(piece - self.chain.sampler_input_piece())
        } else {
            self.final_stream_offset()
        };
        Some((base, held))
    }
}

const _: () = {
    let active = SourceLayout::new(4, 256, 6, 1, 32);
    assert!(SourceLayout::W1_OFFSET == 0);
    assert!(active.w1_words() == W1_WORDS);
    assert!(active.w1_bits_per_word() == W1_BITS_PER_WORD);
    assert!(active.w1_bits() == W1_BITS);
    assert!(active.w1_encoded_bytes() == W1_ENCODED_BYTES);
    assert!(active.permutations() == PERMUTATIONS);
    assert!(active.final_stream_offset() == STREAM);
    assert!(active.sign_word_offset() == STREAM);
    assert!(active.stream_bit_offset(0) == STREAM);
    assert!(active.stream_bit_offset(RATE_BITS - 1) == STREAM + RATE_BITS - 1);
    assert!(active.final_stream_bits() == STREAM_BITS);
    assert!(active.stream_bits() == STREAM_BITS);
    assert!(active.seed_offset() == SEED);
    assert!(active.seed_bits() == SEED_BITS);
    assert!(active.cut_offset() == CUT);
    assert!(active.cuts() == CUTS);
    assert!(active.sampler_cut_offset() == SAMPLER_CUT);
    assert!(active.sampler_cuts() == 1);
    assert!(active.useful_bits() == USEFUL);
    assert!(active.log_bits() == LOG_BITS);
    assert!(active.bits() == BITS);
    assert!(active.words() == WORDS);
    assert!(active.unused_bits() == BITS - USEFUL);

    let two_block = SourceLayout::new(6, 256, 4, 2, 48);
    assert!(two_block.sign_word_offset() == two_block.sampler_cut_start(1));
    assert!(two_block.stream_bit_offset(0) == two_block.sampler_cut_start(1));
    assert!(two_block.stream_bit_offset(RATE_BITS) == two_block.final_stream_offset());
};

#[cfg(all(test, feature = "test-hooks"))]
mod tests;
