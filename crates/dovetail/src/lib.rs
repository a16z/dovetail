//! Dovetail v1 proofs for pure ML-DSA with an empty context.
//!
//! Choose the expected parameter set before decoding a statement. Each module
//! has its own statement and verifier setup types. A caller can use all three
//! sets concurrently without process-wide configuration.
//!
//! Verification is always available. Enable `prover` for proof generation,
//! `parallel-verifier` for verifier workers, or `parallel` for both.
#![forbid(unsafe_code)]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]

// Integration tests link the library without cfg(test). Use the ci profile for optimized tests.
#[cfg(all(feature = "test-hooks", not(any(test, debug_assertions))))]
compile_error!("test-hooks is test-only. Use cargo test --profile ci for optimized tests.");

mod api;
pub use api::{mldsa44, mldsa65, mldsa87};
pub use bit_table::layout::RING_COEFFICIENTS;
pub use statement::{
    BinaryStatementFor, PublicRecordFor, StatementFor, StatementViewFor, INPUT_HEADER_BYTES,
    INPUT_MAGIC,
};

mod codec;
#[cfg(test)]
use dovetail_types::frame_errors;
#[cfg(all(test, feature = "prover"))]
mod input {
    pub(crate) use dovetail_prover::input::{RecordRowsFor, RecordSet};

    mod tests;
}
#[cfg(all(test, feature = "prover"))]
mod research {
    pub(crate) mod diagnostics;
}
mod statement;
#[cfg(test)]
#[path = "../tests/support/statement_digest.rs"]
mod statement_digest_reference;
#[cfg(feature = "prover")]
mod stored_keys;

pub use dovetail_types::{
    profile, public_key_bytes, signature_bytes, Error, FORMAT_VERSION, MAX_ENVELOPE_BYTES,
    MAX_MESSAGE_BYTES, MAX_PROOF_BODY_BYTES, MAX_RECORDS, MAX_TOTAL_MESSAGE_BYTES, STATEMENT_MAGIC,
    TRANSCRIPT_VERSION,
};
use statement::max_statement_bytes;

pub use codec::{
    decode_header_expecting, encode_header_for, parameter_set_byte, parameter_set_from_byte,
    HEADER_BYTES, PARAMETER_SET_BYTE_44, PARAMETER_SET_BYTE_65, PARAMETER_SET_BYTE_87,
    PARAMETER_SET_OFFSET,
};

#[inline]
const fn bytes_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut index = 0;
    while index < left.len() {
        if left[index] != right[index] {
            return false;
        }
        index += 1;
    }
    true
}

const _: () = {
    use params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};

    const fn check<P: ParamSet>(key_bytes: usize) {
        assert!(std::mem::size_of::<P::Key>() == key_bytes);
        assert!(public_key_bytes(P::SET) == key_bytes);
        assert!(
            max_statement_bytes(P::SET)
                == codec::HEADER_BYTES + MAX_RECORDS * (key_bytes + 4) + MAX_TOTAL_MESSAGE_BYTES
        );
    }

    check::<MlDsa44>(1312);
    check::<MlDsa65>(1952);
    check::<MlDsa87>(2592);
};

const SELECTED_SET: dovetail_mldsa::ParameterSet = dovetail_mldsa::ParameterSet::MlDsa44;
use dovetail_commitment::mldsa::mldsa44 as commitment;
use dovetail_hash::mldsa44 as hash;

mod bit_table;
pub mod params;
mod protocol;

mod sampler_memory;

const _: () = {
    use crate::hash::layout;
    use dovetail_mldsa::params::{ParameterSet, RING_DEGREE};
    use params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};

    const fn check<P: ParamSet>(source: layout::SourceLayout) {
        let params = P::SET.params();
        let w1_encoded = params.w1_encode_bytes();
        let sampler_blocks = P::SET.challenge_blocks();
        let seed_bytes = P::CHALLENGE_SEED_BYTES;
        let chain = layout::chain_params(w1_encoded, sampler_blocks, seed_bytes);

        assert!(source.k() == params.k());
        assert!(source.ring_degree() == RING_DEGREE);
        assert!(source.w1_words() == layout::w1_words(params.k(), RING_DEGREE));
        assert!(source.w1_bits_per_word() == params.w1_bits() as usize);
        assert!(source.w1_bits() == P::W1_TOTAL_BITS);
        assert!(source.w1_encoded_bytes() == w1_encoded);
        assert!(source.permutations() == chain.permutations());
        assert!(
            source.permutations() - sampler_blocks == layout::challenge_hash_blocks(w1_encoded)
        );
        assert!(source.seed_bits() == layout::seed_bits(seed_bytes));
        assert!(source.stream_bits() == sampler_blocks * layout::RATE_BITS);
    }

    check::<MlDsa44>(dovetail_hash::mldsa44::layout::SELECTED);
    check::<MlDsa65>(dovetail_hash::mldsa65::layout::SELECTED);
    check::<MlDsa87>(dovetail_hash::mldsa87::layout::SELECTED);

    // The free layout constants always describe ML-DSA-44.
    let mldsa44 = layout::SELECTED;
    assert!(layout::W1_WORDS == mldsa44.w1_words());
    assert!(layout::W1_BITS_PER_WORD == mldsa44.w1_bits_per_word());
    assert!(layout::W1_ENCODED_BYTES == mldsa44.w1_encoded_bytes());
    assert!(layout::PERMUTATIONS == mldsa44.permutations());
    assert!(layout::SEED_BITS == mldsa44.seed_bits());
    assert!(layout::STREAM_BITS == mldsa44.stream_bits());

    let mut i = 0;
    while i < ParameterSet::ALL.len() {
        assert!(ParameterSet::ALL[i]
            .params()
            .c_tilde_bytes()
            .is_multiple_of(8));
        i += 1;
    }
};

pub use dovetail_types::live_draws;

mod roster;
#[cfg(any(feature = "prover", test))]
use roster::SELECTED_QUOTIENT_SLICE;
use roster::{
    SELECTED_BLOCK_VARIABLES, SELECTED_CELLS_PER_RECORD, SELECTED_CELL_VARIABLES, SELECTED_COLUMNS,
    SELECTED_CUBE_SLICES, SELECTED_F3_OFFSET, SELECTED_F4_OFFSET, SELECTED_F5_INDEX,
    SELECTED_F6_INDEX, SELECTED_F7_INDEX, SELECTED_F8_INDEX, SELECTED_HIGH_PLANES,
    SELECTED_LINEAR_CLAIMS, SELECTED_LIVE_ROW_CELLS, SELECTED_L_BIT_WEIGHTS, SELECTED_MATRIX_POLYS,
    SELECTED_OMEGA, SELECTED_ROWS, SELECTED_SIGN_BITS_OFFSET, SELECTED_SLACK_BITS,
    SELECTED_SLACK_BIT_WEIGHTS, SELECTED_TOTAL_CLAIMS, SELECTED_W1_TOTAL_BITS,
    SELECTED_Z_BIT_WEIGHTS,
};
#[cfg(feature = "prover")]
use roster::{
    SELECTED_HASH_SLICES, SELECTED_HASH_SLICE_VARIABLES, SELECTED_LOW_PLANES,
    SELECTED_RESPONSE_PLANES, SELECTED_SAMPLER_SLICES,
};

// Integer certificates for the live prefixes and the padded record. The same
// predicates run on the three reference layouts and on the exported weights.
mod integer_bounds;

#[cfg(test)]
mod tests {
    use super::params::ParamSet;
    use dovetail_mldsa::ParameterSet;

    #[test]
    fn statement_sizes_match_v1() {
        use super::max_statement_bytes;

        assert_eq!(max_statement_bytes(ParameterSet::MlDsa44), 103_022_620);
        assert_eq!(max_statement_bytes(ParameterSet::MlDsa65), 144_965_660);
        assert_eq!(max_statement_bytes(ParameterSet::MlDsa87), 186_908_700);
    }

    #[test]
    fn transcript_and_digest_domains_are_distinct_and_prefix_free() {
        use super::statement::digest_domain;
        use dovetail_types::wire::proof_domain;
        use ParameterSet::{MlDsa44, MlDsa65, MlDsa87};

        for (set, expected) in [
            (MlDsa44, b"dovetail/mldsa44/signature-aggregation/v1"),
            (MlDsa65, b"dovetail/mldsa65/signature-aggregation/v1"),
            (MlDsa87, b"dovetail/mldsa87/signature-aggregation/v1"),
        ] {
            assert_eq!(proof_domain(set), expected);
        }
        let domains = [
            proof_domain(MlDsa44),
            proof_domain(MlDsa65),
            proof_domain(MlDsa87),
            digest_domain(MlDsa44),
            digest_domain(MlDsa65),
            digest_domain(MlDsa87),
        ];
        for (i, left) in domains.iter().enumerate() {
            assert_ne!(left.len(), 0);
            for (j, right) in domains.iter().enumerate() {
                if i != j {
                    assert_ne!(left, right, "domain {i} equals domain {j}");
                    assert!(
                        !left.starts_with(right),
                        "domain {j} is a prefix of domain {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn set_sizes_and_statement_caps_match_fips204_formulas() {
        use super::statement::{record_encoded_len, statement_encoded_len};
        use super::{max_statement_bytes, public_key_bytes, signature_bytes};

        // Independent FIPS 204 Table 1/2 parameters: (set, k, l, z_bits, omega, c_tilde_bytes).
        let cases = [
            (
                ParameterSet::MlDsa44,
                4_usize,
                4_usize,
                18_usize,
                80_usize,
                32_usize,
            ),
            (ParameterSet::MlDsa65, 6, 5, 20, 55, 48),
            (ParameterSet::MlDsa87, 8, 7, 20, 75, 64),
        ];
        for (set, k, l, z_bits, omega, c_tilde) in cases {
            let expected_pk = 32 + k * 256 * 10 / 8;
            let expected_sig = c_tilde + l * 256 * z_bits / 8 + omega + k;
            assert_eq!(public_key_bytes(set), expected_pk, "{set:?}");
            assert_eq!(signature_bytes(set), expected_sig, "{set:?}");
            assert_eq!(
                max_statement_bytes(set),
                28 + 65_536 * (expected_pk + 4) + 16_777_216,
                "{set:?}"
            );
            assert_eq!(record_encoded_len(set, 0), Some(expected_pk + 4), "{set:?}");
            assert_eq!(
                record_encoded_len(set, 37),
                Some(expected_pk + 4 + 37),
                "{set:?}"
            );
            assert_eq!(record_encoded_len(set, usize::MAX), None, "{set:?}");
            assert_eq!(
                statement_encoded_len(set, 256, 1234),
                Some(28 + 256 * (expected_pk + 4) + 1234),
                "{set:?}"
            );
            assert_eq!(statement_encoded_len(set, usize::MAX, 0), None, "{set:?}");
        }
    }

    #[test]
    fn sampler_domains_match_the_squeeze_stream() {
        use super::params::{MlDsa44, MlDsa65, MlDsa87};

        fn check<P: ParamSet>(blocks: usize, slots: usize, slot_bits: usize, tau: usize) {
            // SHAKE256 supplies 136 bytes per block. Only the first eight hold signs.
            let draws = blocks * 136 - 8;
            assert_eq!(super::live_draws(P::SET), draws);
            assert_eq!(P::LIVE_DRAWS, draws);
            assert_eq!(P::SAMPLER_SLOTS_PADDED, slots);
            assert_eq!(P::SAMPLER_SLOT_BITS, slot_bits);
            assert_eq!(P::TAU, tau);
        }
        check::<MlDsa44>(1, 128, 7, 39);
        check::<MlDsa65>(2, 512, 9, 49);
        check::<MlDsa87>(2, 512, 9, 60);
    }
}
