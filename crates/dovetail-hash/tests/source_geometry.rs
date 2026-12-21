//! Independent ML-DSA-44 dimensions for the packed source and content projection.
#![forbid(unsafe_code)]
#![warn(clippy::cast_sign_loss)]
// Keep the SHAKE layout names consistent across input and output tables.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]

use dovetail_hash::mldsa44::{layout, profile};

#[test]
fn hash_dimensions_match_the_record_layout() {
    let live = 1024 * 6 + 1088 + 256 + (13 + 1) * 1600;
    assert_eq!(layout::BITS, 32_768);
    assert_eq!(layout::LOG_BITS, 15);
    assert_eq!(layout::WORDS, 256);
    assert_eq!(layout::CONTENT_BITS, 8192);
    assert_eq!(layout::USEFUL, live);
    assert_eq!(layout::BITS - layout::USEFUL, 2880);
    assert_eq!(layout::PERMUTATIONS, 8);
    assert_eq!(dovetail_keccak_gkr::chain::LAYERS, 12);
    for records in [256, 1024, 32768] {
        let producer = profile::Profile::new(records).unwrap();
        let log = records.trailing_zeros() as usize;
        assert_eq!(producer.words(), records * 256);
        assert_eq!(producer.log_words(), log + 8);
        assert_eq!(producer.log_bits(), log + 15);
        assert_eq!(producer.records() * layout::PERMUTATIONS, records * 8);
        assert_eq!(
            producer.records() * layout::CONTENT_BITS,
            records * 512 * 16
        );
        assert_eq!(producer.words() * 128, records * layout::BITS);
    }
    for bit in 0..layout::BITS {
        assert_eq!(layout::role(bit).is_live(), bit < live);
    }
}

#[test]
fn all_three_profiles_are_available_together() {
    use dovetail_hash::{mldsa44, mldsa65, mldsa87};

    let small = mldsa44::Profile::new(64).unwrap();
    let medium = mldsa65::Profile::new(64).unwrap();
    let large = mldsa87::Profile::new(64).unwrap();
    assert_eq!(small.words(), 64 * 256);
    assert_eq!(medium.words(), 64 * 512);
    assert_eq!(large.words(), 64 * 512);
    assert_eq!(mldsa44::claims::ClaimId::ordered().len(), 8);
    assert_eq!(mldsa65::claims::ClaimId::ordered().len(), 8);
    assert_eq!(mldsa87::claims::ClaimId::ordered().len(), 10);
    assert_eq!(mldsa44::HashProof::draw_counts(small), [271, 23]);
    assert_eq!(mldsa65::HashProof::draw_counts(medium), [284, 41]);
    assert_eq!(mldsa87::HashProof::draw_counts(large), [292, 43]);
    assert_eq!(
        mldsa44::PROFILE_ID,
        b"dovetail/mldsa44/dense-binary-source/v1"
    );
    assert_eq!(
        mldsa65::PROFILE_ID,
        b"dovetail/mldsa65/dense-binary-source/v1"
    );
    assert_eq!(
        mldsa87::PROFILE_ID,
        b"dovetail/mldsa87/dense-binary-source/v1"
    );
}
