use super::{Arc, NegatedBitDecoder, SignedBlockDecoder};

#[test]
#[allow(
    clippy::type_complexity,
    reason = "the type is written out once where it is used"
)]
fn negated_bit_decoder_exact_extrema_matches_decoded_scan() {
    let cases: &[(&[u64], usize, usize, Vec<(usize, i8)>)] = &[
        (&[0, 0], 0, 128, vec![]),
        (&[0, 0], 0, 70, vec![]),
        (&[0, 1 << 5], 0, 70, vec![]),
        (&[0, 1 << 6], 0, 70, vec![]),
        (&[u64::MAX, u64::MAX], 0, 128, vec![]),
        (&[u64::MAX, 0, 1 << 63], 1, 128, vec![]),
        (&[0, 1 << 63], 1, 63, vec![]),
        (&[0, 0], 0, 64, vec![(3, -2)]),
        (&[0, 0], 0, 64, vec![(3, 1)]),
    ];
    for &(raw_words, word_offset, live_bits, ref overrides) in cases {
        let dec = NegatedBitDecoder {
            words: Arc::new(raw_words.to_vec()),
            word_offset,
            live_bits,
            overrides: overrides.clone(),
        };
        let mut decoded = vec![0i8; live_bits];
        dec.decode_i8(0, &mut decoded);
        let expected = decoded
            .iter()
            .fold((0i8, 0i8), |(mn, mx), &v| (mn.min(v), mx.max(v)));
        match dec.exact_extrema_i8(live_bits) {
            Some(got) => {
                assert_eq!(overrides.len(), 0);
                assert_eq!(got, expected);
            }
            None => {
                assert_ne!(overrides.len(), 0);
            }
        }
    }
    let empty = NegatedBitDecoder {
        words: Arc::new(vec![u64::MAX]),
        word_offset: 0,
        live_bits: 64,
        overrides: vec![],
    };
    assert_eq!(empty.exact_extrema_i8(0), Some((0, 0)));
    assert_eq!(empty.exact_extrema_i8(65), None);

    let dec = NegatedBitDecoder {
        words: Arc::new(vec![0x1111, 0x2222, 0x3333]),
        word_offset: 1,
        live_bits: 128,
        overrides: vec![],
    };
    assert_eq!(
        dec.borrowed_negated_binary_u64(0, 128),
        Some(&[0x2222, 0x3333][..])
    );
    assert_eq!(dec.borrowed_negated_binary_u64(64, 64), Some(&[0x3333][..]));
    assert_eq!(dec.borrowed_negated_binary_u64(32, 64), None);
    assert_eq!(dec.borrowed_negated_binary_u64(0, 96), None);
    assert_eq!(dec.borrowed_negated_binary_u64(64, 128), None);
    let with_ov = NegatedBitDecoder {
        words: Arc::new(vec![0x1111, 0x2222]),
        word_offset: 0,
        live_bits: 128,
        overrides: vec![(0, -1)],
    };
    assert_eq!(with_ov.borrowed_negated_binary_u64(0, 128), None);
}

#[test]
fn both_bit_decodings_match_individual_bits_for_every_byte() {
    let bytes: Vec<u8> = (0..=255).collect();
    let mut words = vec![u64::MAX, 0];
    words.extend(
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes),
    );
    let decoder = NegatedBitDecoder {
        words: Arc::new(words),
        word_offset: 1,
        live_bits: 64 + 256 * 8,
        overrides: vec![],
    };
    for (start, len) in [
        (0, 0),
        (0, 64),
        (0, 72),
        (0, 73),
        (64, 2048),
        (0, 2111),
        (127, 513),
    ] {
        let expected: Vec<i8> = (start..start + len)
            .map(|i| {
                let word = decoder.words[1 + i / 64];
                i8::from(word & (1 << (i % 64)) != 0)
            })
            .collect();
        let mut unpacked = vec![42; len];
        decoder.decode_i8(start, &mut unpacked);
        assert!(unpacked.iter().zip(&expected).all(|(&a, &b)| a == -b));
        let empty = decoder
            .decode_negated_binary_01_i8(start, &mut unpacked)
            .unwrap()
            .unwrap();
        assert_eq!(empty, expected.iter().all(|&bit| bit == 0));
        assert_eq!(unpacked, expected);
    }
}

#[test]
fn bit_overrides_can_clear_the_last_one_or_reject_a_non_bit() {
    let mut decoder = NegatedBitDecoder {
        words: Arc::new(vec![1 << 63]),
        word_offset: 0,
        live_bits: 64,
        overrides: vec![(63, 0)],
    };
    let mut out = [42; 64];
    assert!(decoder
        .decode_negated_binary_01_i8(0, &mut out)
        .unwrap()
        .unwrap());
    assert_eq!(out, [0; 64]);
    decoder.overrides.push((63, -2));
    assert!(decoder
        .decode_negated_binary_01_i8(0, &mut out)
        .unwrap()
        .is_err());
    decoder.decode_i8(0, &mut out);
    assert_eq!(out[63], -2);
}
