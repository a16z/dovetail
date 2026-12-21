//! Shared header codec and aggregate framing tests.
pub use dovetail_types::codec::{
    decode_header_expecting, encode_header_for, parameter_set_byte, parameter_set_from_byte,
    HEADER_BYTES, PARAMETER_SET_BYTE_44, PARAMETER_SET_BYTE_65, PARAMETER_SET_BYTE_87,
    PARAMETER_SET_OFFSET,
};
#[cfg(test)]
pub(crate) use dovetail_types::codec::{decode_header_reader_expecting, Reader};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame_errors::check_frame_errors;
    use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
    use crate::{protocol::PROOF_MAGIC, Error, STATEMENT_MAGIC};
    use dovetail_commitment::mldsa::aggregate::AggregateSize;
    use dovetail_mldsa::ParameterSet;

    const SETS: [(ParameterSet, u8); 3] =
        [(MlDsa44::SET, 44), (MlDsa65::SET, 65), (MlDsa87::SET, 87)];

    #[test]
    fn parameter_set_byte_accepts_only_44_65_87_across_all_u8_values() {
        for byte in 0_u8..=u8::MAX {
            let expected = match byte {
                44 => Ok(ParameterSet::MlDsa44),
                65 => Ok(ParameterSet::MlDsa65),
                87 => Ok(ParameterSet::MlDsa87),
                _ => Err(Error::ParameterSet),
            };
            assert_eq!(parameter_set_from_byte(byte), expected, "byte {byte}");
            if let Ok(set) = expected {
                assert_eq!(parameter_set_byte(set), byte);
            }
            for magic in [PROOF_MAGIC, STATEMENT_MAGIC] {
                for (set, tag) in SETS {
                    let mut raw = encode_header_for(magic, set, 256).unwrap();
                    raw[PARAMETER_SET_OFFSET] = byte;
                    let result = if byte == tag {
                        Ok(256)
                    } else {
                        Err(Error::ParameterSet)
                    };
                    assert_eq!(
                        decode_header_reader_expecting(&mut Reader::new(&raw), magic, set),
                        result,
                        "{set:?} byte {byte}"
                    );
                }
            }
        }
    }

    #[test]
    fn header_encoding_matches_literal_bytes_and_refuses_all_cross_set_pairs() {
        assert_eq!(STATEMENT_MAGIC, b"DOVETAIL-PUBLIC\0");
        assert_eq!(PROOF_MAGIC, b"DOVETAIL-PROOF\0\0");
        for magic in [PROOF_MAGIC, STATEMENT_MAGIC] {
            for (set, tag) in SETS {
                for &count in AggregateSize::RECORD_COUNTS {
                    let mut expected = magic.to_vec();
                    expected.extend_from_slice(&[1, 0, 1, 0, tag, 0, 0, 0]);
                    expected.extend_from_slice(&u32::try_from(count).unwrap().to_le_bytes());
                    let encoded = encode_header_for(magic, set, count).unwrap();
                    assert_eq!(encoded.as_slice(), expected);
                    assert_eq!(encoded[PARAMETER_SET_OFFSET], parameter_set_byte(set));
                    let mut reader = Reader::new(&encoded);
                    assert_eq!(
                        decode_header_reader_expecting(&mut reader, magic, set),
                        Ok(count)
                    );
                    reader.finish().unwrap();
                    for receiver in ParameterSet::ALL {
                        let result = if receiver == set {
                            Ok(count)
                        } else {
                            Err(Error::ParameterSet)
                        };
                        assert_eq!(
                            decode_header_expecting(&encoded, magic, receiver),
                            result,
                            "{set:?} under {receiver:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn header_reader_leaves_the_payload_for_every_set() {
        for (set, _) in SETS {
            for magic in [PROOF_MAGIC, STATEMENT_MAGIC] {
                for &count in AggregateSize::RECORD_COUNTS {
                    let mut frame = encode_header_for(magic, set, count).unwrap().to_vec();
                    frame.extend_from_slice(b"payload");
                    let mut reader = Reader::new(&frame);
                    assert_eq!(
                        decode_header_reader_expecting(&mut reader, magic, set),
                        Ok(count)
                    );
                    assert_eq!(reader.take(b"payload".len()).unwrap(), b"payload");
                    reader.finish().unwrap();
                }
            }
        }
    }

    #[test]
    fn header_codec_refuses_bad_count_truncation_trailing_and_mutated_fields() {
        for (set, _) in SETS {
            for magic in [PROOF_MAGIC, STATEMENT_MAGIC] {
                for count in [255, usize::MAX] {
                    assert_eq!(
                        encode_header_for(magic, set, count),
                        Err(Error::RecordCount)
                    );
                }
                let decode_reader = |bytes: &[u8]| {
                    let mut reader = Reader::new(bytes);
                    let count = decode_header_reader_expecting(&mut reader, magic, set)?;
                    reader.finish()?;
                    Ok(count)
                };
                for count in [256, 1024] {
                    let valid = encode_header_for(magic, set, count).unwrap();
                    for cut in 0..valid.len() {
                        let prefix = &valid[..cut];
                        assert_eq!(decode_reader(prefix), Err(Error::Truncated), "cut {cut}");
                        assert_eq!(
                            decode_header_expecting(prefix, magic, set),
                            Err(Error::Truncated),
                            "cut {cut}"
                        );
                    }
                    check_frame_errors(set, &valid, |bytes| decode_reader(bytes).err());
                    check_frame_errors(set, &valid, |bytes| {
                        decode_header_expecting(bytes, magic, set).err()
                    });
                }
            }
        }
    }

    #[test]
    fn decode_header_refuses_foreign_sets_before_mode_flags_and_count() {
        for magic in [PROOF_MAGIC, STATEMENT_MAGIC] {
            for (sender, _) in SETS {
                let mut encoded = encode_header_for(magic, sender, 256).unwrap();
                encoded[PARAMETER_SET_OFFSET + 1..].fill(255);
                for receiver in ParameterSet::ALL {
                    if receiver == sender {
                        continue;
                    }
                    for end in 0..=HEADER_BYTES {
                        let mut reader = Reader::new(&encoded[..end]);
                        let expected = if end <= PARAMETER_SET_OFFSET {
                            Error::Truncated
                        } else {
                            Error::ParameterSet
                        };
                        assert_eq!(
                            decode_header_reader_expecting(&mut reader, magic, receiver),
                            Err(expected),
                            "{sender:?} under {receiver:?} cut {end}"
                        );
                    }
                }
            }
        }
    }
}
