use crate::codec::{parameter_set_byte, PARAMETER_SET_OFFSET};
use crate::Error;

pub fn check_frame_errors(
    set: dovetail_mldsa::ParameterSet,
    valid: &[u8],
    error: impl Fn(&[u8]) -> Option<Error>,
) {
    let mut bytes = valid.to_vec();
    for (offset, expected) in [
        (0, Error::Magic),
        (16, Error::FormatVersion),
        (18, Error::TranscriptVersion),
        (21, Error::Mode),
        (22, Error::Context),
        (23, Error::Flags),
        (24, Error::RecordCount),
    ] {
        bytes[offset] ^= 1;
        assert_eq!(error(&bytes), Some(expected), "offset {offset}");
        bytes[offset] ^= 1;
    }
    for byte in 0_u8..=u8::MAX {
        bytes[PARAMETER_SET_OFFSET] = byte;
        assert_eq!(
            error(&bytes),
            (byte != parameter_set_byte(set)).then_some(Error::ParameterSet),
            "byte {byte}"
        );
    }
    bytes[PARAMETER_SET_OFFSET] = valid[PARAMETER_SET_OFFSET];
    bytes.push(0);
    assert_eq!(error(&bytes), Some(Error::TrailingBytes));
    bytes[PARAMETER_SET_OFFSET] = 45;
    assert_eq!(error(&bytes), Some(Error::ParameterSet));

    bytes.truncate(valid.len());
    bytes[PARAMETER_SET_OFFSET] = valid[PARAMETER_SET_OFFSET];
    for count in [0_u32, 255, 32_769, 65_535, 65_537, 131_072] {
        bytes[24..28].copy_from_slice(&count.to_le_bytes());
        assert_eq!(error(&bytes), Some(Error::RecordCount));
    }
    bytes[0] ^= 1;
    assert_eq!(error(&bytes), Some(Error::Magic));
}
