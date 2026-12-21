//! Dovetail v1 public statements and proofs share a 28-byte little-endian header.
//! Bytes 0..16 hold the NUL-padded magic. Format and transcript versions
//! follow as two u16 values, both 1. Byte 20 selects 44, 65 or 87. Bytes
//! 21..24 encode pure mode, empty context and flags, each zero. Bytes
//! 24..28 give the u32 record count.

use crate::{Error, FORMAT_VERSION, TRANSCRIPT_VERSION};

/// Shared 28-byte header length for canonical statements and envelopes.
pub const HEADER_BYTES: usize = 28;

/// Byte offset of the parameter-set identifier in the 28-byte shared header.
pub const PARAMETER_SET_OFFSET: usize = 20;
/// Header byte encoding `ParameterSet::MlDsa44`.
pub const PARAMETER_SET_BYTE_44: u8 = 44;
/// Header byte encoding `ParameterSet::MlDsa65`.
pub const PARAMETER_SET_BYTE_65: u8 = 65;
/// Header byte encoding `ParameterSet::MlDsa87`.
pub const PARAMETER_SET_BYTE_87: u8 = 87;

/// Encode a standardized `ParameterSet` as its wire header byte.
#[inline]
#[must_use]
pub const fn parameter_set_byte(set: dovetail_mldsa::ParameterSet) -> u8 {
    match set {
        dovetail_mldsa::ParameterSet::MlDsa44 => PARAMETER_SET_BYTE_44,
        dovetail_mldsa::ParameterSet::MlDsa65 => PARAMETER_SET_BYTE_65,
        dovetail_mldsa::ParameterSet::MlDsa87 => PARAMETER_SET_BYTE_87,
    }
}

/// Decode a wire header parameter-set byte, refusing every value other than
/// `44`, `65`, and `87`.
#[inline]
pub const fn parameter_set_from_byte(byte: u8) -> Result<dovetail_mldsa::ParameterSet, Error> {
    match byte {
        PARAMETER_SET_BYTE_44 => Ok(dovetail_mldsa::ParameterSet::MlDsa44),
        PARAMETER_SET_BYTE_65 => Ok(dovetail_mldsa::ParameterSet::MlDsa65),
        PARAMETER_SET_BYTE_87 => Ok(dovetail_mldsa::ParameterSet::MlDsa87),
        _ => Err(Error::ParameterSet),
    }
}

#[inline]
pub(crate) fn header_bytes_for(
    magic: &[u8; 16],
    set: dovetail_mldsa::ParameterSet,
    count: usize,
) -> [u8; HEADER_BYTES] {
    let count = u32::try_from(count).expect("admitted record count fits u32");
    let mut bytes = [0; HEADER_BYTES];
    bytes[..16].copy_from_slice(magic);
    bytes[16..18].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    bytes[18..20].copy_from_slice(&TRANSCRIPT_VERSION.to_le_bytes());
    bytes[PARAMETER_SET_OFFSET] = parameter_set_byte(set);
    bytes[24..28].copy_from_slice(&count.to_le_bytes());
    bytes
}

/// Borrowed exact-consumption reader for parameter-set framing.
pub struct Reader<'a> {
    remaining: &'a [u8],
}

impl<'a> Reader<'a> {
    #[inline]
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { remaining: bytes }
    }

    #[inline]
    pub fn take(&mut self, length: usize) -> Result<&'a [u8], Error> {
        if length > self.remaining.len() {
            return Err(Error::Truncated);
        }
        let (prefix, tail) = self.remaining.split_at(length);
        self.remaining = tail;
        Ok(prefix)
    }

    #[inline]
    pub fn byte(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn u16(&mut self) -> Result<u16, Error> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    #[inline]
    pub fn length(&mut self) -> Result<usize, Error> {
        let bytes = self.take(4)?;
        let value = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        usize::try_from(value).map_err(|_| Error::LengthOverflow)
    }

    #[inline]
    pub fn finish(self) -> Result<(), Error> {
        if self.remaining.is_empty() {
            Ok(())
        } else {
            Err(Error::TrailingBytes)
        }
    }
}

#[inline]
pub(crate) fn check_count(count: usize) -> Result<(), Error> {
    if dovetail_commitment::mldsa::aggregate::AggregateSize::RECORD_COUNTS.contains(&count) {
        Ok(())
    } else {
        Err(Error::RecordCount)
    }
}

/// Encode the 28-byte shared header for `magic`, `set`, and an admitted record `count`.
#[inline]
pub fn encode_header_for(
    magic: &[u8; 16],
    set: dovetail_mldsa::ParameterSet,
    count: usize,
) -> Result<[u8; HEADER_BYTES], Error> {
    check_count(count)?;
    Ok(header_bytes_for(magic, set, count))
}

/// Check the shared header and leave the reader positioned at the payload.
#[inline]
pub fn decode_header_reader_expecting(
    reader: &mut Reader<'_>,
    magic: &[u8; 16],
    expected: dovetail_mldsa::ParameterSet,
) -> Result<usize, Error> {
    if reader.take(16)? != magic {
        return Err(Error::Magic);
    }
    if reader.u16()? != FORMAT_VERSION {
        return Err(Error::FormatVersion);
    }
    if reader.u16()? != TRANSCRIPT_VERSION {
        return Err(Error::TranscriptVersion);
    }
    let set = parameter_set_from_byte(reader.byte()?)?;
    if set != expected {
        return Err(Error::ParameterSet);
    }
    if reader.byte()? != 0 {
        return Err(Error::Mode);
    }
    if reader.byte()? != 0 {
        return Err(Error::Context);
    }
    if reader.byte()? != 0 {
        return Err(Error::Flags);
    }
    let count = reader.length()?;
    check_count(count)?;
    Ok(count)
}

/// Decode a complete 28-byte shared header, refusing any parameter set other than `expected`.
#[inline]
pub fn decode_header_expecting(
    bytes: &[u8],
    magic: &[u8; 16],
    expected: dovetail_mldsa::ParameterSet,
) -> Result<usize, Error> {
    let mut reader = Reader::new(bytes);
    let count = decode_header_reader_expecting(&mut reader, magic, expected)?;
    reader.finish()?;
    Ok(count)
}

const _: () = {
    use dovetail_mldsa::ParameterSet;

    assert!(parameter_set_byte(ParameterSet::MlDsa44) == 44);
    assert!(parameter_set_byte(ParameterSet::MlDsa65) == 65);
    assert!(parameter_set_byte(ParameterSet::MlDsa87) == 87);
    assert!(matches!(
        parameter_set_from_byte(44),
        Ok(ParameterSet::MlDsa44)
    ));
    assert!(matches!(
        parameter_set_from_byte(65),
        Ok(ParameterSet::MlDsa65)
    ));
    assert!(matches!(
        parameter_set_from_byte(87),
        Ok(ParameterSet::MlDsa87)
    ));
};
