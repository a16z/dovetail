//! The eight-byte HASH-V1 tag (one trailing NUL) precedes the permutation
//! and reduction vectors. Each vector starts with a little-endian u32 count
//! followed by that many 16-byte field elements. The profile fixes both
//! counts, so the total is 16 + 16 × (permutation count + reduction count).

use crate::codec::Reader;
use crate::Error;
use dovetail_proof::field::{decode_gf128, encode_gf128, Gf128};

const HASH_MAGIC: &[u8; 8] = b"HASH-V1\0";

/// Counts in wire order, derived from the selected profile, never from the input.
#[derive(Clone, Copy)]
pub(crate) struct HashDimensions(pub(crate) [usize; 2]);

impl HashDimensions {
    /// Exact byte count including the magic and both LE32 element counts.
    pub(crate) fn byte_len(self) -> Result<usize, Error> {
        let [permutation, reduction] = self.0;
        permutation
            .checked_add(reduction)
            .and_then(|n| n.checked_mul(16))
            .and_then(|n| n.checked_add(HASH_MAGIC.len() + 8))
            .ok_or(Error::LengthOverflow)
    }

    /// Validate both vectors before the envelope checks the native stream or allocates.
    pub(crate) fn prepare(self, fields: [&[Gf128]; 2]) -> Result<HashFrame<'_>, Error> {
        if fields.map(<[Gf128]>::len) != self.0 {
            return Err(Error::Encoding);
        }
        let [permutation, reduction] = self
            .0
            .map(|n| u32::try_from(n).map_err(|_| Error::LengthOverflow));
        Ok(HashFrame {
            counts: [permutation?, reduction?],
            fields,
        })
    }

    /// Check both counts and exact EOF before allocating either vector.
    fn slices(self, bytes: &[u8]) -> Result<[&[u8]; 2], Error> {
        let mut reader = Reader::new(bytes);
        if reader.take(HASH_MAGIC.len())? != HASH_MAGIC {
            return Err(Error::Magic);
        }
        let mut slices = [&[][..]; 2];
        for (slice, length) in slices.iter_mut().zip(self.0) {
            if reader.length()? != length {
                return Err(Error::Encoding);
            }
            *slice = reader.take(length.checked_mul(16).ok_or(Error::LengthOverflow)?)?;
        }
        reader.finish()?;
        Ok(slices)
    }

    pub(crate) fn decode(self, bytes: &[u8]) -> Result<[Vec<Gf128>; 2], Error> {
        let [permutation, reduction] = self.slices(bytes)?;
        let fields = |slice: &[u8]| {
            slice
                .as_chunks::<16>()
                .0
                .iter()
                .map(|bytes| decode_gf128(bytes).map_err(|_| Error::Encoding))
                .collect::<Result<Vec<Gf128>, Error>>()
        };
        Ok([fields(permutation)?, fields(reduction)?])
    }
}

/// Borrow the checked vectors until the final envelope buffer is ready.
pub(crate) struct HashFrame<'a> {
    counts: [u32; 2],
    fields: [&'a [Gf128]; 2],
}

impl HashFrame<'_> {
    pub(crate) fn write_to(self, out: &mut Vec<u8>) {
        out.extend_from_slice(HASH_MAGIC);
        for (count, field) in self.counts.into_iter().zip(self.fields) {
            out.extend_from_slice(&count.to_le_bytes());
            for &value in field {
                out.extend_from_slice(&encode_gf128(value));
            }
        }
    }
}
