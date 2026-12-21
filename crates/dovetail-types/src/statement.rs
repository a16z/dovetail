//! Dovetail v1 uses little-endian integers and requires exact EOF.
//!
//! A public statement starts with the 28-byte shared header (DOVETAIL-PUBLIC
//! and one NUL). Each ordered row contains a public key, a u32 message length
//! and that many raw bytes. Keys occupy 1312, 1952 or 2592 bytes for ML-DSA-44,
//! ML-DSA-65 or ML-DSA-87. The total is 28 + rows × (key width + 4) + message bytes.
//!
//! A signed input starts with DOVETAIL-SIGNED and one NUL, u16 version 1,
//! two zero bytes and a u64 public statement length. After those 28 bytes
//! come the complete public statement, a matching u32 signature count and
//! one signature per row in order (2420, 3309 or 4627 bytes respectively).
//! The total is 32 + statement length + rows × signature width.

use crate::codec::{
    check_count, decode_header_reader_expecting, header_bytes_for, Reader, HEADER_BYTES,
};
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
use crate::{Error, MAX_MESSAGE_BYTES, MAX_RECORDS, MAX_TOTAL_MESSAGE_BYTES, STATEMENT_MAGIC};
use dovetail_mldsa::ParameterSet;
#[cfg(feature = "parallel-verifier")]
use rayon::prelude::*;
use std::sync::OnceLock;

mod digest;
#[doc(hidden)]
pub use digest::digest_from_key_hashes;

/// The borrowed public key and message of every framed record.
#[cfg(feature = "parallel-verifier")]
type Rows<'a> = Vec<(&'a [u8], &'a [u8])>;

/// Maximum complete public encoding under the per-message and total budgets.
/// The bound includes a public key and length prefix for each of [`MAX_RECORDS`] rows.
#[must_use]
pub const fn max_statement_bytes(set: ParameterSet) -> usize {
    HEADER_BYTES
        + MAX_RECORDS * (crate::public_key_bytes(set) + RECORD_LENGTH_PREFIX_BYTES)
        + MAX_TOTAL_MESSAGE_BYTES
}

/// Magic of the CLI's private signed-input container.
pub const INPUT_MAGIC: &[u8; 16] = b"DOVETAIL-SIGNED\0";
/// Little-endian signed-input version 1 and two reserved zero bytes.
pub const INPUT_VERSION_AND_RESERVED: [u8; 4] = [1, 0, 0, 0];
/// Signed header width including the version, reserved bytes and statement length.
pub const INPUT_HEADER_BYTES: usize = INPUT_MAGIC.len() + INPUT_VERSION_AND_RESERVED.len() + 8;
/// Encoded signature count after the public statement.
pub const INPUT_COUNT_BYTES: usize = 4;
/// Maximum complete signed-input file for the supplied parameter set.
#[must_use]
pub const fn max_signed_input_bytes(set: ParameterSet) -> usize {
    INPUT_HEADER_BYTES
        + max_statement_bytes(set)
        + INPUT_COUNT_BYTES
        + MAX_RECORDS * set.params().signature_bytes()
}

/// Read the bounded outer frame under the caller's expected parameter set.
/// The returned statement still requires its header, records and count to be checked.
pub fn signed_frame(bytes: &[u8], set: ParameterSet) -> Result<(&[u8], usize, &[u8]), Error> {
    if bytes.len() > max_signed_input_bytes(set) {
        return Err(Error::StatementLength);
    }
    let mut reader = Reader::new(bytes);
    if reader.take(INPUT_MAGIC.len())? != INPUT_MAGIC
        || reader.take(INPUT_VERSION_AND_RESERVED.len())? != INPUT_VERSION_AND_RESERVED
    {
        return Err(Error::Encoding);
    }
    let len = u64::from_le_bytes(reader.take(8)?.try_into().map_err(|_| Error::Truncated)?);
    let len = usize::try_from(len).map_err(|_| Error::LengthOverflow)?;
    if len > max_statement_bytes(set) {
        return Err(Error::StatementLength);
    }
    let public = reader.take(len)?;
    let count = reader.length()?;
    check_count(count)?;
    let len = count
        .checked_mul(set.params().signature_bytes())
        .ok_or(Error::LengthOverflow)?;
    let signatures = reader.take(len)?;
    reader.finish()?;
    Ok((public, count, signatures))
}

// Native key decoding checks length alone. The framing scan and the inline
// array must agree with that length before we can copy a scanned key directly.
const _: () = {
    const fn check<P: ParamSet>() {
        let native = P::SET.params().public_key_bytes();
        assert!(crate::public_key_bytes(P::SET) == native);
        assert!(std::mem::size_of::<P::Key>() == native);
    }
    check::<MlDsa44>();
    check::<MlDsa65>();
    check::<MlDsa87>();
};

/// One canonical public key and raw message. All signature data is private.
/// Construction validates encoding only, not possession of a valid signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublicRecordFor<P: ParamSet> {
    public_key: P::Key,
    message: Vec<u8>,
}

impl<P: ParamSet> PublicRecordFor<P> {
    /// Validate lengths before copying untrusted input. A key of the right
    /// length is a canonical key: its encoding has no other condition.
    pub fn new(public_key: &[u8], message: &[u8]) -> Result<Self, Error> {
        if public_key.len() != crate::public_key_bytes(P::SET) {
            return Err(Error::PublicKeyLength);
        }
        if message.len() > MAX_MESSAGE_BYTES {
            return Err(Error::MessageLength);
        }
        // Matrix/circuit resource admission belongs to the full relation.
        Ok(Self {
            public_key: public_key.try_into().map_err(|_| Error::PublicKeyLength)?,
            message: message.to_vec(),
        })
    }

    /// Canonical public key of the selected parameter set.
    #[must_use]
    pub const fn public_key(&self) -> &P::Key {
        &self.public_key
    }

    /// Raw message, interpreted only in pure mode with empty context.
    #[must_use]
    pub fn message(&self) -> &[u8] {
        &self.message
    }
}

/// Ordered public input at one of the supported exact lane record counts.
/// No deduplication, sorting, implicit batch padding or public signature bytes.
#[derive(Clone, Debug)]
pub struct StatementFor<P: ParamSet> {
    records: Vec<PublicRecordFor<P>>,
    encoded_len: usize,
    digest: OnceLock<[u8; 32]>,
}

impl<P: ParamSet> StatementFor<P> {
    /// Enforce record count and total message budget on checked immutable rows.
    pub fn new(records: Vec<PublicRecordFor<P>>) -> Result<Self, Error> {
        check_count(records.len())?;
        let mut total = 0;
        for record in &records {
            total = add_message(total, record.message.len())?;
        }
        let encoded_len =
            statement_encoded_len(P::SET, records.len(), total).ok_or(Error::LengthOverflow)?;
        if encoded_len > max_statement_bytes(P::SET) {
            return Err(Error::StatementLength);
        }
        Ok(Self {
            records,
            encoded_len,
            digest: OnceLock::new(),
        })
    }

    /// Public records in their original order, including repeated records.
    #[must_use]
    pub fn records(&self) -> &[PublicRecordFor<P>] {
        &self.records
    }

    /// Encode exactly the fixed production grammar.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.encoded_len);
        self.visit_encoding(|part| bytes.extend_from_slice(part));
        bytes
    }

    /// Length of the canonical public encoding, checked during construction.
    #[must_use]
    pub const fn encoded_len(&self) -> usize {
        self.encoded_len
    }

    /// Stream the same canonical public bytes without a second statement buffer.
    pub fn write_to(&self, writer: &mut impl std::io::Write) -> std::io::Result<()> {
        let mut result = Ok(());
        self.visit_encoding(|part| {
            if result.is_ok() {
                result = writer.write_all(part);
            }
        });
        result
    }

    /// Decode with a complete allocation-free framing scan before owned rows.
    /// Records are built only after all lengths and EOF pass.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        let count = Self::validate_framing(bytes)?;
        let mut reader = Reader::new(bytes);
        reader.take(HEADER_BYTES)?;
        let mut records = Vec::with_capacity(count);
        for _ in 0..count {
            let key = reader.take(crate::public_key_bytes(P::SET))?;
            let length = reader.length()?;
            let message = reader.take(length)?;
            records.push(PublicRecordFor {
                public_key: key.try_into().map_err(|_| Error::PublicKeyLength)?,
                message: message.to_vec(),
            });
        }
        reader.finish()?;
        Ok(Self {
            records,
            encoded_len: bytes.len(),
            digest: OnceLock::new(),
        })
    }

    /// [`Self::decode`] with the records built by the workers of the current Rayon
    /// pool. Framing is scanned first on the caller, so every framing error is
    /// the one [`Self::decode`] reports; records are collected by index and
    /// keep the order of the input. The prover and the verifier built with
    /// `parallel-verifier` both decode through this function.
    #[cfg(feature = "parallel-verifier")]
    pub fn decode_on_pool(bytes: &[u8]) -> Result<Self, Error> {
        if rayon::current_num_threads() <= 1 {
            return Self::decode(bytes);
        }
        let rows = Self::rows(bytes)?;
        Self::new(checked_on_pool(&rows, &PublicRecordFor::<P>::new)?)
    }

    // Complete allocation-free framing, message budget, and EOF check.
    fn validate_framing(bytes: &[u8]) -> Result<usize, Error> {
        scan_framing::<P>(bytes, |_| true, None)
    }

    // The borrowed key and message of every record, after the complete framing,
    // message budget and EOF have passed without allocation.
    #[cfg(feature = "parallel-verifier")]
    fn rows(bytes: &[u8]) -> Result<Rows<'_>, Error> {
        let count = Self::validate_framing(bytes)?;
        let mut reader = Reader::new(bytes);
        reader.take(HEADER_BYTES)?;
        let mut rows = Vec::with_capacity(count);
        for _ in 0..count {
            let key = reader.take(crate::public_key_bytes(P::SET))?;
            let length = reader.length()?;
            rows.push((key, reader.take(length)?));
        }
        reader.finish()?;
        Ok(rows)
    }

    /// Bind the canonical header and ordered key hashes, message lengths and messages.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        if let Some(digest) = self.digest.get() {
            return *digest;
        }
        // Rayon workers may also call digest(). Holding the initialization
        // lock while waiting for those workers can deadlock the pool.
        let digest = StatementViewFor::Records(self).digest_rows();
        let _ = self.digest.set(digest);
        digest
    }

    pub fn visit_encoding(&self, mut visit: impl FnMut(&[u8])) {
        visit(&header_bytes_for(
            STATEMENT_MAGIC,
            P::SET,
            self.records.len(),
        ));
        for record in &self.records {
            visit(record.public_key.as_ref());
            let length = u32::try_from(record.message.len()).expect("admitted message fits u32");
            visit(&length.to_le_bytes());
            visit(&record.message);
        }
    }
}

// Scan just the header and length fields. Taking a payload slice checks its
// bounds without reading or copying its contents.
fn scan_framing<P: ParamSet>(
    bytes: &[u8],
    admit: impl FnOnce(usize) -> bool,
    mut ends: Option<&mut Vec<usize>>,
) -> Result<usize, Error> {
    if bytes.len() > max_statement_bytes(P::SET) {
        return Err(Error::StatementLength);
    }
    let mut reader = Reader::new(bytes);
    let count = decode_header_reader_expecting(&mut reader, STATEMENT_MAGIC, P::SET)?;
    if !admit(count) {
        return Err(Error::RecordCount);
    }
    let mut total = 0;
    let key_bytes = crate::public_key_bytes(P::SET);
    let mut end = HEADER_BYTES;
    for _ in 0..count {
        reader.take(key_bytes)?;
        let length = reader.length()?;
        total = add_message(total, length)?;
        reader.take(length)?;
        end += key_bytes + RECORD_LENGTH_PREFIX_BYTES + length;
        if let Some(index) = &mut ends {
            // Wait for a complete row before allocating the bounded index.
            if index.is_empty() {
                index.reserve_exact(count);
            }
            index.push(end);
        }
    }
    reader.finish()?;
    Ok(count)
}

/// Canonical statement indexed once, with one end offset per row.
/// Standalone files own their bytes. Signed containers lend the public prefix.
#[derive(Debug)]
pub struct BinaryStatementFor<'a, P: ParamSet> {
    bytes: std::borrow::Cow<'a, [u8]>,
    ends: Vec<usize>,
    marker: std::marker::PhantomData<P>,
}

impl<'a, P: ParamSet> BinaryStatementFor<'a, P> {
    /// Validate the complete encoding and index the rows without copying payloads.
    pub fn decode(bytes: impl Into<std::borrow::Cow<'a, [u8]>>) -> Result<Self, Error> {
        Self::decode_if(bytes.into(), |_| true)
    }

    /// Require an installed proof layout before indexing the statement rows.
    pub fn decode_for_verification(
        bytes: impl Into<std::borrow::Cow<'a, [u8]>>,
    ) -> Result<Self, Error> {
        Self::decode_if(bytes.into(), P::admits_records)
    }

    fn decode_if(
        bytes: std::borrow::Cow<'a, [u8]>,
        admit: impl FnOnce(usize) -> bool,
    ) -> Result<Self, Error> {
        let mut ends = Vec::new();
        scan_framing::<P>(&bytes, admit, Some(&mut ends))?;
        Ok(Self {
            bytes,
            ends,
            marker: std::marker::PhantomData,
        })
    }

    fn rows(&self) -> impl Iterator<Item = (&[u8], &[u8])> {
        let mut start = HEADER_BYTES;
        self.ends.iter().map(move |&end| {
            let key_end = start + crate::public_key_bytes(P::SET);
            let key = &self.bytes[start..key_end];
            let message = &self.bytes[key_end + RECORD_LENGTH_PREFIX_BYTES..end];
            start = end;
            (key, message)
        })
    }
}

/// Two validated representations of the same canonical public statement.
#[derive(Clone, Copy)]
pub enum StatementViewFor<'a, P: ParamSet> {
    /// Application records or a decoded JSON transport.
    Records(&'a StatementFor<P>),
    /// A binary transport with slices into its original allocation.
    Binary(&'a BinaryStatementFor<'a, P>),
}

impl<'a, P: ParamSet> From<&'a StatementFor<P>> for StatementViewFor<'a, P> {
    fn from(statement: &'a StatementFor<P>) -> Self {
        Self::Records(statement)
    }
}

impl<'a, P: ParamSet> StatementViewFor<'a, P> {
    /// Compute the same statement digest from either validated representation.
    #[must_use]
    pub fn digest(self) -> [u8; 32] {
        match self {
            Self::Records(s) => s.digest(),
            Self::Binary(_) => self.digest_rows(),
        }
    }

    fn digest_rows(self) -> [u8; 32] {
        let (keys, messages) = self.row_slices();
        let hashes = dovetail_tables::public::statement_key_hashes(P::SET, &keys);
        digest_from_key_hashes::<P>(&hashes, &messages)
    }

    /// Count checked by the canonical header or the record constructor.
    #[must_use]
    pub fn record_count(self) -> usize {
        match self {
            Self::Records(s) => s.records.len(),
            Self::Binary(s) => s.ends.len(),
        }
    }

    /// Borrow the ordered keys without allocating a parallel list of messages.
    #[must_use]
    pub fn keys(self) -> Vec<&'a [u8]> {
        match self {
            Self::Records(s) => s.records.iter().map(|r| r.public_key().as_ref()).collect(),
            Self::Binary(s) => s.rows().map(|(key, _)| key).collect(),
        }
    }

    #[must_use]
    pub fn row_slices(self) -> (Vec<&'a [u8]>, Vec<&'a [u8]>) {
        match self {
            Self::Records(s) => s
                .records
                .iter()
                .map(|r| (r.public_key().as_ref(), r.message()))
                .unzip(),
            Self::Binary(s) => s.rows().unzip(),
        }
    }
}

// Cache population is not part of the public statement's identity.
impl<P: ParamSet> PartialEq for StatementFor<P> {
    fn eq(&self, other: &Self) -> bool {
        self.records == other.records && self.encoded_len == other.encoded_len
    }
}

impl<P: ParamSet> Eq for StatementFor<P> {}

/// One record per framed row, in input order, with `check` applied to the
/// rows by the workers of the current Rayon pool. Every row is checked, and
/// the refusal returned is that of the first refused row in input order,
/// whichever worker met a refusal first: the error of a serial loop that
/// stops at its first refusal. The check is an argument so that a test can
/// refuse rows: after the framing scan [`PublicRecordFor::new`] refuses none.
#[cfg(feature = "parallel-verifier")]
fn checked_on_pool<P: ParamSet>(
    rows: &[(&[u8], &[u8])],
    check: &(impl Fn(&[u8], &[u8]) -> Result<PublicRecordFor<P>, Error> + Sync),
) -> Result<Vec<PublicRecordFor<P>>, Error> {
    // Indexed collection keeps the record order.
    let checked: Vec<_> = rows
        .par_iter()
        .map(|&(key, message)| check(key, message))
        .collect();
    // Collecting from the owned vector lets the library unwrap the records
    // where they already lie, in place of a second vector.
    checked.into_iter().collect()
}

fn add_message(total: usize, length: usize) -> Result<usize, Error> {
    if length > MAX_MESSAGE_BYTES {
        return Err(Error::MessageLength);
    }
    let total = total.checked_add(length).ok_or(Error::LengthOverflow)?;
    if total > MAX_TOTAL_MESSAGE_BYTES {
        return Err(Error::TotalMessageLength);
    }
    Ok(total)
}

/// Statement digest domain for `ParameterSet::MlDsa44`.
pub const DIGEST_DOMAIN_44: &[u8] = b"dovetail/mldsa44/statement-parallel-hash/v1";
/// Statement digest domain for `ParameterSet::MlDsa65`.
pub const DIGEST_DOMAIN_65: &[u8] = b"dovetail/mldsa65/statement-parallel-hash/v1";
/// Statement digest domain for `ParameterSet::MlDsa87`.
pub const DIGEST_DOMAIN_87: &[u8] = b"dovetail/mldsa87/statement-parallel-hash/v1";
/// Byte length of the little-endian `u32` message length prefix in each encoded record.
pub const RECORD_LENGTH_PREFIX_BYTES: usize = 4;
/// Byte length of the `ParallelHash256` public-statement digest.
pub const STATEMENT_DIGEST_BYTES: usize = 32;

/// Statement digest domain for `set`.
#[inline]
#[must_use]
pub const fn digest_domain(set: ParameterSet) -> &'static [u8] {
    match set {
        ParameterSet::MlDsa44 => DIGEST_DOMAIN_44,
        ParameterSet::MlDsa65 => DIGEST_DOMAIN_65,
        ParameterSet::MlDsa87 => DIGEST_DOMAIN_87,
    }
}

/// Encoded byte length of one public statement record of `set` carrying a
/// message of `message_bytes` bytes: key bytes plus length prefix plus message.
#[inline]
#[must_use]
pub const fn record_encoded_len(set: ParameterSet, message_bytes: usize) -> Option<usize> {
    let Some(fixed) = crate::public_key_bytes(set).checked_add(RECORD_LENGTH_PREFIX_BYTES) else {
        return None;
    };
    fixed.checked_add(message_bytes)
}

/// Encoded byte length of a public statement of `set` with `record_count`
/// records whose messages sum to `total_message_bytes`.
#[inline]
#[must_use]
pub const fn statement_encoded_len(
    set: ParameterSet,
    record_count: usize,
    total_message_bytes: usize,
) -> Option<usize> {
    let Some(fixed) = crate::public_key_bytes(set).checked_add(RECORD_LENGTH_PREFIX_BYTES) else {
        return None;
    };
    let Some(records_fixed) = record_count.checked_mul(fixed) else {
        return None;
    };
    let Some(with_header) = HEADER_BYTES.checked_add(records_fixed) else {
        return None;
    };
    with_header.checked_add(total_message_bytes)
}

#[cfg(test)]
mod tests;
