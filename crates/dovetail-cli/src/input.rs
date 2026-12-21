//! Bounded private input for the prover. This container is never a public
//! statement or proof and is not accepted by the verifier transport.

use super::{BinaryStatement, Statement, StatementView, SELECTED_SET};
use crate::CliError;
use dovetail_mldsa::bounded::{BoundedVerifyingKey, PreparedBatch};
use dovetail_mldsa::ParameterSet;
use dovetail_types::statement::{INPUT_COUNT_BYTES, INPUT_VERSION_AND_RESERVED};
#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};

pub use dovetail_types::statement::{max_signed_input_bytes, INPUT_HEADER_BYTES, INPUT_MAGIC};
pub const MAX_SIGNED_INPUT_BYTES: usize = max_signed_input_bytes(SELECTED_SET);
pub const SIGNATURE_BYTES: usize = SELECTED_SET.params().signature_bytes();

/// Parsed public statement and matching ordered private signature encodings.
/// Parsing is not native validity. [`Self::prepare`] checks every signature
/// against its own record before any aggregate witness can be constructed.
pub struct SignedInput {
    statement: Statement,
    signatures: Vec<[u8; SIGNATURE_BYTES]>,
}

impl SignedInput {
    /// Encode a checked shape. Native signature validation remains explicit.
    pub fn new(
        statement: Statement,
        signatures: Vec<[u8; SIGNATURE_BYTES]>,
    ) -> Result<Self, CliError> {
        if signatures.len() != statement.records().len() {
            return Err(CliError::InvalidInput);
        }
        Ok(Self {
            statement,
            signatures,
        })
    }

    /// Scan complete framing and EOF before allocating the public statement or
    /// signature vector. The count is independently checked against the statement.
    pub fn decode(bytes: &[u8]) -> Result<Self, CliError> {
        let _stage = tracing::info_span!("dovetail.setup.signed_decode").entered();
        let (public, count, signatures) = frame(bytes)?;
        // With a pool the signatures are copied beside the statement's
        // decode by an indexed collection: the vector is reserved once and
        // every worker writes its own range of it. The copy cannot fail.
        let parent = tracing::Span::current();
        #[cfg(feature = "parallel")]
        let (statement, signatures) = rayon::join(
            || Statement::decode_on_pool(public),
            || signature_arrays(signatures, &parent),
        );
        #[cfg(not(feature = "parallel"))]
        let (statement, signatures) = (
            Statement::decode(public),
            signature_arrays(signatures, &parent),
        );
        let statement = statement.map_err(CliError::public)?;
        if count != statement.records().len() {
            return Err(CliError::InvalidInput);
        }
        Self::new(statement, signatures)
    }

    /// Canonical private input encoding, distinct from `Statement::encode()`.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let public = self.statement.encode();
        let mut bytes = Vec::with_capacity(
            INPUT_HEADER_BYTES
                + public.len()
                + INPUT_COUNT_BYTES
                + self.signatures.len() * SIGNATURE_BYTES,
        );
        bytes.extend_from_slice(INPUT_MAGIC);
        bytes.extend_from_slice(&INPUT_VERSION_AND_RESERVED);
        bytes.extend_from_slice(
            &u64::try_from(public.len())
                .expect("bounded public length fits u64")
                .to_le_bytes(),
        );
        bytes.extend_from_slice(&public);
        bytes.extend_from_slice(
            &u32::try_from(self.signatures.len())
                .expect("fixed record count fits u32")
                .to_le_bytes(),
        );
        for signature in &self.signatures {
            bytes.extend_from_slice(signature);
        }
        bytes
    }

    #[must_use]
    pub const fn statement(&self) -> &Statement {
        &self.statement
    }

    /// Checked native records, in statement order, using pure ML-DSA and
    /// empty context. No claimed mu, private tables or acceptance flags enter.
    /// These records are witness material, not an aggregate verification result.
    pub fn prepare(&self) -> Result<PreparedBatch, CliError> {
        let _stage = tracing::info_span!("dovetail.setup.signed_prepare").entered();
        #[cfg(feature = "parallel")]
        let rows = self.statement.records().par_iter().zip(&self.signatures);
        #[cfg(not(feature = "parallel"))]
        let rows = self.statement.records().iter().zip(&self.signatures);
        // Indexed collection preserves the input order, including the first
        // invalid row. Every row still performs its own bounded native check.
        let records: Vec<Result<_, CliError>> = rows
            .map(|(public, signature)| {
                let key = BoundedVerifyingKey::new(SELECTED_SET, public.public_key())
                    .map_err(|_| CliError::InvalidInput)?;
                key.prepare(public.message(), signature)
                    .map_err(|_| CliError::InvalidInput)
            })
            .collect();
        let records = records.into_iter().collect::<Result<Vec<_>, _>>()?;
        PreparedBatch::new(SELECTED_SET, records).map_err(|_| CliError::InvalidInput)
    }
}

/// Parsed public statement and the ordered private signature encodings, read
/// where they lie in the input bytes. It refuses what [`SignedInput::decode`]
/// refuses, with the same error in the same case, and copies no signature.
pub struct BorrowedSignedInput<'a> {
    statement: BinaryStatement<'a>,
    public: &'a [u8],
    signatures: &'a [[u8; SIGNATURE_BYTES]],
}

impl<'a> BorrowedSignedInput<'a> {
    /// Check the signed frame and index its canonical public rows.
    pub fn decode(bytes: &'a [u8]) -> Result<Self, CliError> {
        let _stage = tracing::info_span!("dovetail.setup.signed_decode").entered();
        let (public, count, signatures) = frame(bytes)?;
        // The frame holds `count` whole encodings, so no byte is left over.
        let (signatures, _) = signatures.as_chunks::<SIGNATURE_BYTES>();
        let statement = BinaryStatement::decode(public).map_err(CliError::public)?;
        if count != StatementView::Binary(&statement).record_count() {
            return Err(CliError::InvalidInput);
        }
        Ok(Self {
            statement,
            public,
            signatures,
        })
    }

    #[must_use]
    pub const fn statement(&self) -> StatementView<'_> {
        StatementView::Binary(&self.statement)
    }

    /// The encoding of the statement, read where it lies in the input bytes.
    /// The decoding of a statement admits one encoding of it: every byte of
    /// the header is fixed or is the record count, every key and message is
    /// taken whole, every length is that of its message, and no byte may
    /// follow. So these are the bytes of [`Statement::encode`].
    #[must_use]
    pub const fn public(&self) -> &'a [u8] {
        self.public
    }

    /// Ordered private encodings, one per record of the statement.
    #[must_use]
    pub const fn encodings(&self) -> &'a [[u8; SIGNATURE_BYTES]] {
        self.signatures
    }

    /// Ordered private encodings for a driver that performs its own native checks.
    #[cfg(feature = "prover")]
    pub(crate) fn signatures(&self) -> Vec<&'a [u8]> {
        self.signatures
            .iter()
            .map(<[u8; SIGNATURE_BYTES]>::as_slice)
            .collect()
    }
}

/// The statement's bytes, the record count and the signatures' bytes of a
/// signed input, after the complete framing and EOF have passed. The
/// signatures' bytes are `count` whole encodings.
fn frame(bytes: &[u8]) -> Result<(&[u8], usize, &[u8]), CliError> {
    frame_for(bytes, SELECTED_SET)
}

/// One owned encoding per signature, in input order, from bytes whose length
/// is a multiple of the signature length.
fn signature_arrays(bytes: &[u8], parent: &tracing::Span) -> Vec<[u8; SIGNATURE_BYTES]> {
    let _copy = tracing::info_span!(parent: parent, "dovetail.setup.signed_copy").entered();
    let (encodings, _) = bytes.as_chunks::<SIGNATURE_BYTES>();
    #[cfg(feature = "parallel")]
    let encodings = encodings.par_iter();
    #[cfg(not(feature = "parallel"))]
    let encodings = encodings.iter();
    encodings.copied().collect()
}

const _: () = assert!(ParameterSet::MlDsa44.params().signature_bytes() == 2420);

#[inline]
fn frame_for(bytes: &[u8], expected: ParameterSet) -> Result<(&[u8], usize, &[u8]), CliError> {
    dovetail_types::statement::signed_frame(bytes, expected).map_err(CliError::public)
}

const _: () = assert!(SIGNATURE_BYTES == dovetail_types::signature_bytes(SELECTED_SET));
const _: () = assert!(MAX_SIGNED_INPUT_BYTES == max_signed_input_bytes(SELECTED_SET));

#[cfg(test)]
mod tests {
    use super::super::{PublicRecord, MAX_STATEMENT_BYTES, PUBLIC_KEY_BYTES};
    use super::*;
    use dovetail_mldsa::scheme;
    use dovetail_types::{
        codec::{encode_header_for, parameter_set_byte, HEADER_BYTES, PARAMETER_SET_OFFSET},
        signature_bytes, Error, MAX_MESSAGE_BYTES, MAX_RECORDS, STATEMENT_MAGIC,
    };

    const RECORDS: usize = 256;

    fn signed_input_encoded_len(
        set: ParameterSet,
        statement_bytes: usize,
        record_count: usize,
    ) -> Option<usize> {
        INPUT_HEADER_BYTES
            .checked_add(statement_bytes)?
            .checked_add(INPUT_COUNT_BYTES)?
            .checked_add(record_count.checked_mul(signature_bytes(set))?)
    }

    // Frame real or synthetic rows independently of the selected encoder.
    fn fixture(set: ParameterSet, rows: &[(&[u8], &[u8], &[u8])]) -> Vec<u8> {
        let mut public = encode_header_for(STATEMENT_MAGIC, set, RECORDS)
            .unwrap()
            .to_vec();
        for &(key, message, _) in rows.iter().cycle().take(RECORDS) {
            assert_eq!(key.len(), set.params().public_key_bytes());
            public.extend_from_slice(key);
            public.extend_from_slice(&u32::try_from(message.len()).unwrap().to_le_bytes());
            public.extend_from_slice(message);
        }
        let mut bytes = INPUT_MAGIC.to_vec();
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&u64::try_from(public.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(&public);
        bytes.extend_from_slice(&u32::try_from(RECORDS).unwrap().to_le_bytes());
        for &(_, _, signature) in rows.iter().cycle().take(RECORDS) {
            bytes.extend_from_slice(signature);
        }
        bytes
    }

    fn assert_refused(label: &str, case: &[u8], expected: &CliError) {
        let owned = SignedInput::decode(case).err();
        let borrowed = BorrowedSignedInput::decode(case).err();
        assert_eq!(owned.as_ref(), Some(expected), "{label}");
        assert_eq!(borrowed, owned, "{label}");
    }

    /// The statement's bytes of a borrowed input are the encoding of the
    /// statement that it decodes, for keys and messages that differ from
    /// record to record and messages of several lengths, the empty one
    /// among them.
    #[test]
    fn borrowed_public_bytes_are_the_encoding_of_the_statement() {
        let records = (0..RECORDS)
            .map(|record| {
                let low = u8::try_from(record % 251).unwrap();
                let key = [low; PUBLIC_KEY_BYTES];
                let message = vec![low ^ 0x5a; record % 7];
                PublicRecord::new(&key, &message).unwrap()
            })
            .collect();
        let statement = Statement::new(records).unwrap();
        let signatures = vec![[0; SIGNATURE_BYTES]; RECORDS];
        let bytes = SignedInput::new(statement.clone(), signatures)
            .unwrap()
            .encode();
        let input = BorrowedSignedInput::decode(&bytes).unwrap();
        assert_eq!(
            input.statement().row_slices(),
            StatementView::from(&statement).row_slices()
        );
        assert_eq!(input.public(), statement.encode());
        assert_eq!(input.public().len(), statement.encoded_len());
    }

    #[test]
    fn signed_input_sizes_match_fips204() {
        for (set, _, _, pk, sig) in crate::fips204_lengths() {
            let max_stmt = 28 + MAX_RECORDS * (pk + 4) + (1 << 24);
            let max_input = INPUT_HEADER_BYTES + max_stmt + INPUT_COUNT_BYTES + MAX_RECORDS * sig;
            assert_eq!(signature_bytes(set), sig, "{set:?}");
            assert_eq!(max_signed_input_bytes(set), max_input, "{set:?}");
            assert_eq!(
                signed_input_encoded_len(set, max_stmt, MAX_RECORDS),
                Some(max_input),
                "{set:?}"
            );
            assert_eq!(
                signed_input_encoded_len(set, usize::MAX, 1),
                None,
                "{set:?}"
            );
        }
        assert_eq!(signature_bytes(ParameterSet::MlDsa44), 2420);
        assert_eq!(signature_bytes(SELECTED_SET), SIGNATURE_BYTES);
        assert_eq!(
            MAX_SIGNED_INPUT_BYTES,
            28 + MAX_STATEMENT_BYTES + 4 + MAX_RECORDS * SIGNATURE_BYTES
        );
    }

    #[test]
    fn real_native_signatures_round_trip_only_for_the_selected_set() {
        for (set_idx, set) in ParameterSet::ALL.into_iter().enumerate() {
            let mut tuples = Vec::new();
            for key_idx in 0_u8..4 {
                let seed = u8::try_from(set_idx * 16 + usize::from(key_idx) + 1).unwrap();
                let (pk, sk) = scheme::keygen_internal(set, &[seed; 32]);
                let msg =
                    format!("dovetail/test/signed-input/{}/{key_idx}", set.name()).into_bytes();
                let sig = scheme::sign(set, &sk, &msg, b"", &[0; 32]).unwrap();
                let bounded = BoundedVerifyingKey::new(set, &pk).unwrap();
                assert!(bounded.prepare(&msg, &sig).is_ok(), "{set:?}");
                tuples.push((pk, msg, sig));
            }
            let rows: Vec<_> = tuples
                .iter()
                .map(|(pk, msg, sig)| (pk.as_slice(), msg.as_slice(), sig.as_slice()))
                .collect();
            let mut encoded = fixture(set, &rows);
            let (public, count, signatures) = frame_for(&encoded, set).unwrap();
            assert_eq!(count, RECORDS);
            assert_eq!(signatures.len(), count * signature_bytes(set));
            assert_eq!(
                encoded.len(),
                signed_input_encoded_len(set, public.len(), count).unwrap()
            );
            if set != SELECTED_SET {
                assert_refused("foreign signature width", &encoded, &CliError::Encoding);
                continue;
            }

            let owned = SignedInput::decode(&encoded).unwrap();
            let borrowed = BorrowedSignedInput::decode(&encoded).unwrap();
            assert_eq!(owned.encode(), encoded);
            assert_eq!(owned.statement().encode(), public);
            assert_eq!(borrowed.public(), public);
            assert_eq!(
                borrowed.statement().row_slices(),
                StatementView::from(owned.statement()).row_slices()
            );
            assert_eq!(borrowed.encodings().len(), RECORDS);
            assert_eq!(owned.signatures.len(), RECORDS);
            for (i, &(pk, msg, sig)) in rows.iter().cycle().take(RECORDS).enumerate() {
                let record = &owned.statement().records()[i];
                assert_eq!(record.public_key().as_slice(), pk);
                assert_eq!(record.message(), msg);
                assert_eq!(owned.signatures[i].as_slice(), sig);
                assert_eq!(borrowed.encodings()[i].as_slice(), sig);
            }
            for other in ParameterSet::ALL {
                if other != set {
                    encoded[INPUT_HEADER_BYTES + PARAMETER_SET_OFFSET] = parameter_set_byte(other);
                    assert_refused("foreign inner tag", &encoded, &CliError::UnsupportedProfile);
                }
            }
        }
    }

    #[test]
    fn wide_readers_refuse_foreign_signatures_and_keys() {
        let set = SELECTED_SET;
        let other = match set {
            ParameterSet::MlDsa65 => ParameterSet::MlDsa87,
            ParameterSet::MlDsa87 | ParameterSet::MlDsa44 => ParameterSet::MlDsa65,
        };
        let (pk, sk) = scheme::keygen_internal(set, &[41; 32]);
        let signature = scheme::sign(set, &sk, b"wide", b"", &[0; 32]).unwrap();
        let (other_pk, other_secret) = scheme::keygen_internal(other, &[42; 32]);
        let foreign = scheme::sign(other, &other_secret, b"wide", b"", &[0; 32]).unwrap();
        assert!(PublicRecord::new(&other_pk, b"wide").is_err());

        let statement =
            Statement::new(vec![PublicRecord::new(&pk, b"wide").unwrap(); RECORDS]).unwrap();
        let signatures = vec![signature.as_slice().try_into().unwrap(); RECORDS];
        let mut file = SignedInput::new(statement, signatures).unwrap().encode();
        let borrowed = BorrowedSignedInput::decode(&file).unwrap();
        assert_eq!(borrowed.encodings().len(), 256);
        assert_eq!(borrowed.encodings()[255].as_slice(), signature.as_slice());
        let prepared = SignedInput::decode(&file).unwrap().prepare().unwrap();
        assert_eq!(prepared.records().len(), 256);

        file.truncate(file.len() - signature.len());
        file.extend_from_slice(&foreign);
        assert_refused("foreign last signature", &file, &CliError::Encoding);

        // Correctly sized signatures let both readers reach the foreign key header.
        let crossed = fixture(other, &[(&other_pk, b"wide", &signature)]);
        assert_refused("foreign keys", &crossed, &CliError::UnsupportedProfile);
    }

    fn small_valid_input() -> (Vec<u8>, usize) {
        let mut records = Vec::with_capacity(RECORDS);
        records.push(PublicRecord::new(&[1; PUBLIC_KEY_BYTES], b"x").unwrap());
        for _ in 1..RECORDS {
            records.push(PublicRecord::new(&[0; PUBLIC_KEY_BYTES], b"").unwrap());
        }
        let statement = Statement::new(records).unwrap();
        let count_offset = INPUT_HEADER_BYTES + statement.encoded_len();
        let valid = SignedInput::new(statement, vec![[0; SIGNATURE_BYTES]; RECORDS])
            .unwrap()
            .encode();
        (valid, count_offset)
    }

    #[test]
    fn every_proper_prefix_is_refused() {
        let (valid, _) = small_valid_input();
        for cut in 0..valid.len() {
            let prefix = &valid[..cut];
            let owned = SignedInput::decode(prefix).err();
            assert_eq!(owned, Some(CliError::Encoding), "cut {cut}");
            assert_eq!(
                BorrowedSignedInput::decode(prefix).err(),
                owned,
                "cut {cut}"
            );
        }
    }

    #[test]
    fn malformed_frames_preserve_error_precedence() {
        let (valid, count_offset) = small_valid_input();
        for offset in [0, 16, 18, 19] {
            let mut bad = valid.clone();
            bad[offset] ^= 1;
            assert_refused("outer magic or version", &bad, &CliError::Encoding);
        }

        let mut trailing = valid.clone();
        trailing.push(0);
        assert_refused("trailing byte", &trailing, &CliError::Encoding);

        let mut wrong_magic_count_255 = valid.clone();
        wrong_magic_count_255[INPUT_HEADER_BYTES] ^= 1;
        wrong_magic_count_255[count_offset..count_offset + INPUT_COUNT_BYTES]
            .copy_from_slice(&255_u32.to_le_bytes());
        assert_refused(
            "wrong statement magic with count 255",
            &wrong_magic_count_255,
            &CliError::UnsupportedProfile,
        );

        let mut param45_trailing = valid.clone();
        param45_trailing[INPUT_HEADER_BYTES + PARAMETER_SET_OFFSET] = 45;
        param45_trailing.push(0);
        assert_refused(
            "parameter byte 45 with trailing byte",
            &param45_trailing,
            &CliError::Encoding,
        );

        let mut param45 = valid.clone();
        param45[INPUT_HEADER_BYTES + PARAMETER_SET_OFFSET] = 45;
        assert_refused("parameter byte 45", &param45, &CliError::UnsupportedProfile);

        for bad_count in [0_u32, 255, 32_769, 65_535, 65_537] {
            let mut bad = valid[..count_offset].to_vec();
            bad.extend_from_slice(&bad_count.to_le_bytes());
            assert_refused("bad outer count", &bad, &CliError::UnsupportedProfile);
        }
        let mut missing_signatures = valid[..count_offset].to_vec();
        missing_signatures.extend_from_slice(&65_536_u32.to_le_bytes());
        assert_refused(
            "missing signatures at maximum count",
            &missing_signatures,
            &CliError::Encoding,
        );

        let mut inner_count_zero = valid.clone();
        inner_count_zero[INPUT_HEADER_BYTES + 24..INPUT_HEADER_BYTES + 28]
            .copy_from_slice(&0_u32.to_le_bytes());
        assert_refused(
            "inner count 0",
            &inner_count_zero,
            &CliError::UnsupportedProfile,
        );

        let mut count_mismatch = valid[..count_offset].to_vec();
        count_mismatch.extend_from_slice(&1024_u32.to_le_bytes());
        count_mismatch.resize(count_mismatch.len() + 1024 * SIGNATURE_BYTES, 0);
        assert_refused("count mismatch", &count_mismatch, &CliError::InvalidInput);

        let mut msg_over_limit = valid;
        let msg_len_at = INPUT_HEADER_BYTES + HEADER_BYTES + PUBLIC_KEY_BYTES;
        let over_msg = u32::try_from(MAX_MESSAGE_BYTES + 1).unwrap();
        msg_over_limit[msg_len_at..msg_len_at + 4].copy_from_slice(&over_msg.to_le_bytes());
        assert_refused(
            "message length over limit",
            &msg_over_limit,
            &CliError::Resource,
        );
    }

    #[test]
    fn signature_count_must_match_the_statement() {
        let (valid, _) = small_valid_input();
        let input = SignedInput::decode(&valid).unwrap();
        let short = vec![[0; SIGNATURE_BYTES]; RECORDS - 1];
        assert_eq!(
            SignedInput::new(input.statement, short).err(),
            Some(CliError::InvalidInput)
        );
    }

    #[test]
    fn foreign_frames_check_signature_width_before_the_inner_tag() {
        for set in ParameterSet::ALL {
            let key = vec![parameter_set_byte(set); set.params().public_key_bytes()];
            let signature = vec![0; signature_bytes(set)];
            let encoded = fixture(set, &[(&key, b"abc", &signature)]);
            let (public, count, _) = frame_for(&encoded, set).unwrap();
            let prefix_len = INPUT_HEADER_BYTES + public.len() + INPUT_COUNT_BYTES;
            for expected in ParameterSet::ALL {
                if expected == set {
                    continue;
                }
                assert_eq!(
                    frame_for(&encoded, expected).err(),
                    Some(CliError::Encoding)
                );
                let sig_bytes = count * signature_bytes(expected);
                let mut reframed = encoded[..prefix_len].to_vec();
                reframed.resize(prefix_len + sig_bytes, 0);
                let (statement, n, sigs) = frame_for(&reframed, expected).unwrap();
                assert_eq!(statement, public);
                assert_eq!(n, RECORDS);
                assert_eq!(sigs.len(), sig_bytes);
                if expected == SELECTED_SET {
                    assert_eq!(
                        Statement::decode(statement).err(),
                        Some(Error::ParameterSet)
                    );
                    assert_refused(
                        "foreign statement",
                        &reframed,
                        &CliError::UnsupportedProfile,
                    );
                }
                let short = &reframed[..reframed.len() - 1];
                assert_eq!(frame_for(short, expected).err(), Some(CliError::Encoding));
                reframed.push(0);
                assert_eq!(
                    frame_for(&reframed, expected).err(),
                    Some(CliError::Encoding)
                );
            }
        }
    }

    #[test]
    fn selected_caps_apply_before_magic_and_after_a_valid_header() {
        let mut buf = vec![0; MAX_SIGNED_INPUT_BYTES + 1];
        let cap = MAX_SIGNED_INPUT_BYTES;
        assert_refused("invalid magic at cap", &buf[..cap], &CliError::Encoding);
        assert_refused("invalid magic over cap", &buf, &CliError::Resource);

        buf[..16].copy_from_slice(INPUT_MAGIC);
        buf[16..20].copy_from_slice(&1_u32.to_le_bytes());
        buf[20..28].copy_from_slice(&u64::try_from(HEADER_BYTES).unwrap().to_le_bytes());
        let header = encode_header_for(STATEMENT_MAGIC, SELECTED_SET, RECORDS).unwrap();
        buf[INPUT_HEADER_BYTES..INPUT_HEADER_BYTES + HEADER_BYTES].copy_from_slice(&header);
        // At the inclusive total cap the zero signature count is reached.
        assert_refused("total at cap", &buf[..cap], &CliError::UnsupportedProfile);
        assert_refused("total over cap", &buf, &CliError::Resource);

        let end = INPUT_HEADER_BYTES + MAX_STATEMENT_BYTES;
        let limit = u64::try_from(MAX_STATEMENT_BYTES).unwrap();
        buf[20..28].copy_from_slice(&limit.to_le_bytes());
        assert_refused(
            "missing count at statement cap",
            &buf[..end],
            &CliError::Encoding,
        );
        buf[20..28].copy_from_slice(&(limit + 1).to_le_bytes());
        assert_refused("over statement cap", &buf[..=end], &CliError::Resource);
        assert_refused(
            "over cap before body",
            &buf[..INPUT_HEADER_BYTES],
            &CliError::Resource,
        );
    }
}
