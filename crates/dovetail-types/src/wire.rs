//! A Dovetail v1 proof starts with the shared 28-byte header (DOVETAIL-PROOF
//! and two NULs), the 32-byte statement digest, the 32-byte manifest digest
//! and a little-endian u32 body length. The file ends after 96 + body length bytes.
//!
//! The body contains the eight bytes PROOF-V1, a little-endian u32 hash proof
//! length, the hash proof, a little-endian u32 native stream length and the
//! native stream. Both parts are nonempty. Their lengths plus 16 bytes of
//! framing must fit in 64 MiB. The session binds the statement before the first challenge.

mod hash;

use self::hash::HashDimensions;
use crate::binding::STATEMENT_ROOT_BYTES;
use crate::codec::{decode_header_reader_expecting, encode_header_for, Reader, HEADER_BYTES};
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
use crate::profile::AggregateProfile;
use crate::{Error, MAX_PROOF_BODY_BYTES};
use dovetail_mldsa::ParameterSet;
use dovetail_proof::field::Gf128;

/// The hash messages and installed sizes must come from the same parameter set.
pub trait ProofSet: ParamSet {
    type HashProof;
    #[must_use]
    fn sizes() -> &'static [usize] {
        Self::installed_record_counts()
    }
    #[must_use]
    fn supports_records(records: usize) -> bool {
        Self::admits_records(records)
    }
    fn hash_lengths(records: usize) -> Result<[usize; 2], Error>;
    fn messages(proof: &Self::HashProof) -> [&[Gf128]; 2];
    fn from_messages(messages: [Vec<Gf128>; 2]) -> Self::HashProof;
}

macro_rules! proof_set {
    ($set:ident, $module:ident) => {
        wire_api!($set, $module);

        impl ProofSet for $set {
            type HashProof = dovetail_hash::$module::HashProof;

            fn hash_lengths(records: usize) -> Result<[usize; 2], Error> {
                let profile = dovetail_hash::$module::Profile::new(records)
                    .map_err(|_| Error::RecordCount)?;
                Ok(Self::HashProof::lengths(&profile))
            }

            fn messages(proof: &Self::HashProof) -> [&[Gf128]; 2] {
                [&proof.permutation, &proof.reduction]
            }

            fn from_messages([permutation, reduction]: [Vec<Gf128>; 2]) -> Self::HashProof {
                Self::HashProof {
                    permutation,
                    reduction,
                }
            }
        }
    };
}

#[cfg(any(test, feature = "test-layout"))]
#[doc(hidden)]
pub fn hash_bytes_for<P: ProofSet>(profile: &AggregateProfile) -> Result<usize, Error> {
    HashDimensions(P::hash_lengths(profile.records())?).byte_len()
}

/// Outer identifier for all three Dovetail v1 parameter sets.
pub const PROOF_MAGIC: &[u8; 16] = b"DOVETAIL-PROOF\0\0";

#[cfg(test)]
mod const_assertions;

/// Set-specific session domain for the Dovetail v1 binding.
#[must_use]
pub const fn proof_domain(set: ParameterSet) -> &'static [u8] {
    match set {
        ParameterSet::MlDsa44 => b"dovetail/mldsa44/signature-aggregation/v1",
        ParameterSet::MlDsa65 => b"dovetail/mldsa65/signature-aggregation/v1",
        ParameterSet::MlDsa87 => b"dovetail/mldsa87/signature-aggregation/v1",
    }
}

const BODY_MAGIC: &[u8; 8] = b"PROOF-V1";
/// The body identifier and the two little-endian stream lengths.
pub const BODY_FRAMING_BYTES: usize = BODY_MAGIC.len() + std::mem::size_of::<[u32; 2]>();

/// Bytes of the envelope in front of its body: the header, the 32-byte
/// statement digest, the manifest digest and the length of the body.
pub const ENVELOPE_FIXED_BYTES: usize = HEADER_BYTES + STATEMENT_ROOT_BYTES + 32 + 4;
/// The decoder and CLI accept the same complete proof size.
pub const MAX_PROTOCOL_ENVELOPE_BYTES: usize = crate::MAX_ENVELOPE_BYTES;
pub const MAX_PROTOCOL_PROOF_FILE_BYTES: usize = crate::MAX_ENVELOPE_BYTES;

/// Decoded outer envelope (unverified framing only).
#[derive(Debug)]
pub struct ProofEnvelope<'a> {
    pub records: usize,
    /// The 32-byte statement digest the prover opened its session on
    /// ([`crate::statement::StatementViewFor::digest`]).
    pub statement: [u8; STATEMENT_ROOT_BYTES],
    pub manifest: [u8; 32],
    pub body: &'a [u8],
}

/// Decoded two-part body: binary hash proof + native prime/extension stream.
pub struct ProofBodyFor<'a, P: ProofSet> {
    pub hash: P::HashProof,
    pub native: &'a [u8],
}

impl<'a> ProofEnvelope<'a> {
    /// Parse the outer envelope and check exact outer EOF.
    pub fn decode_for<P: ProofSet>(bytes: &'a [u8]) -> Result<Self, Error> {
        if bytes.len() > MAX_PROTOCOL_ENVELOPE_BYTES {
            return Err(Error::ProofLength);
        }
        let mut reader = Reader::new(bytes);
        let records = decode_header_reader_expecting(&mut reader, PROOF_MAGIC, P::SET)?;
        if !P::supports_records(records) {
            return Err(Error::RecordCount);
        }
        let statement: [u8; STATEMENT_ROOT_BYTES] = reader
            .take(STATEMENT_ROOT_BYTES)?
            .try_into()
            .map_err(|_| Error::Truncated)?;
        let manifest: [u8; 32] = reader.take(32)?.try_into().map_err(|_| Error::Truncated)?;
        let length = reader.length()?;
        if length == 0 || length > MAX_PROOF_BODY_BYTES {
            return Err(Error::ProofLength);
        }
        let body = reader.take(length)?;
        reader.finish()?;
        Ok(Self {
            records,
            statement,
            manifest,
            body,
        })
    }

    /// Encode the complete proof envelope.
    pub fn encode_for<P: ProofSet>(
        records: usize,
        statement_root: &[u8; STATEMENT_ROOT_BYTES],
        manifest_digest: &[u8; 32],
        hash_proof: &P::HashProof,
        native_stream: &[u8],
    ) -> Result<Vec<u8>, Error> {
        if !P::supports_records(records) {
            return Err(Error::RecordCount);
        }
        let profile = AggregateProfile::new(records)?;
        let dimensions = HashDimensions(P::hash_lengths(profile.records())?);
        let hash = dimensions.prepare(P::messages(hash_proof))?;
        let hash_len = dimensions.byte_len()?;
        if hash_len == 0 || native_stream.is_empty() {
            return Err(Error::ProofLength);
        }
        let body_len = BODY_FRAMING_BYTES
            .checked_add(hash_len)
            .and_then(|n| n.checked_add(native_stream.len()))
            .ok_or(Error::ProofLength)?;
        if body_len > MAX_PROOF_BODY_BYTES {
            return Err(Error::ProofLength);
        }
        let mut out = Vec::with_capacity(ENVELOPE_FIXED_BYTES + body_len);
        out.extend_from_slice(&encode_header_for(PROOF_MAGIC, P::SET, records)?);
        out.extend_from_slice(statement_root);
        out.extend_from_slice(manifest_digest);
        out.extend_from_slice(
            &u32::try_from(body_len)
                .map_err(|_| Error::ProofLength)?
                .to_le_bytes(),
        );
        out.extend_from_slice(BODY_MAGIC);
        out.extend_from_slice(
            &u32::try_from(hash_len)
                .map_err(|_| Error::ProofLength)?
                .to_le_bytes(),
        );
        hash.write_to(&mut out);
        out.extend_from_slice(
            &u32::try_from(native_stream.len())
                .map_err(|_| Error::ProofLength)?
                .to_le_bytes(),
        );
        out.extend_from_slice(native_stream);
        Ok(out)
    }

    /// Verify that outer envelope metadata matches the expected record count,
    /// the statement digest of the caller's statement, and the loaded manifest
    /// digest.
    pub fn check_binding(
        &self,
        expected_records: usize,
        expected_statement: &[u8; STATEMENT_ROOT_BYTES],
        expected_manifest: &[u8; 32],
    ) -> Result<(), Error> {
        if self.records != expected_records
            || &self.statement != expected_statement
            || &self.manifest != expected_manifest
        {
            return Err(Error::StatementMismatch);
        }
        Ok(())
    }

    /// Decode the inner body with strict body EOF without yet checking the envelope
    /// binding against the caller's statement digest. Callers must check
    /// [`Self::check_binding`] before consuming any byte of the decoded body.
    pub fn decode_body_unbound<P: ProofSet>(&self) -> Result<ProofBodyFor<'a, P>, Error> {
        let profile = AggregateProfile::new(self.records)?;
        let mut reader = Reader::new(self.body);
        if reader.take(BODY_MAGIC.len())? != BODY_MAGIC {
            return Err(Error::Magic);
        }
        let hash_len = reader.length()?;
        if hash_len == 0 || hash_len > MAX_PROOF_BODY_BYTES {
            return Err(Error::ProofLength);
        }
        // Borrow only. ML-DSA-44 reports a missing payload before a dimension
        // mismatch, while the wide engines check the declared size first.
        let hash_slice = reader.take(hash_len);
        let dimensions = HashDimensions(P::hash_lengths(profile.records())?);
        let expected_hash_len = dimensions.byte_len()?;
        if matches!(P::SET, ParameterSet::MlDsa44)
            && (hash_slice.is_err() || hash_len < expected_hash_len)
        {
            return Err(Error::Truncated);
        }
        if hash_len != expected_hash_len {
            return Err(Error::Encoding);
        }
        let hash_slice = hash_slice?;
        let native_len = reader.length()?;
        if native_len == 0 || native_len > MAX_PROOF_BODY_BYTES {
            return Err(Error::ProofLength);
        }
        let body_len = BODY_FRAMING_BYTES + hash_len + native_len;
        if body_len > MAX_PROOF_BODY_BYTES {
            // Preserve the ML-DSA-44 short-read error when the stream is absent.
            return Err(
                if matches!(P::SET, ParameterSet::MlDsa44) && body_len > self.body.len() {
                    Error::Truncated
                } else {
                    Error::ProofLength
                },
            );
        }
        let native = reader.take(native_len)?;
        reader.finish()?;
        let hash = P::from_messages(dimensions.decode(hash_slice)?);
        Ok(ProofBodyFor { hash, native })
    }

    /// Bind envelope metadata to the statement digest and loaded manifest digest,
    /// then decode the inner body with strict body EOF.
    pub fn bind_and_decode_body_for<P: ProofSet>(
        self,
        expected_records: usize,
        expected_statement: &[u8; STATEMENT_ROOT_BYTES],
        expected_manifest: &[u8; 32],
    ) -> Result<ProofBodyFor<'a, P>, Error> {
        self.check_binding(expected_records, expected_statement, expected_manifest)?;
        self.decode_body_unbound::<P>()
    }
}

// Concrete envelopes keep four-field literals and exhaustive patterns available
// while fixing the parameter set for every operation on the borrowed body.
macro_rules! wire_api {
    ($set:ident, $module:ident) => {
        pub mod $module {
            pub use super::{
                proof_domain, ENVELOPE_FIXED_BYTES, MAX_PROTOCOL_ENVELOPE_BYTES,
                MAX_PROTOCOL_PROOF_FILE_BYTES, PROOF_MAGIC,
            };
            use super::{
                $set, Error, ParamSet, ProofEnvelope as Inner, ProofSet, STATEMENT_ROOT_BYTES,
            };
            pub use dovetail_commitment::mldsa::$module::protocol::installed_sizes;
            use dovetail_hash::$module::HashProof;

            pub const PROOF_DOMAIN: &[u8] = proof_domain($set::SET);
            pub type ProofBody<'a> = super::ProofBodyFor<'a, $set>;

            #[must_use]
            pub fn supported_records(records: usize) -> bool {
                $set::supports_records(records)
            }

            /// Decoded outer framing. The statement and manifest are still unverified.
            #[derive(Debug)]
            pub struct ProofEnvelope<'a> {
                pub records: usize,
                pub statement: [u8; STATEMENT_ROOT_BYTES],
                pub manifest: [u8; 32],
                pub body: &'a [u8],
            }

            impl<'a> ProofEnvelope<'a> {
                pub fn decode(bytes: &'a [u8]) -> Result<Self, Error> {
                    let envelope = Inner::decode_for::<$set>(bytes)?;
                    Ok(Self {
                        records: envelope.records,
                        statement: envelope.statement,
                        manifest: envelope.manifest,
                        body: envelope.body,
                    })
                }

                pub fn encode(
                    records: usize,
                    statement_root: &[u8; STATEMENT_ROOT_BYTES],
                    manifest_digest: &[u8; 32],
                    hash_proof: &HashProof,
                    native_stream: &[u8],
                ) -> Result<Vec<u8>, Error> {
                    Inner::encode_for::<$set>(
                        records,
                        statement_root,
                        manifest_digest,
                        hash_proof,
                        native_stream,
                    )
                }

                /// Check the expected metadata before decoding either body stream.
                pub fn bind_and_decode_body(
                    self,
                    expected_records: usize,
                    expected_statement: &[u8; STATEMENT_ROOT_BYTES],
                    expected_manifest: &[u8; 32],
                ) -> Result<ProofBody<'a>, Error> {
                    Inner {
                        records: self.records,
                        statement: self.statement,
                        manifest: self.manifest,
                        body: self.body,
                    }
                    .bind_and_decode_body_for::<$set>(
                        expected_records,
                        expected_statement,
                        expected_manifest,
                    )
                }
            }

            #[test]
            fn wire_helpers_match_the_explicit_set() {
                use super::{hash_bytes_for, AggregateProfile};
                use dovetail_commitment::mldsa::aggregate::AggregateSize;

                assert_eq!(PROOF_DOMAIN, proof_domain($set::SET));
                assert_eq!(installed_sizes(), $set::sizes());
                assert_eq!(installed_sizes(), AggregateSize::RECORD_COUNTS);
                let small = AggregateProfile::new(256).unwrap();
                let base = hash_bytes_for::<$set>(&small).unwrap();
                for &records in AggregateSize::RECORD_COUNTS {
                    assert!(supported_records(records));
                    let profile = AggregateProfile::new(records).unwrap();
                    let extra_rounds = records.ilog2() as usize - 8;
                    assert_eq!(
                        hash_bytes_for::<$set>(&profile).unwrap(),
                        base + extra_rounds * 24 * 16
                    );
                }
            }
        }
    };
}

proof_set!(MlDsa44, mldsa44);
proof_set!(MlDsa65, mldsa65);
proof_set!(MlDsa87, mldsa87);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame_errors::check_frame_errors;

    fn hash_dimensions<P: ProofSet>(profile: &AggregateProfile) -> Result<HashDimensions, Error> {
        P::hash_lengths(profile.records()).map(HashDimensions)
    }

    const MANIFEST: [u8; 32] = [0x4d; 32];

    /// A root with another byte at every place.
    fn root() -> [u8; STATEMENT_ROOT_BYTES] {
        std::array::from_fn(|at| 0x80 | at as u8)
    }

    /// Header, root, manifest digest, body length and body, written out.
    fn envelope<P: ProofSet>(root: &[u8], body: &[u8]) -> Vec<u8> {
        let mut bytes = encode_header_for(PROOF_MAGIC, P::SET, 256)
            .unwrap()
            .to_vec();
        bytes.extend_from_slice(root);
        bytes.extend_from_slice(&MANIFEST);
        bytes.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(body);
        bytes
    }

    #[test]
    fn typed_statements_and_proofs_round_trip_for_every_set() {
        use crate::statement::{
            BinaryStatementFor, PublicRecordFor, StatementFor, StatementViewFor,
        };

        fn decode_statement<P: ParamSet>(bytes: &[u8]) -> Result<BinaryStatementFor<'_, P>, Error> {
            BinaryStatementFor::<P>::decode_for_verification(bytes)
        }

        fn check<P: ProofSet, Other: ProofSet>(tag: u8, width: usize, counts: [usize; 2]) {
            let record = PublicRecordFor::<P>::new(&vec![tag; width], b"abc").unwrap();
            let statement = StatementFor::new(vec![record; 256]).unwrap();
            let public = statement.encode();
            assert_eq!(public[crate::codec::PARAMETER_SET_OFFSET], tag);
            let indexed = decode_statement::<P>(&public).unwrap();
            let view = StatementViewFor::Binary(&indexed);
            assert_eq!(view.digest(), statement.digest());
            assert_eq!(
                BinaryStatementFor::<Other>::decode_for_verification(public.as_slice())
                    .unwrap_err(),
                Error::ParameterSet
            );

            // Every installed count reaches the row reader.
            for &records in P::sizes() {
                let header = encode_header_for(crate::STATEMENT_MAGIC, P::SET, records).unwrap();
                assert_eq!(
                    decode_statement::<P>(&header).unwrap_err(),
                    Error::Truncated
                );
            }

            // An unsupported count takes precedence over missing rows and invalid streams.
            let invalid = 1_u32 << 17;
            let mut header = encode_header_for(crate::STATEMENT_MAGIC, P::SET, 256).unwrap();
            header[24..28].copy_from_slice(&invalid.to_le_bytes());
            assert_eq!(
                BinaryStatementFor::<P>::decode_for_verification(header.as_slice()).unwrap_err(),
                Error::RecordCount
            );

            let [permutation, reduction] = counts;
            let hash = P::from_messages([
                vec![Gf128::new(1, 2); permutation],
                vec![Gf128::new(3, 4); reduction],
            ]);
            assert_eq!(
                ProofEnvelope::encode_for::<P>(
                    invalid as usize,
                    &statement.digest(),
                    &MANIFEST,
                    &hash,
                    &[]
                ),
                Err(Error::RecordCount)
            );
            let bytes = ProofEnvelope::encode_for::<P>(
                256,
                &statement.digest(),
                &MANIFEST,
                &hash,
                b"native",
            )
            .unwrap();
            assert_eq!(bytes[crate::codec::PARAMETER_SET_OFFSET], tag);
            assert_eq!(
                ProofEnvelope::decode_for::<Other>(&bytes).unwrap_err(),
                Error::ParameterSet
            );
            let body = ProofEnvelope::decode_for::<P>(&bytes)
                .unwrap()
                .bind_and_decode_body_for::<P>(view.record_count(), &view.digest(), &MANIFEST)
                .unwrap();
            assert_eq!(P::messages(&body.hash), P::messages(&hash));
            assert_eq!(body.native, b"native");
            assert_eq!(body.native.as_ptr_range().end, bytes.as_ptr_range().end);
        }

        check::<MlDsa44, MlDsa65>(44, 1312, [1287, 38]);
        check::<MlDsa65, MlDsa87>(65, 1952, [1309, 40]);
        check::<MlDsa87, MlDsa44>(87, 2592, [1327, 42]);
    }

    #[test]
    fn envelope_supports_four_field_literals_and_exhaustive_patterns() {
        macro_rules! check {
            ($($envelope:ident)::+) => {{
                let $($envelope)::+ {
                    records,
                    statement,
                    manifest,
                    body,
                } = $($envelope)::+ {
                    records: 256,
                    statement: root(),
                    manifest: MANIFEST,
                    body: b"body",
                };
                assert_eq!(
                    (records, statement, manifest, body),
                    (256, root(), MANIFEST, b"body".as_slice())
                );
            }};
        }

        check!(ProofEnvelope);
        check!(mldsa44::ProofEnvelope);
        check!(mldsa65::ProofEnvelope);
        check!(mldsa87::ProofEnvelope);
    }

    #[test]
    fn envelope_has_a_digest_of_32_bytes_in_a_fixed_part_of_96() {
        fn check<P: ProofSet>() {
            assert_eq!(STATEMENT_ROOT_BYTES, 32);
            assert_eq!(ENVELOPE_FIXED_BYTES, 96);
            assert_eq!(MAX_PROTOCOL_ENVELOPE_BYTES, MAX_PROOF_BODY_BYTES + 96);
            assert_eq!(MAX_PROTOCOL_PROOF_FILE_BYTES, crate::MAX_ENVELOPE_BYTES);

            let bytes = envelope::<P>(&root(), b"body");
            assert_eq!(bytes[28..60], root());
            assert_eq!(bytes[60..92], MANIFEST);
            assert_eq!(bytes[92..96], 4_u32.to_le_bytes());
            let decoded = ProofEnvelope::decode_for::<P>(&bytes).unwrap();
            assert_eq!(decoded.records, 256);
            assert_eq!(decoded.statement, root());
            assert_eq!(decoded.manifest, MANIFEST);
            assert_eq!(decoded.body, b"body");
            decoded.check_binding(256, &root(), &MANIFEST).unwrap();
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    #[test]
    fn binding_compares_every_byte_of_the_root_the_count_and_the_manifest() {
        fn check<P: ProofSet>() {
            let bytes = envelope::<P>(&root(), b"body");
            let decoded = ProofEnvelope::decode_for::<P>(&bytes).unwrap();
            for at in 0..STATEMENT_ROOT_BYTES {
                for bit in [0x01, 0x80] {
                    let mut other = root();
                    other[at] ^= bit;
                    assert_eq!(
                        decoded.check_binding(256, &other, &MANIFEST).unwrap_err(),
                        Error::StatementMismatch,
                        "root byte {at}"
                    );
                }
            }
            for at in 0..32 {
                let mut other = MANIFEST;
                other[at] ^= 0x01;
                assert_eq!(
                    decoded.check_binding(256, &root(), &other).unwrap_err(),
                    Error::StatementMismatch,
                    "manifest byte {at}"
                );
            }
            assert_eq!(
                decoded.check_binding(1024, &root(), &MANIFEST).unwrap_err(),
                Error::StatementMismatch
            );
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    #[test]
    fn envelope_cut_anywhere_or_extended_is_refused() {
        fn check<P: ProofSet>() {
            let bytes = envelope::<P>(&root(), b"body");
            for cut in 0..bytes.len() {
                let refused = ProofEnvelope::decode_for::<P>(&bytes[..cut]).unwrap_err();
                assert_eq!(refused, Error::Truncated, "cut at {cut}");
            }
            let mut longer = bytes.clone();
            longer.push(0);
            assert_eq!(
                ProofEnvelope::decode_for::<P>(&longer).unwrap_err(),
                Error::TrailingBytes
            );
            let mut no_body = bytes.clone();
            no_body.truncate(ENVELOPE_FIXED_BYTES);
            no_body[92..96].copy_from_slice(&0_u32.to_le_bytes());
            assert_eq!(
                ProofEnvelope::decode_for::<P>(&no_body).unwrap_err(),
                Error::ProofLength
            );
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    /// An envelope carrying a 64-byte root is
    /// misaligned against this format's 32-byte digest slot: its upper 32 root
    /// bytes are read as the manifest digest and the leading 4 bytes of its
    /// manifest are read as the body length. Decoding refuses unless those 4
    /// bytes happen to frame what follows, and then binding refuses the
    /// manifest digest even when the leading 32 bytes match.
    #[test]
    fn envelope_with_a_root_of_64_bytes_is_refused() {
        fn check<P: ProofSet>() {
            let own = root();
            ProofEnvelope::decode_for::<P>(&envelope::<P>(&own, &[0xbb; 64]))
                .unwrap()
                .check_binding(256, &own, &MANIFEST)
                .unwrap();
            let mut wide = [0xa5_u8; 64];
            wide[..32].copy_from_slice(&own);
            for body in [b"body".to_vec(), vec![0xa5; 300]] {
                assert_eq!(
                    ProofEnvelope::decode_for::<P>(&envelope::<P>(&wide, &body)).unwrap_err(),
                    Error::ProofLength
                );
            }
            // A 64-byte-root envelope whose bytes 92..96 frame the trailing bytes
            // decodes with `wide[32..64]` in the manifest slot and fails binding.
            let mut bytes = envelope::<P>(&wide, &[0xbb; 64]);
            let rest = u32::try_from(bytes.len() - ENVELOPE_FIXED_BYTES).unwrap();
            bytes[92..96].copy_from_slice(&rest.to_le_bytes());
            let decoded = ProofEnvelope::decode_for::<P>(&bytes).unwrap();
            assert_eq!(decoded.statement, own);
            assert_eq!(decoded.manifest, wide[32..64]);
            assert_eq!(
                decoded.check_binding(256, &own, &MANIFEST).unwrap_err(),
                Error::StatementMismatch
            );
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    /// Keep the historical disjointness check on every installed manifest.
    #[test]
    fn no_installed_manifest_digest_holds_the_body_magic_behind_four_bytes() {
        use dovetail_commitment::mldsa::{mldsa44, mldsa65, mldsa87};

        fn check<P: ProofSet>(manifest: impl Fn(usize) -> [u8; 32]) {
            assert_eq!(
                P::sizes(),
                dovetail_commitment::mldsa::aggregate::AggregateSize::RECORD_COUNTS
            );
            for &records in P::sizes() {
                let digest = manifest(records);
                assert_ne!(digest[4..12], *BODY_MAGIC, "{records} records");
            }
        }

        check::<MlDsa44>(|records| {
            *mldsa44::protocol::ProofProfile::load(records)
                .expect("installed profile")
                .manifest_digest()
        });
        check::<MlDsa65>(|records| {
            *mldsa65::protocol::ProofProfile::load(records)
                .expect("installed profile")
                .manifest_digest()
        });
        check::<MlDsa87>(|records| {
            *mldsa87::protocol::ProofProfile::load(records)
                .expect("installed profile")
                .manifest_digest()
        });
    }

    #[test]
    fn envelope_decode_reads_a_body_at_its_cap_and_refuses_one_byte_more() {
        fn check<P: ProofSet>() {
            let mut largest = envelope::<P>(&root(), &[]);
            largest[92..96]
                .copy_from_slice(&u32::try_from(MAX_PROOF_BODY_BYTES).unwrap().to_le_bytes());
            largest.resize(MAX_PROTOCOL_ENVELOPE_BYTES, 0);
            let decoded = ProofEnvelope::decode_for::<P>(&largest).unwrap();
            assert_eq!(decoded.body.len(), MAX_PROOF_BODY_BYTES);

            drop(largest);
            let mut oversized = vec![0_u8; MAX_PROTOCOL_ENVELOPE_BYTES + 1];
            oversized[..16].copy_from_slice(PROOF_MAGIC);
            assert_eq!(
                ProofEnvelope::decode_for::<P>(&oversized).unwrap_err(),
                Error::ProofLength
            );
            // The length field one above the cap, in an envelope within the
            // bound on the whole.
            let mut long_body = envelope::<P>(&root(), b"body");
            long_body[92..96].copy_from_slice(
                &u32::try_from(MAX_PROOF_BODY_BYTES + 1)
                    .unwrap()
                    .to_le_bytes(),
            );
            assert_eq!(
                ProofEnvelope::decode_for::<P>(&long_body).unwrap_err(),
                Error::ProofLength
            );
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    #[test]
    fn envelope_admits_only_installed_record_counts() {
        fn check<P: ProofSet>() {
            let mut bytes = envelope::<P>(&root(), b"body");
            for &records in P::sizes() {
                let header = encode_header_for(PROOF_MAGIC, P::SET, records).unwrap();
                assert_eq!(
                    header[24..28],
                    u32::try_from(records).unwrap().to_le_bytes()
                );
                bytes[..HEADER_BYTES].copy_from_slice(&header);
                assert!(P::supports_records(records));
                assert_eq!(
                    ProofEnvelope::decode_for::<P>(&bytes).unwrap().records,
                    records
                );
            }
            for invalid in [128_u32, 513, 32_769, 65_535, 65_537, 131_072] {
                bytes[24..28].copy_from_slice(&invalid.to_le_bytes());
                assert!(!P::supports_records(invalid as usize));
                assert_eq!(
                    ProofEnvelope::decode_for::<P>(&bytes).unwrap_err(),
                    Error::RecordCount
                );
            }
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    #[test]
    fn session_and_catalog_admission() {
        fn check<P: ProofSet>(domain: &[u8], manifest_tag: u8) {
            use crate::binding::session_statement;

            let tag = crate::codec::parameter_set_byte(P::SET);
            assert_eq!(domain, proof_domain(P::SET));
            assert_eq!(PROOF_MAGIC, b"DOVETAIL-PROOF\0\0");
            assert_eq!(BODY_MAGIC, b"PROOF-V1");
            for wrong_magic in [crate::STATEMENT_MAGIC, crate::statement::INPUT_MAGIC] {
                let mut bytes = envelope::<P>(&root(), b"PROOF-V2");
                assert!(matches!(
                    ProofEnvelope::decode_for::<P>(&bytes)
                        .unwrap()
                        .bind_and_decode_body_for::<P>(256, &root(), &MANIFEST),
                    Err(Error::Magic)
                ));
                bytes[..16].copy_from_slice(wrong_magic);
                assert_eq!(
                    ProofEnvelope::decode_for::<P>(&bytes).unwrap_err(),
                    Error::Magic
                );
            }
            assert_eq!(manifest_tag, tag);
            let session = session_statement(P::SET, 256, &MANIFEST, &root());
            let bytes = envelope::<P>(&root(), b"body");
            assert_eq!(session[0], tag);
            assert_eq!(bytes[20], tag);
            ProofEnvelope::decode_for::<P>(&bytes).unwrap();
        }

        check::<MlDsa44>(
            mldsa44::PROOF_DOMAIN,
            dovetail_commitment::mldsa::mldsa44::protocol::MANIFEST_SET_TAG,
        );
        check::<MlDsa65>(
            mldsa65::PROOF_DOMAIN,
            dovetail_commitment::mldsa::mldsa65::protocol::MANIFEST_SET_TAG,
        );
        check::<MlDsa87>(
            mldsa87::PROOF_DOMAIN,
            dovetail_commitment::mldsa::mldsa87::protocol::MANIFEST_SET_TAG,
        );
    }

    #[test]
    fn hash_counts_body_bounds_and_stream_eof() {
        fn check<P: ProofSet>() {
            use crate::binding::session_statement;
            use dovetail_proof::transcript::{new_verifier_channel, receive_bytes};

            // Independent 256-record counts. These are framing bytes only.
            let counts = match P::SET {
                ParameterSet::MlDsa44 => [1095_u32 + 24 * 8, 38],
                ParameterSet::MlDsa65 => [1117_u32 + 24 * 8, 40],
                ParameterSet::MlDsa87 => [1135_u32 + 24 * 8, 42],
            };
            let mut hash = b"HASH-V1\0".to_vec();
            for count in counts {
                hash.extend_from_slice(&count.to_le_bytes());
                hash.resize(hash.len() + 16 * count as usize, 0);
            }
            let mut body = BODY_MAGIC.to_vec();
            body.extend_from_slice(&(hash.len() as u32).to_le_bytes());
            body.extend_from_slice(&hash);
            let native_at = body.len();
            body.extend_from_slice(&2_u32.to_le_bytes());
            body.extend_from_slice(&[1, 2]);

            let bytes = envelope::<P>(&root(), &body);
            let decoded = ProofEnvelope::decode_for::<P>(&bytes)
                .unwrap()
                .bind_and_decode_body_for::<P>(256, &root(), &MANIFEST)
                .unwrap();
            assert_eq!(decoded.native, &[1, 2]);
            let encoded = ProofEnvelope::encode_for::<P>(
                256,
                &root(),
                &MANIFEST,
                &decoded.hash,
                decoded.native,
            );
            assert_eq!(encoded.unwrap(), bytes);
            let profile = AggregateProfile::new(256).unwrap();
            let dimensions = hash_dimensions::<P>(&profile).unwrap();
            let fields = P::messages(&decoded.hash);
            let mut frame = Vec::with_capacity(dimensions.byte_len().unwrap());
            dimensions.prepare(fields).unwrap().write_to(&mut frame);
            assert_eq!(frame, hash);
            let profile = AggregateProfile::new(32_768).unwrap();
            let large = hash_dimensions::<P>(&profile).unwrap();
            assert_eq!(large.prepare(fields).err(), Some(Error::Encoding));
            assert_eq!(
                ProofEnvelope::encode_for::<P>(32_768, &root(), &MANIFEST, &decoded.hash, &[])
                    .unwrap_err(),
                Error::Encoding
            );
            assert_eq!(large.byte_len().unwrap(), hash.len() + 7 * 24 * 16);

            let rejected = |body: &[u8]| {
                let bytes = envelope::<P>(&root(), body);
                ProofEnvelope::decode_for::<P>(&bytes)
                    .unwrap()
                    .bind_and_decode_body_for::<P>(256, &root(), &MANIFEST)
                    .err()
            };
            assert_eq!(rejected(&body[..body.len() - 1]), Some(Error::Truncated));
            let mut longer = body.clone();
            longer.push(0);
            assert_eq!(rejected(&longer), Some(Error::TrailingBytes));
            for at in [8, native_at] {
                for len in [0, MAX_PROOF_BODY_BYTES as u32 + 1] {
                    let mut wrong = body.clone();
                    wrong[at..at + 4].copy_from_slice(&len.to_le_bytes());
                    assert_eq!(rejected(&wrong), Some(Error::ProofLength));
                }
            }
            let mut short_hash = body.clone();
            short_hash[8..12].copy_from_slice(&((hash.len() - 1) as u32).to_le_bytes());
            let (hash_error, native_error) = match P::SET {
                ParameterSet::MlDsa44 => (Error::Truncated, Error::Truncated),
                ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => {
                    (Error::Encoding, Error::ProofLength)
                }
            };
            assert_eq!(rejected(&short_hash), Some(hash_error));
            let mut missing_hash = body.clone();
            missing_hash[8..12].copy_from_slice(&(MAX_PROOF_BODY_BYTES as u32).to_le_bytes());
            assert_eq!(rejected(&missing_hash), Some(hash_error));
            let mut oversized = body.clone();
            oversized[native_at..native_at + 4]
                .copy_from_slice(&(MAX_PROOF_BODY_BYTES as u32).to_le_bytes());
            assert_eq!(rejected(&oversized), Some(native_error));
            for at in [8, 20, 24 + 16 * counts[0] as usize] {
                let mut wrong = body.clone();
                wrong[at] ^= 1;
                assert_eq!(rejected(&wrong), Some(Error::Encoding));
            }

            let session = session_statement(P::SET, 256, &MANIFEST, &root());
            for len in 1..=3 {
                let stream = &[1, 2, 0][..len];
                let mut channel =
                    new_verifier_channel(proof_domain(P::SET), &session, stream).unwrap();
                let exact = receive_bytes(&mut channel, 2).is_ok() && channel.check_eof().is_ok();
                assert_eq!(exact, len == 2);
            }
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    #[test]
    fn parameter_set_tag_values() {
        use crate::binding::parameter_set_tag;

        assert_eq!(parameter_set_tag(ParameterSet::MlDsa44), 44);
        assert_eq!(parameter_set_tag(ParameterSet::MlDsa65), 65);
        assert_eq!(parameter_set_tag(ParameterSet::MlDsa87), 87);
    }

    #[test]
    fn channel_roots_separate_every_ordered_pair() {
        use dovetail_proof::transcript::{new_verifier_channel, FieldChannel};

        let challenges = ParameterSet::ALL.map(|set| {
            let mut channel = new_verifier_channel(proof_domain(set), &[], &[]).unwrap();
            (set, channel.challenge_bytes::<32>().unwrap())
        });
        for (sender, left) in &challenges {
            for (receiver, right) in &challenges {
                assert_eq!(left == right, sender == receiver);
            }
        }
    }

    #[test]
    fn session_statements_separate_sets_on_identical_roots() {
        fn check<P: ProofSet>() {
            use crate::binding::session_statement;

            let root = root();
            let local = session_statement(P::SET, 256, &MANIFEST, &root);
            for set in ParameterSet::ALL {
                let peer = session_statement(set, 256, &MANIFEST, &root);
                assert_eq!(peer[0], crate::codec::parameter_set_byte(set));
                assert_eq!(peer[1..], local[1..]);
                assert_eq!(peer == local, set == P::SET);
            }
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    #[test]
    fn envelope_headers_bind_the_expected_set() {
        fn check<P: ProofSet>() {
            assert_eq!(crate::codec::PARAMETER_SET_OFFSET, 20);
            for sender in ParameterSet::ALL {
                let header = encode_header_for(PROOF_MAGIC, sender, 256).unwrap();
                let mut bytes = envelope::<P>(&root(), b"body");
                bytes[..HEADER_BYTES].copy_from_slice(&header);
                for end in [20, 21, HEADER_BYTES] {
                    let expected = if end <= crate::codec::PARAMETER_SET_OFFSET || sender == P::SET
                    {
                        Error::Truncated
                    } else {
                        Error::ParameterSet
                    };
                    assert_eq!(
                        ProofEnvelope::decode_for::<P>(&bytes[..end]).unwrap_err(),
                        expected
                    );
                }
                let count = crate::codec::decode_header_expecting(&header, PROOF_MAGIC, P::SET);
                let decoded = ProofEnvelope::decode_for::<P>(&bytes);
                if sender == P::SET {
                    assert_eq!(count, Ok(256));
                    assert_eq!(header[20], crate::codec::parameter_set_byte(P::SET));
                    assert_eq!(decoded.unwrap().records, 256);
                    check_frame_errors(P::SET, &bytes, |frame| {
                        ProofEnvelope::decode_for::<P>(frame).err()
                    });
                } else {
                    assert_eq!(count, Err(Error::ParameterSet));
                    assert_eq!(decoded.unwrap_err(), Error::ParameterSet);
                    bytes[21..HEADER_BYTES].fill(255);
                    assert_eq!(
                        ProofEnvelope::decode_for::<P>(&bytes).unwrap_err(),
                        Error::ParameterSet
                    );
                }
            }
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }
}
