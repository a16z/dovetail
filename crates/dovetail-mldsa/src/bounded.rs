//! Capacity-restricted pure-mode, empty-context witness export for Dovetail.
//!
//! Public matrix expansion has five SHAKE128 blocks per entry and one shared
//! continuation block. Challenge sampling has one/two/two SHAKE256 blocks.
//! Overflow rejects the restricted relation; native verification is unchanged.
//! These traces are witness generation, not a proof of their own correctness.

use crate::{
    hoisted::{ExpandedVerifyingKey, KeyTransforms, TransformedKey},
    packing,
    params::ParameterSet,
    poly::Poly,
    witness::VerifiedSignature,
    Error,
};
use dovetail_keccak::{Backend, BackendClosure};

#[cfg(feature = "prover")]
mod stored;

/// Maximum batch length; the challenge block caps are sized for this bound.
pub const MAX_BATCH: usize = 65_536;

/// Ordinary SHAKE128 blocks allocated to each matrix entry.
pub const MATRIX_BLOCKS_PER_ENTRY: usize = 5;

/// The entries of the largest matrix of a parameter set.
pub const MAX_MATRIX_ENTRIES: usize = 8 * 7;

const _: () = {
    let mut set = 0;
    while set < ParameterSet::ALL.len() {
        let params = ParameterSet::ALL[set].params();
        assert!(params.k() * params.l() <= MAX_MATRIX_ENTRIES);
        set += 1;
    }
};

/// Consumed output blocks in row-major matrix order; the optional index names
/// the only entry allowed to consume a sixth block of its existing XOF stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixUsage {
    /// The count of every entry, and zero past the entries of the matrix.
    blocks: [u8; MAX_MATRIX_ENTRIES],
    /// The entries of the matrix.
    entries: usize,
    continuation_entry: Option<usize>,
}

/// Public key admitted by the Dovetail 5+1 matrix block policy.
pub struct BoundedVerifyingKey {
    set: ParameterSet,
    key: ExpandedVerifyingKey,
    usage: MatrixUsage,
}

impl core::fmt::Debug for BoundedVerifyingKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BoundedVerifyingKey")
            .field("set", &self.set)
            .field("usage", &self.usage)
            .finish_non_exhaustive()
    }
}

impl BoundedVerifyingKey {
    /// Expand and validate a canonical key against the matrix budget.
    pub fn new(set: ParameterSet, pk: &[u8]) -> Result<Self, Error> {
        Self::new_batch(set, &[pk])
            .pop()
            .expect("one result for one key")
    }

    /// [`Self::new`] of every key: one result per key, in the order of the
    /// keys. The result of a key is a function of its bytes alone, so a
    /// refused key changes nothing in the result of another.
    ///
    /// The matrix streams and the key hashes of the keys that decode share
    /// the lanes of the Keccak kernel, so a batch of several keys leaves
    /// fewer lanes idle than the same keys one by one.
    #[must_use]
    pub fn new_batch(set: ParameterSet, keys: &[&[u8]]) -> Vec<Result<Self, Error>> {
        let params = set.params();
        let mut decoded: Vec<_> = keys
            .iter()
            .map(|key| KeyTransforms::decode(params, key))
            .collect();
        // The keys that decode, in order: their seeds and their bytes.
        let (seeds, inputs): (Vec<[u8; 32]>, Vec<&[u8]>) = decoded
            .iter()
            .zip(keys)
            .filter_map(|(decoded, &key)| decoded.as_ref().ok().map(|(rho, _)| (*rho, key)))
            .unzip();
        let mut hashes = vec![[0; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]; inputs.len()];
        crate::public::hash_valid_keys_into(params.public_key_bytes, &inputs, &mut hashes);
        // The entries of the matrices of the same keys, key by key: every
        // matrix is expanded into the allocation of its key.
        let mut entries: Vec<_> = decoded
            .iter_mut()
            .filter_map(|decoded| decoded.as_mut().ok())
            .flat_map(|(_, transforms)| transforms.split_mut().0)
            .collect();
        let mut expanded = crate::expand::expand_matrices_with_usage(params, &seeds, &mut entries)
            .into_iter()
            .zip(hashes);
        decoded
            .into_iter()
            .map(|decoded| {
                let (_, transforms) = decoded?;
                let (usage, tr) = expanded
                    .next()
                    .expect("an expansion for every key that decodes");
                let usage = usage?;
                Ok(Self {
                    set,
                    key: ExpandedVerifyingKey::from_transforms(params, tr, transforms),
                    usage,
                })
            })
            .collect()
    }

    /// Parameter set admitted by this key.
    #[must_use]
    pub fn parameter_set(&self) -> ParameterSet {
        self.set
    }

    /// Access ordinary FIPS 204 verification under this key.
    #[must_use]
    pub fn verifying_key(&self) -> &ExpandedVerifyingKey {
        &self.key
    }

    /// Matrix sampling resource use.
    #[must_use]
    pub fn usage(&self) -> &MatrixUsage {
        &self.usage
    }

    /// Pure ML-DSA with empty context only. All signature-derived bytes remain
    /// in the private record. The public part is exactly key, message and mu.
    pub fn prepare(&self, message: &[u8], signature: &[u8]) -> Result<PreparedRecord, Error> {
        let mu = self.key.message_representative(message, b"")?;
        let sig = packing::sig_decode(self.set.params(), signature)?;
        let sample_in_ball = dovetail_keccak::trace::Shake256Trace::new(
            &[&sig.c_tilde],
            self.set.challenge_blocks() * dovetail_keccak::SHAKE256_RATE_BYTES,
        );
        let (sampler, challenge) = replay_challenge(self.set, sample_in_ball.output())?;
        let (verified, w1_encoded, challenge_hash) =
            self.key.verify_core(sig, challenge, |bytes| {
                let trace = dovetail_keccak::trace::Shake256Trace::new(
                    &[&mu, bytes],
                    self.set.params().c_tilde_bytes,
                );
                (trace.output().to_vec(), trace)
            })?;
        let hash_trace = crate::shake_trace::PrivateHashTrace::new(challenge_hash, sample_in_ball);
        Ok(PreparedRecord {
            set: self.set,
            tr: *self.key.tr(),
            mu,
            verified,
            sampler,
            w1_encoded,
            hash_trace,
        })
    }
}

/// The memory of the bounded expansion of one key at a time.
///
/// A [`BoundedVerifyingKey`] keeps the transform-domain values of its key
/// in an allocation of its own. A reader that needs the values of many
/// keys, each of them once, expands every key into one `KeyScratch` in
/// turn: its allocation, the size of that of one key, is made with the
/// scratch, and every expansion writes all of it. The key hash is not
/// computed and the sampling record is not kept: an expansion gives the
/// verdict of the matrix budget and lends the values.
pub struct KeyScratch {
    set: ParameterSet,
    transforms: KeyTransforms,
}

impl core::fmt::Debug for KeyScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("KeyScratch")
            .field("set", &self.set)
            .finish_non_exhaustive()
    }
}

impl KeyScratch {
    /// A scratch for keys of `set`. This makes its one allocation.
    #[must_use]
    pub fn new(set: ParameterSet) -> Self {
        Self {
            set,
            transforms: KeyTransforms::zeroed(set.params()),
        }
    }

    /// Expand a canonical key into this memory and validate it against the
    /// matrix budget: the transform-domain values that
    /// [`BoundedVerifyingKey::new`] keeps for these bytes, or its refusal
    /// when it refuses them. The result is a function of the bytes alone,
    /// whatever was expanded here before.
    ///
    /// The values of the key before are overwritten, also by a key over the
    /// matrix budget, so they are lent for an admitted key only and until
    /// the next expansion.
    pub fn expand(&mut self, pk: &[u8]) -> Result<TransformedKey<'_>, Error> {
        struct Write<'a> {
            scratch: &'a mut KeyScratch,
            pk: &'a [u8],
            verdict: &'a mut Result<(), Error>,
        }

        impl BackendClosure for Write<'_> {
            fn call_once<B: Backend>(self) {
                *self.verdict = self.scratch.write_on::<B>(self.pk);
            }
        }

        let mut verdict = Ok(());
        dovetail_keccak::with_backend(Write {
            scratch: &mut *self,
            pk,
            verdict: &mut verdict,
        });
        verdict?;
        Ok(self.lent())
    }

    /// [`Self::expand`] on the kernel `B`.
    #[cfg(test)]
    pub(crate) fn expand_on_kernel<B: Backend>(
        &mut self,
        pk: &[u8],
    ) -> Result<TransformedKey<'_>, Error> {
        self.write_on::<B>(pk)?;
        Ok(self.lent())
    }

    /// Decode `pk` and expand its seed into this memory on the kernel `B`:
    /// the refusal of the decoding, which writes nothing, or the verdict of
    /// the matrix budget on the expansion, which has written every
    /// coefficient.
    fn write_on<B: Backend>(&mut self, pk: &[u8]) -> Result<(), Error> {
        let params = self.set.params();
        let rho = self.transforms.decode_into(params, pk)?;
        let (matrix, _) = self.transforms.split_mut();
        let mut entries: Vec<_> = matrix.iter_mut().collect();
        crate::expand::expand_matrix_with_usage_on::<B>(params, &rho, &mut entries)?;
        Ok(())
    }

    /// The values that are here, as those of a key: the caller has
    /// expanded an admitted key last.
    fn lent(&self) -> TransformedKey<'_> {
        TransformedKey::new(self.set.params(), &self.transforms)
    }
}

/// Read-only output from native verification, suitable for constructing proof
/// witnesses. No public constructor certifies arbitrary prover-supplied tables.
pub struct PreparedRecord {
    set: ParameterSet,
    tr: [u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES],
    mu: [u8; 64],
    verified: VerifiedSignature,
    sampler: ChallengeTrace,
    w1_encoded: Vec<u8>,
    hash_trace: crate::shake_trace::PrivateHashTrace,
}

impl core::fmt::Debug for PreparedRecord {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedRecord")
            .field("set", &self.set)
            .finish_non_exhaustive()
    }
}

impl PreparedRecord {
    /// Hash of the canonical public key used to verify this record.
    #[must_use]
    pub fn tr(&self) -> &[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES] {
        &self.tr
    }

    /// Parameter set admitted by the preparing key.
    #[must_use]
    pub fn parameter_set(&self) -> ParameterSet {
        self.set
    }

    /// Cached private SHAKE streams; no hashing is repeated.
    #[must_use]
    pub fn hash_trace(&self) -> &crate::shake_trace::PrivateHashTrace {
        &self.hash_trace
    }

    /// Public message representative for pure mode with empty context.
    #[must_use]
    pub fn mu(&self) -> &[u8; 64] {
        &self.mu
    }

    /// Values from the single native acceptance predicate.
    #[must_use]
    pub fn verified(&self) -> &VerifiedSignature {
        &self.verified
    }

    /// Challenge sampling replay data.
    #[must_use]
    pub fn sampler(&self) -> &ChallengeTrace {
        &self.sampler
    }

    /// Encoded high bits bound by the challenge hash.
    #[must_use]
    pub fn w1_encoded(&self) -> &[u8] {
        &self.w1_encoded
    }
}

/// Ordered, single-profile batch whose nonempty length is within the Dovetail bound.
/// Records retain their private traces; consumers may prefer processing chunks
/// rather than retaining all 65536 records and their full permutation states.
pub struct PreparedBatch {
    set: ParameterSet,
    records: Vec<PreparedRecord>,
}

impl core::fmt::Debug for PreparedBatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedBatch")
            .field("set", &self.set)
            .field("records", &self.records.len())
            .finish_non_exhaustive()
    }
}

impl PreparedBatch {
    /// Admit exactly the supplied ordered records after checking their count and profile.
    pub fn new(set: ParameterSet, records: Vec<PreparedRecord>) -> Result<Self, Error> {
        BatchSize::new(records.len())?;
        if records.iter().any(|record| record.parameter_set() != set) {
            return Err(Error::BatchParameterMismatch);
        }
        Ok(Self { set, records })
    }

    /// Parameter set shared by every admitted record.
    #[must_use]
    pub fn parameter_set(&self) -> ParameterSet {
        self.set
    }

    /// Read the admitted records in their original order.
    #[must_use]
    pub fn records(&self) -> &[PreparedRecord] {
        &self.records
    }
}

/// Validated nonzero record count for streaming batch consumers.
#[derive(Debug, PartialEq, Eq)]
pub struct BatchSize(usize);

impl BatchSize {
    /// Enforce the same bound used to size challenge sampling capacity.
    pub fn new(records: usize) -> Result<Self, Error> {
        if (1..=MAX_BATCH).contains(&records) {
            Ok(Self(records))
        } else {
            Err(Error::BatchCapacity)
        }
    }

    /// Number of records admitted.
    #[must_use]
    pub fn get(&self) -> usize {
        self.0
    }
}

impl MatrixUsage {
    /// The usage of a matrix from the blocks that each of its entries
    /// consumed, in row-major order, or the refusal of the block policy.
    /// Panics on more than [`MAX_MATRIX_ENTRIES`] counts.
    pub(crate) fn new(counts: impl IntoIterator<Item = usize>) -> Result<Self, Error> {
        let mut blocks = [0; MAX_MATRIX_ENTRIES];
        let mut entries = 0;
        let mut continuation_entry = None;
        for (entry, count) in counts.into_iter().enumerate() {
            if count > MATRIX_BLOCKS_PER_ENTRY {
                if count > MATRIX_BLOCKS_PER_ENTRY + 1 || continuation_entry.is_some() {
                    return Err(Error::MatrixCapacity);
                }
                continuation_entry = Some(entry);
            }
            // An admitted count is at most one above the ordinary budget.
            blocks[entry] = count as u8;
            entries = entry + 1;
        }
        Ok(Self {
            blocks,
            entries,
            continuation_entry,
        })
    }

    /// Consumed blocks for each row-major matrix entry.
    #[must_use]
    pub fn blocks(&self) -> &[u8] {
        &self.blocks[..self.entries]
    }

    /// Entry consuming the single shared continuation, if any.
    #[must_use]
    pub fn continuation_entry(&self) -> Option<usize> {
        self.continuation_entry
    }
}

/// Sampling offsets into `PrivateHashTrace::sample_in_ball().output()`.
/// `draw_ends` gives exclusive byte offsets after each accepted insertion. Sign
/// bytes occupy offsets 0..8; replay performs the specified swap, not overwrite.
pub struct ChallengeTrace {
    draw_ends: Vec<u16>,
}

impl core::fmt::Debug for ChallengeTrace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ChallengeTrace")
            .field("draws", &self.draw_ends.len())
            .finish_non_exhaustive()
    }
}

impl ChallengeTrace {
    /// Exclusive byte offsets of accepted sampling draws.
    #[must_use]
    pub fn draw_ends(&self) -> &[u16] {
        &self.draw_ends
    }
}

/// The check of `replay_challenge` that refused a stream. A caller sees
/// [`Error::ChallengeCapacity`] for both. A stream without its sign bytes has no draw
/// byte either, so the second check alone would refuse it with the same public error;
/// this name alone tells the two apart, and the tests of this module assert it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChallengeRefusal {
    /// The stream is shorter than its eight sign bytes.
    SignBytes,
    /// The stream ended before the last accepted draw.
    Draws,
}

impl From<ChallengeRefusal> for Error {
    fn from(_: ChallengeRefusal) -> Self {
        Error::ChallengeCapacity
    }
}

fn replay_challenge(
    set: ParameterSet,
    output: &[u8],
) -> Result<(ChallengeTrace, Poly), ChallengeRefusal> {
    let mut challenge = Poly { c: [0; 256] };
    let mut signs = u64::from_le_bytes(
        *output
            .first_chunk::<8>()
            .ok_or(ChallengeRefusal::SignBytes)?,
    );
    let mut offset = 8;
    let mut draw_ends = Vec::with_capacity(set.params().tau as usize);
    for i in 256 - set.params().tau as usize..256 {
        let index = loop {
            let candidate = usize::from(*output.get(offset).ok_or(ChallengeRefusal::Draws)?);
            offset += 1;
            if candidate <= i {
                break candidate;
            }
        };
        challenge.c[i] = challenge.c[index];
        challenge.c[index] = 1 - 2 * (signs as i32 & 1);
        signs >>= 1;
        draw_ends.push(offset as u16);
    }
    Ok((ChallengeTrace { draw_ends }, challenge))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        expand,
        hash::H256,
        hoisted::test_support::{direct_public_key, direct_signature},
        PolyVec,
    };

    /// Key bytes with no structure, from a xorshift sequence. Every string
    /// of the length of a key decodes.
    fn random_key(set: ParameterSet, state: &mut u64) -> Vec<u8> {
        (0..set.params().public_key_bytes)
            .map(|_| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                *state as u8
            })
            .collect()
    }

    /// Batch sizes around the width of the selected kernel: no key, a tail
    /// on the kernel, the kernel filled, one key more, and many keys.
    fn batch_sizes() -> Vec<usize> {
        let width = dovetail_keccak::backend_parallel_width();
        let mut sizes = vec![0, 1, 2, 3, width, width + 1, 2 * width + 1, 24, 25];
        sizes.extend(width.checked_sub(1));
        sizes
    }

    /// The key of a batch against the plain reference for its bytes: the
    /// streaming hash of the bytes, which binds the key to them, and the
    /// matrix and vector of the single-key expansion.
    fn assert_is_the_key_of(set: ParameterSet, bounded: &BoundedVerifyingKey, bytes: &[u8]) {
        let reference = ExpandedVerifyingKey::new(set, bytes).unwrap();
        let key = bounded.verifying_key();
        assert_eq!(bounded.parameter_set(), set);
        assert_eq!(key.tr(), &H256::digest::<64>(&[bytes]));
        assert_eq!(key.tr(), reference.tr());
        assert_eq!(key.transformed(), reference.transformed());
        let alone = BoundedVerifyingKey::new(set, bytes).unwrap();
        assert_eq!(bounded.usage(), alone.usage());
        assert_eq!(alone.verifying_key().tr(), key.tr());
        assert_eq!(alone.verifying_key().transformed(), key.transformed());
    }

    #[test]
    fn a_batch_of_keys_gives_every_key_as_it_is_alone() {
        let mut state = 0x1319_8a2e_0370_7344_u64;
        for set in ParameterSet::ALL {
            for count in batch_sizes() {
                let keys: Vec<_> = (0..count).map(|_| random_key(set, &mut state)).collect();
                let bytes: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                let batch = BoundedVerifyingKey::new_batch(set, &bytes);
                assert_eq!(batch.len(), count);
                for (result, bytes) in batch.iter().zip(&bytes) {
                    assert_is_the_key_of(set, result.as_ref().unwrap(), bytes);
                }
            }
        }
    }

    /// Keys expanded one after another into one scratch, in their order and
    /// backwards: every key has the values of its kept expansion, whatever
    /// key was there before, also after a key that does not decode, which
    /// is refused as the kept expansion refuses it.
    #[test]
    fn a_scratch_gives_every_key_the_values_of_its_kept_expansion() {
        let mut state = 0x13c6_ef37_2fe9_4f82_u64;
        for set in ParameterSet::ALL {
            let keys: Vec<_> = (0..4).map(|_| random_key(set, &mut state)).collect();
            let short = &keys[0][..keys[0].len() - 1];
            let refusal = BoundedVerifyingKey::new(set, short).unwrap_err();
            let mut scratch = KeyScratch::new(set);
            for key in keys.iter().chain(keys.iter().rev()) {
                let kept = BoundedVerifyingKey::new(set, key).unwrap();
                let expected = kept.verifying_key().transformed();
                let lent = scratch.expand(key).unwrap();
                assert_eq!(lent.params().parameter_set(), set);
                assert_eq!(lent.transformed(), expected);
                assert_eq!(scratch.expand(short).err(), Some(refusal));
                assert_eq!(scratch.expand(key).unwrap().transformed(), expected);
                let direct = kept.verifying_key().transformed_key();
                assert_eq!(direct.transformed(), expected);
            }
        }
    }

    /// The key hashes of a batch are those of the keys expanded alone, and a
    /// key of another length is refused at its place, as its expansion
    /// refuses it, with the hashes of its neighbours unchanged.
    #[test]
    fn the_key_hashes_of_a_batch_are_those_of_the_expanded_keys() {
        let mut state = 0xbe54_66cf_34e9_0c6c_u64;
        for set in ParameterSet::ALL {
            for count in batch_sizes() {
                let mut keys: Vec<_> = (0..count).map(|_| random_key(set, &mut state)).collect();
                // Every third key is one byte short.
                for key in keys.iter_mut().skip(1).step_by(3) {
                    key.pop();
                }
                let bytes: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                let hashes = crate::public::key_hashes(set, &bytes);
                assert_eq!(hashes.len(), count);
                for (hash, bytes) in hashes.iter().zip(&bytes) {
                    let alone = BoundedVerifyingKey::new(set, bytes);
                    let expected = alone.map(|key| *key.verifying_key().tr());
                    assert_eq!(*hash, expected);
                }
            }
        }
    }

    /// The hash of a key in a batch is the published SHAKE256 of its bytes,
    /// taken here from the independent reference implementation.
    #[test]
    fn the_key_hash_of_a_batch_is_the_reference_shake256_of_the_bytes() {
        use sha3_legacy::digest::{ExtendableOutput as _, Update as _, XofReader as _};
        let mut state = 0xa409_3822_299f_31d0_u64;
        for set in ParameterSet::ALL {
            let keys: Vec<_> = (0..7).map(|_| random_key(set, &mut state)).collect();
            let bytes: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
            for (result, bytes) in BoundedVerifyingKey::new_batch(set, &bytes)
                .iter()
                .zip(&bytes)
            {
                let mut reference = sha3_legacy::Shake256::default();
                reference.update(bytes);
                let mut expected = [0; 64];
                reference.finalize_xof().read(&mut expected);
                assert_eq!(result.as_ref().unwrap().verifying_key().tr(), &expected);
            }
        }
    }

    #[test]
    fn a_key_of_wrong_length_is_refused_at_its_place_and_its_neighbours_are_not() {
        let mut state = 0x082e_fa98_ec4e_6c89_u64;
        let set = ParameterSet::MlDsa44;
        let expected = set.params().public_key_bytes;
        for count in batch_sizes().into_iter().filter(|&count| count > 0) {
            for places in [
                vec![0],
                vec![count / 2],
                vec![count - 1],
                vec![0, count / 2, count - 1],
                (0..count).collect(),
            ] {
                let mut keys: Vec<_> = (0..count).map(|_| random_key(set, &mut state)).collect();
                for (turn, &place) in places.iter().enumerate() {
                    // One byte short, one byte long, and no byte at all.
                    match turn % 3 {
                        0 => keys[place].truncate(expected - 1),
                        1 => keys[place].resize(expected + 1, 0),
                        _ => keys[place].clear(),
                    }
                }
                let bytes: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                let batch = BoundedVerifyingKey::new_batch(set, &bytes);
                assert_eq!(batch.len(), count);
                for (place, (result, bytes)) in batch.iter().zip(&bytes).enumerate() {
                    if places.contains(&place) {
                        let refusal = Error::InvalidLength {
                            what: "public key",
                            expected,
                            got: bytes.len(),
                        };
                        assert_eq!(result.as_ref().err(), Some(&refusal), "key {place}");
                        assert_eq!(
                            BoundedVerifyingKey::new(set, bytes).err(),
                            Some(refusal),
                            "key {place}"
                        );
                    } else {
                        assert_is_the_key_of(set, result.as_ref().unwrap(), bytes);
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_export_agrees_with_native_all_profiles() {
        for set in ParameterSet::ALL {
            for message in [b"".as_slice(), b"Dovetail", &[7; 137]] {
                let (_, _, sig) = direct_signature(
                    set,
                    message,
                    b"",
                    &PolyVec::zero(set.params().l),
                    &PolyVec::zero(set.params().k),
                );
                let key = BoundedVerifyingKey::new(set, &direct_public_key(set)).unwrap();
                let record = key.prepare(message, &sig).unwrap();
                let (_, challenge) =
                    replay_challenge(set, record.hash_trace().sample_in_ball().output()).unwrap();
                assert_eq!(
                    challenge,
                    expand::sample_in_ball(set.params(), record.verified.c_tilde())
                );
                assert_eq!(record.w1_encoded.len(), set.params().w1_encode_bytes);
                assert_eq!(
                    H256::new()
                        .absorb(&record.mu)
                        .absorb(&record.w1_encoded)
                        .squeeze::<64>()[..set.params().c_tilde_bytes],
                    *record.verified.c_tilde()
                );
                assert!(key.prepare(b"changed", &sig).is_err());
                assert!(key.prepare(message, &sig[..sig.len() - 1]).is_err());
            }
            let (_, _, other_context) = direct_signature(
                set,
                b"Dovetail",
                b"ctx",
                &PolyVec::zero(set.params().l),
                &PolyVec::zero(set.params().k),
            );
            assert!(BoundedVerifyingKey::new(set, &direct_public_key(set))
                .unwrap()
                .prepare(b"Dovetail", &other_context)
                .is_err());
        }
    }

    /// The record that the prover reads keeps the challenge twice, as the
    /// replayed polynomial and as the transform that verification
    /// multiplied: the first must be the coefficient form of the second, and
    /// the polynomial that the challenge seed samples.
    #[test]
    fn prepared_challenge_is_the_coefficient_form_of_its_transform() {
        for set in ParameterSet::ALL {
            let params = set.params();
            let mut z = PolyVec::zero(params.l);
            z.v[0].c[5] = 3;
            z.v[params.l - 1].c[255] = -7;
            let (_, _, sig) =
                direct_signature(set, b"two forms", b"", &z, &PolyVec::zero(params.k));
            let key = BoundedVerifyingKey::new(set, &direct_public_key(set)).unwrap();
            let record = key.prepare(b"two forms", &sig).unwrap();
            let verified = record.verified();
            let challenge = verified.challenge();
            let nonzero = challenge.coeffs().iter().filter(|&&c| c != 0).count();
            assert_eq!(nonzero, params.tau as usize);
            assert_eq!(
                *challenge,
                Poly::coefficient_poly(verified.challenge_ntt().coeffs())
            );
            assert_eq!(
                *challenge,
                expand::sample_in_ball(params, verified.c_tilde())
            );
        }
    }

    #[test]
    fn sampler_rejects_overflow_and_moves_previous_insertions() {
        let set = ParameterSet::MlDsa44;
        assert!(matches!(
            replay_challenge(set, &[255; 136]),
            Err(ChallengeRefusal::Draws)
        ));
        let mut bytes = vec![0; 136];
        bytes[0] = 2;
        bytes[8] = 255; // reject first draw; second sign is negative
        let (trace, challenge) = replay_challenge(set, &bytes).unwrap();
        assert_eq!(trace.draw_ends[0], 10);
        assert_eq!(challenge.c[218], 1);
        assert_eq!(challenge.c[219], -1);
        assert_eq!(challenge.c.iter().filter(|&&c| c != 0).count(), 39);
    }

    #[test]
    fn sampler_accepts_draw_equal_to_insertion_index() {
        for set in ParameterSet::ALL {
            let mut bytes = vec![0; set.challenge_blocks() * dovetail_keccak::SHAKE256_RATE_BYTES];
            let start = 256 - set.params().tau as usize;
            for (offset, index) in (start..256).enumerate() {
                bytes[8 + offset] = index as u8;
            }
            let (trace, challenge) = replay_challenge(set, &bytes).unwrap();
            assert_eq!(
                trace.draw_ends(),
                &(9..=8 + set.params().tau as u16).collect::<Vec<_>>()
            );
            assert!(challenge.c[..start].iter().all(|&c| c == 0));
            assert!(challenge.c[start..].iter().all(|&c| c == 1));
        }
    }

    #[test]
    fn batches_require_one_parameter_set() {
        let record = |set| {
            let (_, _, sig) = direct_signature(
                set,
                b"batch",
                b"",
                &PolyVec::zero(set.params().l),
                &PolyVec::zero(set.params().k),
            );
            BoundedVerifyingKey::new(set, &direct_public_key(set))
                .unwrap()
                .prepare(b"batch", &sig)
                .unwrap()
        };
        for set in ParameterSet::ALL {
            let batch = PreparedBatch::new(set, vec![record(set), record(set)]).unwrap();
            assert_eq!(batch.parameter_set(), set);
            assert!(batch.records().iter().all(|r| r.parameter_set() == set));
            assert_eq!(
                PreparedBatch::new(set, vec![]).unwrap_err(),
                Error::BatchCapacity
            );
            for other in ParameterSet::ALL.into_iter().filter(|&other| other != set) {
                assert_eq!(
                    PreparedBatch::new(set, vec![record(set), record(other)]).unwrap_err(),
                    Error::BatchParameterMismatch
                );
                assert_eq!(
                    PreparedBatch::new(set, vec![record(other)]).unwrap_err(),
                    Error::BatchParameterMismatch
                );
            }
        }
    }

    #[test]
    fn batch_limits_include_nonpowers_and_64k() {
        for n in [1, 3, 32769, 65536] {
            assert!(BatchSize::new(n).is_ok());
        }
        for n in [0, 65537, usize::MAX] {
            assert_eq!(BatchSize::new(n), Err(Error::BatchCapacity));
        }
    }

    #[test]
    fn replay_challenge_capacity_limits_all_sets() {
        let mut per_set = [0usize; 3];
        for (idx, set) in ParameterSet::ALL.into_iter().enumerate() {
            per_set[idx] += 1;
            let tau = set.params().tau as usize;
            let start = 256 - tau;
            let buf_len = set.challenge_blocks() * dovetail_keccak::SHAKE256_RATE_BYTES;
            // Literal pin of the 1, 2, 2 squeeze blocks of 136 bytes.
            assert_eq!(buf_len, [136, 272, 272][idx]);

            // Missing sign bytes (every length under 8): the sign-byte check
            // refuses, and a caller sees ChallengeCapacity.
            for len in 0..8 {
                let err = replay_challenge(set, &[0u8; 7][..len]).unwrap_err();
                assert_eq!(err, ChallengeRefusal::SignBytes, "{len} bytes");
                let err = Error::from(err);
                assert_eq!(err, Error::ChallengeCapacity);
                assert_eq!(err.to_string(), "challenge capacity exceeded");
            }
            // Eight sign bytes and no draw byte: the draw check refuses.
            let err = replay_challenge(set, &[0u8; 8]).unwrap_err();
            assert_eq!(err, ChallengeRefusal::Draws);
            assert_eq!(Error::from(err), Error::ChallengeCapacity);

            // Full-capacity all-0xff buffer exhausts the draw stream.
            let full_ff = vec![0xffu8; buf_len];
            let err = replay_challenge(set, &full_ff).unwrap_err();
            assert_eq!(err, ChallengeRefusal::Draws);

            // Exact minimum valid length (8 + tau) succeeds; one byte shorter refuses.
            let mut min_valid = vec![0u8; 8 + tau];
            for (offset, index) in (start..256).enumerate() {
                min_valid[8 + offset] = index as u8;
            }
            assert!(replay_challenge(set, &min_valid).is_ok());
            let err = replay_challenge(set, &min_valid[..8 + tau - 1]).unwrap_err();
            assert_eq!(err, ChallengeRefusal::Draws);

            // Exact block-budget boundary: consuming the last byte succeeds, while
            // one extra rejected 0xff byte runs out at offset == buf_len.
            let mut at_budget = vec![0xffu8; buf_len];
            at_budget[..8].fill(0);
            for (offset, index) in (start..256).enumerate() {
                at_budget[buf_len - tau + offset] = index as u8;
            }
            let (trace, _) = replay_challenge(set, &at_budget).unwrap();
            assert_eq!(trace.draw_ends().last(), Some(&(buf_len as u16)));

            let mut over_budget = vec![0xffu8; buf_len];
            over_budget[..8].fill(0);
            for (offset, index) in (start..255).enumerate() {
                over_budget[buf_len - (tau - 1) + offset] = index as u8;
            }
            let err = replay_challenge(set, &over_budget).unwrap_err();
            assert_eq!(err, ChallengeRefusal::Draws);
        }
        assert_eq!(per_set, [1, 1, 1]);
    }
}
