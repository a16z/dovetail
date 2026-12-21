//! The stored form of an admitted key, for a prover that keeps the
//! expansions of a key set between proofs.
//!
//! Compiled with `prover` only. One stored key is, in this order: the
//! canonical key bytes; one byte per matrix entry, the SHAKE128 blocks that
//! the entry consumed, in row-major order; the 64-byte key hash; the
//! transform-domain matrix in row-major order and then the transform of
//! `t1 * 2^13`, every coefficient as four little-endian bytes. That is
//! 21,872 bytes for ML-DSA-44.
//!
//! [`BoundedVerifyingKey::read_stored`] binds a stored key to key bytes by
//! exact comparison of the bytes and recomputes the key hash used in the
//! statement digest. It checks the block policy and coefficient ranges.
//! The prover trusts the store for the transforms. The verifier never reads it.

use super::{BoundedVerifyingKey, MatrixUsage, MATRIX_BLOCKS_PER_ENTRY};
use crate::{
    hash::H256,
    hoisted::{ExpandedVerifyingKey, KeyTransforms},
    params::{ParameterSet, Q, RING_DEGREE},
};

const HASH_BYTES: usize = dovetail_keccak::SHAKE256_OUTPUT_64_BYTES;
const POLY_BYTES: usize = RING_DEGREE * 4;

/// The transform of `t1 * 2^13` is below this in magnitude.
const VECTOR_BOUND: u32 = 9 * Q;

impl BoundedVerifyingKey {
    /// The length of the stored form of a key of `set`.
    #[must_use]
    pub const fn stored_bytes(set: ParameterSet) -> usize {
        let params = set.params();
        let entries = params.k() * params.l();
        params.public_key_bytes() + entries + HASH_BYTES + (entries + params.k()) * POLY_BYTES
    }

    /// Append the stored form of this key to `out`:
    /// [`Self::stored_bytes`] bytes. `pk` is the canonical bytes that this
    /// key was built from, which the key does not keep: the caller answers
    /// for them, as it does for the store.
    pub fn write_stored(&self, pk: &[u8], out: &mut Vec<u8>) {
        debug_assert_eq!(H256::digest::<HASH_BYTES>(&[pk]), *self.key.tr());
        let (matrix, vector) = self.key.transformed();
        out.reserve(Self::stored_bytes(self.set));
        out.extend_from_slice(pk);
        out.extend_from_slice(self.usage.blocks());
        out.extend_from_slice(self.key.tr());
        for coefficient in matrix.iter().chain(vector).flatten() {
            out.extend_from_slice(&coefficient.to_le_bytes());
        }
    }

    /// The key of `pk` from `stored`, its stored form, or `None` when
    /// `stored` is not the stored form of an admitted key of exactly these
    /// bytes: another length, other key bytes, a block count below the
    /// ordinary budget of an entry, block counts outside the matrix budget, a
    /// matrix coefficient outside `[0, q)` or a vector coefficient of
    /// magnitude `9q` or more.
    ///
    /// The key hash must match `pk`. The coefficients are not derived again. A
    /// stored form written by [`Self::write_stored`] of the key of `pk`
    /// gives the key that [`Self::new`] gives for `pk`.
    #[must_use]
    pub fn read_stored(set: ParameterSet, pk: &[u8], stored: &[u8]) -> Option<Self> {
        let params = set.params();
        if stored.len() != Self::stored_bytes(set) {
            return None;
        }
        let (stored_pk, rest) = stored.split_at(params.public_key_bytes());
        if stored_pk != pk {
            return None;
        }
        let (blocks, rest) = rest.split_at(params.k() * params.l());
        let (hash, coefficients) = rest.split_at(HASH_BYTES);
        // The proof now binds this hash. Derive it from the public statement.
        let tr = H256::digest::<HASH_BYTES>(&[pk]);
        if hash != tr {
            return None;
        }
        // An entry of the matrix consumes the ordinary budget at least.
        if blocks
            .iter()
            .any(|&blocks| usize::from(blocks) < MATRIX_BLOCKS_PER_ENTRY)
        {
            return None;
        }
        let usage = MatrixUsage::new(blocks.iter().map(|&blocks| usize::from(blocks))).ok()?;
        let coefficients = coefficients
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect();
        let transforms = KeyTransforms::from_coefficients(params, coefficients)?;
        let (matrix, vector) = transforms.split();
        let canonical = |c: &i32| (0..Q as i32).contains(c);
        let bounded = |c: &i32| c.unsigned_abs() < VECTOR_BOUND;
        if !matrix.iter().flatten().all(canonical) || !vector.iter().flatten().all(bounded) {
            return None;
        }
        Some(Self {
            set,
            key: ExpandedVerifyingKey::from_transforms(params, tr, transforms),
            usage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Key bytes with no structure, from a xorshift sequence. Every string
    /// of the length of a key decodes.
    fn random_key(set: ParameterSet, state: &mut u64) -> Vec<u8> {
        (0..set.params().public_key_bytes())
            .map(|_| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                *state as u8
            })
            .collect()
    }

    fn stored(key: &BoundedVerifyingKey, pk: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        key.write_stored(pk, &mut bytes);
        bytes
    }

    #[test]
    fn a_stored_key_is_read_back_as_the_expansion_of_its_bytes() {
        assert_eq!(
            BoundedVerifyingKey::stored_bytes(ParameterSet::MlDsa44),
            21_872
        );
        let mut state = 0x243f_6a88_85a3_08d3_u64;
        for set in ParameterSet::ALL {
            for _ in 0..4 {
                let pk = random_key(set, &mut state);
                let Ok(expanded) = BoundedVerifyingKey::new(set, &pk) else {
                    // A key over the matrix budget has no stored form.
                    continue;
                };
                let bytes = stored(&expanded, &pk);
                assert_eq!(bytes.len(), BoundedVerifyingKey::stored_bytes(set));
                let read = BoundedVerifyingKey::read_stored(set, &pk, &bytes).unwrap();
                assert_eq!(read.parameter_set(), set);
                assert_eq!(read.usage(), expanded.usage());
                let (read, expanded) = (read.verifying_key(), expanded.verifying_key());
                assert_eq!(read.tr(), expanded.tr());
                assert_eq!(read.transformed(), expanded.transformed());
            }
        }
    }

    #[test]
    fn a_stored_key_is_refused_for_other_bytes_and_when_it_is_damaged() {
        let set = ParameterSet::MlDsa44;
        let params = set.params();
        let mut state = 0x1319_8a2e_0370_7344_u64;
        let pk = random_key(set, &mut state);
        let bytes = stored(&BoundedVerifyingKey::new(set, &pk).unwrap(), &pk);
        assert!(BoundedVerifyingKey::read_stored(set, &pk, &bytes).is_some());

        // Other key bytes, differing in the last byte alone.
        let mut other = pk.clone();
        *other.last_mut().unwrap() ^= 1;
        assert!(BoundedVerifyingKey::read_stored(set, &other, &bytes).is_none());
        assert!(BoundedVerifyingKey::read_stored(set, &pk[..pk.len() - 1], &bytes).is_none());

        // Another length: one byte short, one byte long, empty.
        assert!(BoundedVerifyingKey::read_stored(set, &pk, &bytes[..bytes.len() - 1]).is_none());
        let mut long = bytes.clone();
        long.push(0);
        assert!(BoundedVerifyingKey::read_stored(set, &pk, &long).is_none());
        assert!(BoundedVerifyingKey::read_stored(set, &pk, &[]).is_none());

        // A block count below the ordinary budget, one above the
        // continuation, and two continuations.
        let blocks = params.public_key_bytes();
        for count in [0, 4] {
            let mut damaged = bytes.clone();
            damaged[blocks] = count;
            assert!(BoundedVerifyingKey::read_stored(set, &pk, &damaged).is_none());
        }
        let mut damaged = bytes.clone();
        damaged[blocks] = 7;
        assert!(BoundedVerifyingKey::read_stored(set, &pk, &damaged).is_none());
        let mut damaged = bytes.clone();
        damaged[blocks] = 6;
        damaged[blocks + 1] = 6;
        assert!(BoundedVerifyingKey::read_stored(set, &pk, &damaged).is_none());

        let mut damaged = bytes.clone();
        damaged[blocks + params.k() * params.l()] ^= 1;
        assert!(BoundedVerifyingKey::read_stored(set, &pk, &damaged).is_none());

        // A matrix coefficient equal to q, and a negative one.
        let matrix = blocks + params.k() * params.l() + HASH_BYTES;
        for value in [Q as i32, -1] {
            let mut damaged = bytes.clone();
            damaged[matrix..matrix + 4].copy_from_slice(&value.to_le_bytes());
            assert!(BoundedVerifyingKey::read_stored(set, &pk, &damaged).is_none());
        }

        // A vector coefficient of magnitude 9q, of either sign and the least
        // 32-bit value.
        let vector = bytes.len() - 4;
        for value in [VECTOR_BOUND as i32, -(VECTOR_BOUND as i32), i32::MIN] {
            let mut damaged = bytes.clone();
            damaged[vector..].copy_from_slice(&value.to_le_bytes());
            assert!(BoundedVerifyingKey::read_stored(set, &pk, &damaged).is_none());
        }
    }
}
