//! Public coefficient and hash operations for aggregation statements.

use crate::params::RING_DEGREE;
use dovetail_keccak::SHAKE256_OUTPUT_64_BYTES;

use crate::{error::Result, hash::H256, packing, ParameterSet, Poly, PolyVec};

/// Decode the canonical public key and return `t1 * 2^13` without expanding A.
pub fn shifted_t1(set: ParameterSet, bytes: &[u8]) -> Result<PolyVec> {
    let (_, mut t1) = packing::pk_decode(set.params(), bytes)?;
    for poly in &mut t1.v {
        poly.shift_left_d();
    }
    Ok(t1)
}

/// Expand a correctly sized public challenge seed into coefficient-domain c.
pub fn challenge(set: ParameterSet, seed: &[u8]) -> Result<Poly> {
    let expected = set.params().c_tilde_bytes;
    if seed.len() != expected {
        return Err(crate::Error::InvalidLength {
            what: "challenge seed",
            expected,
            got: seed.len(),
        });
    }
    Ok(crate::expand::sample_in_ball(set.params(), seed))
}

/// The key hash `tr` of every key, the 64-byte SHAKE256 output of its bytes:
/// one result per key, in the order of the keys. A key of another length
/// than that of `set` is refused as the decoding of a public key refuses
/// it, which is the one refusal of that decoding, and is not hashed. The
/// result of a key is a function of its bytes alone, so a refused key
/// changes nothing in the result of another.
///
/// The keys that are hashed share the lanes of the Keccak kernel, so a
/// batch of several keys leaves fewer lanes idle than the same keys one by
/// one. No key is expanded.
#[must_use]
pub fn key_hashes(
    set: ParameterSet,
    keys: &[&[u8]],
) -> Vec<Result<[u8; SHAKE256_OUTPUT_64_BYTES]>> {
    let params = set.params();
    let decodes = |key: &[u8]| packing::pk_split(params, key).map(|_| ());
    let inputs: Vec<&[u8]> = keys
        .iter()
        .copied()
        .filter(|&key| decodes(key).is_ok())
        .collect();
    let mut hashes = vec![[0; SHAKE256_OUTPUT_64_BYTES]; inputs.len()];
    hash_valid_keys_into(params.public_key_bytes, &inputs, &mut hashes);
    let mut hashes = hashes.into_iter();
    keys.iter()
        .map(|&key| {
            decodes(key)?;
            Ok(hashes.next().expect("a hash for every key that decodes"))
        })
        .collect()
}

/// Write the 64-byte SHAKE256 key hash `tr` of every key directly into `out`.
///
/// Validates every key length in order before hashing, returning the first
/// decoding error without allocating intermediate vectors.
///
/// # Panics
/// Panics if `out.len() != keys.len()`.
pub fn key_hashes_into(
    set: ParameterSet,
    keys: &[&[u8]],
    out: &mut [[u8; SHAKE256_OUTPUT_64_BYTES]],
) -> Result<()> {
    assert_eq!(out.len(), keys.len());
    let params = set.params();
    for &key in keys {
        let _ = packing::pk_split(params, key)?;
    }
    hash_valid_keys_into(params.public_key_bytes, keys, out);
    Ok(())
}

/// Hash pre-validated equal-length public keys (`pk_len` bytes each) to their
/// 64-byte `SHAKE256` key hashes `tr`.
///
/// On little-endian `AArch64` with runtime-detected `SHA3`, pairs two keys at
/// a time through the two-state `SHA3` assembly permutation (rate 136, ten
/// permutations per ML-DSA-44 key). If any key has a length other than
/// `pk_len`, or when `SHA3` is absent, falls back to
/// `dovetail_keccak::shake256_64_batch_into`.
///
/// # Panics
/// Panics if `keys.len() != out.len()`.
pub(crate) fn hash_valid_keys_into(
    pk_len: usize,
    keys: &[&[u8]],
    out: &mut [[u8; SHAKE256_OUTPUT_64_BYTES]],
) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(token) = dovetail_keccak::Sha3Token::detect_unpinned() {
        hash_equal_len_paired_sha3(token, pk_len, keys, out);
        return;
    }
    let _ = pk_len;
    dovetail_keccak::shake256_64_batch_into(keys, out);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
fn pad_shake256_tail(tail: &[u8]) -> [u8; dovetail_keccak::SHAKE256_RATE_BYTES] {
    debug_assert!(tail.len() < dovetail_keccak::SHAKE256_RATE_BYTES);
    let mut block = [0_u8; dovetail_keccak::SHAKE256_RATE_BYTES];
    block[..tail.len()].copy_from_slice(tail);
    block[tail.len()] = dovetail_keccak::SHAKE_SUFFIX;
    block[dovetail_keccak::SHAKE256_RATE_BYTES - 1] |= 0x80;
    block
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn hash_equal_len_paired_sha3(
    token: dovetail_keccak::Sha3Token,
    pk_len: usize,
    keys: &[&[u8]],
    out: &mut [[u8; SHAKE256_OUTPUT_64_BYTES]],
) {
    use dovetail_keccak::SHAKE256_RATE_BYTES;

    assert_eq!(keys.len(), out.len(), "one key hash output per key");
    if !keys.iter().all(|key| key.len() == pk_len) {
        dovetail_keccak::shake256_64_batch_into(keys, out);
        return;
    }
    let full_bytes = (pk_len / SHAKE256_RATE_BYTES) * SHAKE256_RATE_BYTES;

    let (key_pairs, last_keys) = keys.as_chunks::<2>();
    let (out_pairs, last_outputs) = out.as_chunks_mut::<2>();
    for (kp, [first_out, second_out]) in key_pairs.iter().zip(out_pairs) {
        let last0 = pad_shake256_tail(&kp[0][full_bytes..]);
        let last1 = pad_shake256_tail(&kp[1][full_bytes..]);

        token.shake256_pair_blocks_64(
            (&kp[0][..full_bytes], &kp[1][..full_bytes]),
            (&last0, &last1),
            first_out,
            second_out,
        );
    }
    if let ([last_pk], [last_out]) = (last_keys, last_outputs) {
        let last = pad_shake256_tail(&last_pk[full_bytes..]);
        let mut scratch = [0_u8; SHAKE256_OUTPUT_64_BYTES];
        token.shake256_pair_blocks_64(
            (&last_pk[..full_bytes], &last_pk[..full_bytes]),
            (&last, &last),
            last_out,
            &mut scratch,
        );
    }
}

/// Pure-mode message representative; no signature decoding or verification.
/// Public-key bytes are hashed as supplied, without decoding or validation.
pub fn message_representative(
    pk: &[u8],
    message: &[u8],
    ctx: &[u8],
) -> Result<[u8; SHAKE256_OUTPUT_64_BYTES]> {
    let tr: [u8; SHAKE256_OUTPUT_64_BYTES] = H256::digest(&[pk]);
    crate::hash::mu_from_tr(&tr, message, ctx)
}

/// Hash canonical high bits with a message representative. Reject wrong shape
/// and coefficients outside `[0, (q-1)/(2 gamma2))` before encoding.
pub fn w1_challenge(
    set: ParameterSet,
    mu: &[u8; SHAKE256_OUTPUT_64_BYTES],
    coefficients: &[[i32; RING_DEGREE]],
) -> Result<Vec<u8>> {
    let p = set.params();
    let m = p.high_bits_modulus() as i32;
    if coefficients.len() != p.k || coefficients.iter().flatten().any(|x| !(0..m).contains(x)) {
        return Err(crate::Error::NonCanonical("high bits"));
    }
    let w1 = PolyVec {
        v: coefficients.iter().map(|c| Poly { c: *c }).collect(),
    };
    let bytes = packing::w1_encode(p, &w1);
    Ok(crate::hash::challenge_hash(p, mu, &bytes))
}

/// Maximum pure-mode context length, encoded in one byte by FIPS 204.
pub const MAX_CONTEXT_BYTES: usize = u8::MAX as usize;

pub use crate::expand::uniform_residue;
pub use crate::hash::{
    empty_context_representatives_into, message_representatives_into, mu_from_tr,
};

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn key_hashes_into_matches_key_hashes_and_first_error() {
        let len = ParameterSet::MlDsa44.params().public_key_bytes();
        let owned: Vec<Vec<u8>> = (0..29usize)
            .map(|i| vec![(i.wrapping_mul(37) ^ 0x5a) as u8; len])
            .collect();
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let expected: Vec<[u8; SHAKE256_OUTPUT_64_BYTES]> =
            key_hashes(ParameterSet::MlDsa44, &slices)
                .into_iter()
                .collect::<Result<_>>()
                .unwrap();
        let mut actual = vec![[0u8; SHAKE256_OUTPUT_64_BYTES]; slices.len()];
        key_hashes_into(ParameterSet::MlDsa44, &slices, &mut actual).unwrap();
        assert_eq!(actual, expected);

        let mut empty = Vec::new();
        key_hashes_into(ParameterSet::MlDsa44, &[], &mut empty).unwrap();

        let bad_short = vec![0u8; len - 3];
        let bad_long = vec![0u8; len + 5];
        let mixed = [
            slices[0],
            bad_short.as_slice(),
            slices[1],
            bad_long.as_slice(),
        ];
        let expected_err = key_hashes(ParameterSet::MlDsa44, &mixed)
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .unwrap_err();
        let mut out = vec![[0u8; SHAKE256_OUTPUT_64_BYTES]; mixed.len()];
        let actual_err = key_hashes_into(ParameterSet::MlDsa44, &mixed, &mut out).unwrap_err();
        assert_eq!(actual_err, expected_err);
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    pub(crate) fn require_or_skip_sha3(test_name: &str) -> Option<dovetail_keccak::Sha3Token> {
        let token = dovetail_keccak::Sha3Token::detect();
        if token.is_none() {
            assert!(
                std::env::var_os("DOVETAIL_REQUIRE_AARCH64_SHA3").is_none(),
                "DOVETAIL_REQUIRE_AARCH64_SHA3 is set but CPU lacks sha3"
            );
            eprintln!(
                "SKIPPED {test_name}: CPU lacks aarch64 sha3 feature (set DOVETAIL_REQUIRE_AARCH64_SHA3=1 to fail instead of skipping)"
            );
        }
        token
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn paired_sha3_key_hashes_match_portable_and_reference() {
        use sha3_legacy::digest::{ExtendableOutput as _, Update as _, XofReader as _};

        let Some(token) =
            require_or_skip_sha3("paired_sha3_key_hashes_match_portable_and_reference")
        else {
            return;
        };

        let mut rng = 0x517c_c1b7_2722_0a95_u64;
        let mut next_byte = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u8
        };

        // Check all three ML-DSA parameter sets across counts including 0, odd,
        // even, batch boundaries, and thousands of keys for ML-DSA-44.
        for (set, counts) in [
            (
                ParameterSet::MlDsa44,
                &[0_usize, 1, 2, 3, 4, 5, 23, 24, 25, 256, 2_048][..],
            ),
            (ParameterSet::MlDsa65, &[0, 1, 2, 3, 17][..]),
            (ParameterSet::MlDsa87, &[0, 1, 2, 3, 17][..]),
        ] {
            let pk_len = set.params().public_key_bytes();
            let max_n = counts.iter().copied().max().unwrap_or(0);
            let owned: Vec<Vec<u8>> = (0..max_n)
                .map(|_| (0..pk_len).map(|_| next_byte()).collect())
                .collect();
            let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

            for &n in counts {
                let mut paired = vec![[0_u8; SHAKE256_OUTPUT_64_BYTES]; n];
                let mut portable = vec![[0_u8; SHAKE256_OUTPUT_64_BYTES]; n];
                let mut dispatch = vec![[0_u8; SHAKE256_OUTPUT_64_BYTES]; n];
                hash_equal_len_paired_sha3(token, pk_len, &slices[..n], &mut paired);
                dovetail_keccak::shake256_64_batch_into(&slices[..n], &mut portable);
                key_hashes_into(set, &slices[..n], &mut dispatch).expect("valid keys");
                assert_eq!(paired, portable, "{set:?} n={n}: paired vs portable");
                assert_eq!(dispatch, portable, "{set:?} n={n}: dispatch vs portable");
            }

            // Cross-check against independent sha3_legacy::Shake256.
            let sample = max_n.min(16);
            let mut got = vec![[0_u8; SHAKE256_OUTPUT_64_BYTES]; sample];
            hash_equal_len_paired_sha3(token, pk_len, &slices[..sample], &mut got);
            for (idx, (&pk, hash)) in slices[..sample].iter().zip(&got).enumerate() {
                let mut ref_h = sha3_legacy::Shake256::default();
                ref_h.update(pk);
                let mut want = [0_u8; SHAKE256_OUTPUT_64_BYTES];
                ref_h.finalize_xof().read(&mut want);
                assert_eq!(hash, &want, "{set:?} key {idx} vs sha3_legacy");
            }
        }

        // General non-8-byte-aligned lengths including 0, 135 (pad bytes collide
        // in one word), 136 (exact rate boundary), and 137.
        for len in [0_usize, 1, 7, 8, 9, 135, 136, 137, 271, 272, 273] {
            let owned: Vec<Vec<u8>> = (0..5)
                .map(|_| (0..len).map(|_| next_byte()).collect())
                .collect();
            let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
            let mut paired = vec![[0_u8; SHAKE256_OUTPUT_64_BYTES]; 5];
            let mut portable = vec![[0_u8; SHAKE256_OUTPUT_64_BYTES]; 5];
            hash_equal_len_paired_sha3(token, len, &slices, &mut paired);
            dovetail_keccak::shake256_64_batch_into(&slices, &mut portable);
            assert_eq!(paired, portable, "general len={len}");
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn paired_sha3_falls_back_for_unexpected_or_unequal_key_lengths() {
        let Some(token) =
            require_or_skip_sha3("paired_sha3_falls_back_for_unexpected_or_unequal_key_lengths")
        else {
            return;
        };

        let pk_len = ParameterSet::MlDsa44.params().public_key_bytes();
        let exact: Vec<u8> = (0..pk_len)
            .map(|i| (i.wrapping_mul(29) ^ 0x11) as u8)
            .collect();
        let longer: Vec<u8> = (0..pk_len + 17)
            .map(|i| (i.wrapping_mul(31) ^ 0xa5) as u8)
            .collect();
        let shorter: Vec<u8> = (0..pk_len - 17)
            .map(|i| (i.wrapping_mul(37) ^ 0x5c) as u8)
            .collect();

        for (label, batch) in [
            ("single-longer", &[longer.as_slice()][..]),
            (
                "exact-and-longer",
                &[exact.as_slice(), longer.as_slice()][..],
            ),
            ("single-shorter", &[shorter.as_slice()][..]),
            (
                "mixed-lengths",
                &[exact.as_slice(), longer.as_slice(), shorter.as_slice()][..],
            ),
        ] {
            let mut want = vec![[0_u8; SHAKE256_OUTPUT_64_BYTES]; batch.len()];
            dovetail_keccak::shake256_64_batch_into(batch, &mut want);

            let mut got_direct = vec![[0_u8; SHAKE256_OUTPUT_64_BYTES]; batch.len()];
            hash_equal_len_paired_sha3(token, pk_len, batch, &mut got_direct);
            assert_eq!(got_direct, want, "{label}: direct paired path");

            let mut got_dispatch = vec![[0_u8; SHAKE256_OUTPUT_64_BYTES]; batch.len()];
            hash_valid_keys_into(pk_len, batch, &mut got_dispatch);
            assert_eq!(got_dispatch, want, "{label}: dispatch path");
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn paired_sha3_panics_when_output_slice_length_differs_from_keys() {
        let Some(token) =
            require_or_skip_sha3("paired_sha3_panics_when_output_slice_length_differs_from_keys")
        else {
            return;
        };
        let pk_len = ParameterSet::MlDsa44.params().public_key_bytes();
        let k0 = vec![0x11_u8; pk_len];
        let k1 = vec![0x22_u8; pk_len];

        let short_res = std::panic::catch_unwind(|| {
            let mut short_out = [[0_u8; SHAKE256_OUTPUT_64_BYTES]; 1];
            hash_equal_len_paired_sha3(
                token,
                pk_len,
                &[k0.as_slice(), k1.as_slice()],
                &mut short_out,
            );
        });
        assert!(
            short_res.is_err(),
            "paired SHA3 key hash must panic when out.len() < keys.len()"
        );

        let long_res = std::panic::catch_unwind(|| {
            let mut long_out = [[0_u8; SHAKE256_OUTPUT_64_BYTES]; 3];
            hash_equal_len_paired_sha3(
                token,
                pk_len,
                &[k0.as_slice(), k1.as_slice()],
                &mut long_out,
            );
        });
        assert!(
            long_res.is_err(),
            "paired SHA3 key hash must panic when out.len() > keys.len()"
        );
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn paired_sha3_key_hashes_match_portable_after_input_flips() {
        let Some(token) =
            require_or_skip_sha3("paired_sha3_key_hashes_match_portable_after_input_flips")
        else {
            return;
        };

        let pk_len = ParameterSet::MlDsa44.params().public_key_bytes();
        let k0: Vec<u8> = (0..pk_len)
            .map(|i| (i.wrapping_mul(17) ^ 0x33) as u8)
            .collect();
        let k1: Vec<u8> = (0..pk_len)
            .map(|i| (i.wrapping_mul(43) ^ 0xcc) as u8)
            .collect();
        let keys = [k0.as_slice(), k1.as_slice()];

        let mut portable = [[0_u8; SHAKE256_OUTPUT_64_BYTES]; 2];
        dovetail_keccak::shake256_64_batch_into(&keys, &mut portable);

        let mut clean = [[0_u8; SHAKE256_OUTPUT_64_BYTES]; 2];
        hash_equal_len_paired_sha3(token, pk_len, &keys, &mut clean);
        assert_eq!(clean, portable);

        // Inject a pairing fault at the fused call boundary: state 0 gets
        // state 1's padded tail, while its full blocks still come from key 0.
        let full =
            pk_len / dovetail_keccak::SHAKE256_RATE_BYTES * dovetail_keccak::SHAKE256_RATE_BYTES;
        let tail1 = pad_shake256_tail(&k1[full..]);
        let mut crossed0 = [0; SHAKE256_OUTPUT_64_BYTES];
        let mut crossed1 = [0; SHAKE256_OUTPUT_64_BYTES];
        token.shake256_pair_blocks_64(
            (&k0[..full], &k1[..full]),
            (&tail1, &tail1),
            &mut crossed0,
            &mut crossed1,
        );
        assert_ne!(crossed0, portable[0]);
        assert_eq!(crossed1, portable[1]);

        // Corrupt one byte of key 0 (both inside full blocks and in the final tail):
        // key 0 must diverge while key 1 stays equal.
        for pos in [0_usize, 600, pk_len - 1] {
            let mut k0_bad = k0.clone();
            k0_bad[pos] ^= 1;
            let mut bad0 = [[0_u8; SHAKE256_OUTPUT_64_BYTES]; 2];
            let mutated = [k0_bad.as_slice(), k1.as_slice()];
            hash_equal_len_paired_sha3(token, pk_len, &mutated, &mut bad0);
            let mut expected = [[0_u8; SHAKE256_OUTPUT_64_BYTES]; 2];
            dovetail_keccak::shake256_64_batch_into(&mutated, &mut expected);
            assert_eq!(bad0, expected);
            assert_ne!(
                bad0[0], portable[0],
                "corrupted key 0 at byte {pos} must alter key 0 hash"
            );
            assert_eq!(
                bad0[1], portable[1],
                "corrupted key 0 at byte {pos} must not alter key 1 hash"
            );
        }

        // Corrupt one byte of key 1: key 1 must diverge while key 0 stays equal.
        for pos in [0_usize, 600, pk_len - 1] {
            let mut k1_bad = k1.clone();
            k1_bad[pos] ^= 1;
            let mut bad1 = [[0_u8; SHAKE256_OUTPUT_64_BYTES]; 2];
            let mutated = [k0.as_slice(), k1_bad.as_slice()];
            hash_equal_len_paired_sha3(token, pk_len, &mutated, &mut bad1);
            let mut expected = [[0_u8; SHAKE256_OUTPUT_64_BYTES]; 2];
            dovetail_keccak::shake256_64_batch_into(&mutated, &mut expected);
            assert_eq!(bad1, expected);
            assert_eq!(
                bad1[0], portable[0],
                "corrupted key 1 at byte {pos} must not alter key 0 hash"
            );
            assert_ne!(
                bad1[1], portable[1],
                "corrupted key 1 at byte {pos} must alter key 1 hash"
            );
        }
    }
}
