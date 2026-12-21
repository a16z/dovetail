//! Cached public-key preprocessing for repeated ML-DSA verification.
//! Coefficient storage is 20/36/64 KiB for ML-DSA-44/65/87, in one
//! allocation. The public-key bytes are not kept.

use crate::error::{Error, Result};
use crate::expand::{expand_matrix, sample_in_ball};
use crate::hash::H256;
use crate::ntt;
use crate::packing::{pk_split, sig_decode, unpack_t1, w1_encode, PackedT1Polynomial};
use crate::params::{Params, RING_DEGREE};
use crate::poly::{shift_left_d, Coefficients};
use crate::polyvec::{mul_montgomery, pointwise_poly_montgomery, PolyVec};
use crate::witness::VerifiedSignature;
use dovetail_keccak::SHAKE256_OUTPUT_64_BYTES;

/// The transform-domain values of one key in one allocation: the `k * l`
/// entries of the matrix in row-major order, then the `k` polynomials of
/// the transform of `t1 * 2^13`.
pub(crate) struct KeyTransforms {
    /// `RING_DEGREE` coefficients for every polynomial.
    coefficients: Box<[i32]>,
    /// The entries of the matrix.
    cells: usize,
}

impl KeyTransforms {
    /// The values of a key of `params` with every coefficient zero.
    pub(crate) fn zeroed(params: &Params) -> Self {
        let cells = params.k * params.l;
        KeyTransforms {
            coefficients: vec![0; (cells + params.k) * RING_DEGREE].into_boxed_slice(),
            cells,
        }
    }

    /// Decode a canonical public key: its matrix seed, and the values of
    /// the key with the transform of `t1 * 2^13` in place and every entry of
    /// the matrix zero, to be written by the expansion of the seed.
    pub(crate) fn decode(params: &Params, pk_bytes: &[u8]) -> Result<([u8; 32], Self)> {
        let (rho, packed) = pk_split(params, pk_bytes)?;
        let mut transforms = Self::zeroed(params);
        transforms.write_vector(packed);
        Ok((rho, transforms))
    }

    /// [`Self::decode`] into these values, which were made for `params`:
    /// the matrix seed of the key, with the transform of its `t1 * 2^13` in
    /// place of the vector that was here. The entries of the matrix are not
    /// touched: they stay those of the key before until the expansion of the
    /// seed writes them. A key that does not decode changes nothing.
    pub(crate) fn decode_into(&mut self, params: &Params, pk_bytes: &[u8]) -> Result<[u8; 32]> {
        debug_assert_eq!(self.cells, params.k * params.l);
        let (rho, packed) = pk_split(params, pk_bytes)?;
        self.write_vector(packed);
        Ok(rho)
    }

    /// Write the transform of `t1 * 2^13` from the packed polynomials of
    /// `t1`, one for every polynomial of the vector: every coefficient of
    /// the vector is written.
    fn write_vector(&mut self, packed: &[PackedT1Polynomial]) {
        let (_, vector) = self.split_mut();
        debug_assert_eq!(vector.len(), packed.len());
        for (poly, packed) in vector.iter_mut().zip(packed) {
            unpack_t1(packed, poly);
            shift_left_d(poly);
            ntt::ntt(poly);
        }
    }

    /// The values of a key of `params` from all their coefficients in the
    /// order of the type, or `None` when their count is not that of a key
    /// of `params`.
    #[cfg(feature = "prover")]
    pub(crate) fn from_coefficients(params: &Params, coefficients: Box<[i32]>) -> Option<Self> {
        let cells = params.k * params.l;
        if coefficients.len() != (cells + params.k) * RING_DEGREE {
            return None;
        }
        Some(KeyTransforms {
            coefficients,
            cells,
        })
    }

    /// The entries of the matrix in row-major order, and the polynomials of
    /// the transform of `t1 * 2^13`.
    pub(crate) fn split(&self) -> (&[Coefficients], &[Coefficients]) {
        // The length is a whole number of polynomials.
        let (polys, _) = self.coefficients.as_chunks::<RING_DEGREE>();
        polys.split_at(self.cells)
    }

    /// [`Self::split`], to write the values.
    pub(crate) fn split_mut(&mut self) -> (&mut [Coefficients], &mut [Coefficients]) {
        let (polys, _) = self.coefficients.as_chunks_mut::<RING_DEGREE>();
        polys.split_at_mut(self.cells)
    }
}

/// The transform-domain values of one key, borrowed from what holds them:
/// an [`ExpandedVerifyingKey`], which keeps them for its key, or a
/// [`KeyScratch`](crate::bounded::KeyScratch), which holds those of one key
/// at a time. The arithmetic crate borrows these values to compute
/// the weights of the module congruence.
#[derive(Clone, Copy)]
pub struct TransformedKey<'a> {
    params: &'static Params,
    transforms: &'a KeyTransforms,
}

impl core::fmt::Debug for TransformedKey<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TransformedKey")
            .field("set", &self.params.parameter_set())
            .finish_non_exhaustive()
    }
}

impl<'a> TransformedKey<'a> {
    /// The values `transforms` of a key of `params`. The caller answers for
    /// them: they hold the expansion of the seed of the key and the
    /// transform of its `t1 * 2^13`.
    pub(crate) fn new(params: &'static Params, transforms: &'a KeyTransforms) -> Self {
        TransformedKey { params, transforms }
    }

    /// Parameter set.
    #[must_use]
    pub fn params(&self) -> &'static Params {
        self.params
    }

    /// The transform-domain matrix, its entries in row-major order, and the
    /// transform of `t1 * 2^13`. The matrix entries are canonical; the
    /// vector's are below `9q` in magnitude.
    #[must_use]
    pub fn transformed(&self) -> (&'a [Coefficients], &'a [Coefficients]) {
        self.transforms.split()
    }
}

/// A verifying key with all public preprocessing done once.
pub struct ExpandedVerifyingKey {
    params: &'static Params,
    tr: [u8; SHAKE256_OUTPUT_64_BYTES],
    transforms: KeyTransforms,
}

impl core::fmt::Debug for ExpandedVerifyingKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExpandedVerifyingKey")
            .field("set", &self.params.parameter_set())
            .finish_non_exhaustive()
    }
}

impl ExpandedVerifyingKey {
    /// Build from canonical public key bytes. The expanded key is
    /// bound to exactly these bytes (`tr` is recomputed here, never
    /// caller-supplied) and keeps no copy of them.
    pub fn new(set: crate::ParameterSet, pk_bytes: &[u8]) -> Result<Self> {
        let params = set.params();
        let (rho, mut transforms) = KeyTransforms::decode(params, pk_bytes)?;
        let (matrix, _) = transforms.split_mut();
        let mut entries: Vec<_> = matrix.iter_mut().collect();
        expand_matrix(params, &rho, &mut entries);
        let tr = H256::digest(&[pk_bytes]);
        Ok(Self::from_transforms(params, tr, transforms))
    }

    /// The key of some public key bytes from its hash and its
    /// transform-domain values, which are taken as given: `tr` is the
    /// 64-byte SHAKE256 output of the bytes, and `transforms` holds the
    /// expansion of the seed of the key and the transform of its
    /// `t1 * 2^13`. The caller answers for both.
    pub(crate) fn from_transforms(
        params: &'static Params,
        tr: [u8; SHAKE256_OUTPUT_64_BYTES],
        transforms: KeyTransforms,
    ) -> Self {
        ExpandedVerifyingKey {
            params,
            tr,
            transforms,
        }
    }

    /// Coefficient-domain A with centered representatives, derived from the
    /// cached NTT expansion. This does not repeat matrix sampling.
    #[must_use]
    pub fn coefficient_matrix(&self) -> Vec<Vec<crate::Poly>> {
        let (matrix, _) = self.transformed();
        matrix
            .chunks_exact(self.params.l)
            .map(|row| row.iter().map(crate::Poly::coefficient_poly).collect())
            .collect()
    }

    /// The cached transform-domain matrix, its entries in row-major order,
    /// and the cached transform of `t1 * 2^13`. The matrix entries are
    /// canonical; the vector's are below `9q` in magnitude.
    pub(crate) fn transformed(&self) -> (&[Coefficients], &[Coefficients]) {
        self.transforms.split()
    }

    /// The cached transform-domain values of this key, for a reader that
    /// takes them from a kept key and from a reused buffer alike.
    #[must_use]
    pub fn transformed_key(&self) -> TransformedKey<'_> {
        TransformedKey::new(self.params, &self.transforms)
    }

    /// Coefficient-domain `t1 * 2^13`, recovered from cached preprocessing.
    /// Returns canonical coefficients without decoding the key again.
    #[must_use]
    pub fn shifted_t1(&self) -> PolyVec {
        let (_, vector) = self.transformed();
        PolyVec {
            v: vector
                .iter()
                .map(|p| {
                    let mut p = crate::Poly::coefficient_poly(p);
                    p.caddq();
                    p
                })
                .collect(),
        }
    }

    /// Hash of the canonical public key, binding prepared records to this key.
    #[must_use]
    pub fn tr(&self) -> &[u8; SHAKE256_OUTPUT_64_BYTES] {
        &self.tr
    }

    /// Parameter set.
    #[must_use]
    pub fn params(&self) -> &'static Params {
        self.params
    }

    /// `mu = H(tr || M')` for a pure-mode message under this key.
    /// Public-data-only: this is the hoistable part of verification.
    pub fn message_representative(&self, message: &[u8], ctx: &[u8]) -> Result<[u8; 64]> {
        crate::hash::mu_from_tr(&self.tr, message, ctx)
    }

    /// Verify a pure-mode signature using the cached expansion.
    pub fn verify(
        &self,
        message: &[u8],
        ctx: &[u8],
        sig_bytes: &[u8],
    ) -> Result<VerifiedSignature> {
        let mu = self.message_representative(message, ctx)?;
        self.verify_with_mu(&mu, sig_bytes)
    }

    /// Verify against a precomputed message representative. The caller must
    /// bind `mu` to the intended key, framing, context and message.
    pub fn verify_with_mu(&self, mu: &[u8; 64], sig_bytes: &[u8]) -> Result<VerifiedSignature> {
        let sig = sig_decode(self.params, sig_bytes)?;
        let c = sample_in_ball(self.params, &sig.c_tilde);
        self.verify_core(sig, c, |bytes| {
            (crate::hash::challenge_hash(self.params, mu, bytes), ())
        })
        .map(|(verified, _, ())| verified)
    }

    pub(crate) fn verify_core<T>(
        &self,
        sig: crate::packing::SigParts,
        c: crate::Poly,
        hash: impl FnOnce(&[u8]) -> (Vec<u8>, T),
    ) -> Result<(VerifiedSignature, Vec<u8>, T)> {
        let params = self.params;

        let gamma1 = params.gamma1 as i32;
        let gamma2 = params.gamma2 as i32;
        let beta = params.beta as i32;

        if sig.z.exceeds_norm(gamma1 - beta) {
            return Err(Error::VerificationFailed);
        }

        let mut c_hat = c.clone();
        c_hat.ntt();

        let mut z_hat = sig.z.clone();
        z_hat.ntt();
        let (matrix, t1_shifted_hat) = self.transformed();
        let mut az = mul_montgomery(matrix, &z_hat);
        let ct1 = pointwise_poly_montgomery(t1_shifted_hat.iter(), &c_hat);
        az.sub_assign(&ct1);
        az.reduce();
        az.invntt_tomont();
        az.reduce();
        az.caddq();

        let w1_prime = az.use_hint(gamma2, &sig.h);
        let w1_bytes = w1_encode(params, &w1_prime);
        let (check, trace) = hash(&w1_bytes);
        if check != sig.c_tilde {
            return Err(Error::VerificationFailed);
        }
        c_hat.reduce();
        c_hat.caddq();
        Ok((
            VerifiedSignature::new(sig.c_tilde, sig.z, sig.h, c, c_hat, w1_prime, az),
            w1_bytes,
            trace,
        ))
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::{
        packing::{pk_encode, sig_encode},
        polyvec::PolyVec,
        ParameterSet,
    };

    /// The public key bytes of every [`direct_signature`] of `set`.
    pub(crate) fn direct_public_key(set: ParameterSet) -> Vec<u8> {
        let p = set.params();
        pk_encode(p, &[79; 32], &PolyVec::zero(p.k))
    }

    // t1 = 0 makes A*z independent of the challenge, so arbitrary responses
    // and hints can be hashed consistently without solving a fixed point.
    pub(crate) fn direct_signature(
        set: ParameterSet,
        message: &[u8],
        ctx: &[u8],
        z: &PolyVec,
        hints: &PolyVec,
    ) -> (ExpandedVerifyingKey, [u8; 64], Vec<u8>) {
        let p = set.params();
        let key = ExpandedVerifyingKey::new(set, &direct_public_key(set)).unwrap();
        let mu = key.message_representative(message, ctx).unwrap();
        let mut z_hat = z.clone();
        z_hat.ntt();
        let mut az = mul_montgomery(key.transformed().0, &z_hat);
        az.reduce();
        az.invntt_tomont();
        az.reduce();
        az.caddq();
        let w1 = az.use_hint(p.gamma2 as i32, hints);
        let mut challenge = vec![0; p.c_tilde_bytes];
        H256::new()
            .absorb(&mu)
            .absorb(&w1_encode(p, &w1))
            .finalize()
            .read(&mut challenge);
        let sig = sig_encode(p, &challenge, z, hints);
        (key, mu, sig)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{direct_public_key, direct_signature};
    use super::*;
    use crate::ParameterSet;

    fn signature(set: ParameterSet, hints: &PolyVec) -> (ExpandedVerifyingKey, [u8; 64], Vec<u8>) {
        direct_signature(
            set,
            b"hint policy",
            b"",
            &PolyVec::zero(set.params().l),
            hints,
        )
    }

    #[test]
    fn strict_response_boundary_and_just_below() {
        for set in ParameterSet::ALL {
            let p = set.params();
            let pk = direct_public_key(set);
            for magnitude in [p.gamma1 - p.beta - 1, p.gamma1 - p.beta, p.gamma1 - 1] {
                for sign in [-1, 1] {
                    let mut z = PolyVec::zero(p.l);
                    z.v[0].c[0] = sign * magnitude as i32;
                    let (key, mu, sig) =
                        direct_signature(set, b"bound", b"", &z, &PolyVec::zero(p.k));
                    let accept = magnitude < p.gamma1 - p.beta;
                    assert_eq!(key.verify_with_mu(&mu, &sig).is_ok(), accept);
                    assert_eq!(
                        crate::scheme::verify(set, &pk, b"bound", b"", &sig).is_ok(),
                        accept
                    );
                    assert_eq!(
                        crate::bounded::BoundedVerifyingKey::new(set, &pk)
                            .unwrap()
                            .prepare(b"bound", &sig)
                            .is_ok(),
                        accept
                    );
                }
            }
        }
    }

    #[test]
    fn challenge_comparison_rejects_another_representative() {
        for set in ParameterSet::ALL {
            let (key, mut mu, sig) = signature(set, &PolyVec::zero(set.params().k));
            assert!(key.verify_with_mu(&mu, &sig).is_ok());
            mu[0] ^= 1;
            assert!(matches!(
                key.verify_with_mu(&mu, &sig),
                Err(Error::VerificationFailed)
            ));
        }
    }

    #[test]
    fn verified_challenge_is_the_coefficient_form_of_its_transform() {
        for set in ParameterSet::ALL {
            let (key, mu, sig) = signature(set, &PolyVec::zero(set.params().k));
            let verified = key.verify_with_mu(&mu, &sig).unwrap();
            let challenge = verified.challenge();
            let nonzero = challenge.coeffs().iter().filter(|&&c| c != 0).count();
            assert_eq!(nonzero, set.params().tau as usize);
            assert_eq!(
                *challenge,
                crate::Poly::coefficient_poly(verified.challenge_ntt().coeffs())
            );
        }
    }

    #[test]
    fn hint_order_is_the_only_changed_condition() {
        for set in ParameterSet::ALL {
            let p = set.params();
            let mut h = PolyVec::zero(p.k);
            h.v[0].c[1] = 1;
            h.v[0].c[3] = 1;
            let (key, mu, mut sig) = signature(set, &h);
            assert!(key.verify_with_mu(&mu, &sig).is_ok());
            let start = p.signature_bytes - p.omega as usize - p.k;
            sig.swap(start, start + 1);
            assert_eq!(
                key.verify_with_mu(&mu, &sig).unwrap_err(),
                Error::NonCanonical("hint positions not increasing")
            );
        }
    }

    #[test]
    fn hint_count_limit_is_the_only_failed_check() {
        for set in ParameterSet::ALL {
            let p = set.params();
            let omega = p.omega as usize;
            let first = omega.div_ceil(2);
            let last = omega - first;
            let mut h = PolyVec::zero(p.k);
            h.v[0].c[..first].fill(1);
            h.v[p.k - 1].c[..last].fill(1);
            let (key, mu, valid) = signature(set, &h);
            assert!(key.verify_with_mu(&mu, &valid).is_ok());
            h.v[p.k - 1].c[first] = 1;
            // The extra position overlaps the first cumulative count byte.
            // Its value is exactly `first`, so all positions are increasing,
            // all counts are monotone, and the hash binds these omega+1 hints.
            let (key, mu, over_budget) = signature(set, &h);
            assert_eq!(
                key.verify_with_mu(&mu, &over_budget).unwrap_err(),
                Error::NonCanonical("hint counts")
            );
        }
    }

    #[test]
    fn decreasing_count_preserves_all_decoded_hints() {
        for set in ParameterSet::ALL {
            let p = set.params();
            let mut h = PolyVec::zero(p.k);
            h.v[0].c[0] = 1;
            let (key, mu, mut sig) = signature(set, &h);
            assert!(key.verify_with_mu(&mu, &sig).is_ok());
            // Row 1 is empty. A parser without monotonicity skips it even
            // when its count decreases, then resumes at the original index.
            sig[p.signature_bytes - p.k + 1] = 0;
            assert_eq!(
                key.verify_with_mu(&mu, &sig).unwrap_err(),
                Error::NonCanonical("hint counts")
            );
        }
    }
}
