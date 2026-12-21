//! Read-only verified values for the Dovetail relation.
//!
//! The only way to obtain decoded,
//! verified arithmetic values is to run native verification. The
//! constructor is `pub(crate)`; fields are read-only.

use crate::poly::Poly;
use crate::polyvec::PolyVec;

/// The values a successful verification establishes, kept instead of
/// discarded. These are exactly the hidden witnesses the ML-DSA
/// aggregation relation consumes (`z`, hints, challenge, `w1'`,
/// `w_approx`), plus the private `c_tilde` binding them.
///
/// `Debug` prints shape only; witness values never leak through it.
pub struct VerifiedSignature {
    c_tilde: Vec<u8>,
    z: PolyVec,
    hints: PolyVec,
    challenge: Poly,
    challenge_ntt: Poly,
    w1_prime: PolyVec,
    w_approx: PolyVec,
}

impl core::fmt::Debug for VerifiedSignature {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VerifiedSignature")
            .field("c_tilde_bytes", &self.c_tilde.len())
            .field("l", &self.z.len())
            .field("k", &self.hints.len())
            .finish_non_exhaustive()
    }
}

impl VerifiedSignature {
    #[allow(clippy::large_types_passed_by_value)] // constructor consumes, one call site
    pub(crate) fn new(
        c_tilde: Vec<u8>,
        z: PolyVec,
        hints: PolyVec,
        challenge: Poly,
        challenge_ntt: Poly,
        w1_prime: PolyVec,
        w_approx: PolyVec,
    ) -> Self {
        VerifiedSignature {
            c_tilde,
            z,
            hints,
            challenge,
            challenge_ntt,
            w1_prime,
            w_approx,
        }
    }

    /// Challenge seed `c_tilde` from the signature.
    #[must_use]
    pub fn c_tilde(&self) -> &[u8] {
        &self.c_tilde
    }

    /// The challenge polynomial `c = SampleInBall(c_tilde)`, coefficient
    /// domain with coefficients in `{-1, 0, 1}`: the polynomial whose
    /// transform verification multiplied by `t1 * 2^d`.
    #[must_use]
    pub fn challenge(&self) -> &Poly {
        &self.challenge
    }

    /// Response vector `z`, centered coefficients,
    /// `||z||_inf < gamma1 - beta` (verified).
    #[must_use]
    pub fn z(&self) -> &PolyVec {
        &self.z
    }

    /// Hint vector, 0/1 coefficients, canonical (verified).
    #[must_use]
    pub fn hints(&self) -> &PolyVec {
        &self.hints
    }

    /// The challenge polynomial `c = SampleInBall(c_tilde)`, NTT domain with canonical coefficients in `[0, q)`.
    #[must_use]
    pub fn challenge_ntt(&self) -> &Poly {
        &self.challenge_ntt
    }

    /// `w1' = UseHint(h, w_approx)`, the recovered commitment high bits
    /// whose encoding hashed to `c_tilde` (verified).
    #[must_use]
    pub fn w1_prime(&self) -> &PolyVec {
        &self.w1_prime
    }

    /// `w_approx = A*z - c*t1*2^d`, canonical coefficients.
    #[must_use]
    pub fn w_approx(&self) -> &PolyVec {
        &self.w_approx
    }
}
