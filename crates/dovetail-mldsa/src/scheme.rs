//! Pure FIPS 204 verification and optional fixture generation.
//!
//! The `signing` feature exists for test and benchmark fixtures. It is not a
//! hardened production signer: no constant-time audit has been performed.
//! Callers own and must erase input seeds, randomness and secret-key buffers.

use crate::error::{Error, Result};
use crate::hoisted::ExpandedVerifyingKey;
use crate::params::ParameterSet;
#[cfg(feature = "signing")]
use crate::params::Params;
use crate::witness::VerifiedSignature;
#[cfg(feature = "signing")]
use crate::{
    expand::{expand_a, expand_mask, expand_s, sample_in_ball},
    hash::H256,
    packing::{pk_encode, sig_encode, sk_decode, sk_encode, w1_encode, SkParts},
};
#[cfg(feature = "signing")]
use zeroize::Zeroizing;

#[cfg(feature = "signing")]
use dovetail_keccak::SHAKE256_OUTPUT_64_BYTES;

pub(crate) fn pure_prefix(ctx: &[u8]) -> Result<[u8; 2]> {
    if ctx.len() > crate::public::MAX_CONTEXT_BYTES {
        return Err(Error::ContextTooLong);
    }
    Ok([0, ctx.len() as u8])
}

/// `ML-DSA.KeyGen_internal(xi)`: deterministic keypair from a 32-byte
/// seed. Returns `(pk_bytes, sk_bytes)`.
#[cfg(feature = "signing")]
#[must_use]
pub fn keygen_internal(set: ParameterSet, xi: &[u8; 32]) -> (Vec<u8>, Zeroizing<Vec<u8>>) {
    let params = set.params();
    // (rho, rho', K) = H(xi || k || l, 128)
    let seed = Zeroizing::new(H256::digest::<128>(&[
        xi,
        &[params.k as u8],
        &[params.l as u8],
    ]));
    let mut rho = [0u8; 32];
    let mut rho_prime = Zeroizing::new([0u8; 64]);
    let mut key = Zeroizing::new([0u8; 32]);
    rho.copy_from_slice(&seed[..32]);
    rho_prime.copy_from_slice(&seed[32..96]);
    key.copy_from_slice(&seed[96..128]);

    let a_hat = expand_a(params, &rho);
    let (s1, s2) = expand_s(params, &rho_prime);

    // t = A*s1 + s2 (plain domain, canonical)
    let mut s1_hat = s1.clone();
    s1_hat.ntt();
    let mut t = a_hat.mul_montgomery(&s1_hat);
    t.reduce();
    t.invntt_tomont();
    t.add_assign(&s2);
    t.reduce();
    t.caddq();

    let (t1, t0) = t.power2round();
    let pk = pk_encode(params, &rho, &t1);
    let tr: [u8; SHAKE256_OUTPUT_64_BYTES] = H256::digest(&[&pk]);
    let sk = sk_encode(params, &rho, &key, &tr, &s1, &s2, &t0);
    (pk, sk)
}

/// `ML-DSA.Sign_internal(sk, M', rnd)`. `m_prime` is passed as parts
/// to avoid concatenating large messages. Deterministic given
/// `(sk, m_prime, rnd)`.
#[cfg(feature = "signing")]
#[doc(hidden)]
pub fn sign_internal(
    set: ParameterSet,
    sk_bytes: &[u8],
    m_prime: &[&[u8]],
    rnd: &[u8; 32],
) -> Result<Vec<u8>> {
    let params = set.params();
    let sk = sk_decode(params, sk_bytes)?;
    let mu: [u8; 64] = H256::new().absorb(&sk.tr).absorb_parts(m_prime).squeeze();
    sign_decoded(params, &sk, &mu, rnd)
}

#[cfg(all(test, feature = "signing"))]
#[derive(Clone, Copy)]
enum SignHook {
    ForceCt0Reject,
    ForceHintOverflow,
    HintCountAtOmega,
}

#[cfg(feature = "signing")]
fn sign_decoded(params: &Params, sk: &SkParts, mu: &[u8; 64], rnd: &[u8; 32]) -> Result<Vec<u8>> {
    sign_loop(
        params,
        sk,
        mu,
        rnd,
        #[cfg(test)]
        None,
    )
}

/// The signing loop over a decoded key and message representative.
#[cfg(feature = "signing")]
fn sign_loop(
    params: &Params,
    sk: &SkParts,
    mu: &[u8; 64],
    rnd: &[u8; 32],
    #[cfg(test)] hook: Option<SignHook>,
) -> Result<Vec<u8>> {
    let a_hat = expand_a(params, &sk.rho);

    let mut s1_hat = sk.s1.clone();
    s1_hat.ntt();
    let mut s2_hat = sk.s2.clone();
    s2_hat.ntt();
    let mut t0_hat = sk.t0.clone();
    t0_hat.ntt();

    let rho_pp = Zeroizing::new(H256::digest::<64>(&[&sk.key, rnd, mu]));

    let gamma1 = params.gamma1 as i32;
    let gamma2 = params.gamma2 as i32;
    let beta = params.beta as i32;

    #[cfg(test)]
    let mut injected = false;
    let mut kappa: u32 = 0;
    loop {
        let nonce = u16::try_from(kappa).map_err(|_| Error::SigningExhausted)?;
        let (y, w) = masked_commitment(params, &a_hat, &rho_pp, nonce)?;
        // The wider counter preserves the last complete u16 nonce group.
        kappa += params.l as u32;

        let (w1, _) = w.decompose(gamma2);
        let mut c_tilde = Zeroizing::new(vec![0; params.c_tilde_bytes]);
        let w1_bytes = Zeroizing::new(w1_encode(params, &w1));
        H256::new()
            .absorb_parts(&[mu, &w1_bytes])
            .finalize()
            .read(&mut c_tilde);
        let mut c_hat = sample_in_ball(params, &c_tilde);
        c_hat.ntt();

        // z = y + c*s1
        let mut cs1 = s1_hat.pointwise_poly_montgomery(&c_hat);
        cs1.reduce();
        cs1.invntt_tomont();
        let mut z = y.clone();
        z.add_assign(&cs1);
        z.reduce();
        if z.exceeds_norm(gamma1 - beta) {
            continue;
        }

        // r0 = LowBits(w - c*s2)
        let mut cs2 = s2_hat.pointwise_poly_montgomery(&c_hat);
        cs2.reduce();
        cs2.invntt_tomont();
        let mut wm = w.clone();
        wm.sub_assign(&cs2);
        wm.reduce();
        wm.caddq();
        let (_, r0) = wm.decompose(gamma2);
        if r0.exceeds_norm(gamma2 - beta) {
            continue;
        }

        // hints for the ct0 perturbation
        let mut ct0 = t0_hat.pointwise_poly_montgomery(&c_hat);
        ct0.reduce();
        ct0.invntt_tomont();
        ct0.reduce();
        #[cfg(test)]
        if matches!(hook, Some(SignHook::ForceCt0Reject)) && !injected {
            ct0.v[0].c[0] = gamma2;
            injected = true;
        }
        if ct0.exceeds_norm(gamma2) {
            continue;
        }
        // r = w - c*s2 + c*t0 (canonical), perturbation z_h = -c*t0
        let mut r = wm.clone();
        r.add_assign(&ct0);
        r.reduce();
        r.caddq();
        let neg_ct0_canonical = ct0.negated_canonical();
        let (h, hint_count) = r.make_hint(gamma2, &neg_ct0_canonical);
        #[cfg(test)]
        let hint_count = if matches!(hook, Some(SignHook::ForceHintOverflow)) && !injected {
            injected = true;
            params.omega as usize + 1
        } else if matches!(hook, Some(SignHook::HintCountAtOmega)) && !injected {
            injected = true;
            params.omega as usize
        } else {
            hint_count
        };
        if hint_count > params.omega as usize {
            continue;
        }

        return Ok(sig_encode(params, &c_tilde, &z, &h));
    }
}

/// Sample the mask and its canonical public-matrix product.
#[cfg(feature = "signing")]
fn masked_commitment(
    params: &Params,
    matrix: &crate::polyvec::Matrix,
    seed: &[u8; 64],
    nonce: u16,
) -> Result<(crate::PolyVec, crate::PolyVec)> {
    let y = expand_mask(params, seed, nonce)?;
    let mut y_hat = y.clone();
    y_hat.ntt();
    let mut w = matrix.mul_montgomery(&y_hat);
    w.reduce();
    w.invntt_tomont();
    w.reduce();
    w.caddq();
    Ok((y, w))
}

/// Generate a pure ML-DSA fixture. `rnd` is the 32-byte hedging value;
/// `[0u8; 32]` selects deterministic fixture generation.
#[cfg(feature = "signing")]
pub fn sign(
    set: ParameterSet,
    sk_bytes: &[u8],
    message: &[u8],
    ctx: &[u8],
    rnd: &[u8; 32],
) -> Result<Vec<u8>> {
    let frame = pure_prefix(ctx)?;
    sign_internal(set, sk_bytes, &[&frame, ctx, message], rnd)
}

/// Verify pure ML-DSA and export the values checked by the predicate.
pub fn verify(
    set: ParameterSet,
    pk: &[u8],
    message: &[u8],
    ctx: &[u8],
    sig: &[u8],
) -> Result<VerifiedSignature> {
    ExpandedVerifyingKey::new(set, pk)?.verify(message, ctx, sig)
}

#[cfg(all(test, feature = "signing"))]
mod tests {
    use super::*;

    #[test]
    fn mask_nonce_is_checked_before_sampling() {
        for set in ParameterSet::ALL {
            assert!(matches!(
                expand_mask(set.params(), &[0; 64], u16::MAX),
                Err(Error::SigningExhausted)
            ));
        }
    }

    #[test]
    fn forced_ct0_and_hint_rejections_retry_before_returning() {
        for set in ParameterSet::ALL {
            let p = set.params();
            let (pk, sk) = keygen_internal(set, &[53; 32]);
            let key = ExpandedVerifyingKey::new(set, &pk).unwrap();
            let mu = key.message_representative(b"rejections", b"").unwrap();
            let parts = sk_decode(p, &sk).unwrap();
            let ordinary = sign_decoded(p, &parts, &mu, &[0; 32]).unwrap();
            for hook in [SignHook::ForceCt0Reject, SignHook::ForceHintOverflow] {
                let retried = sign_loop(p, &parts, &mu, &[0; 32], Some(hook)).unwrap();
                assert_ne!(
                    ordinary, retried,
                    "forced rejection must advance the mask nonce"
                );
                assert!(key.verify_with_mu(&mu, &retried).is_ok());
            }
        }
    }

    #[test]
    fn signing_hint_budget_includes_equality() {
        for set in ParameterSet::ALL {
            let p = set.params();
            let (pk, sk) = keygen_internal(set, &[73; 32]);
            let key = ExpandedVerifyingKey::new(set, &pk).unwrap();
            let mu = key.message_representative(b"hint count", b"").unwrap();
            let parts = sk_decode(p, &sk).unwrap();
            let ordinary = sign_decoded(p, &parts, &mu, &[0; 32]).unwrap();
            // Inject the exact boundary into the policy check, keeping its valid
            // signature unchanged; >= must reject and advance the nonce.
            assert_eq!(
                sign_loop(p, &parts, &mu, &[0; 32], Some(SignHook::HintCountAtOmega)).unwrap(),
                ordinary
            );
        }
    }
}
