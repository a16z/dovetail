//! Ring elements: arithmetic, transforms, sampling kernels.

#[cfg(test)]
use crate::hash::G128Reader;
use crate::hash::H256Reader;
use crate::ntt;
#[cfg(test)]
use crate::params::Q;
use crate::params::RING_DEGREE;
use crate::reduce::{caddq, montgomery_reduce, reduce32};
use crate::rounding;

/// One element of `Z_q[X]/(X^256 + 1)`, coefficients in `i32`.
/// Domain (plain vs NTT, canonical vs lazy) is tracked by usage, as in
/// every production implementation; functions document their contracts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Poly {
    pub(crate) c: [i32; RING_DEGREE],
}

/// The coefficients of one polynomial, for values that are kept outside a
/// [`Poly`].
pub type Coefficients = [i32; RING_DEGREE];

/// Multiply the decoded coefficients of `t1` by `2^D` in place.
pub fn shift_left_d(coefficients: &mut Coefficients) {
    for c in coefficients {
        *c <<= crate::params::D_DROPPED_BITS;
    }
}

impl Default for Poly {
    fn default() -> Self {
        Poly {
            c: [0; RING_DEGREE],
        }
    }
}

impl Poly {
    /// Convert the NTT coefficients `transform` to the polynomial with
    /// centered representatives in `[-(q-1)/2, (q-1)/2]`.
    pub(crate) fn coefficient_poly(transform: &Coefficients) -> Self {
        let mut out = Poly { c: *transform };
        out.reduce();
        out.invntt_tomont();
        for x in &mut out.c {
            *x = reduce32(montgomery_reduce(i64::from(*x)));
        }
        out
    }

    pub(crate) fn reduce(&mut self) {
        for c in &mut self.c {
            *c = reduce32(*c);
        }
    }

    /// Make all coefficients canonical `[0, q)`; requires `|c| < q`
    /// after a prior `reduce()`.
    pub(crate) fn caddq(&mut self) {
        for c in &mut self.c {
            *c = caddq(*c);
        }
    }

    pub(crate) fn add_assign(&mut self, rhs: &Poly) {
        for (a, b) in self.c.iter_mut().zip(rhs.c.iter()) {
            *a += *b;
        }
    }

    pub(crate) fn sub_assign(&mut self, rhs: &Poly) {
        for (a, b) in self.c.iter_mut().zip(rhs.c.iter()) {
            *a -= *b;
        }
    }

    pub(crate) fn ntt(&mut self) {
        ntt::ntt(&mut self.c);
    }

    pub(crate) fn invntt_tomont(&mut self) {
        ntt::invntt_tomont(&mut self.c);
    }

    /// `a * b * R^{-1}` pointwise (NTT domain), of the coefficients of two
    /// polynomials.
    pub(crate) fn pointwise_montgomery(a: &Coefficients, b: &Coefficients) -> Poly {
        let mut r = Poly::default();
        ntt::add_products(&mut r.c, a, b);
        r
    }

    /// Multiply every coefficient by `2^d` (for `t1 * 2^d`); inputs
    /// small enough that no reduction is needed (`t1 < 2^10`).
    pub(crate) fn shift_left_d(&mut self) {
        shift_left_d(&mut self.c);
    }

    /// Branch-free infinity-norm check: true iff some centered
    /// coefficient satisfies `|c| >= bound`. Coefficients must already
    /// be centered representatives (`|c| < q`), which is how all
    /// checked vectors (z, r0, ct0) are produced.
    pub(crate) fn exceeds_norm(&self, bound: i32) -> bool {
        let mut acc = 0i32;
        for &a in &self.c {
            // |a| without branches: a >= 0 ? a : -a
            let mask = a >> 31;
            let abs = (a ^ mask) - mask;
            // (bound - 1 - abs) < 0 iff abs >= bound
            acc |= (bound - 1 - abs) >> 31;
        }
        acc != 0
    }

    // ---- rounding, vectorized over coefficients ----

    #[cfg(feature = "signing")]
    pub(crate) fn power2round(&self) -> (Poly, Poly) {
        let (mut p1, mut p0) = (Poly::default(), Poly::default());
        for i in 0..RING_DEGREE {
            let (r1, r0) = rounding::power2round(self.c[i]);
            p1.c[i] = r1;
            p0.c[i] = r0;
        }
        (p1, p0)
    }

    #[cfg(feature = "signing")]
    pub(crate) fn decompose(&self, gamma2: i32) -> (Poly, Poly) {
        if gamma2 == rounding::GAMMA2_32 {
            self.decompose_inner::<{ rounding::GAMMA2_32 }>()
        } else {
            self.decompose_inner::<{ rounding::GAMMA2_88 }>()
        }
    }

    #[cfg(feature = "signing")]
    fn decompose_inner<const G2: i32>(&self) -> (Poly, Poly) {
        let (mut p1, mut p0) = (Poly::default(), Poly::default());
        for i in 0..RING_DEGREE {
            let (r1, r0) = rounding::decompose_const::<G2>(self.c[i]);
            p1.c[i] = r1;
            p0.c[i] = r0;
        }
        (p1, p0)
    }

    /// Hints for the perturbation `z` (given as canonical
    /// representatives) applied to `self` (canonical). Returns the hint
    /// poly (0/1 coefficients) and the number of set hints.
    #[cfg(feature = "signing")]
    pub(crate) fn make_hint(&self, gamma2: i32, z: &Poly) -> (Poly, usize) {
        if gamma2 == rounding::GAMMA2_32 {
            self.make_hint_inner::<{ rounding::GAMMA2_32 }>(z)
        } else {
            self.make_hint_inner::<{ rounding::GAMMA2_88 }>(z)
        }
    }

    #[cfg(feature = "signing")]
    fn make_hint_inner<const G2: i32>(&self, z: &Poly) -> (Poly, usize) {
        let mut h = Poly::default();
        let mut n = 0usize;
        for i in 0..RING_DEGREE {
            h.c[i] = rounding::make_hint_const::<G2>(z.c[i], self.c[i]);
            n += h.c[i] as usize;
        }
        (h, n)
    }

    #[must_use]
    pub(crate) fn use_hint(&self, gamma2: i32, h: &Poly) -> Poly {
        if gamma2 == rounding::GAMMA2_32 {
            self.use_hint_inner::<{ rounding::GAMMA2_32 }>(h)
        } else {
            self.use_hint_inner::<{ rounding::GAMMA2_88 }>(h)
        }
    }

    fn use_hint_inner<const G2: i32>(&self, h: &Poly) -> Poly {
        let mut r = Poly::default();
        for i in 0..RING_DEGREE {
            r.c[i] = rounding::use_hint_const::<G2>(h.c[i], self.c[i]);
        }
        r
    }

    // ---- sampling kernels ----

    /// Rejection-sample uniform NTT-domain coefficients from SHAKE128
    /// (`RejNTTPoly`): 3 bytes -> 23 bits, accept `< q`.
    #[cfg(test)]
    pub(crate) fn rej_ntt(xof: &mut G128Reader) -> Poly {
        let mut p = Poly::default();
        let mut i = 0usize;
        let mut buf = [0u8; 168]; // one SHAKE128 rate block per refill
        loop {
            xof.read(&mut buf[..]);
            for chunk in buf.as_chunks::<3>().0 {
                if i == RING_DEGREE {
                    return p;
                }
                let v = u32::from(chunk[0])
                    | (u32::from(chunk[1]) << 8)
                    | (u32::from(chunk[2] & 0x7f) << 16);
                if v < Q {
                    p.c[i] = v as i32;
                    i += 1;
                }
            }
            if i == RING_DEGREE {
                return p;
            }
        }
    }

    /// Rejection-sample coefficients in `[-eta, eta]` from SHAKE256
    /// half-bytes (`RejBoundedPoly`).
    #[cfg(feature = "signing")]
    pub(crate) fn rej_eta(eta: u32, xof: &mut H256Reader) -> Poly {
        let mut p = Poly::default();
        let mut i = 0usize;
        let mut buf = zeroize::Zeroizing::new([0u8; 136]); // one SHAKE256 rate block per refill
        loop {
            xof.read(&mut buf[..]);
            for &byte in buf.iter() {
                for half in [byte & 0x0f, byte >> 4] {
                    if i == RING_DEGREE {
                        return p;
                    }
                    match eta {
                        2 => {
                            if half < 15 {
                                p.c[i] = 2 - i32::from(half % 5);
                                i += 1;
                            }
                        }
                        4 => {
                            if half < 9 {
                                p.c[i] = 4 - i32::from(half);
                                i += 1;
                            }
                        }
                        _ => unreachable!("eta is 2 or 4"),
                    }
                }
            }
            if i == RING_DEGREE {
                return p;
            }
        }
    }

    /// Unpack one mask polynomial with coefficients in
    /// `[-gamma1 + 1, gamma1]` from `32 * (1 + log2(gamma1))` bytes.
    #[cfg(feature = "signing")]
    pub(crate) fn unpack_gamma1(params: &crate::Params, bytes: &[u8]) -> Poly {
        let gamma1 = params.gamma1 as i32;
        let bits = params.z_bits() as usize;
        debug_assert_eq!(bytes.len(), RING_DEGREE * bits / 8);
        let mut p = Poly::default();
        let mut acc = 0u64;
        let mut nbits = 0usize;
        let mut idx = 0usize;
        let mask = (1u64 << bits) - 1;
        for &b in bytes {
            acc |= u64::from(b) << nbits;
            nbits += 8;
            while nbits >= bits && idx < RING_DEGREE {
                let v = (acc & mask) as i64;
                acc >>= bits;
                nbits -= bits;
                p.c[idx] = (i64::from(gamma1) - v) as i32;
                idx += 1;
            }
        }
        debug_assert_eq!(idx, RING_DEGREE);
        p
    }

    /// `SampleInBall`: tau coefficients of +-1 from a SHAKE256 stream
    /// seeded with `c_tilde`. Returns the challenge polynomial.
    pub(crate) fn sample_in_ball(tau: u32, xof: &mut H256Reader) -> Poly {
        let mut p = Poly::default();
        let mut signs = [0u8; 8];
        xof.read(&mut signs);
        let mut sign_bits = u64::from_le_bytes(signs);
        for i in (RING_DEGREE - tau as usize)..RING_DEGREE {
            let j = loop {
                let b = xof.read_byte() as usize;
                if b <= i {
                    break b;
                }
            };
            p.c[i] = p.c[j];
            p.c[j] = 1 - 2 * ((sign_bits & 1) as i32);
            sign_bits >>= 1;
        }
        p
    }
}

impl Poly {
    /// Read coefficients in their documented witness domain.
    #[must_use]
    pub fn coeffs(&self) -> &[i32; 256] {
        &self.c
    }
}

#[cfg(feature = "signing")]
impl Drop for Poly {
    fn drop(&mut self) {
        zeroize::Zeroize::zeroize(&mut self.c);
    }
}
#[cfg(feature = "signing")]
impl zeroize::ZeroizeOnDrop for Poly {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::{G128, H256};
    use crate::reduce::QI;

    #[test]
    fn sample_in_ball_shape() {
        for tau in [39u32, 49, 60] {
            for seed in 0..20u8 {
                let mut xof = H256::new().absorb(&[seed, tau as u8]).finalize();
                let c = Poly::sample_in_ball(tau, &mut xof);
                let nonzero = c.c.iter().filter(|&&x| x != 0).count();
                assert_eq!(nonzero, tau as usize);
                assert!(c.c.iter().all(|&x| x == 0 || x == 1 || x == -1));
            }
        }
    }

    #[test]
    fn rej_ntt_uniform_range() {
        let mut xof = G128::new().absorb(b"test").finalize();
        let p = Poly::rej_ntt(&mut xof);
        assert!(p.c.iter().all(|&x| (0..QI).contains(&x)));
        // Not all equal (sanity that sampling actually happened).
        assert!(p.c.iter().any(|&x| x != p.c[0]));
    }

    #[test]
    #[cfg(feature = "signing")]
    fn rej_eta_ranges() {
        for eta in [2u32, 4] {
            let mut xof = H256::new().absorb(&[eta as u8]).finalize();
            let p = Poly::rej_eta(eta, &mut xof);
            let e = eta as i32;
            assert!(p.c.iter().all(|&x| (-e..=e).contains(&x)));
            assert!(p.c.iter().any(|&x| x != p.c[0]));
        }
    }

    #[test]
    fn exceeds_norm_boundary() {
        let mut p = Poly::default();
        p.c[137] = 100;
        assert!(!p.exceeds_norm(101));
        assert!(p.exceeds_norm(100));
        p.c[137] = -100;
        assert!(!p.exceeds_norm(101));
        assert!(p.exceeds_norm(100));
    }
}
