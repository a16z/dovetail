//! FIPS 204 byte encodings, with strict canonical decoding.
//!
//! Every decoder rejects non-canonical inputs: out-of-range
//! coefficients, malformed hint blocks, wrong lengths. Strictness here
//! is cryptography, not pedantry: accepting a second encoding of the
//! same signature breaks strong unforgeability.

use crate::error::{Error, Result};
#[cfg(feature = "signing")]
use crate::params::D_DROPPED_BITS;
use crate::params::{Params, RING_DEGREE};
use crate::poly::{Coefficients, Poly};
use crate::polyvec::PolyVec;

// ---- generic bit packing ----

/// Append `RING_DEGREE` values of `bits` width (values must already be
/// in `[0, 2^bits)`).
fn pack_bits(out: &mut Vec<u8>, values: impl Iterator<Item = u32>, bits: usize) {
    let mut acc = 0u64;
    let mut nbits = 0usize;
    for v in values {
        debug_assert!(bits == 32 || u64::from(v) < (1u64 << bits));
        acc |= u64::from(v) << nbits;
        nbits += bits;
        while nbits >= 8 {
            out.push((acc & 0xff) as u8);
            acc >>= 8;
            nbits -= 8;
        }
    }
    debug_assert_eq!(nbits, 0, "poly packings are byte-aligned");
}

/// Read `RING_DEGREE` values of `bits` width.
fn unpack_bits(bytes: &[u8], bits: usize) -> impl Iterator<Item = u32> + '_ {
    debug_assert_eq!(bytes.len() * 8, RING_DEGREE * bits);
    let mask = (1u64 << bits) - 1;
    let mut acc = 0u64;
    let mut nbits = 0usize;
    let mut iter = bytes.iter();
    core::iter::from_fn(move || {
        while nbits < bits {
            acc |= u64::from(*iter.next()?) << nbits;
            nbits += 8;
        }
        let v = (acc & mask) as u32;
        acc >>= bits;
        nbits -= bits;
        Some(v)
    })
}

/// Signed convention `BitPack(w, a, b)`: store `b - w` in
/// `bitlen(a + b)` bits; decode returns `b - v` and enforces the
/// range `[-a, b]`.
#[cfg(any(test, feature = "signing"))]
fn pack_signed(out: &mut Vec<u8>, p: &Poly, b: i32, bits: usize) {
    pack_bits(out, p.c.iter().map(|&w| (b - w) as u32), bits);
}

fn unpack_signed(bytes: &[u8], a: i32, b: i32, bits: usize, what: &'static str) -> Result<Poly> {
    let mut p = Poly::default();
    for (i, v) in unpack_bits(bytes, bits).enumerate() {
        let w = b - v as i32;
        if w < -a || w > b {
            return Err(Error::NonCanonical(what));
        }
        p.c[i] = w;
    }
    Ok(p)
}

// ---- public key ----

/// `pkEncode`: `rho || SimpleBitPack(t1, 10 bits)`.
#[cfg(any(test, feature = "signing", feature = "test-utils"))]
#[must_use]
pub fn pk_encode(params: &Params, rho: &[u8; 32], t1: &PolyVec) -> Vec<u8> {
    let mut out = Vec::with_capacity(params.public_key_bytes);
    out.extend_from_slice(rho);
    for p in &t1.v {
        pack_bits(&mut out, p.c.iter().map(|&x| x as u32), 10);
    }
    debug_assert_eq!(out.len(), params.public_key_bytes);
    out
}

/// Bytes of one packed `t1` polynomial: ten bits per coefficient.
const T1_POLY_BYTES: usize = RING_DEGREE * 10 / 8;
pub(crate) type PackedT1Polynomial = [u8; T1_POLY_BYTES];

/// Strict `pkDecode`. Every 10-bit value is a valid `t1` coefficient
/// (range `[0, 1023]` is exactly the t1 range), so the only failure
/// mode is length.
pub fn pk_decode(params: &Params, bytes: &[u8]) -> Result<([u8; 32], PolyVec)> {
    let (rho, packed) = pk_split(params, bytes)?;
    let mut t1 = PolyVec::zero(params.k);
    for (poly, packed) in t1.v.iter_mut().zip(packed) {
        unpack_t1(packed, &mut poly.c);
    }
    Ok((rho, t1))
}

/// The two parts of a public key of the length of `params`: `rho`, and the
/// packed polynomials of `t1` in their order, `k` of them. The length is the
/// only failure mode of `pkDecode`, and [`unpack_t1`] decodes every part.
pub fn pk_split<'a>(
    params: &Params,
    bytes: &'a [u8],
) -> Result<([u8; 32], &'a [PackedT1Polynomial])> {
    if bytes.len() != params.public_key_bytes {
        return Err(Error::InvalidLength {
            what: "public key",
            expected: params.public_key_bytes,
            got: bytes.len(),
        });
    }
    let (rho, packed) = bytes.split_at(32);
    let packed = packed.as_chunks::<T1_POLY_BYTES>().0;
    debug_assert_eq!(packed.len(), params.k);
    Ok((rho.try_into().expect("32 bytes of rho"), packed))
}

/// Decode one 320-byte `t1` polynomial from [`pk_split`] at ten bits per
/// coefficient. Every coefficient of `t1` is written.
///
/// Value `i` is the bits `10 i` to `10 i + 9` of the bytes read as one
/// little-endian integer, so five bytes hold four values at fixed places:
/// value `j` of a group is the bits `10 j` to `10 j + 9` of its 40 bits.
pub fn unpack_t1(bytes: &[u8], t1: &mut Coefficients) {
    debug_assert_eq!(bytes.len(), T1_POLY_BYTES);
    let (groups, _) = t1.as_chunks_mut::<4>();
    for (values, &[b0, b1, b2, b3, b4]) in groups.iter_mut().zip(bytes.as_chunks::<5>().0) {
        let group = u64::from_le_bytes([b0, b1, b2, b3, b4, 0, 0, 0]);
        *values = [0, 10, 20, 30].map(|shift| ((group >> shift) & 0x3ff) as i32);
    }
}

// ---- secret key ----

/// Byte length of one eta-packed polynomial.
#[cfg(feature = "signing")]
fn eta_poly_bytes(params: &Params) -> usize {
    RING_DEGREE * eta_bits(params) / 8
}

#[cfg(feature = "signing")]
fn eta_bits(params: &Params) -> usize {
    match params.eta {
        2 => 3,
        4 => 4,
        _ => unreachable!("eta is 2 or 4"),
    }
}

/// Secret key length for this parameter set.
#[cfg(feature = "signing")]
pub fn sk_len(params: &Params) -> usize {
    128 + (params.l + params.k) * eta_poly_bytes(params) + params.k * RING_DEGREE * 13 / 8
}

/// `skEncode`: `rho || K || tr || s1 || s2 || t0`.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "signing")]
pub fn sk_encode(
    params: &Params,
    rho: &[u8; 32],
    key: &[u8; 32],
    tr: &[u8; 64],
    s1: &PolyVec,
    s2: &PolyVec,
    t0: &PolyVec,
) -> zeroize::Zeroizing<Vec<u8>> {
    let mut out = zeroize::Zeroizing::new(Vec::with_capacity(sk_len(params)));
    out.extend_from_slice(rho);
    out.extend_from_slice(key);
    out.extend_from_slice(tr);
    let (eta, ebits) = (params.eta as i32, eta_bits(params));
    for p in s1.v.iter().chain(s2.v.iter()) {
        pack_signed(&mut out, p, eta, ebits);
    }
    let half = 1i32 << (D_DROPPED_BITS - 1);
    for p in &t0.v {
        pack_signed(&mut out, p, half, 13);
    }
    debug_assert_eq!(out.len(), sk_len(params));
    out
}

/// Decoded secret key contents. Secrets are zeroized on drop.
#[cfg(feature = "signing")]
pub struct SkParts {
    pub rho: [u8; 32],
    pub key: [u8; 32],
    pub tr: [u8; 64],
    pub s1: PolyVec,
    pub s2: PolyVec,
    pub t0: PolyVec,
}

#[cfg(feature = "signing")]
impl Drop for SkParts {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.key.zeroize();
    }
}

/// Strict `skDecode`.
#[cfg(feature = "signing")]
pub fn sk_decode(params: &Params, bytes: &[u8]) -> Result<SkParts> {
    if bytes.len() != sk_len(params) {
        return Err(Error::InvalidLength {
            what: "secret key",
            expected: sk_len(params),
            got: bytes.len(),
        });
    }
    let (mut rho, mut key, mut tr) = ([0u8; 32], zeroize::Zeroizing::new([0u8; 32]), [0u8; 64]);
    rho.copy_from_slice(&bytes[..32]);
    key.copy_from_slice(&bytes[32..64]);
    tr.copy_from_slice(&bytes[64..128]);
    let (eta, ebits, epb) = (params.eta as i32, eta_bits(params), eta_poly_bytes(params));
    let mut off = 128;
    let read_eta_vec = |off: &mut usize, n: usize| -> Result<PolyVec> {
        // Reserve before any secret is written: growing a Vec could free
        // an old allocation without running polynomial destructors.
        let mut pv = PolyVec {
            v: Vec::with_capacity(n),
        };
        for _ in 0..n {
            pv.v.push(unpack_signed(
                &bytes[*off..*off + epb],
                eta,
                eta,
                ebits,
                "secret key eta coefficient",
            )?);
            *off += epb;
        }
        Ok(pv)
    };
    let s1 = read_eta_vec(&mut off, params.l)?;
    let s2 = read_eta_vec(&mut off, params.k)?;
    let half = 1i32 << (D_DROPPED_BITS - 1);
    let t0pb = RING_DEGREE * 13 / 8;
    let mut t0 = PolyVec {
        v: Vec::with_capacity(params.k),
    };
    for _ in 0..params.k {
        // full 13-bit range is exactly (-2^12, 2^12]; no canonicality gap
        t0.v.push(unpack_signed(
            &bytes[off..off + t0pb],
            half - 1,
            half,
            13,
            "secret key t0 coefficient",
        )?);
        off += t0pb;
    }
    Ok(SkParts {
        rho,
        key: *key,
        tr,
        s1,
        s2,
        t0,
    })
}

// ---- w1 (hash input only) ----

/// `w1Encode`: `SimpleBitPack` of high-bit values, 6 bits (m = 44) or
/// 4 bits (m = 16) per coefficient.
pub fn w1_encode(params: &Params, w1: &PolyVec) -> Vec<u8> {
    let bits = params.w1_bits() as usize;
    let mut out = Vec::with_capacity(params.w1_encode_bytes);
    for p in &w1.v {
        pack_bits(&mut out, p.c.iter().map(|&x| x as u32), bits);
    }
    debug_assert_eq!(out.len(), params.w1_encode_bytes);
    out
}

// ---- signature ----

/// `sigEncode`: `c_tilde || BitPack(z) || HintBitPack(h)`.
#[cfg(any(test, feature = "signing"))]
pub fn sig_encode(params: &Params, c_tilde: &[u8], z: &PolyVec, h: &PolyVec) -> Vec<u8> {
    debug_assert_eq!(c_tilde.len(), params.c_tilde_bytes);
    let mut out = Vec::with_capacity(params.signature_bytes);
    out.extend_from_slice(c_tilde);
    let g1 = params.gamma1 as i32;
    for p in &z.v {
        pack_signed(&mut out, p, g1, params.z_bits() as usize);
    }
    // HintBitPack: omega position bytes then k running counts.
    let start = out.len();
    out.resize(start + params.omega as usize + params.k, 0);
    let y = &mut out[start..];
    let mut index = 0usize;
    for (i, p) in h.v.iter().enumerate() {
        for (j, &bit) in p.c.iter().enumerate() {
            if bit != 0 {
                y[index] = j as u8;
                index += 1;
            }
        }
        y[params.omega as usize + i] = index as u8;
    }
    debug_assert_eq!(out.len(), params.signature_bytes);
    out
}

/// Decoded signature contents.
pub struct SigParts {
    pub c_tilde: Vec<u8>,
    pub z: PolyVec,
    pub h: PolyVec,
}

/// Strict `sigDecode`, including full hint canonicality: counts
/// monotone and bounded by omega, positions strictly increasing within
/// each polynomial, unused position bytes zero.
pub fn sig_decode(params: &Params, bytes: &[u8]) -> Result<SigParts> {
    if bytes.len() != params.signature_bytes {
        return Err(Error::InvalidLength {
            what: "signature",
            expected: params.signature_bytes,
            got: bytes.len(),
        });
    }
    let ct = params.c_tilde_bytes;
    let c_tilde = bytes[..ct].to_vec();

    let g1 = params.gamma1 as i32;
    let zb = params.z_bits() as usize;
    let zpb = RING_DEGREE * zb / 8;
    let mut z = PolyVec {
        v: Vec::with_capacity(params.l),
    };
    let mut off = ct;
    for _ in 0..params.l {
        // full-width range: every packed value is valid (gamma1 power of 2)
        z.v.push(unpack_signed(
            &bytes[off..off + zpb],
            g1 - 1,
            g1,
            zb,
            "signature z coefficient",
        )?);
        off += zpb;
    }

    // HintBitUnpack with canonicality (FIPS 204 Algorithm 21 plus the
    // strictness conditions it mandates).
    let omega = params.omega as usize;
    let y = &bytes[off..off + omega + params.k];
    let mut h = PolyVec::zero(params.k);
    let mut index = 0usize;
    for i in 0..params.k {
        let end = y[omega + i] as usize;
        if end < index || end > omega {
            return Err(Error::NonCanonical("hint counts"));
        }
        let mut first = true;
        while index < end {
            let pos = y[index] as usize;
            if !first && y[index] <= y[index - 1] {
                return Err(Error::NonCanonical("hint positions not increasing"));
            }
            first = false;
            h.v[i].c[pos] = 1;
            index += 1;
        }
    }
    for &pad in &y[index..omega] {
        if pad != 0 {
            return Err(Error::NonCanonical("hint padding"));
        }
    }
    Ok(SigParts { c_tilde, z, h })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::ParameterSet;

    fn arb_poly(seed: u64, lo: i32, hi: i32) -> Poly {
        let mut s = seed;
        let mut p = Poly::default();
        let span = (hi - lo + 1) as u64;
        for c in &mut p.c {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *c = lo + ((s >> 33) % span) as i32;
        }
        p
    }

    /// The grouped parse of `t1` against the bit-by-bit reader: the same 256
    /// values for no bit set, every bit set, one bit set at every place, one
    /// value of every extreme at every place, and bytes with no structure.
    /// The parse writes over coefficients that are no value of `t1`.
    #[test]
    fn the_grouped_parse_of_t1_matches_the_bit_reader() {
        const BYTES: usize = T1_POLY_BYTES;
        let unpacked = |bytes: &[u8; BYTES]| {
            let mut t1 = [-1; RING_DEGREE];
            unpack_t1(bytes, &mut t1);
            t1
        };
        let check = |bytes: &[u8; BYTES]| {
            let expected: Vec<i32> = unpack_bits(bytes, 10).map(|v| v as i32).collect();
            assert_eq!(expected.len(), RING_DEGREE);
            assert_eq!(unpacked(bytes).as_slice(), expected);
        };
        check(&[0; BYTES]);
        check(&[0xff; BYTES]);
        for bit in 0..8 * BYTES {
            let mut bytes = [0; BYTES];
            bytes[bit / 8] = 1 << (bit % 8);
            check(&bytes);
            bytes = [0xff; BYTES];
            bytes[bit / 8] ^= 1 << (bit % 8);
            check(&bytes);
        }
        for place in 0..RING_DEGREE {
            for value in [1, 0x155, 0x2aa, 0x200, 0x3ff] {
                let mut poly = Poly::default();
                poly.c[place] = value;
                let mut bytes = Vec::new();
                pack_bits(&mut bytes, poly.c.iter().map(|&x| x as u32), 10);
                let bytes: [u8; BYTES] = bytes.try_into().unwrap();
                check(&bytes);
                assert_eq!(unpacked(&bytes), poly.c);
            }
        }
        let mut state = 0xbe54_66cf_34e9_0c6c_u64;
        for _ in 0..200 {
            let bytes = std::array::from_fn(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            });
            check(&bytes);
        }
    }

    #[test]
    fn pk_roundtrip() {
        for set in ParameterSet::ALL {
            let p = set.params();
            let rho = [0xA5u8; 32];
            let t1 = PolyVec {
                v: (0..p.k).map(|i| arb_poly(i as u64, 0, 1023)).collect(),
            };
            let bytes = pk_encode(p, &rho, &t1);
            assert_eq!(bytes.len(), p.public_key_bytes);
            let (rho2, t12) = pk_decode(p, &bytes).unwrap();
            assert_eq!(rho, rho2);
            assert_eq!(t1, t12);
            assert!(pk_decode(p, &bytes[1..]).is_err());
        }
    }

    #[test]
    #[cfg(feature = "signing")]
    fn sk_roundtrip_and_eta_canonicality() {
        for set in ParameterSet::ALL {
            let p = set.params();
            let e = p.eta as i32;
            let s1 = PolyVec {
                v: (0..p.l).map(|i| arb_poly(i as u64 + 10, -e, e)).collect(),
            };
            let s2 = PolyVec {
                v: (0..p.k).map(|i| arb_poly(i as u64 + 20, -e, e)).collect(),
            };
            let t0 = PolyVec {
                v: (0..p.k)
                    .map(|i| arb_poly(i as u64 + 30, -(1 << 12) + 1, 1 << 12))
                    .collect(),
            };
            let bytes = sk_encode(p, &[1u8; 32], &[2u8; 32], &[3u8; 64], &s1, &s2, &t0);
            assert_eq!(bytes.len(), sk_len(p));
            let parts = sk_decode(p, &bytes).unwrap();
            assert_eq!(parts.s1, s1);
            assert_eq!(parts.s2, s2);
            assert_eq!(parts.t0, t0);

            // Out-of-range eta encoding must be rejected: force an
            // all-ones half-byte pattern into the s1 region.
            let mut bad = bytes.clone();
            bad[128] = 0xff;
            assert!(
                matches!(sk_decode(p, &bad), Err(Error::NonCanonical(_))),
                "{}",
                set.name()
            );
        }
    }

    #[test]
    fn sig_roundtrip_and_hint_canonicality() {
        for set in ParameterSet::ALL {
            let p = set.params();
            let g1 = p.gamma1 as i32;
            let c_tilde = vec![0x5Au8; p.c_tilde_bytes];
            let z = PolyVec {
                v: (0..p.l)
                    .map(|i| arb_poly(i as u64 + 40, -(g1 - 1), g1))
                    .collect(),
            };
            // A hint vector with a few set bits per poly.
            let mut h = PolyVec::zero(p.k);
            for (i, hp) in h.v.iter_mut().enumerate() {
                hp.c[3 * i + 1] = 1;
                hp.c[3 * i + 7] = 1;
            }
            let bytes = sig_encode(p, &c_tilde, &z, &h);
            assert_eq!(bytes.len(), p.signature_bytes);
            let parts = sig_decode(p, &bytes).unwrap();
            assert_eq!(parts.c_tilde, c_tilde);
            assert_eq!(parts.z, z);
            assert_eq!(parts.h, h);

            let omega = p.omega as usize;
            let hint_off = p.c_tilde_bytes + p.l * RING_DEGREE * p.z_bits() as usize / 8;

            // decreasing positions
            let mut bad = bytes.clone();
            bad[hint_off] = 9;
            bad[hint_off + 1] = 3;
            assert!(sig_decode(p, &bad).is_err(), "{}: order", set.name());

            // count above omega
            let mut bad = bytes.clone();
            bad[hint_off + omega] = (omega + 1) as u8;
            assert!(sig_decode(p, &bad).is_err(), "{}: count", set.name());

            // decreasing counts
            let mut bad = bytes.clone();
            bad[hint_off + omega] = 4;
            bad[hint_off + omega + 1] = 2;
            assert!(sig_decode(p, &bad).is_err(), "{}: monotone", set.name());

            // nonzero padding
            let mut bad = bytes.clone();
            bad[hint_off + omega - 1] = 77;
            assert!(sig_decode(p, &bad).is_err(), "{}: padding", set.name());

            // duplicate position (equal, not just decreasing)
            let mut bad = bytes.clone();
            bad[hint_off] = bad[hint_off + 1];
            assert!(sig_decode(p, &bad).is_err(), "{}: dup", set.name());
        }
    }

    #[test]
    fn w1_encode_sizes() {
        for set in ParameterSet::ALL {
            let p = set.params();
            let m = p.high_bits_modulus() as i32;
            let w1 = PolyVec {
                v: (0..p.k).map(|i| arb_poly(i as u64, 0, m - 1)).collect(),
            };
            assert_eq!(w1_encode(p, &w1).len(), p.w1_encode_bytes);
        }
    }
}
