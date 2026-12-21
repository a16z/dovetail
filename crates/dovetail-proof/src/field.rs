//! Stock arithmetic fields and strict, fixed-width canonical encodings.
//!
//! Prime limbs use little-endian bytes. Extension coefficients are ordered
//! `(c0, c1)` in the basis `1, u`, where `u² = 2`. Binary coefficients use
//! the polynomial basis of `dovetail-keccak-gkr`, in increasing degree order.

use jolt_field::{CanonicalBytes, CanonicalEncoding};

/// The stock prime field with modulus `2^64 - 59`.
pub type Fp = jolt_field::Prime64Offset59;
/// The stock native commitment prime with modulus `2^64 - 59`.
pub type PcsPrime = Fp;
/// The stock quadratic extension `Fp[u]/(u² - 2)`.
pub type Ext2 = jolt_field::Ext2<Fp>;
/// Canonical polynomial-basis GF(2^128) from the Keccak GKR crate.
pub use dovetail_keccak_gkr::F as Gf128;

/// Prime-field modulus; a canonical limb is strictly smaller than this value.
pub const MODULUS: u64 = u64::MAX - 58;

/// Failure to decode exactly one canonical field element.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EncodingError {
    /// The input length differs from the field's fixed encoded width.
    Length,
    /// At least one prime-field coefficient is greater than or equal to the modulus.
    NonCanonical,
}

impl core::fmt::Display for EncodingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Length => "incorrect field encoding length",
            Self::NonCanonical => "noncanonical prime-field limb",
        })
    }
}
impl std::error::Error for EncodingError {}

/// Encode a canonical prime element as eight little-endian bytes.
#[must_use]
pub fn encode_fp(value: Fp) -> [u8; 8] {
    let mut bytes = [0; 8];
    value.to_bytes_le(&mut bytes);
    bytes
}

/// Decode exactly eight bytes, rejecting noncanonical limbs and trailing bytes.
pub fn decode_fp(bytes: &[u8]) -> Result<Fp, EncodingError> {
    if bytes.len() != 8 {
        return Err(EncodingError::Length);
    }
    Fp::from_bytes_le_checked(bytes).ok_or(EncodingError::NonCanonical)
}

/// Encode the two canonical extension coefficients, constant coefficient first.
#[must_use]
pub fn encode_ext2(value: Ext2) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&encode_fp(value.c0()));
    bytes[8..].copy_from_slice(&encode_fp(value.c1()));
    bytes
}

/// Decode exactly sixteen bytes and check each prime coefficient separately.
pub fn decode_ext2(bytes: &[u8]) -> Result<Ext2, EncodingError> {
    if bytes.len() != 16 {
        return Err(EncodingError::Length);
    }
    Ok(Ext2::new(decode_fp(&bytes[..8])?, decode_fp(&bytes[8..])?))
}

/// Encode all 128 polynomial coefficients, low limb first.
#[must_use]
pub fn encode_gf128(value: Gf128) -> [u8; 16] {
    value.to_le_bytes()
}

/// Decode exactly sixteen bytes; every 128-bit polynomial is canonical.
pub fn decode_gf128(bytes: &[u8]) -> Result<Gf128, EncodingError> {
    let bytes = bytes.try_into().map_err(|_| EncodingError::Length)?;
    Ok(Gf128::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{One, Ring};

    /// Encode a native prime element as eight canonical little-endian bytes.
    #[must_use]
    fn encode_pcs_prime(value: PcsPrime) -> [u8; 8] {
        let mut bytes = [0; 8];
        value.to_bytes_le(&mut bytes);
        bytes
    }

    /// Decode exactly one native prime element without modular reduction.
    fn decode_pcs_prime(bytes: &[u8]) -> Result<PcsPrime, EncodingError> {
        if bytes.len() != 8 {
            return Err(EncodingError::Length);
        }
        PcsPrime::from_bytes_le_checked(bytes).ok_or(EncodingError::NonCanonical)
    }

    #[test]
    fn native_p64_codec_rejects_old_width_and_modular_aliases() {
        for limb in [0, 1, MODULUS - 1] {
            let value = PcsPrime::from_u64(limb);
            assert_eq!(encode_pcs_prime(value), limb.to_le_bytes());
            assert_eq!(decode_pcs_prime(&limb.to_le_bytes()), Ok(value));
            assert_eq!(
                decode_pcs_prime(&u128::from(limb).to_le_bytes()),
                Err(EncodingError::Length)
            );
        }
        for limb in [MODULUS, u64::MAX] {
            assert_eq!(
                decode_pcs_prime(&limb.to_le_bytes()),
                Err(EncodingError::NonCanonical)
            );
        }
    }

    #[test]
    fn canonical_roundtrips_and_boundaries() {
        for limb in [0, 1, 2, 59, MODULUS / 2, MODULUS - 1] {
            let value = Fp::from_u64(limb);
            assert_eq!(decode_fp(&encode_fp(value)), Ok(value));
            for high in [0, 1, MODULUS - 1] {
                let extension = Ext2::new(value, Fp::from_u64(high));
                assert_eq!(decode_ext2(&encode_ext2(extension)), Ok(extension));
            }
        }
        for value in [Gf128::ZERO, Gf128::ONE, Gf128::new(u64::MAX, u64::MAX)] {
            assert_eq!(decode_gf128(&encode_gf128(value)), Ok(value));
        }
        for limb in [MODULUS, MODULUS + 1, u64::MAX] {
            assert_eq!(
                decode_fp(&limb.to_le_bytes()),
                Err(EncodingError::NonCanonical)
            );
            for offset in [0, 8] {
                let mut bytes = [0; 16];
                bytes[offset..offset + 8].copy_from_slice(&limb.to_le_bytes());
                assert_eq!(decode_ext2(&bytes), Err(EncodingError::NonCanonical));
            }
        }
        assert_eq!(
            Ext2::new(Fp::from_u64(0), Fp::one()).square(),
            Ext2::from_u64(2)
        );
    }

    #[test]
    fn wrong_lengths_and_trailing_bytes_reject() {
        for length in [0, 1, 7, 9, 15, 16, 17, 32] {
            if length != 8 {
                assert_eq!(decode_fp(&vec![0; length]), Err(EncodingError::Length));
            }
            if length != 16 {
                assert_eq!(decode_ext2(&vec![0; length]), Err(EncodingError::Length));
                assert_eq!(decode_gf128(&vec![0; length]), Err(EncodingError::Length));
            }
        }
    }
}
