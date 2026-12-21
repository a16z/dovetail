//! `BitTest` uses the prime field of order 2^64 − 59 and its quadratic extension.
#[allow(unused_imports)]
use jolt_field::Ring as _;
pub use jolt_field::{Ext2, Prime64Offset59};
pub type F = Prime64Offset59;
pub type E = Ext2<F>;
pub const MODULUS: u64 = u64::MAX - 58;
#[must_use]
pub fn from_base(x: F) -> E {
    E::new(x, F::from_u64(0))
}
#[must_use]
pub fn from_i64(x: i64) -> F {
    let magnitude = x.unsigned_abs() % MODULUS;
    F::from_u64(if x < 0 && magnitude != 0 {
        MODULUS - magnitude
    } else {
        magnitude
    })
}
#[must_use]
pub fn centered(x: F) -> i128 {
    let v = x.to_canonical_u64();
    if v > MODULUS / 2 {
        i128::from(v) - i128::from(MODULUS)
    } else {
        i128::from(v)
    }
}
#[must_use]
pub fn encode(x: E) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&x.c0().to_canonical_u64().to_le_bytes());
    bytes[8..].copy_from_slice(&x.c1().to_canonical_u64().to_le_bytes());
    bytes
}

/// Scale an extension value with exactly two base-field multiplications.
#[must_use]
pub fn scale(x: E, b: F) -> E {
    E::new(x.c0() * b, x.c1() * b)
}
