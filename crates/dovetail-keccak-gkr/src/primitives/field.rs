//! GF(2^128) modulo x^128 + x^7 + x^2 + x + 1, in polynomial basis.
//! `c0` holds coefficients x^0..x^63; `c1` holds x^64..x^127.
/// Bits in the fixed binary extension field.
pub(crate) const FIELD_BITS: usize = 128;
/// Bits in a polynomial storage word.
pub(crate) const WORD_BITS: usize = u64::BITS as usize;
/// Words in a field element.
pub(crate) const FIELD_WORDS: usize = FIELD_BITS / WORD_BITS;
// The modulus and vector kernels implement exactly GF(2^128).
const _: () = assert!(FIELD_BITS == 128 && FIELD_WORDS == 2);

use core::ops::{Add, AddAssign, BitXorAssign, Mul, MulAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// Polynomial-basis GF(2^128), modulo x^128 + x^7 + x^2 + x + 1.
pub struct F {
    pub(crate) c0: u64,
    pub(crate) c1: u64,
}
impl F {
    /// Polynomial limbs in increasing degree order.
    #[must_use]
    pub const fn limbs(self) -> [u64; 2] {
        [self.c0, self.c1]
    }

    /// Additive identity.
    pub const ZERO: Self = Self::new(0, 0);
    /// Multiplicative identity.
    pub const ONE: Self = Self::new(1, 0);
    /// Construct from low and high polynomial limbs.
    #[must_use]
    pub const fn new(c0: u64, c1: u64) -> Self {
        Self { c0, c1 }
    }
    /// Encode the low polynomial limb first, with little-endian bytes in each limb.
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&self.c0.to_le_bytes());
        bytes[8..].copy_from_slice(&self.c1.to_le_bytes());
        bytes
    }
    /// Decode the polynomial coefficients in increasing degree order.
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; 16]) -> Self {
        Self::new(
            u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes")),
            u64::from_le_bytes(bytes[8..].try_into().expect("eight bytes")),
        )
    }
    #[inline]
    /// Square this element.
    #[must_use]
    pub fn square(self) -> Self {
        self * self
    }
    /// Multiplicative inverse.
    ///
    /// # Panics
    /// Panics for zero.
    #[must_use]
    pub fn inv(self) -> Self {
        assert!(self != Self::ZERO);
        // After iteration i, r = self^(2^(i+1) - 1). The final square
        // gives self^(2^128 - 2).
        let mut r = self;
        for _ in 1..127 {
            r = r.square() * self;
        }
        r.square()
    }
    pub(crate) fn sum(xs: impl Iterator<Item = Self>) -> Self {
        xs.fold(Self::ZERO, |a, b| a + b)
    }
    #[inline]
    pub(crate) fn mul_unreduced(self, b: Self) -> Unreduced {
        let lo = gf2_64::mul_wide(self.c0, b.c0);
        let hi = gf2_64::mul_wide(self.c1, b.c1);
        let cross = gf2_64::mul_wide(self.c0 ^ self.c1, b.c0 ^ b.c1) ^ lo ^ hi;
        Unreduced([lo ^ (cross << 64), hi ^ (cross >> 64)])
    }
}
// Addition in characteristic two is coefficient-wise XOR.
#[allow(
    clippy::suspicious_arithmetic_impl,
    reason = "Field addition in characteristic two is coefficient-wise XOR."
)]
impl Add for F {
    type Output = Self;
    #[inline]
    fn add(self, b: Self) -> Self {
        Self::new(self.c0 ^ b.c0, self.c1 ^ b.c1)
    }
}
impl AddAssign for F {
    #[inline]
    fn add_assign(&mut self, b: Self) {
        *self = *self + b;
    }
}
impl Mul for F {
    type Output = Self;
    #[inline]
    fn mul(self, b: Self) -> Self {
        self.mul_unreduced(b).reduce()
    }
}
impl MulAssign for F {
    #[inline]
    fn mul_assign(&mut self, b: Self) {
        *self = *self * b;
    }
}
impl std::iter::Sum for F {
    fn sum<I: Iterator<Item = Self>>(xs: I) -> Self {
        Self::sum(xs)
    }
}
/// XOR sum of full carry-less products, prior to reduction by the field modulus.
#[derive(Clone, Copy, Debug, Default)]
pub struct Unreduced([u128; 2]);
impl Unreduced {
    /// Additive identity.
    #[cfg(any(test, feature = "prover"))]
    pub const ZERO: Self = Self([0; 2]);
    /// Construct from raw unreduced 128-bit polynomial limbs.
    #[cfg(any(
        test,
        all(
            feature = "prover",
            any(target_arch = "x86_64", all(aarch64_neon_le, target_feature = "aes"))
        )
    ))]
    #[inline]
    pub(crate) const fn from_limbs(limbs: [u128; 2]) -> Self {
        Self(limbs)
    }
    /// Add one product without reducing either the sum or the product.
    #[cfg(feature = "prover")]
    #[inline]
    pub fn add_product(&mut self, a: F, b: F) {
        *self ^= a.mul_unreduced(b);
    }
    /// Reduce the accumulated carry-less product sum modulo the field polynomial.
    #[must_use]
    #[inline]
    pub fn reduce(self) -> F {
        let [lo, hi] = self.0;
        // x^128 = 1 + x + x^2 + x^7. First fold the high half;
        // then fold its at most seven overflow bits once more.
        let overflow = (hi >> 127) ^ (hi >> 126) ^ (hi >> 121);
        let reduced = lo
            ^ hi
            ^ (hi << 1)
            ^ (hi << 2)
            ^ (hi << 7)
            ^ overflow
            ^ (overflow << 1)
            ^ (overflow << 2)
            ^ (overflow << 7);
        F::from(reduced)
    }
}
impl BitXorAssign for Unreduced {
    #[inline]
    fn bitxor_assign(&mut self, b: Self) {
        self.0[0] ^= b.0[0];
        self.0[1] ^= b.0[1];
    }
}
#[allow(unsafe_code)] // Carry-less multiplication intrinsics.
#[allow(clippy::inline_always)] // `mul_wide` sits in the field multiply's inner loop.
pub mod gf2_64 {
    /// Carryless polynomial product; no GF(2^64) reduction.
    ///
    /// A target that enables PMULL (`aes` on aarch64) or PCLMULQDQ uses the
    /// instruction inline. Otherwise each call asks the CPU, whose answer std
    /// caches: the default `x86_64` and `aarch64-unknown-linux-gnu` targets
    /// enable neither, yet the CPUs they run on usually have one, and the
    /// portable loop is about nine times slower per product.
    #[inline(always)]
    pub fn mul_wide(a: u64, b: u64) -> u128 {
        #[cfg(all(aarch64_neon_le, target_feature = "aes"))]
        // SAFETY: AES/PMULL is enabled at compile time; the operands are values.
        unsafe {
            core::arch::aarch64::vmull_p64(a, b)
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        // SAFETY: PCLMULQDQ is enabled at compile time.
        unsafe {
            clmul_x86(a, b)
        }
        #[cfg(all(aarch64_neon_le, not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                // SAFETY: the CPU reports AES/PMULL.
                unsafe { clmul_aarch64(a, b) }
            } else {
                portable(a, b)
            }
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "pclmulqdq")))]
        {
            if std::arch::is_x86_feature_detected!("pclmulqdq") {
                // SAFETY: the CPU reports PCLMULQDQ.
                unsafe { clmul_x86(a, b) }
            } else {
                portable(a, b)
            }
        }
        #[cfg(not(any(aarch64_neon_le, target_arch = "x86_64")))]
        {
            portable(a, b)
        }
    }

    #[cfg(all(aarch64_neon_le, not(target_feature = "aes")))]
    #[target_feature(enable = "aes")]
    #[inline]
    unsafe fn clmul_aarch64(a: u64, b: u64) -> u128 {
        core::arch::aarch64::vmull_p64(a, b)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "pclmulqdq")]
    #[inline]
    unsafe fn clmul_x86(a: u64, b: u64) -> u128 {
        use core::arch::x86_64::{_mm_clmulepi64_si128, _mm_set_epi64x};
        // SAFETY: the vector and u128 have identical size.
        unsafe {
            core::mem::transmute(_mm_clmulepi64_si128::<0>(
                _mm_set_epi64x(0, a.cast_signed()),
                _mm_set_epi64x(0, b.cast_signed()),
            ))
        }
    }

    /// Shift-and-xor product for CPUs without a carry-less multiply.
    #[cfg_attr(
        any(
            all(aarch64_neon_le, target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq")
        ),
        allow(dead_code)
    )]
    pub(crate) fn portable(a: u64, b: u64) -> u128 {
        (0..64)
            .filter(|i| b >> i & 1 != 0)
            .fold(0, |acc, i| acc ^ (u128::from(a) << i))
    }
}

impl From<u128> for F {
    fn from(value: u128) -> Self {
        Self::from_le_bytes(value.to_le_bytes())
    }
}
impl From<F> for u128 {
    fn from(value: F) -> Self {
        Self::from_le_bytes(value.to_le_bytes())
    }
}
