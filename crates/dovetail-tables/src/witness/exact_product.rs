//! Linear integer products using a 512-point Goldilocks NTT.
//!
//! With centered A, |A| <= 4,190,208, |z| < 524,288, l <= 7,
//! and at most 60 nonzero challenge coefficients, each accumulated
//! coefficient has magnitude at most
//! `7*RING_DEGREE*4_190_208*524_288 + 60*1023*8192 < 2^53`.
//! This is below half of `2^64-2^32+1`, so centering recovers the integer.

use dovetail_mldsa::params::RING_DEGREE;
use std::sync::OnceLock;

const P: u64 = 0xffff_ffff_0000_0001;

const EPS: u64 = 0xffff_ffff;

pub(crate) const LEN: usize = 2 * RING_DEGREE;

#[inline]
fn canonical(x: u64) -> u64 {
    if x >= P {
        x - P
    } else {
        x
    }
}

#[inline]
fn add(a: u64, b: u64) -> u64 {
    let (s, carry) = a.overflowing_add(b);
    canonical(if carry { s.wrapping_add(EPS) } else { s })
}

#[inline]
fn sub(a: u64, b: u64) -> u64 {
    let (d, borrow) = a.overflowing_sub(b);
    if borrow {
        d.wrapping_sub(EPS)
    } else {
        d
    }
}

#[inline]
fn mul(a: u64, b: u64) -> u64 {
    let product = u128::from(a) * u128::from(b);
    let low = product as u64;
    let high = (product >> 64) as u64;
    // 2^64 = EPS and 2^96 = -1 modulo P.
    let (first, borrow) = low.overflowing_sub(high >> 32);
    let first = if borrow {
        first.wrapping_sub(EPS)
    } else {
        first
    };
    let (value, carry) = first.overflowing_add((high & EPS) * EPS);
    canonical(if carry {
        value.wrapping_add(EPS)
    } else {
        value
    })
}

fn pow(mut a: u64, mut exponent: u64) -> u64 {
    let mut result = 1;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = mul(result, a);
        }
        a = mul(a, a);
        exponent >>= 1;
    }
    result
}

/// Transform constants shared by all keys; inputs must meet the module bounds.
pub(crate) struct Ntt {
    forward: [u64; RING_DEGREE],
    inverse: [u64; RING_DEGREE],
    scale: u64,
}

impl Ntt {
    /// Initialize and reuse the profile-independent transform constants.
    pub(crate) fn get() -> &'static Self {
        static TABLES: OnceLock<Ntt> = OnceLock::new();
        TABLES.get_or_init(|| {
            let root = pow(0x1856_29dc_da58_878c, 1 << 23);
            let inv = pow(root, P - 2);
            let powers = |base| {
                let mut value = 1;
                std::array::from_fn(|_| {
                    let out = value;
                    value = mul(value, base);
                    out
                })
            };
            Self {
                forward: powers(root),
                inverse: powers(inv),
                scale: pow(LEN as u64, P - 2),
            }
        })
    }

    /// Transform bounded coefficient-domain input.
    #[must_use]
    pub(crate) fn forward(&self, input: &[i32; RING_DEGREE]) -> [u64; LEN] {
        // All callers validate public tables/responses before entering the kernel.
        assert!(input
            .iter()
            .all(|x| x.unsigned_abs() < dovetail_mldsa::params::Q));
        let mut out = [0; LEN];
        // Zero padding makes the first DIF butterfly (x, 0) equal (x, x*twiddle).
        for (i, &x) in input.iter().enumerate() {
            out[i] = if x < 0 {
                P - u64::from(x.unsigned_abs())
            } else {
                x as u64
            };
            out[i + RING_DEGREE] = mul(out[i], self.forward[i]);
        }
        let mut half = RING_DEGREE / 2;
        while half != 0 {
            let stride = LEN / (2 * half);
            for block in out.chunks_exact_mut(2 * half) {
                for i in 0..half {
                    let (a, b) = (block[i], block[i + half]);
                    block[i] = add(a, b);
                    block[i + half] = mul(sub(a, b), self.forward[i * stride]);
                }
            }
            half /= 2;
        }
        out
    }

    /// Invert canonical transform residues and center the integer result.
    #[must_use]
    pub(crate) fn inverse(&self, mut out: [u64; LEN]) -> [i64; LEN] {
        let mut half = 1;
        while half < LEN {
            let stride = LEN / (2 * half);
            for block in out.chunks_exact_mut(2 * half) {
                for i in 0..half {
                    let a = block[i];
                    let b = mul(block[i + half], self.inverse[i * stride]);
                    block[i] = add(a, b);
                    block[i + half] = sub(a, b);
                }
            }
            half *= 2;
        }
        out.map(|x| {
            let x = mul(x, self.scale);
            // Centered residues fit i64 because P/2 < i64::MAX.
            if x > P / 2 {
                -(P - x).cast_signed()
            } else {
                x.cast_signed()
            }
        })
    }
}

/// Accumulate a signed pointwise product of canonical transform residues.
pub(crate) fn accumulate(acc: &mut [u64; LEN], a: &[u64; LEN], b: &[u64; LEN], subtract: bool) {
    for ((dst, &x), &y) in acc.iter_mut().zip(a).zip(b) {
        let value = mul(x, y);
        *dst = if subtract {
            sub(*dst, value)
        } else {
            add(*dst, value)
        };
    }
}
