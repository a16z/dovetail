// Adapted from leanEthereum/leanVM, commit 5bd58de304ed6b4525a59ebdcee6a79f19d83dff.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! A field element as a binary polynomial in a challenge `s`, and back.
//!
//! In the power basis of `s`, a sum of bits weighted by powers of `s` is the bits themselves, and
//! multiplying it by a weight is a carry-less product. So the prover moves its weights into that
//! basis once, accumulates unreduced polynomials in `s`, and evaluates each total at `s` at the end.

use crate::primitives::field::{F, FIELD_BITS, FIELD_WORDS};

/// The coefficients of an element on `1, s, ..., s^127`.
pub type Element = [u64; FIELD_WORDS];

fn bits(a: F) -> [u64; FIELD_WORDS] {
    [a.c0, a.c1]
}

fn xor_words(a: &mut [u64; FIELD_WORDS], b: &[u64; FIELD_WORDS]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x ^= y;
    }
}

/// The map from a field element to its coefficients on `1, s, ..., s^127`.
pub struct PowerBasis {
    tables: Vec<[[u64; FIELD_WORDS]; 256]>,
}

impl PowerBasis {
    /// `None` when `s` lies in a proper subfield, where its powers do not span the field.
    pub fn new(s: F) -> Option<Self> {
        // Row `r` holds bit `r` of every power, beside the identity.
        let mut rows = vec![([0u64; FIELD_WORDS], [0u64; FIELD_WORDS]); FIELD_BITS];
        let mut power = F::ONE;
        for b in 0..FIELD_BITS {
            let p = bits(power);
            for (r, row) in rows.iter_mut().enumerate() {
                row.0[b / 64] |= (p[r / 64] >> (r % 64) & 1) << (b % 64);
            }
            power *= s;
        }
        for (r, row) in rows.iter_mut().enumerate() {
            row.1[r / 64] = 1 << (r % 64);
        }
        for b in 0..FIELD_BITS {
            let pivot = (b..FIELD_BITS).find(|&r| rows[r].0[b / 64] >> (b % 64) & 1 == 1)?;
            rows.swap(b, pivot);
            let (pa, pi) = rows[b];
            for (r, row) in rows.iter_mut().enumerate() {
                if r != b && row.0[b / 64] >> (b % 64) & 1 == 1 {
                    xor_words(&mut row.0, &pa);
                    xor_words(&mut row.1, &pi);
                }
            }
        }
        // Row `b` of the inverse is coefficient `b` as a function of the element's bits.
        let mut columns = [[0u64; FIELD_WORDS]; FIELD_BITS];
        for (b, row) in rows.iter().enumerate() {
            for (r, column) in columns.iter_mut().enumerate() {
                column[b / 64] |= (row.1[r / 64] >> (r % 64) & 1) << (b % 64);
            }
        }
        let tables = (0..16)
            .map(|k| {
                let mut t = [[0u64; FIELD_WORDS]; 256];
                for byte in 1..256usize {
                    let low = byte.trailing_zeros() as usize;
                    t[byte] = t[byte & (byte - 1)];
                    xor_words(&mut t[byte], &columns[8 * k + low]);
                }
                t
            })
            .collect();
        Some(Self { tables })
    }

    pub fn to_poly(&self, a: F) -> Element {
        let a = bits(a);
        let mut p = [0u64; FIELD_WORDS];
        for (k, table) in self.tables.iter().enumerate() {
            xor_words(&mut p, &table[usize::from(a[k / 8].to_le_bytes()[k % 8])]);
        }
        p
    }
}

/// Evaluation at `s` of binary polynomials of at most `8 * n_bytes` coefficients.
pub struct PolyEval {
    tables: Vec<[F; 256]>,
}

impl PolyEval {
    pub fn new(s: F, n_bytes: usize) -> Self {
        let mut power = F::ONE;
        let tables = (0..n_bytes)
            .map(|_| {
                let mut t = [F::ZERO; 256];
                for bit in 0..8 {
                    for byte in 1usize << bit..2 << bit {
                        t[byte] = t[byte - (1 << bit)] + power;
                    }
                    power *= s;
                }
                t
            })
            .collect();
        Self { tables }
    }

    #[inline]
    pub fn eval(&self, words: &[u64]) -> F {
        let mut acc = F::ZERO;
        for (k, table) in self.tables.iter().enumerate() {
            acc += table[usize::from(words[k / 8].to_le_bytes()[k % 8])];
        }
        acc
    }
}

/// The polynomial whose word `i` starts `acc[i]`.
#[inline(always)]
pub fn carry<const N: usize, const M: usize>(acc: &[u128; N]) -> [u64; M] {
    let mut out = [0u64; M];
    for (i, &x) in acc.iter().enumerate() {
        out[i] ^= x as u64;
        out[i + 1] ^= (x >> 64) as u64;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::field::gf2_64::mul_wide;
    use crate::primitives::test_rng::Rng;

    #[test]
    fn power_basis_round_trips_and_products_are_carryless() {
        let mut rng = Rng::new(11);
        for _ in 0..5 {
            let s = rng.ext();
            let basis = PowerBasis::new(s).expect("a generic element");
            let eval = PolyEval::new(s, 40);
            for _ in 0..50 {
                let (a, b) = (rng.ext(), rng.next_u64());
                let pa = basis.to_poly(a);
                assert_eq!(eval.eval(&[pa[0], pa[1], 0, 0, 0]), a);
                let acc: [u128; FIELD_WORDS] = std::array::from_fn(|k| mul_wide(pa[k], b));
                let product: [u64; 3] = carry(&acc);
                let pb = eval.eval(&[b, 0, 0, 0, 0]);
                assert_eq!(
                    eval.eval(&[product[0], product[1], product[2], 0, 0]),
                    a * pb
                );
            }
        }
        assert!(PowerBasis::new(F::ONE).is_none());
    }
}
