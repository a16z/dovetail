//! Vectors and matrices of ring elements, runtime-dimensioned.

use crate::poly::{Coefficients, Poly};

/// A length-`k` or length-`l` vector of polynomials.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PolyVec {
    pub(crate) v: Vec<Poly>,
}

impl PolyVec {
    #[cfg(feature = "signing")]
    pub(crate) fn negated_canonical(&self) -> Self {
        let mut result = self.clone();
        for poly in &mut result.v {
            for c in &mut poly.c {
                *c = -*c;
            }
        }
        result.reduce();
        result.caddq();
        result
    }

    pub(crate) fn zero(len: usize) -> Self {
        PolyVec {
            v: vec![Poly::default(); len],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.v.len()
    }

    pub(crate) fn reduce(&mut self) {
        for p in &mut self.v {
            p.reduce();
        }
    }

    pub(crate) fn caddq(&mut self) {
        for p in &mut self.v {
            p.caddq();
        }
    }

    #[cfg(feature = "signing")]
    pub(crate) fn add_assign(&mut self, rhs: &PolyVec) {
        debug_assert_eq!(self.len(), rhs.len());
        for (a, b) in self.v.iter_mut().zip(rhs.v.iter()) {
            a.add_assign(b);
        }
    }

    pub(crate) fn sub_assign(&mut self, rhs: &PolyVec) {
        debug_assert_eq!(self.len(), rhs.len());
        for (a, b) in self.v.iter_mut().zip(rhs.v.iter()) {
            a.sub_assign(b);
        }
    }

    pub(crate) fn ntt(&mut self) {
        for p in &mut self.v {
            p.ntt();
        }
    }

    pub(crate) fn invntt_tomont(&mut self) {
        for p in &mut self.v {
            p.invntt_tomont();
        }
    }

    /// Multiply every polynomial pointwise by `c` (NTT domain,
    /// Montgomery product).
    #[cfg(feature = "signing")]
    #[must_use]
    pub(crate) fn pointwise_poly_montgomery(&self, c: &Poly) -> PolyVec {
        pointwise_poly_montgomery(self.v.iter().map(|p| &p.c), c)
    }

    pub(crate) fn exceeds_norm(&self, bound: i32) -> bool {
        self.v.iter().any(|p| p.exceeds_norm(bound))
    }

    #[cfg(feature = "signing")]
    pub(crate) fn power2round(&self) -> (PolyVec, PolyVec) {
        let mut hi = PolyVec {
            v: Vec::with_capacity(self.len()),
        };
        let mut lo = PolyVec {
            v: Vec::with_capacity(self.len()),
        };
        for p in &self.v {
            let (h, l) = p.power2round();
            hi.v.push(h);
            lo.v.push(l);
        }
        (hi, lo)
    }

    #[cfg(feature = "signing")]
    pub(crate) fn decompose(&self, gamma2: i32) -> (PolyVec, PolyVec) {
        let mut hi = PolyVec {
            v: Vec::with_capacity(self.len()),
        };
        let mut lo = PolyVec {
            v: Vec::with_capacity(self.len()),
        };
        for p in &self.v {
            let (h, l) = p.decompose(gamma2);
            hi.v.push(h);
            lo.v.push(l);
        }
        (hi, lo)
    }

    #[cfg(feature = "signing")]
    pub(crate) fn make_hint(&self, gamma2: i32, z: &PolyVec) -> (PolyVec, usize) {
        debug_assert_eq!(self.len(), z.len());
        let mut hints = PolyVec {
            v: Vec::with_capacity(self.len()),
        };
        let mut total = 0usize;
        for (p, zp) in self.v.iter().zip(z.v.iter()) {
            let (h, n) = p.make_hint(gamma2, zp);
            hints.v.push(h);
            total += n;
        }
        (hints, total)
    }

    #[must_use]
    pub(crate) fn use_hint(&self, gamma2: i32, h: &PolyVec) -> PolyVec {
        debug_assert_eq!(self.len(), h.len());
        PolyVec {
            v: self
                .v
                .iter()
                .zip(h.v.iter())
                .map(|(p, hp)| p.use_hint(gamma2, hp))
                .collect(),
        }
    }
}

/// Multiply every polynomial of `polys`, given by its coefficients, pointwise
/// by `c` (NTT domain, Montgomery product).
#[must_use]
pub(crate) fn pointwise_poly_montgomery<'a>(
    polys: impl Iterator<Item = &'a Coefficients>,
    c: &Poly,
) -> PolyVec {
    PolyVec {
        v: polys
            .map(|poly| Poly::pointwise_montgomery(&c.c, poly))
            .collect(),
    }
}

/// NTT-domain dot product with Montgomery products of the polynomials of
/// `a`, given by their coefficients, and those of `b`. Coefficients are
/// accumulated lazily then `reduce32`-normalized by the caller if needed.
/// `k, l <= 8` keeps sums far inside `i32`.
pub(crate) fn dot_montgomery<'a>(
    a: impl ExactSizeIterator<Item = &'a Coefficients>,
    b: &PolyVec,
) -> Poly {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = Poly::default();
    for (pa, pb) in a.zip(b.v.iter()) {
        let t = Poly::pointwise_montgomery(pa, &pb.c);
        acc.add_assign(&t);
    }
    acc
}

/// `A * s` for NTT-domain `s` and the matrix whose entries are `entries`,
/// given by their coefficients in row-major order with rows of the length
/// of `s`; output is NTT-domain, lazy coefficients (callers `reduce()`
/// before the inverse transform).
pub(crate) fn mul_montgomery(entries: &[Coefficients], s: &PolyVec) -> PolyVec {
    PolyVec {
        v: entries
            .chunks_exact(s.len())
            .map(|row| dot_montgomery(row.iter(), s))
            .collect(),
    }
}

/// `k x l` matrix in the NTT domain (rows of length `l`).
#[cfg(any(test, feature = "signing", feature = "test-utils"))]
#[derive(Clone, Debug)]
pub struct Matrix {
    pub rows: Vec<PolyVec>,
}

#[cfg(feature = "signing")]
impl Matrix {
    /// `A * s` for NTT-domain `s`; output is NTT-domain, lazy
    /// coefficients (callers `reduce()` before the inverse transform).
    pub(crate) fn mul_montgomery(&self, s: &PolyVec) -> PolyVec {
        PolyVec {
            v: self
                .rows
                .iter()
                .map(|row| dot_montgomery(row.v.iter().map(|p| &p.c), s))
                .collect(),
        }
    }
}

#[cfg(feature = "signing")]
impl zeroize::Zeroize for PolyVec {
    fn zeroize(&mut self) {
        for p in &mut self.v {
            zeroize::Zeroize::zeroize(&mut p.c);
        }
    }
}
#[cfg(feature = "signing")]
impl zeroize::ZeroizeOnDrop for PolyVec {}
impl PolyVec {
    /// Read the polynomials in vector order.
    #[must_use]
    pub fn polys(&self) -> &[Poly] {
        &self.v
    }
}
