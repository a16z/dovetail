//! Candidate arithmetic kernels for the scalar Booleanity-defect sumcheck.
//!
//! All choices implement identical field equations. `Deferred` accumulates
//! integer products in the pinned field backend before reducing. `Packed`
//! uses that backend's compile-time SIMD packing, without transmuting field
//! objects or allocating a packed copy of the source. Native builds select
//! AVX-512/AVX2 or NEON; a generic x86 build has width one and falls back.
//! A native build as a whole still requires its compiler-selected CPU ISA.
use crate::field::{E, F};
use jolt_field::{Fold, Packed, Ring, Unreduced, WithPacking, Zero};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    #[default]
    Scalar,
    Deferred,
    Packed,
}

thread_local! {
    static SELECTED: std::cell::Cell<Backend> = const { std::cell::Cell::new(Backend::Scalar) };
}

#[must_use]
// Kernel dispatch reads this in hot loops; the closure form keeps their generated code as measured.
#[allow(clippy::redundant_closure_for_method_calls)]
pub fn selected() -> Backend {
    SELECTED.with(|b| b.get())
}

/// Scope a kernel choice to the current thread; restore it on unwinding.
pub fn with_backend<T>(backend: Backend, f: impl FnOnce() -> T) -> T {
    struct Restore(Backend);
    impl Drop for Restore {
        fn drop(&mut self) {
            SELECTED.with(|b| b.set(self.0));
        }
    }
    let _restore = Restore(SELECTED.with(|b| b.replace(backend)));
    f()
}

type PF = <F as WithPacking>::Packing;
type Product = <F as Unreduced>::Product;
const BLOCK: usize = 1024;

#[must_use]
pub const fn packed_width() -> usize {
    PF::WIDTH
}

/// Check the ISA needed by the packing selected when jolt-field was compiled.
/// This is a dispatch guard, not a promise that a `target-cpu=native` binary
/// can run on an older CPU: other compiled code can use that ISA as well.
#[must_use]
pub fn packed_available() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512dq"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(all(target_feature = "avx512f", target_feature = "avx512dq"))
    ))]
    {
        return std::arch::is_x86_feature_detected!("avx2");
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        PF::WIDTH > 1
    }
}

/// Returns `(sum l*(l-1), sum (r-l)^2)` for the two halves.
#[must_use]
pub fn dense_coefficients(xs: &[E], backend: Backend) -> (E, E) {
    // A fully bound source has no remaining pairs. Preserve ScalarSource's
    // convention when a caller asks for statistics after the last round.
    if xs.len() <= 1 {
        return (E::zero(), E::zero());
    }
    assert!(xs.len().is_multiple_of(2));
    let half = xs.len() / 2;
    match backend {
        Backend::Scalar => scalar_coefficients(half, |i| (xs[i], xs[i + half])),
        Backend::Deferred => deferred_coefficients(half, |i| (xs[i], xs[i + half])),
        Backend::Packed if packed_available() => packed_coefficients(xs),
        Backend::Packed => deferred_coefficients(half, |i| (xs[i], xs[i + half])),
    }
}

/// Fold in place. Scalar/deferred use the existing backend Fold matrix;
/// packed uses parallel base-coordinate arithmetic with a fixed challenge.
pub fn fold(xs: &mut Vec<E>, r: E, backend: Backend) {
    assert!(xs.len() >= 2 && xs.len().is_multiple_of(2));
    let half = xs.len() / 2;
    let mut i = 0;
    if backend == Backend::Packed && packed_available() {
        let r = Pair::broadcast(r);
        while i + PF::WIDTH <= half {
            let l = Pair::load(xs, i);
            let h = Pair::load(xs, i + half);
            l.fold(h, r).store(xs, i);
            i += PF::WIDTH;
        }
    }
    let context = E::precompute(r);
    for i in i..half {
        xs[i] = E::fold_one(&context, xs[i], xs[i + half]);
    }
    xs.truncate(half);
}

/// Fold and compute the next round's two coefficients in the same traversal.
/// Reads all four quarters before writing, including in a SIMD block.
pub fn fold_and_coefficients(xs: &mut Vec<E>, r: E, backend: Backend) -> (E, E) {
    assert!(xs.len() >= 4 && xs.len().is_multiple_of(4));
    let quarter = xs.len() / 4;
    if backend == Backend::Packed && packed_available() {
        return packed_fold_and_coefficients(xs, r);
    }
    let context = E::precompute(r);
    let mut endpoints = |i| {
        let l = E::fold_one(&context, xs[i], xs[i + 2 * quarter]);
        let h = E::fold_one(&context, xs[i + quarter], xs[i + 3 * quarter]);
        xs[i] = l;
        xs[i + quarter] = h;
        (l, h)
    };
    let result = if backend == Backend::Scalar {
        scalar_coefficients(quarter, &mut endpoints)
    } else {
        deferred_coefficients(quarter, &mut endpoints)
    };
    xs.truncate(2 * quarter);
    result
}

fn scalar_coefficients(n: usize, mut endpoint: impl FnMut(usize) -> (E, E)) -> (E, E) {
    let (mut c0, mut c2) = (E::zero(), E::zero());
    for i in 0..n {
        let (l, r) = endpoint(i);
        let d = r - l;
        c0 += l.square() - l;
        c2 += d.square();
    }
    (c0, c2)
}

/// Two widening base products per extension square, with no product reduction
/// inside the loop. For u^2=2, set A=(a+b)(a+2b), B=ab; x²=(A-3B,2B).
/// The additions forming A are field additions, so only the equality modulo
/// p is intended. Each Product stores separate u128 sums of u64 limbs. With
/// <=1024 products every limb is <2^74, far below the 2^128 limit. Source
/// coordinate sums satisfy the same bound. Subtractions occur after reduction,
/// never in a supposedly nonnegative wide accumulator.
pub(crate) fn deferred_coefficients(n: usize, mut endpoint: impl FnMut(usize) -> (E, E)) -> (E, E) {
    let (mut c0, mut c2) = (E::zero(), E::zero());
    for start in (0..n).step_by(BLOCK) {
        let mut l_acc = [Product::zero(); 2];
        let mut d_acc = [Product::zero(); 2];
        let mut linear = [0u128; 2];
        for i in start..(start + BLOCK).min(n) {
            let (l, r) = endpoint(i);
            accumulate_square(&mut l_acc, l);
            accumulate_square(&mut d_acc, r - l);
            linear[0] += u128::from(l.c0().to_canonical_u64());
            linear[1] += u128::from(l.c1().to_canonical_u64());
        }
        c0 += reduce_square(l_acc)
            - E::new(
                crate::verifier_lookup::reduce_wide(linear[0]),
                crate::verifier_lookup::reduce_wide(linear[1]),
            );
        c2 += reduce_square(d_acc);
    }
    (c0, c2)
}

#[inline(always)]
fn accumulate_square(acc: &mut [Product; 2], x: E) {
    let a = x.c0();
    let b = x.c1();
    acc[0] += (a + b).mul_unreduced(a + b + b);
    acc[1] += a.mul_unreduced(b);
}

#[inline(always)]
fn reduce_square(acc: [Product; 2]) -> E {
    let a = F::reduce_product(acc[0]);
    let b = F::reduce_product(acc[1]);
    E::new(a - (b + b + b), b + b)
}

#[derive(Clone, Copy)]
struct Pair {
    a: PF,
    b: PF,
}

impl Pair {
    #[inline(always)]
    fn from_fn(f: impl Fn(usize) -> E) -> Self {
        Self {
            a: PF::from_fn(|j| f(j).c0()),
            b: PF::from_fn(|j| f(j).c1()),
        }
    }
    #[inline(always)]
    fn load(xs: &[E], at: usize) -> Self {
        // Access only through canonical field coordinates. In particular avoid
        // Ext2::Packing::from_fn, which allocates a Vec for every lane group.
        Self {
            a: PF::from_fn(|j| xs[at + j].c0()),
            b: PF::from_fn(|j| xs[at + j].c1()),
        }
    }
    #[inline(always)]
    fn store(self, xs: &mut [E], at: usize) {
        for j in 0..PF::WIDTH {
            xs[at + j] = E::new(self.a.extract(j), self.b.extract(j));
        }
    }
    #[inline(always)]
    fn broadcast(x: E) -> Self {
        Self {
            a: PF::broadcast(x.c0()),
            b: PF::broadcast(x.c1()),
        }
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self {
            a: self.a + other.a,
            b: self.b + other.b,
        }
    }
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Self {
            a: self.a - other.a,
            b: self.b - other.b,
        }
    }
    #[inline(always)]
    fn square(self) -> Self {
        let ab = self.a * self.b;
        Self {
            a: (self.a + self.b) * (self.a + self.b + self.b) - (ab + ab + ab),
            b: ab + ab,
        }
    }
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        let v0 = self.a * other.a;
        let v1 = self.b * other.b;
        let cross = (self.a + self.b) * (other.a + other.b);
        Self {
            a: v0 + v1 + v1,
            b: cross - v0 - v1,
        }
    }
    #[inline(always)]
    fn fold(self, other: Self, r: Self) -> Self {
        let d = other.sub(self);
        // Three-product Karatsuba; challenge broadcasts are outside the loop.
        let v0 = r.a * d.a;
        let v1 = r.b * d.b;
        let cross = (r.a + r.b) * (d.a + d.b);
        self.add(Self {
            a: v0 + v1 + v1,
            b: cross - v0 - v1,
        })
    }
    fn sum(self) -> E {
        let mut result = E::zero();
        for j in 0..PF::WIDTH {
            result += E::new(self.a.extract(j), self.b.extract(j));
        }
        result
    }
}

/// A packed weighted quadratic for one equality-weight block. If
/// `need_linear` is false, coefficient one is left zero for claim recovery.
/// The endpoint callback must be pure: packing can read each endpoint more
/// than once through its separate canonical-coordinate accessors.
pub fn weighted_coefficients(
    weights: &[E],
    endpoint: impl Fn(usize) -> (E, E),
    need_linear: bool,
) -> [E; 3] {
    let zero = Pair::broadcast(E::zero());
    let one = Pair::broadcast(E::from_u64(1));
    let mut result = [zero; 3];
    let mut i = 0;
    if packed_available() {
        while i + PF::WIDTH <= weights.len() {
            let w = Pair::load(weights, i);
            let l = Pair::from_fn(|j| endpoint(i + j).0);
            let d = Pair::from_fn(|j| endpoint(i + j).1).sub(l);
            result[0] = result[0].add(w.mul(l.square().sub(l)));
            result[2] = result[2].add(w.mul(d.square()));
            if need_linear {
                result[1] = result[1].add(w.mul(d.mul(l.add(l).sub(one))));
            }
            i += PF::WIDTH;
        }
    }
    let mut result = result.map(Pair::sum);
    for (j, &weight) in weights.iter().enumerate().skip(i) {
        let (l, r) = endpoint(j);
        let d = r - l;
        result[0] += weight * (l.square() - l);
        result[2] += weight * d.square();
        if need_linear {
            result[1] += weight * d * (l + l - E::from_u64(1));
        }
    }
    result
}

fn packed_coefficients(xs: &[E]) -> (E, E) {
    let half = xs.len() / 2;
    let mut c0 = Pair::broadcast(E::zero());
    let mut c2 = c0;
    let mut i = 0;
    while i + PF::WIDTH <= half {
        let l = Pair::load(xs, i);
        let d = Pair::load(xs, i + half).sub(l);
        c0 = c0.add(l.square().sub(l));
        c2 = c2.add(d.square());
        i += PF::WIDTH;
    }
    let tail = scalar_coefficients(half - i, |j| (xs[i + j], xs[half + i + j]));
    (c0.sum() + tail.0, c2.sum() + tail.1)
}

fn packed_fold_and_coefficients(xs: &mut Vec<E>, r: E) -> (E, E) {
    let quarter = xs.len() / 4;
    let mut c0 = Pair::broadcast(E::zero());
    let mut c2 = c0;
    let rp = Pair::broadcast(r);
    let mut i = 0;
    while i + PF::WIDTH <= quarter {
        let a = Pair::load(xs, i);
        let b = Pair::load(xs, i + quarter);
        let c = Pair::load(xs, i + 2 * quarter);
        let d = Pair::load(xs, i + 3 * quarter);
        let l = a.fold(c, rp);
        let h = b.fold(d, rp);
        l.store(xs, i);
        h.store(xs, i + quarter);
        c0 = c0.add(l.square().sub(l));
        c2 = c2.add(h.sub(l).square());
        i += PF::WIDTH;
    }
    let context = E::precompute(r);
    let tail = scalar_coefficients(quarter - i, |j| {
        let at = i + j;
        let l = E::fold_one(&context, xs[at], xs[at + 2 * quarter]);
        let h = E::fold_one(&context, xs[at + quarter], xs[at + 3 * quarter]);
        xs[at] = l;
        xs[at + quarter] = h;
        (l, h)
    });
    xs.truncate(2 * quarter);
    (c0.sum() + tail.0, c2.sum() + tail.1)
}

/// Fold a pair of equal-length slices in place: `low[i] <- low[i] + r * (high[i] - low[i])`.
pub(crate) fn fold_chunk(low: &mut [E], high: &[E], r: E) {
    debug_assert_eq!(low.len(), high.len());
    let len = low.len();
    let mut i = 0;
    if packed_available() {
        let rp = Pair::broadcast(r);
        while i + PF::WIDTH <= len {
            let l = Pair::load(low, i);
            let h = Pair::load(high, i);
            l.fold(h, rp).store(low, i);
            i += PF::WIDTH;
        }
    }
    let context = E::precompute(r);
    for k in i..len {
        low[k] = E::fold_one(&context, low[k], high[k]);
    }
}

/// Dense Booleanity coefficients `(sum l*(l-1), sum (h-l)^2)` on equal-length halves.
pub(crate) fn dense_coefficients_slice(low: &[E], high: &[E]) -> (E, E) {
    debug_assert_eq!(low.len(), high.len());
    let len = low.len();
    if packed_available() {
        let mut c0 = Pair::broadcast(E::zero());
        let mut c2 = c0;
        let mut i = 0;
        while i + PF::WIDTH <= len {
            let l = Pair::load(low, i);
            let d = Pair::load(high, i).sub(l);
            c0 = c0.add(l.square().sub(l));
            c2 = c2.add(d.square());
            i += PF::WIDTH;
        }
        let tail = scalar_coefficients(len - i, |j| (low[i + j], high[i + j]));
        return (c0.sum() + tail.0, c2.sum() + tail.1);
    }
    deferred_coefficients(len, |i| (low[i], high[i]))
}

/// Fold four equal-length quarter slices in place (`q0 <- fold(q0, q2, r)`,
/// `q1 <- fold(q1, q3, r)`) and return the next round's Booleanity coefficients
/// `(sum l*(l-1), sum (h-l)^2)` in the same pass.
pub(crate) fn fold_and_coefficients_quarters(
    q0: &mut [E],
    q1: &mut [E],
    q2: &[E],
    q3: &[E],
    r: E,
) -> (E, E) {
    debug_assert_eq!(q0.len(), q1.len());
    debug_assert_eq!(q0.len(), q2.len());
    debug_assert_eq!(q0.len(), q3.len());
    let len = q0.len();
    if packed_available() {
        let mut c0 = Pair::broadcast(E::zero());
        let mut c2 = c0;
        let rp = Pair::broadcast(r);
        let mut i = 0;
        while i + PF::WIDTH <= len {
            let a = Pair::load(q0, i);
            let b = Pair::load(q1, i);
            let c = Pair::load(q2, i);
            let d = Pair::load(q3, i);
            let l = a.fold(c, rp);
            let h = b.fold(d, rp);
            l.store(q0, i);
            h.store(q1, i);
            c0 = c0.add(l.square().sub(l));
            c2 = c2.add(h.sub(l).square());
            i += PF::WIDTH;
        }
        let context = E::precompute(r);
        let tail = scalar_coefficients(len - i, |j| {
            let at = i + j;
            let l = E::fold_one(&context, q0[at], q2[at]);
            let h = E::fold_one(&context, q1[at], q3[at]);
            q0[at] = l;
            q1[at] = h;
            (l, h)
        });
        return (c0.sum() + tail.0, c2.sum() + tail.1);
    }
    let context = E::precompute(r);
    deferred_coefficients(len, |i| {
        let l = E::fold_one(&context, q0[i], q2[i]);
        let h = E::fold_one(&context, q1[i], q3[i]);
        q0[i] = l;
        q1[i] = h;
        (l, h)
    })
}

/// Compute one extension-field dot product using SIMD packing when available.
#[must_use]
pub fn dot_one(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut total = E::zero();
    let mut i = 0;
    if packed_available() {
        let mut acc = Pair::broadcast(E::zero());
        while i + PF::WIDTH <= n {
            acc = acc.add(Pair::load(a, i).mul(Pair::load(b, i)));
            i += PF::WIDTH;
        }
        total = acc.sum();
    }
    for k in i..n {
        total += a[k] * b[k];
    }
    total
}

/// Compute three or four extension-field dot products sharing one input slice
/// `row` in a single SIMD pass. When `w3` is `None`, the fourth entry is zero.
#[must_use]
pub fn dot_four(row: &[E], w0: &[E], w1: &[E], w2: &[E], w3: Option<&[E]>) -> [E; 4] {
    let n = row.len();
    assert_eq!(w0.len(), n);
    assert_eq!(w1.len(), n);
    assert_eq!(w2.len(), n);
    if let Some(w3) = w3 {
        assert_eq!(w3.len(), n);
    }
    let mut out = [E::zero(); 4];
    let mut i = 0;
    if packed_available() {
        let zero = Pair::broadcast(E::zero());
        let (mut a0, mut a1, mut a2) = (zero, zero, zero);
        if let Some(w3) = w3 {
            let mut a3 = zero;
            while i + PF::WIDTH <= n {
                let u = Pair::load(row, i);
                a0 = a0.add(u.mul(Pair::load(w0, i)));
                a1 = a1.add(u.mul(Pair::load(w1, i)));
                a2 = a2.add(u.mul(Pair::load(w2, i)));
                a3 = a3.add(u.mul(Pair::load(w3, i)));
                i += PF::WIDTH;
            }
            out[3] = a3.sum();
        } else {
            while i + PF::WIDTH <= n {
                let u = Pair::load(row, i);
                a0 = a0.add(u.mul(Pair::load(w0, i)));
                a1 = a1.add(u.mul(Pair::load(w1, i)));
                a2 = a2.add(u.mul(Pair::load(w2, i)));
                i += PF::WIDTH;
            }
        }
        out[0] = a0.sum();
        out[1] = a1.sum();
        out[2] = a2.sum();
    }
    if let Some(w3) = w3 {
        for k in i..n {
            let u = row[k];
            out[0] += u * w0[k];
            out[1] += u * w1[k];
            out[2] += u * w2[k];
            out[3] += u * w3[k];
        }
    } else {
        for k in i..n {
            let u = row[k];
            out[0] += u * w0[k];
            out[1] += u * w1[k];
            out[2] += u * w2[k];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::MODULUS;
    use jolt_field::One;

    fn mixed_bits(n: usize) -> Vec<u8> {
        let mut state = 0x8c3c_010c_b475_4c91u64;
        (0..n)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state.rotate_left((i % 64) as u32) ^ i as u64) & 1) as u8
            })
            .collect()
    }

    #[test]
    fn backend_scope_restores_after_nesting_and_unwinding() {
        let initial = selected();
        with_backend(Backend::Deferred, || {
            assert_eq!(selected(), Backend::Deferred);
            with_backend(Backend::Packed, || assert_eq!(selected(), Backend::Packed));
            assert_eq!(selected(), Backend::Deferred);
            let panic = std::panic::catch_unwind(|| {
                with_backend(Backend::Packed, || {
                    assert_eq!(selected(), Backend::Packed);
                    panic!("deliberate test of backend scope restoration");
                });
            });
            assert!(panic.is_err());
            assert_eq!(selected(), Backend::Deferred);
        });
        assert_eq!(selected(), initial);
    }

    fn fold_reference(xs: &mut Vec<E>, r: E) {
        let (lo, hi) = xs.split_at(xs.len() / 2);
        *xs = lo.iter().zip(hi).map(|(&x, &y)| x + r * (y - x)).collect();
    }

    #[test]
    fn weighted_rounds_match_dense_reference_across_backends() {
        let bits = mixed_bits(1 << 12);
        let challenges = values(12, false);
        for degenerate in [false, true] {
            let mut eq = values(12, false);
            if degenerate {
                eq[0] = E::one();
                eq[5] = E::zero();
                eq[8] = E::one();
            }
            for backend in [Backend::Scalar, Backend::Deferred, Backend::Packed] {
                let mut xs: Vec<_> = bits.iter().map(|&b| E::from_u64(u64::from(b))).collect();
                let mut dense = xs.clone();
                for (round, &r) in challenges.iter().enumerate() {
                    let weights = crate::engine::eq_table(&eq[round + 1..]);
                    let half = weights.len();
                    let coeff = weighted_coefficients(&weights, |i| (xs[i], xs[i + half]), true);
                    fold_reference(&mut dense, r);
                    let expected = dense
                        .iter()
                        .zip(weights)
                        .fold(E::zero(), |acc, (&x, w)| acc + w * x * (x - E::one()));
                    assert_eq!(coeff[0] + r * (coeff[1] + r * coeff[2]), expected);
                    fold(&mut xs, r, backend);
                    assert_eq!(xs, dense);
                }
            }
        }
    }

    /// Dense polynomial reference independent of the fused source, prefix,
    /// startup and extension-kernel implementations. Explicitly construct W on
    /// the Boolean cube, then multiply the two affine restrictions each round.
    fn dense_projection_reference(
        bits: &[u8],
        projection: &crate::projection::Projection,
        lambda: &[E],
        challenges: &[E],
    ) -> (Vec<[E; 3]>, E) {
        use crate::projection::VerifierStrategy;
        let log_n = bits.len().ilog2() as usize;
        let mut xs: Vec<_> = bits.iter().map(|&b| E::from_u64(u64::from(b))).collect();
        let mut ws: Vec<_> = (0..bits.len())
            .map(|i| {
                let point: Vec<_> = (0..log_n)
                    .rev()
                    .map(|bit| E::from_u64(((i >> bit) & 1) as u64))
                    .collect();
                projection
                    .verifier_eval(&point, lambda, VerifierStrategy::Reference)
                    .unwrap()
            })
            .collect();
        let mut rounds = Vec::with_capacity(log_n);
        while xs.len() > 1 {
            let half = xs.len() / 2;
            let mut coefficients = [E::zero(); 3];
            for i in 0..half {
                let x = xs[i];
                let dx = xs[i + half] - x;
                let w = ws[i];
                let dw = ws[i + half] - w;
                coefficients[0] += x * (x - E::one() + w);
                coefficients[1] += dx * (x - E::one() + w) + x * (dx + dw);
                coefficients[2] += dx * (dx + dw);
            }
            let challenge = challenges[rounds.len()];
            fold_reference(&mut xs, challenge);
            fold_reference(&mut ws, challenge);
            rounds.push(coefficients);
        }
        (rounds, xs[0])
    }

    #[test]
    fn full_projection_matches_dense_reference_across_startups() {
        use crate::{
            engine::{output_claim, Prover, SAMPLER},
            packed_bits::PackedBits,
            packed_projection::PackedProjection,
            projection::{Config, ForwardStrategy},
        };
        for (groups, widths, radices) in [
            (2, vec![3, 5, 3], vec![16, 16, 16]),
            (2, vec![3, 5, 3], vec![8, 4, 4]),
            (2, vec![3, 2, 3], vec![4, 4, 4]),
            (1, vec![3], vec![8]),
            (3, vec![5, 3], vec![8, 16]),
            (3, vec![5, 3], vec![16, 8]),
        ] {
            let config = Config {
                groups,
                widths,
                radices,
            };
            let n = config.validate().unwrap();
            let bits = mixed_bits(n);
            let packed = PackedBits::from_bytes(&bits).unwrap();
            let projection = PackedProjection::sample(config, [0x7b; 32], SAMPLER).unwrap();
            let eager = projection.as_eager_reference();
            let forward = projection.forward_packed(&packed).unwrap();
            let reference = eager
                .forward_bits(&bits, ForwardStrategy::PackedBits)
                .unwrap();
            assert_eq!(forward.outputs, reference.outputs);
            assert_eq!(forward.prefixes, reference.prefixes);
            let lambda = values(projection.config.outputs(), false);
            let challenges = values(n.ilog2() as usize, true);
            let (rounds, terminal) =
                dense_projection_reference(&bits, &eager, &lambda, &challenges);
            for startup in 0..=challenges.len().saturating_sub(6) {
                let mut prover =
                    Prover::new(&packed, &projection, &forward, &lambda, startup).unwrap();
                let mut claim = output_claim(&forward.outputs, &lambda).unwrap();
                for (&r, &expected) in challenges.iter().zip(&rounds) {
                    let (c0, c2) = prover.coefficients().unwrap();
                    let c1 = claim - c0 - c0 - c2;
                    assert_eq!([c0, c1, c2], expected);
                    claim = c0 + r * (c1 + r * c2);
                    prover.bind(r).unwrap();
                }
                assert_eq!(prover.terminal(), Some(terminal));
                let w = projection.verifier_eval(&challenges, &lambda).unwrap();
                assert_eq!(claim, terminal * (terminal - E::one() + w));
                let bad = terminal + E::one();
                assert_ne!(claim, bad * (bad - E::one() + w));
            }
        }
    }

    fn values(n: usize, near_modulus: bool) -> Vec<E> {
        let mut state = 0x6_5432_1765_4321_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            F::from_u64(if near_modulus {
                MODULUS - 1 - state % 128
            } else {
                state % MODULUS
            })
        };
        (0..n).map(|_| E::new(next(), next())).collect()
    }

    #[test]
    fn extension_candidates_match_independent_formulas() {
        // Non-power-of-two sizes exercise vector tails and accumulator-block
        // boundaries. Endpoints near p test carries, never just small values.
        for n in [4, 12, 28, 32, 60, 4092, 4096, 4100, 8196] {
            for near_modulus in [false, true] {
                let xs = values(n, near_modulus);
                let expected = (0..n / 2).fold((E::zero(), E::zero()), |(a, b), i| {
                    let l = xs[i];
                    let d = xs[i + n / 2] - l;
                    (a + l * (l - E::one()), b + d * d)
                });
                for backend in [Backend::Scalar, Backend::Deferred, Backend::Packed] {
                    assert_eq!(
                        dense_coefficients(&xs, backend),
                        expected,
                        "{backend:?} n={n}"
                    );
                    for r in [
                        E::zero(),
                        E::one(),
                        E::new(F::from_u64(MODULUS - 1), F::from_u64(MODULUS - 2)),
                    ] {
                        let folded: Vec<_> = (0..n / 2)
                            .map(|i| xs[i] + r * (xs[i + n / 2] - xs[i]))
                            .collect();
                        let mut actual = xs.clone();
                        fold(&mut actual, r, backend);
                        assert_eq!(actual, folded, "fold {backend:?} n={n}");
                        let mut actual = xs.clone();
                        let coefficients = fold_and_coefficients(&mut actual, r, backend);
                        assert_eq!(actual, folded, "fused fold {backend:?} n={n}");
                        assert_eq!(
                            coefficients,
                            dense_coefficients(&folded, Backend::Scalar),
                            "fused coefficients {backend:?} n={n}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn extension_candidates_zero_and_constant_tables() {
        for backend in [Backend::Scalar, Backend::Deferred, Backend::Packed] {
            assert_eq!(dense_coefficients(&[], backend), (E::zero(), E::zero()));
            assert_eq!(
                dense_coefficients(&[E::one()], backend),
                (E::zero(), E::zero())
            );
        }
        for value in [
            E::zero(),
            E::one(),
            E::new(F::from_u64(MODULUS - 1), F::from_u64(MODULUS - 1)),
        ] {
            let xs = vec![value; 4096];
            let expected = (E::from_u64(2048) * value * (value - E::one()), E::zero());
            for backend in [Backend::Scalar, Backend::Deferred, Backend::Packed] {
                assert_eq!(dense_coefficients(&xs, backend), expected);
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn weighted_candidates_match_scalar_with_and_without_linear_term() {
        for n in [1, 3, 8, 17, 255, 256, 257, 1025] {
            for near_modulus in [false, true] {
                let weights = values(n, near_modulus);
                let source = values(2 * n, near_modulus);
                let endpoint = |i| (source[i], source[i + n]);
                for need_linear in [false, true] {
                    let mut expected = [E::zero(); 3];
                    for i in 0..n {
                        let (l, r) = endpoint(i);
                        let d = r - l;
                        expected[0] += weights[i] * l * (l - E::one());
                        expected[2] += weights[i] * d * d;
                        if need_linear {
                            expected[1] += weights[i] * d * (l + l - E::one());
                        }
                    }
                    assert_eq!(
                        weighted_coefficients(&weights, endpoint, need_linear),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn dot_four_and_quarter_fold_match_scalar() {
        for n in [1, 7, 8, 15, 256, 263] {
            for near_modulus in [false, true] {
                let row = values(n, near_modulus);
                let w0 = values(n, !near_modulus);
                let w1: Vec<E> = values(n, near_modulus).into_iter().rev().collect();
                let w2: Vec<E> = (0..n).map(|i| row[i] + w0[i]).collect();
                let w3: Vec<E> = (0..n).map(|i| w1[i] - w0[i]).collect();
                let mut exp = [E::zero(); 4];
                for i in 0..n {
                    exp[0] += row[i] * w0[i];
                    exp[1] += row[i] * w1[i];
                    exp[2] += row[i] * w2[i];
                    exp[3] += row[i] * w3[i];
                }
                assert_eq!(dot_four(&row, &w0, &w1, &w2, Some(&w3)), exp);
                assert_eq!(dot_one(&row, &w0), exp[0]);
                assert_eq!(dot_one(&row, &w3), exp[3]);
                assert_eq!(
                    dot_four(&row, &w0, &w1, &w2, None),
                    [exp[0], exp[1], exp[2], E::zero()]
                );
            }
        }
        let r = E::new(F::from_u64(19), F::from_u64(37));
        for quarter in [1, 7, 8, 16, 65] {
            let mut xs = values(4 * quarter, true);
            let mut expected_xs = xs.clone();
            fold(&mut expected_xs, r, Backend::Scalar);
            let expected_c = dense_coefficients(&expected_xs, Backend::Scalar);
            let (low, high) = xs.split_at_mut(2 * quarter);
            let (q0, q1) = low.split_at_mut(quarter);
            let (q2, q3) = high.split_at(quarter);
            let actual_c = fold_and_coefficients_quarters(q0, q1, q2, q3, r);
            xs.truncate(2 * quarter);
            assert_eq!(xs, expected_xs);
            assert_eq!(actual_c, expected_c);
        }
    }
}
