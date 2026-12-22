//! Negacyclic number-theoretic transform over `Z_q[X]/(X^256 + 1)`.
//!
//! Layout follows FIPS 204 (and the pq-crystals reference): the forward
//! transform consumes twiddles `zeta^brv8(k)` for `k = 1..256` in
//! Montgomery form, producing the standard bit-reversed NTT-domain
//! order. This layout is normative, not an implementation detail:
//! `ExpandA` emits matrix coefficients directly in this domain, so any
//! deviation changes scheme outputs.
//!
//! The twiddle table is built by a `const fn` from `zeta = 1753`; no
//! memorized tables. Ring semantics are validated in tests against a
//! schoolbook negacyclic multiplier.
//!
//! On `aarch64` builds with NEON the two transforms and the sums of pointwise
//! products run in the `neon` module; on `x86_64` builds they dispatch at
//! runtime to AVX-512F or AVX2 in `ntt::x86`; other targets run the scalar
//! functions of this file, which are the reference. Every backend returns the
//! same coefficients bit for bit, so which one runs changes no output of the
//! crate.

use crate::params::{Q, RING_DEGREE};
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
use crate::reduce::montgomery_reduce;

// The crate denies unsafe code, which SIMD intrinsics need; these modules are
// the exceptions and every unsafe block in them carries a safety comment.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[allow(unsafe_code)]
mod neon;
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86;

/// Primitive 512th root of unity mod `q` (FIPS 204).
pub const ZETA: u64 = 1753;

/// Final inverse-NTT scaling factor: `2^64 / 256 mod q` (Montgomery
/// form of `256^{-1}`), applied once per coefficient.
const F: i64 = 41_978; // == 2^56 mod q, verified in tests

/// Bit-reverse an 8-bit value.
const fn brv8(x: usize) -> usize {
    let mut r = 0;
    let mut i = 0;
    while i < 8 {
        r |= ((x >> i) & 1) << (7 - i);
        i += 1;
    }
    r
}

const fn pow_mod(mut b: u64, mut e: u64, m: u64) -> u64 {
    let mut acc = 1u64;
    b %= m;
    while e > 0 {
        if e & 1 == 1 {
            acc = acc * b % m;
        }
        b = b * b % m;
        e >>= 1;
    }
    acc
}

/// `zetas[k] = zeta^brv8(k) * 2^32 mod q`, **centered** representatives
/// (`|zeta| <= q/2`). Centering is load-bearing: it halves the twiddle
/// magnitude so that `zeta * coefficient` stays inside Montgomery
/// reduction's valid input range for lazily-grown coefficients.
const fn build_zetas() -> [i32; RING_DEGREE] {
    let mut z = [0i32; RING_DEGREE];
    let mut k = 0;
    while k < RING_DEGREE {
        let p = pow_mod(ZETA, brv8(k) as u64, Q as u64);
        let m = (((p as u128) << 32) % (Q as u128)) as i64;
        let centered = if m > ((Q as i64) - 1) / 2 {
            m - Q as i64
        } else {
            m
        };
        z[k] = centered as i32;
        k += 1;
    }
    z
}

pub(crate) const ZETAS: [i32; RING_DEGREE] = build_zetas();

/// In-place forward NTT. Input coefficients must satisfy
/// `|a_i| < q`; output coefficients satisfy `|a_i| < 9q` (lazy).
pub fn ntt(a: &mut [i32; RING_DEGREE]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    neon::forward(a);
    #[cfg(target_arch = "x86_64")]
    x86::forward(a);
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        target_arch = "x86_64"
    )))]
    ntt_scalar(a);
}

/// The scalar forward transform: the reference for every other form, and
/// the fallback when neither `AArch64` NEON nor x86-64 AVX2/AVX-512F is selected.
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
fn ntt_scalar(a: &mut [i32; RING_DEGREE]) {
    let mut k = 0usize;
    let mut len = 128usize;
    while len > 0 {
        let mut start = 0usize;
        while start < RING_DEGREE {
            k += 1;
            let zeta = i64::from(ZETAS[k]);
            let mut j = start;
            while j < start + len {
                let t = montgomery_reduce(zeta * i64::from(a[j + len]));
                a[j + len] = a[j] - t;
                a[j] += t;
                j += 1;
            }
            start += 2 * len;
        }
        len >>= 1;
    }
}

/// In-place inverse NTT, including the `256^{-1}` scaling and the
/// Montgomery factor so that `invntt(ntt(a)) == a * 2^32 mod q`
/// composed with pointwise Montgomery multiplication stays in the
/// plain domain.
///
/// Precondition: `|a_i| <= 6283008` (the `reduce32` output range).
/// Coefficients grow by up to 2x per layer (8 layers, factor 256), so
/// this bound keeps everything inside `i32` and every twiddle product
/// inside Montgomery range. Callers accumulate sums first, `reduce32`,
/// then call this. Output `|a_i| < q`.
pub fn invntt_tomont(a: &mut [i32; RING_DEGREE]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    neon::inverse(a);
    #[cfg(target_arch = "x86_64")]
    x86::inverse(a);
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        target_arch = "x86_64"
    )))]
    invntt_tomont_scalar(a);
}

/// The scalar inverse transform: the reference for every other form, and
/// the fallback when neither `AArch64` NEON nor x86-64 AVX2/AVX-512F is selected.
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
fn invntt_tomont_scalar(a: &mut [i32; RING_DEGREE]) {
    let mut k = RING_DEGREE;
    let mut len = 1usize;
    while len < RING_DEGREE {
        let mut start = 0usize;
        while start < RING_DEGREE {
            k -= 1;
            let zeta = -i64::from(ZETAS[k]);
            let mut j = start;
            while j < start + len {
                let t = a[j];
                a[j] = t + a[j + len];
                a[j + len] = t - a[j + len];
                a[j + len] = montgomery_reduce(zeta * i64::from(a[j + len]));
                j += 1;
            }
            start += 2 * len;
        }
        len <<= 1;
    }
    for c in a.iter_mut() {
        *c = montgomery_reduce(F * i64::from(*c));
    }
}

/// `sum[i] += montgomery_reduce(x[i] * y[i])` for every coefficient: the
/// pointwise product of two polynomials of the transform domain, added to
/// `sum`. With `|x[i] * y[i]| <= 2^31 q` each product is below `2q` in
/// magnitude; the caller keeps the sums inside `i32`.
pub(crate) fn add_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    neon::add_products(sum, x, y);
    #[cfg(target_arch = "x86_64")]
    x86::add_products(sum, x, y);
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        target_arch = "x86_64"
    )))]
    add_products_scalar(sum, x, y);
}

/// The scalar sum of products: the reference for every other form, and
/// the fallback when neither `AArch64` NEON nor x86-64 AVX2/AVX-512F is selected.
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
fn add_products_scalar(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    for ((sum, &x), &y) in sum.iter_mut().zip(x).zip(y) {
        *sum += montgomery_reduce(i64::from(x) * i64::from(y));
    }
}

/// `sum[i] += montgomery_reduce(x[255 - i] * y[i])` for every coefficient:
/// reversing `x` in the transform domain gives the product with `x(1/X)`.
/// Keep each input product within `2^31 q` in magnitude and each sum
/// within `i32`. The reduced products have magnitude below `2q`.
pub fn add_reversed_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    neon::add_reversed_products(sum, x, y);
    #[cfg(target_arch = "x86_64")]
    x86::add_reversed_products(sum, x, y);
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        target_arch = "x86_64"
    )))]
    add_reversed_products_scalar(sum, x, y);
}

/// The scalar sum of products with one factor reversed: the reference for
/// every other form, and the fallback when neither `AArch64` NEON nor x86-64
/// AVX2/AVX-512F is selected.
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
fn add_reversed_products_scalar(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    for ((sum, &x), &y) in sum.iter_mut().zip(x.iter().rev()).zip(y) {
        *sum += montgomery_reduce(i64::from(x) * i64::from(y));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::{caddq, reduce32, QI, QINV};
    fn freeze(x: i32) -> i32 {
        caddq(reduce32(x))
    }

    fn schoolbook_negacyclic(a: &[i32; 256], b: &[i32; 256]) -> [i32; 256] {
        let (qi, mut out) = (i64::from(QI), [0i64; 256]);
        for (i, &ai) in a.iter().enumerate() {
            for (j, &bj) in b.iter().enumerate() {
                let (idx, sign) = if i + j < 256 {
                    (i + j, 1)
                } else {
                    (i + j - 256, -1)
                };
                out[idx] = (out[idx] + sign * i64::from(ai) * i64::from(bj)).rem_euclid(qi);
            }
        }
        let mut r = [0i32; 256];
        for (dst, &src) in r.iter_mut().zip(out.iter()) {
            *dst = src as i32;
        }
        r
    }

    fn rng_poly(seed: u64) -> [i32; 256] {
        // Deterministic LCG poly with canonical coefficients.
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut p = [0i32; 256];
        for c in &mut p {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *c = ((s >> 33) % QI as u64) as i32;
        }
        p
    }

    #[test]
    fn zeta_table_spot_values() {
        // Independently derived (python: (1753^brv8(k) << 32) % q, centered).
        // Entries 1 and 2 also match the published reference table.
        assert_eq!(ZETAS[0], -4_186_625);
        assert_eq!(ZETAS[1], 25_847);
        assert_eq!(ZETAS[2], -2_608_894);
        assert_eq!(ZETAS[3], -518_909);
        assert_eq!(ZETAS[4], 237_124);
        assert_eq!(ZETAS[128], 2_091_667);
        assert_eq!(ZETAS[255], 1_976_782);
        for &z in &ZETAS {
            assert!(z.abs() <= (QI - 1) / 2, "twiddles must be centered");
        }
    }

    #[test]
    fn ntt_invntt_roundtrip_is_identity() {
        for seed in 0..8u64 {
            let orig = rng_poly(seed);
            let mut a = orig;
            ntt(&mut a);
            invntt_tomont(&mut a);
            // invntt_tomont leaves an extra factor 2^32; strip it with a
            // Montgomery reduce of a*1 (i.e. multiply by R^{-1}).
            for (got, &want) in a.iter().zip(orig.iter()) {
                let plain = freeze(montgomery_reduce(i64::from(*got)));
                assert_eq!(plain, want);
            }
        }
    }

    #[test]
    fn ntt_pointwise_matches_schoolbook() {
        for seed in 0..4u64 {
            let pa = rng_poly(seed * 2 + 1);
            let pb = rng_poly(seed * 2 + 2);
            let want = schoolbook_negacyclic(&pa, &pb);

            let (mut a, mut b) = (pa, pb);
            ntt(&mut a);
            ntt(&mut b);
            let mut c = [0i32; 256];
            for i in 0..256 {
                // a*b*R^{-1} in NTT domain
                c[i] = montgomery_reduce(i64::from(a[i]) * i64::from(b[i]));
            }
            invntt_tomont(&mut c);
            // Domains: pointwise gave X*R^{-1}; invntt_tomont multiplied
            // by R; net factor is exactly 1.
            for i in 0..256 {
                assert_eq!(freeze(c[i]), want[i], "coeff {i} seed {seed}");
            }
        }
    }

    #[test]
    fn lazy_ranges_hold() {
        use crate::reduce::reduce32;
        // Worst-ish case: all coefficients at q-1.
        let mut a = [QI - 1; 256];
        ntt(&mut a);
        for &c in &a {
            assert!(i64::from(c).abs() < 9 * i64::from(QI));
        }
        // Real pipelines reduce32 before the inverse transform.
        for c in &mut a {
            *c = reduce32(*c);
        }
        invntt_tomont(&mut a);
        for &c in &a {
            assert!(i64::from(c).abs() < i64::from(QI));
        }
    }

    type Transform = fn(&mut [i32; 256]);

    /// Nanoseconds per call of `transform` on fresh copies of `input`: the
    /// best of several timings on this thread. The copy of the input (1 KiB)
    /// is inside the timed loop, the same for every transform.
    fn nanoseconds(transform: Transform, input: &[i32; 256]) -> f64 {
        const CALLS: u32 = 200_000;
        let mut best = f64::INFINITY;
        for _ in 0..7 {
            let started = std::time::Instant::now();
            for _ in 0..CALLS {
                let mut a = std::hint::black_box(*input);
                transform(&mut a);
                std::hint::black_box(&a);
            }
            best = best.min(started.elapsed().as_secs_f64() * 1e9 / f64::from(CALLS));
        }
        best
    }

    fn print_rate(name: &str, scalar: Transform, selected: Transform, input: &[i32; 256]) {
        let reference = nanoseconds(scalar, input);
        let built = nanoseconds(selected, input);
        let ratio = reference / built;
        println!("{name}: scalar {reference:.1} ns, selected {built:.1} ns, ratio {ratio:.2}");
    }

    /// The scalar reference against the transform that the process selects:
    /// the NEON form on aarch64, the level of the dispatcher on `x86_64` and
    /// the scalar form itself elsewhere, where a ratio near 1 checks the
    /// instrument. Not a correctness test.
    #[test]
    #[ignore = "prints nanoseconds per transform; run alone in a release build"]
    fn transform_rates() {
        let forward_input = rng_poly(1);
        let mut inverse_input = forward_input;
        ntt_scalar(&mut inverse_input);
        for c in &mut inverse_input {
            *c = reduce32(*c);
        }
        print_rate("forward", ntt_scalar, ntt, &forward_input);
        print_rate(
            "inverse",
            invntt_tomont_scalar,
            invntt_tomont,
            &inverse_input,
        );
    }

    /// A sum of pointwise products in one of its forms.
    type Products = fn(&mut [i32; 256], &[i32; 256], &[i32; 256]);

    /// Largest magnitude of a factor that a caller passes to the sums of
    /// products: what the forward transform leaves.
    const LAZY_BOUND: i32 = 9 * QI - 1;
    /// Magnitude of a sum that seven products of the largest magnitude that
    /// `montgomery_reduce` returns have entered: the eighth is the last one
    /// that a caller adds.
    const SUM_BOUND: i32 = 14 * QI;

    /// Coefficients uniform in `[-bound, bound]` from the generator of the
    /// tests above.
    fn signed_poly(seed: u64, bound: i32) -> [i32; 256] {
        let span = 2 * u64::from(bound.unsigned_abs()) + 1;
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut p = [0i32; 256];
        for c in &mut p {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *c = ((s >> 33) % span) as i32 - bound;
        }
        p
    }

    /// Zero, both extremes of the range, the extremes alternating in blocks
    /// of several lengths (within a vector, between vectors and between
    /// halves), and one nonzero coefficient at positions on both sides of
    /// vector and layer boundaries.
    fn edge_polys(bound: i32) -> Vec<[i32; 256]> {
        let mut polys = vec![[0i32; 256], [bound; 256], [-bound; 256]];
        for block in [1usize, 2, 4, 8, 128] {
            let mut p = [0i32; 256];
            for (i, c) in p.iter_mut().enumerate() {
                *c = if (i / block).is_multiple_of(2) {
                    bound
                } else {
                    -bound
                };
            }
            polys.push(p);
            polys.push(p.map(|c| -c));
        }
        for position in [0usize, 1, 2, 3, 4, 127, 128, 254, 255] {
            for value in [1, -1, bound, -bound, QI - 1, 1 - QI] {
                if value.abs() <= bound {
                    let mut p = [0i32; 256];
                    p[position] = value;
                    polys.push(p);
                }
            }
        }
        polys
    }

    /// The edge polynomials at the largest lazy magnitude, and the constant
    /// polynomials at the canonical one.
    fn product_operands() -> Vec<[i32; 256]> {
        let mut operands = edge_polys(LAZY_BOUND);
        operands.push([QI - 1; 256]);
        operands.push([1 - QI; 256]);
        operands
    }

    type TransformForm = dyn Fn(&mut [i32; 256]);
    type AddProductsForm = dyn Fn(&mut [i32; 256], &[i32; 256], &[i32; 256]);

    /// One implementation of the two transforms and the two sums of products,
    /// with the name that a failure prints.
    pub(super) struct Form {
        pub name: String,
        pub forward: Box<TransformForm>,
        pub inverse: Box<TransformForm>,
        pub add_products: Box<AddProductsForm>,
        pub add_reversed_products: Box<AddProductsForm>,
    }

    /// Every form that this build holds and this CPU can run, the scalar one
    /// included.
    fn forms() -> Vec<Form> {
        #[cfg(target_arch = "x86_64")]
        return super::x86::forms();
        #[cfg(not(target_arch = "x86_64"))]
        return vec![
            Form {
                name: "scalar".into(),
                forward: Box::new(ntt_scalar),
                inverse: Box::new(invntt_tomont_scalar),
                add_products: Box::new(add_products_scalar),
                add_reversed_products: Box::new(add_reversed_products_scalar),
            },
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Form {
                name: "NEON".into(),
                forward: Box::new(neon::forward),
                inverse: Box::new(neon::inverse),
                add_products: Box::new(neon::add_products),
                add_reversed_products: Box::new(neon::add_reversed_products),
            },
        ];
    }

    /// The powers of the 512th root of unity 1753 of FIPS 204, modulo `q`.
    fn root_powers() -> Vec<i64> {
        std::iter::successors(Some(1), |&power| Some(power * 1753 % i64::from(QI)))
            .take(512)
            .collect()
    }

    /// The residue of `a` at the root of every index `i` by direct evaluation:
    /// `a(1753^(2 brv8(i) + 1))`, the transform as FIPS 204 defines it.
    fn values_at_roots(a: &[i32; 256], powers: &[i64]) -> [i64; 256] {
        let q = i64::from(QI);
        std::array::from_fn(|i| {
            let step = 2 * usize::from((i as u8).reverse_bits()) + 1;
            let terms = a.iter().enumerate();
            terms
                .map(|(j, &c)| i64::from(c) * powers[step * j % 512] % q)
                .sum::<i64>()
                .rem_euclid(q)
        })
    }

    /// The edge polynomials, random ones and, for each root, the polynomial
    /// whose terms at that root all have one sign and the largest magnitude.
    fn transform_inputs(bound: i32, powers: &[i64]) -> Vec<[i32; 256]> {
        let mut polys = edge_polys(bound);
        polys.extend((0..100).map(|seed| signed_poly(seed, bound)));
        polys.extend((0..256).map(|i| {
            std::array::from_fn(|j| {
                if powers[(2 * i + 1) * j % 512] > i64::from(QI / 2) {
                    -bound
                } else {
                    bound
                }
            })
        }));
        polys
    }

    #[test]
    fn every_forward_transform_gives_the_values_at_the_roots() {
        let (forms, powers) = (forms(), root_powers());
        for input in transform_inputs(QI - 1, &powers) {
            let want = values_at_roots(&input, &powers);
            for form in &forms {
                let mut a = input;
                (form.forward)(&mut a);
                assert!(a.iter().all(|c| c.abs() < 9 * QI), "{}", form.name);
                let got = a.map(|c| i64::from(c).rem_euclid(i64::from(QI)));
                assert_eq!(got, want, "{} transform of {input:?}", form.name);
            }
        }
    }

    /// The polynomial that an inverse transform returns has at every root the
    /// input coefficient of that root, times `2^32`.
    #[test]
    fn every_inverse_transform_interpolates_its_input() {
        let (forms, powers) = (forms(), root_powers());
        let q = i64::from(QI);
        for input in transform_inputs(6_283_008, &powers) {
            let want = input.map(|c| (i64::from(c) * ((1 << 32) % q)).rem_euclid(q));
            for form in &forms {
                let mut a = input;
                (form.inverse)(&mut a);
                assert!(a.iter().all(|c| c.abs() < QI), "{}", form.name);
                let got = values_at_roots(&a, &powers);
                assert_eq!(got, want, "{} inverse of {input:?}", form.name);
            }
        }
    }

    /// The definition of the Montgomery product, in exact integers: `r` with
    /// `x y - 2^32 r = t q` for a signed 32-bit word `t`. Only one `r` has it.
    fn is_montgomery_product(r: i32, x: i32, y: i32) -> bool {
        let rest = i64::from(x) * i64::from(y) - (i64::from(r) << 32);
        let q = i64::from(QI);
        rest % q == 0 && i32::try_from(rest / q).is_ok()
    }

    /// Both sums of products of one form against their definition.
    fn check_sums(form: &Form, sum: &[i32; 256], x: &[i32; 256], y: &[i32; 256]) {
        let (mut direct, mut reversed) = (*sum, *sum);
        (form.add_products)(&mut direct, x, y);
        (form.add_reversed_products)(&mut reversed, x, y);
        for i in 0..256 {
            assert!(
                is_montgomery_product(direct[i] - sum[i], x[i], y[i]),
                "{} product {i} of {} and {}",
                form.name,
                x[i],
                y[i]
            );
            assert!(
                is_montgomery_product(reversed[i] - sum[i], x[255 - i], y[i]),
                "{} reversed product {i} of {} and {}",
                form.name,
                x[255 - i],
                y[i]
            );
        }
    }

    #[test]
    fn sums_of_products_equal_their_definition_on_random_inputs() {
        for form in forms() {
            for seed in 0..1_000u64 {
                let sum = signed_poly(3 * seed, SUM_BOUND);
                let x = signed_poly(3 * seed + 1, LAZY_BOUND);
                let y = signed_poly(3 * seed + 2, LAZY_BOUND);
                check_sums(&form, &sum, &x, &y);
            }
        }
    }

    #[test]
    fn sums_of_products_equal_their_definition_on_edge_inputs() {
        let operands = product_operands();
        for form in forms() {
            for sum in [[0i32; 256], [SUM_BOUND; 256], [-SUM_BOUND; 256]] {
                for x in &operands {
                    for y in &operands {
                        check_sums(&form, &sum, x, y);
                    }
                }
            }
        }
    }

    /// `SQDMULH` on one lane: the high word of twice the product, saturated.
    fn doubled_high_word(a: i32, b: i32) -> i32 {
        let high = (2 * i128::from(a) * i128::from(b)) >> 32;
        high.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32
    }

    /// `SHSUB` on one lane: half the difference, rounded down, with no wrap
    /// of the difference.
    fn halved_difference(a: i32, b: i32) -> i32 {
        ((i64::from(a) - i64::from(b)) >> 1) as i32
    }

    /// The product of the NEON module on one lane, instruction by
    /// instruction, in integers that every target has.
    fn lane_product(x: i32, y: i32) -> i32 {
        let t = x.wrapping_mul(y).wrapping_mul(QINV);
        halved_difference(doubled_high_word(x, y), doubled_high_word(t, QI))
    }

    /// The identity that the NEON product rests on, checked where no NEON
    /// exists: it is `montgomery_reduce` of the product for every pair of
    /// words but `(-2^31, -2^31)`, where the first instruction saturates and
    /// the result is one less.
    #[test]
    fn lane_product_equals_montgomery_reduce() {
        let edges = [
            i32::MIN,
            i32::MIN + 1,
            -LAZY_BOUND,
            -6_283_009,
            1 - QI,
            -(QI - 1) / 2,
            -1,
            0,
            1,
            (QI - 1) / 2,
            QI - 1,
            QI,
            6_283_008,
            LAZY_BOUND,
            i32::MAX,
        ];
        for &x in &edges {
            for &y in &edges {
                let want = montgomery_reduce(i64::from(x) * i64::from(y));
                if (x, y) == (i32::MIN, i32::MIN) {
                    assert_eq!(lane_product(x, y), want - 1);
                } else {
                    assert_eq!(lane_product(x, y), want, "{x} times {y}");
                }
            }
        }
        let mut s = 0x9E37_79B9_7F4A_7C15_u64;
        let mut word = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 32) as i32
        };
        for _ in 0..1_000_000 {
            let (x, y) = (word(), word());
            let want = montgomery_reduce(i64::from(x) * i64::from(y));
            assert_eq!(lane_product(x, y), want, "{x} times {y}");
        }
    }

    /// Nanoseconds per call of `products` on one pair of polynomials: the
    /// best of several timings on this thread, as for the transforms.
    fn product_nanoseconds(products: Products, x: &[i32; 256], y: &[i32; 256]) -> f64 {
        const CALLS: u32 = 200_000;
        let mut best = f64::INFINITY;
        for _ in 0..7 {
            let started = std::time::Instant::now();
            for _ in 0..CALLS {
                let mut sum = std::hint::black_box([0i32; 256]);
                products(&mut sum, std::hint::black_box(x), std::hint::black_box(y));
                std::hint::black_box(&sum);
            }
            best = best.min(started.elapsed().as_secs_f64() * 1e9 / f64::from(CALLS));
        }
        best
    }

    fn print_product_rate(
        name: &str,
        scalar: Products,
        selected: Products,
        x: &[i32; 256],
        y: &[i32; 256],
    ) {
        let reference = product_nanoseconds(scalar, x, y);
        let built = product_nanoseconds(selected, x, y);
        let ratio = reference / built;
        println!("{name}: scalar {reference:.1} ns, selected {built:.1} ns, ratio {ratio:.2}");
    }

    /// The scalar sums of 256 products against the form the process selects,
    /// as [`transform_rates`] for the transforms. Not a correctness test.
    #[test]
    #[ignore = "prints nanoseconds per 256 products; run alone in a release build"]
    fn product_rates() {
        let mut x = rng_poly(2);
        let mut y = rng_poly(3);
        ntt_scalar(&mut x);
        ntt_scalar(&mut y);
        print_product_rate("products", add_products_scalar, add_products, &x, &y);
        print_product_rate(
            "reversed products",
            add_reversed_products_scalar,
            add_reversed_products,
            &x,
            &y,
        );
    }

    /// The transforms and sums of products of every SIMD form against the
    /// scalar reference, coefficient for coefficient and not only modulo `q`.
    mod simd_equals_scalar {
        use super::super::{
            add_products_scalar, add_reversed_products_scalar, invntt_tomont_scalar, ntt_scalar,
        };
        use super::{edge_polys, forms, product_operands, signed_poly, LAZY_BOUND, SUM_BOUND};
        use crate::reduce::{reduce32, QI};

        /// Largest magnitude the forward transform accepts.
        const FORWARD_BOUND: i32 = QI - 1;
        /// Largest magnitude the inverse transform accepts (what `reduce32`
        /// leaves).
        const INVERSE_BOUND: i32 = 6_283_008;
        const RANDOM_INPUTS: u64 = 4_000;

        /// Coefficients over all of `i32`, from the generator of the tests
        /// above.
        fn word_poly(seed: u64) -> [i32; 256] {
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            let mut p = [0i32; 256];
            for c in &mut p {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *c = (s >> 32) as i32;
            }
            p
        }

        fn assert_forward_equal(inputs: impl IntoIterator<Item = [i32; 256]>) {
            let forms = forms();
            for input in inputs {
                let mut want = input;
                ntt_scalar(&mut want);
                for form in &forms {
                    let mut got = input;
                    (form.forward)(&mut got);
                    assert_eq!(got, want, "{} transform of {input:?}", form.name);
                }
            }
        }

        fn assert_inverse_equal(inputs: impl IntoIterator<Item = [i32; 256]>) {
            let forms = forms();
            for input in inputs {
                let mut want = input;
                invntt_tomont_scalar(&mut want);
                for form in &forms {
                    let mut got = input;
                    (form.inverse)(&mut got);
                    assert_eq!(got, want, "{} inverse of {input:?}", form.name);
                }
            }
        }

        /// Both sums of products for the triples of a sum and two factors.
        fn assert_sums_equal(triples: impl IntoIterator<Item = [[i32; 256]; 3]>) {
            let forms = forms();
            for [sum, x, y] in triples {
                let (mut direct, mut reversed) = (sum, sum);
                add_products_scalar(&mut direct, &x, &y);
                add_reversed_products_scalar(&mut reversed, &x, &y);
                for form in &forms {
                    let (mut got, mut got_reversed) = (sum, sum);
                    (form.add_products)(&mut got, &x, &y);
                    (form.add_reversed_products)(&mut got_reversed, &x, &y);
                    assert_eq!(got, direct, "{} products", form.name);
                    assert_eq!(got_reversed, reversed, "{} reversed products", form.name);
                }
            }
        }

        #[test]
        fn forward_equals_scalar_on_random_and_edge_inputs() {
            assert_forward_equal((0..RANDOM_INPUTS).map(|seed| signed_poly(seed, FORWARD_BOUND)));
            assert_forward_equal(edge_polys(FORWARD_BOUND));
        }

        #[test]
        fn inverse_equals_scalar_on_random_and_edge_inputs() {
            assert_inverse_equal((0..RANDOM_INPUTS).map(|seed| signed_poly(seed, INVERSE_BOUND)));
            assert_inverse_equal(edge_polys(INVERSE_BOUND));
        }

        /// One nonzero coefficient at every position in turn, at both signs
        /// of the unit and of the largest magnitude: each lane of each
        /// twiddle is met alone.
        fn single_coefficients(bound: i32) -> impl Iterator<Item = [i32; 256]> {
            (0..256).flat_map(move |position| {
                [1, -1, bound, -bound].map(|value| {
                    let mut poly = [0i32; 256];
                    poly[position] = value;
                    poly
                })
            })
        }

        #[test]
        fn transforms_equal_scalar_on_every_single_coefficient() {
            assert_forward_equal(single_coefficients(FORWARD_BOUND));
            assert_inverse_equal(single_coefficients(INVERSE_BOUND));
        }

        /// Every coefficient at the largest magnitude with signs that
        /// alternate inside the eight positions of one step of the layers of
        /// distances 1 and 2, in every one of the 256 sign patterns.
        fn sign_patterns(bound: i32) -> impl Iterator<Item = [i32; 256]> {
            (0..256u32).map(move |pattern| {
                std::array::from_fn(|position| {
                    if (pattern >> (position % 8)) & 1 == 1 {
                        bound
                    } else {
                        -bound
                    }
                })
            })
        }

        #[test]
        fn transforms_equal_scalar_on_every_sign_pattern_of_eight() {
            assert_forward_equal(sign_patterns(FORWARD_BOUND));
            assert_inverse_equal(sign_patterns(INVERSE_BOUND));
        }

        /// Forward, `reduce32`, inverse: the order every caller uses.
        #[test]
        fn round_trip_equals_scalar_round_trip() {
            let mut polys = edge_polys(FORWARD_BOUND);
            polys.extend((0..RANDOM_INPUTS / 8).map(|seed| signed_poly(seed, FORWARD_BOUND)));
            assert_inverse_equal(polys.into_iter().map(|mut poly| {
                ntt_scalar(&mut poly);
                poly.map(reduce32)
            }));
        }

        #[test]
        fn products_equal_scalar_on_random_inputs() {
            assert_sums_equal((0..RANDOM_INPUTS).map(|seed| {
                [
                    signed_poly(3 * seed, SUM_BOUND),
                    signed_poly(3 * seed + 1, LAZY_BOUND),
                    signed_poly(3 * seed + 2, LAZY_BOUND),
                ]
            }));
        }

        #[test]
        fn products_equal_scalar_on_edge_inputs() {
            let operands = product_operands();
            for sum in [[0i32; 256], [SUM_BOUND; 256], [-SUM_BOUND; 256]] {
                for x in &operands {
                    assert_sums_equal(operands.iter().map(|y| [sum, *x, *y]));
                }
            }
        }

        /// Factors over all of `i32`, beyond what any caller passes. The NEON
        /// form differs only where both factors of an index are `-2^31`,
        /// which a random pair is with probability `2^-64`. The sums start
        /// at zero, so no form overflows.
        #[test]
        fn products_equal_scalar_on_whole_words() {
            assert_sums_equal(
                (0..RANDOM_INPUTS)
                    .map(|seed| [[0i32; 256], word_poly(2 * seed), word_poly(2 * seed + 1)]),
            );
        }
    }
}
