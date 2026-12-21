// SPDX-License-Identifier: MIT OR Apache-2.0
//! The power-basis loops shared by Tables and Tail. Cache the two entries together.

use super::{carry5, chi_lane_dots_portable, Element, PowerField};
use crate::kernels::x86_rt::{self as rt, Level};
use std::sync::OnceLock;

type Planes<'a> = (&'a [u64], &'a [u64]);
type Output<'a> = (&'a mut [u64], &'a mut [u64]);
type Dot = [u64; 6];

type Dots = unsafe fn(
    &mut Dot,
    &mut Dot,
    &mut Dot,
    Planes<'_>,
    Planes<'_>,
    Planes<'_>,
    Planes<'_>,
    Planes<'_>,
    Planes<'_>,
    &Element,
    usize,
    bool,
);
type Fold = unsafe fn(&PowerField, Output<'_>, Planes<'_>, Planes<'_>, &Element, usize);

struct Kernels {
    dots: Dots,
    fold: Fold,
}

impl Kernels {
    fn new(level: Level) -> Self {
        assert!(level.supported(), "level {} on this CPU", level.name());
        let (dots, fold): (Dots, Fold) = match level {
            Level::Portable => (chi_lane_dots_portable, PowerField::fold_row_planes_portable),
            Level::Pclmul => (pclmul::dots, pclmul::fold),
            Level::Avx2 => (avx2::dots, avx2::fold),
            Level::Avx512 => (avx512::dots, avx512::fold),
        };
        Self { dots, fold }
    }

    fn process() -> &'static Self {
        static ENTRIES: OnceLock<Kernels> = OnceLock::new();
        ENTRIES.get_or_init(|| Self::new(rt::level()))
    }
}

impl PowerField {
    #[allow(clippy::too_many_arguments)]
    pub fn chi_lane_dots(
        zero: &mut Dot,
        infinity: &mut Dot,
        endpoint: &mut Dot,
        weights: Planes<'_>,
        constant: Planes<'_>,
        a0: Planes<'_>,
        a1: Planes<'_>,
        b0: Planes<'_>,
        b1: Planes<'_>,
        kappa: &Element,
        width: usize,
        direct: bool,
    ) {
        assert!([weights, constant, a0, a1, b0, b1]
            .iter()
            .all(|(lo, hi)| lo.len() >= width && hi.len() >= width));
        // SAFETY: Kernels::new checked every feature of this entry.
        unsafe {
            (Kernels::process().dots)(
                zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width, direct,
            );
        }
    }

    #[allow(clippy::needless_pass_by_value)]
    pub fn fold_row_planes(
        &self,
        dst: Output<'_>,
        lo: Planes<'_>,
        hi: Planes<'_>,
        rho: &Element,
        len: usize,
    ) {
        assert!(
            dst.0.len() >= len
                && dst.1.len() >= len
                && lo.0.len() >= len
                && lo.1.len() >= len
                && hi.0.len() >= len
                && hi.1.len() >= len
        );
        // SAFETY: Kernels::new checked every feature of this entry.
        unsafe { (Kernels::process().fold)(self, dst, lo, hi, rho, len) };
    }
}

// Keep the limb schedule of power.rs. A target-feature wrapper around the ordinary
// mul_wide would still compile its cfg-selected feature test into every product.
macro_rules! power_kernels {
    ($module:ident, $features:literal) => {
        mod $module {
            use super::{carry5, Dot, Element, Output, Planes, PowerField};
            use core::arch::x86_64::{__m128i, _mm_clmulepi64_si128, _mm_set_epi64x};

            #[inline]
            #[target_feature(enable = $features)]
            fn mul_wide(a: u64, b: u64) -> u128 {
                let p = _mm_clmulepi64_si128::<0>(
                    _mm_set_epi64x(0, a.cast_signed()),
                    _mm_set_epi64x(0, b.cast_signed()),
                );
                // SAFETY: two equally sized, fully initialized bit strings on little-endian x86.
                unsafe { core::mem::transmute::<__m128i, u128>(p) }
            }

            #[inline]
            #[target_feature(enable = $features)]
            fn mul_wide2(a: &Element, b: &Element) -> [u64; 4] {
                let lo = mul_wide(a[0], b[0]);
                let hi = mul_wide(a[1], b[1]);
                let cross = mul_wide(a[0] ^ a[1], b[0] ^ b[1]) ^ lo ^ hi;
                [
                    lo as u64,
                    (lo >> 64) as u64 ^ cross as u64,
                    (cross >> 64) as u64 ^ hi as u64,
                    (hi >> 64) as u64,
                ]
            }

            #[inline]
            #[target_feature(enable = $features)]
            fn add_mul_4x2(acc: &mut [u128; 5], q: &[u64; 4], b: &Element) {
                let bs = b[0] ^ b[1];
                let lo0 = mul_wide(q[0], b[0]);
                let hi0 = mul_wide(q[1], b[1]);
                let cr0 = mul_wide(q[0] ^ q[1], bs) ^ lo0 ^ hi0;
                let lo1 = mul_wide(q[2], b[0]);
                let hi1 = mul_wide(q[3], b[1]);
                let cr1 = mul_wide(q[2] ^ q[3], bs) ^ lo1 ^ hi1;
                acc[0] ^= lo0;
                acc[1] ^= cr0;
                acc[2] ^= hi0 ^ lo1;
                acc[3] ^= cr1;
                acc[4] ^= hi1;
            }

            #[inline]
            #[target_feature(enable = $features)]
            fn reduce(field: &PowerField, p: &[u64; 4]) -> Element {
                let (h0, h1) = (p[2], p[3]);
                // Only terms (0, 1), (1, 0), (1, 1) of `high * barrett` reach words 2 and 3.
                let m01 = mul_wide(h0, field.barrett[1]);
                let m10 = mul_wide(h1, field.barrett[0]);
                let m11 = mul_wide(h1, field.barrett[1]);
                let cross = m01 ^ m10;
                let q0 = h0 ^ (cross >> 64) as u64 ^ m11 as u64;
                let q1 = h1 ^ (m11 >> 64) as u64;
                // Only terms (0, 0), (0, 1), (1, 0) of `q * modulus` reach words 0 and 1.
                let r00 = mul_wide(q0, field.modulus[0]);
                let r01 = mul_wide(q0, field.modulus[1]);
                let r10 = mul_wide(q1, field.modulus[0]);
                [
                    p[0] ^ r00 as u64,
                    p[1] ^ (r00 >> 64) as u64 ^ r01 as u64 ^ r10 as u64,
                ]
            }

            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = $features)]
            pub(super) unsafe fn dots(
                zero: &mut Dot,
                infinity: &mut Dot,
                endpoint: &mut Dot,
                weights: Planes<'_>,
                constant: Planes<'_>,
                a0: Planes<'_>,
                a1: Planes<'_>,
                b0: Planes<'_>,
                b1: Planes<'_>,
                kappa: &Element,
                width: usize,
                direct: bool,
            ) {
                let mut z_acc = [0u128; 5];
                let mut i_acc = [0u128; 5];
                let mut e_acc = [0u128; 5];
                for j in 0..width {
                    let w = [weights.0[j], weights.1[j]];
                    let c = [constant.0[j], constant.1[j]];
                    let t0a = [a0.0[j], a0.1[j]];
                    let t1a = [a1.0[j], a1.1[j]];
                    let t0b = [b0.0[j], b0.1[j]];
                    let t1b = [b1.0[j], b1.1[j]];

                    let mut q0 = mul_wide2(&w, &[t0a[0] ^ kappa[0], t0a[1] ^ kappa[1]]);
                    q0[0] ^= c[0];
                    q0[1] ^= c[1];
                    add_mul_4x2(&mut z_acc, &q0, &t0b);

                    let da = [t0a[0] ^ t1a[0], t0a[1] ^ t1a[1]];
                    let db = [t0b[0] ^ t1b[0], t0b[1] ^ t1b[1]];
                    let qi = mul_wide2(&w, &da);
                    add_mul_4x2(&mut i_acc, &qi, &db);

                    if direct {
                        let mut q1 = mul_wide2(&w, &[t1a[0] ^ kappa[0], t1a[1] ^ kappa[1]]);
                        q1[0] ^= c[0];
                        q1[1] ^= c[1];
                        add_mul_4x2(&mut e_acc, &q1, &t1b);
                    }
                }
                let z = carry5(&z_acc);
                let i = carry5(&i_acc);
                for k in 0..6 {
                    zero[k] ^= z[k];
                    infinity[k] ^= i[k];
                }
                if direct {
                    let e = carry5(&e_acc);
                    for k in 0..6 {
                        endpoint[k] ^= e[k];
                    }
                }
            }

            #[allow(clippy::needless_pass_by_value)]
            #[target_feature(enable = $features)]
            pub(super) unsafe fn fold(
                field: &PowerField,
                dst: Output<'_>,
                lo: Planes<'_>,
                hi: Planes<'_>,
                rho: &Element,
                len: usize,
            ) {
                for j in 0..len {
                    let delta = [lo.0[j] ^ hi.0[j], lo.1[j] ^ hi.1[j]];
                    let folded = reduce(field, &mul_wide2(rho, &delta));
                    dst.0[j] = lo.0[j] ^ folded[0];
                    dst.1[j] = lo.1[j] ^ folded[1];
                }
            }
        }
    };
}

power_kernels!(pclmul, "pclmulqdq");
power_kernels!(avx2, "avx2,pclmulqdq");
power_kernels!(avx512, "avx512f,avx512bw,vpclmulqdq,gfni,pclmulqdq");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::test_rng::Rng;

    fn agrees(kernels: &Kernels) -> bool {
        let mut rng = Rng::new(7761);
        for n in [0, 1, 2, 3, 7, 16, 63, 64, 65, 320, 1600] {
            let field = PowerField::new(rng.ext()).unwrap();
            for case in 0..5 {
                let mut word = || match case {
                    0 => 0,
                    1 => u64::MAX,
                    2 => 1 << (rng.next_u64() % 64),
                    3 => 0x5555_5555_5555_5555,
                    _ => rng.next_u64(),
                };
                let input: [Vec<u64>; 12] =
                    std::array::from_fn(|_| (0..n + 2).map(|_| word()).collect());
                let [weights, constant, a0, a1, b0, b1]: [Planes<'_>; 6] =
                    std::array::from_fn(|j| (&input[2 * j][1..], &input[2 * j + 1][1..]));
                let kappa = [word(), word()];
                let rho = [word(), word()];
                let mut got = [vec![17; n + 2], vec![19; n + 2]];
                let mut want = got.clone();
                let [low, high] = &mut got;
                // SAFETY: the entries are checked by Kernels::new or ordinary test functions.
                unsafe {
                    (kernels.fold)(&field, (&mut low[1..], &mut high[1..]), a0, a1, &rho, n);
                }
                let [low, high] = &mut want;
                field.fold_row_planes_portable((&mut low[1..], &mut high[1..]), a0, a1, &rho, n);
                if got != want {
                    return false;
                }
                let mut actual = ([7; 6], [11; 6], [13; 6]);
                let mut expected = actual;
                for direct in [false, true] {
                    let (zero, infinity, endpoint) = &mut actual;
                    // SAFETY: the same checked entries or feature-free controls as for fold.
                    unsafe {
                        (kernels.dots)(
                            zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, &kappa, n,
                            direct,
                        );
                    }
                    let (zero, infinity, endpoint) = &mut expected;
                    chi_lane_dots_portable(
                        zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, &kappa, n,
                        direct,
                    );
                    if actual != expected {
                        return false;
                    }
                }
            }
        }
        true
    }

    #[test]
    fn both_loops_at_every_supported_level_match_portable() {
        let mut checked = 0;
        for level in Level::ALL.into_iter().skip(1) {
            if !level.supported() {
                eprintln!("unsupported power level {}", level.name());
                continue;
            }
            assert!(agrees(&Kernels::new(level)), "{}", level.name());
            checked += 1;
        }
        eprintln!("power: {checked} levels checked");
        rt::check_level_count(checked, 3);
    }

    #[test]
    fn a_wrong_high_word_in_either_loop_fails() {
        #[allow(
            clippy::needless_pass_by_value,
            reason = "the signature of the fold entry"
        )]
        fn wrong_fold(
            field: &PowerField,
            dst: Output<'_>,
            lo: Planes<'_>,
            hi: Planes<'_>,
            rho: &Element,
            n: usize,
        ) {
            field.fold_row_planes_portable((&mut *dst.0, &mut *dst.1), lo, hi, rho, n);
            if n == 320 {
                dst.1[n - 1] ^= 1 << 63;
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn wrong_dots(
            zero: &mut Dot,
            infinity: &mut Dot,
            endpoint: &mut Dot,
            weights: Planes<'_>,
            constant: Planes<'_>,
            a0: Planes<'_>,
            a1: Planes<'_>,
            b0: Planes<'_>,
            b1: Planes<'_>,
            kappa: &Element,
            width: usize,
            direct: bool,
        ) {
            chi_lane_dots_portable(
                zero, infinity, endpoint, weights, constant, a0, a1, b0, b1, kappa, width, direct,
            );
            if direct && width == 64 {
                endpoint[5] ^= 1 << 63;
            }
        }

        let mut bad = Kernels::new(Level::Portable);
        bad.fold = wrong_fold;
        assert!(!agrees(&bad));
        let mut bad = Kernels::new(Level::Portable);
        bad.dots = wrong_dots;
        assert!(!agrees(&bad));
    }
}
