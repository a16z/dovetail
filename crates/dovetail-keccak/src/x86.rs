//! x86-64 Keccak-f1600 times-four and times-eight backends.
//!
//! The round function is adapted from `RustCrypto`'s MIT/Apache-2.0 `keccak`
//! implementation. Its portable-SIMD lane operations are replaced by stable
//! `std::arch` intrinsics. States are transposed into vectors before the 24
//! rounds and transposed back afterwards.
//! See the repository's THIRD-PARTY-NOTICES.md for the upstream licence notice.

use hybrid_array::{typenum::U4, typenum::U8, Array};
use keccak::{Backend, Fn1600, ParFn1600, ParState1600, State1600};
use std::{
    arch::x86_64::{
        __m256i, __m512i, _mm256_andnot_si256, _mm256_or_si256, _mm256_set1_epi64x,
        _mm256_slli_epi64, _mm256_srli_epi64, _mm256_xor_si256, _mm512_rol_epi64,
        _mm512_set1_epi64, _mm512_ternarylogic_epi64, _mm512_xor_si512,
    },
    array,
};

const ROUNDS: usize = 24;
const RHO: [u32; ROUNDS] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];
const PI: [usize; ROUNDS] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];
const RC: [u64; ROUNDS] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

pub(crate) struct Avx2Backend;

impl Backend for Avx2Backend {
    type ParSize1600 = U4;

    fn get_p1600<const ROUND_COUNT: usize>() -> Fn1600 {
        platform_p1600::<ROUND_COUNT>()
    }

    fn get_par_p1600<const ROUND_COUNT: usize>() -> ParFn1600<Self> {
        if ROUND_COUNT == ROUNDS {
            permute4
        } else {
            |states| {
                let permutation = Self::get_p1600::<ROUND_COUNT>();
                states.iter_mut().for_each(permutation);
            }
        }
    }
}

pub(crate) struct Avx512Backend;

impl Backend for Avx512Backend {
    type ParSize1600 = U8;

    fn get_p1600<const ROUND_COUNT: usize>() -> Fn1600 {
        platform_p1600::<ROUND_COUNT>()
    }

    fn get_par_p1600<const ROUND_COUNT: usize>() -> ParFn1600<Self> {
        if ROUND_COUNT == ROUNDS {
            permute8
        } else {
            |states| {
                let permutation = Self::get_p1600::<ROUND_COUNT>();
                states.iter_mut().for_each(permutation);
            }
        }
    }
}

fn platform_p1600<const ROUND_COUNT: usize>() -> Fn1600 {
    let mut permutation = None;
    keccak::Keccak::new().with_p1600::<ROUND_COUNT>(|function| permutation = Some(function));
    permutation.expect("Keccak backend must supply p1600")
}

macro_rules! unroll5 {
    ($index:ident, $body:block) => {{
        const $index: usize = 0;
        $body
    }
    {
        const $index: usize = 1;
        $body
    }
    {
        const $index: usize = 2;
        $body
    }
    {
        const $index: usize = 3;
        $body
    }
    {
        const $index: usize = 4;
        $body
    }};
}

macro_rules! unroll24 {
    ($index:ident, $body:block) => {{
        const $index: usize = 0;
        $body
    }
    {
        const $index: usize = 1;
        $body
    }
    {
        const $index: usize = 2;
        $body
    }
    {
        const $index: usize = 3;
        $body
    }
    {
        const $index: usize = 4;
        $body
    }
    {
        const $index: usize = 5;
        $body
    }
    {
        const $index: usize = 6;
        $body
    }
    {
        const $index: usize = 7;
        $body
    }
    {
        const $index: usize = 8;
        $body
    }
    {
        const $index: usize = 9;
        $body
    }
    {
        const $index: usize = 10;
        $body
    }
    {
        const $index: usize = 11;
        $body
    }
    {
        const $index: usize = 12;
        $body
    }
    {
        const $index: usize = 13;
        $body
    }
    {
        const $index: usize = 14;
        $body
    }
    {
        const $index: usize = 15;
        $body
    }
    {
        const $index: usize = 16;
        $body
    }
    {
        const $index: usize = 17;
        $body
    }
    {
        const $index: usize = 18;
        $body
    }
    {
        const $index: usize = 19;
        $body
    }
    {
        const $index: usize = 20;
        $body
    }
    {
        const $index: usize = 21;
        $body
    }
    {
        const $index: usize = 22;
        $body
    }
    {
        const $index: usize = 23;
        $body
    }};
}

macro_rules! rotate4 {
    ($v:expr, $r:expr) => {
        _mm256_or_si256(
            _mm256_slli_epi64::<{ ($r).cast_signed() }>($v),
            _mm256_srli_epi64::<{ 64 - ($r).cast_signed() }>($v),
        )
    };
}

macro_rules! rotate8 {
    ($v:expr, $r:expr) => {
        _mm512_rol_epi64::<{ ($r).cast_signed() }>($v)
    };
}

macro_rules! xor3 {
    (4, $a:expr, $b:expr, $c:expr) => {
        _mm256_xor_si256(_mm256_xor_si256($a, $b), $c)
    };
    (8, $a:expr, $b:expr, $c:expr) => {
        _mm512_ternarylogic_epi64::<0x96>($a, $b, $c)
    };
}

// Truth table for a ^ (!b & c), indexed by 4a + 2b + c.
macro_rules! chi {
    (4, $a:expr, $b:expr, $c:expr) => {
        _mm256_xor_si256($a, _mm256_andnot_si256($b, $c))
    };
    (8, $a:expr, $b:expr, $c:expr) => {
        _mm512_ternarylogic_epi64::<0xd2>($a, $b, $c)
    };
}

// Compile the rounds with the same target features as their callers so the
// compiler can inline the SIMD intrinsics even in a portable binary.
macro_rules! permutation {
    ($module:ident, $isa:literal, $n:tt, $v:ty, $xor:ident, $splat:ident, $rol:ident) => {
        mod $module {
            use super::*;

            #[target_feature(enable = $isa)]
            #[inline]
            pub(super) fn pack(words: [u64; $n]) -> $v {
                // SAFETY: the two types have identical size and admit every bit pattern.
                unsafe { std::mem::transmute::<[u64; $n], $v>(words) }
            }

            #[target_feature(enable = $isa)]
            #[inline]
            pub(super) fn unpack(v: $v) -> [u64; $n] {
                // SAFETY: inverse of pack, by value with no alignment requirement.
                unsafe { std::mem::transmute::<$v, [u64; $n]>(v) }
            }

            #[target_feature(enable = $isa)]
            #[inline]
            #[allow(non_upper_case_globals, unused_assignments)]
            pub(super) fn permute(a: &mut [$v; 25]) {
                for rc in RC {
                    let mut c = [a[0]; 5];
                    unroll5!(x, {
                        let t = xor3!($n, a[x], a[x + 5], a[x + 10]);
                        c[x] = xor3!($n, t, a[x + 15], a[x + 20]);
                    });
                    unroll5!(x, {
                        let d = $xor(c[(x + 4) % 5], $rol!(c[(x + 1) % 5], 1_u32));
                        unroll5!(y, {
                            a[x + 5 * y] = $xor(a[x + 5 * y], d);
                        });
                    });
                    let mut last = a[1];
                    unroll24!(i, {
                        let next = a[PI[i]];
                        a[PI[i]] = $rol!(last, RHO[i]);
                        last = next;
                    });
                    unroll5!(y, {
                        c.copy_from_slice(&a[5 * y..5 * y + 5]);
                        unroll5!(x, {
                            a[5 * y + x] = chi!($n, c[x], c[(x + 1) % 5], c[(x + 2) % 5]);
                        });
                    });
                    a[0] = $xor(a[0], $splat(rc.cast_signed()));
                }
            }

            #[target_feature(enable = $isa)]
            #[inline]
            pub(super) fn load(states: &[State1600; $n]) -> [$v; 25] {
                let mut a = [$splat(0); 25];
                for (i, v) in a.iter_mut().enumerate() {
                    *v = pack(array::from_fn(|lane| states[lane][i]));
                }
                a
            }

            // Store either a SHAKE128 rate block or the entire state.
            #[target_feature(enable = $isa)]
            #[inline]
            pub(super) fn store<const WORDS: usize>(a: &[$v; 25], states: &mut [[u64; WORDS]; $n]) {
                const { assert!(WORDS <= 25) };
                for (i, &v) in a[..WORDS].iter().enumerate() {
                    for (dst, word) in states.iter_mut().zip(unpack(v)) {
                        dst[i] = word;
                    }
                }
            }

            #[target_feature(enable = $isa)]
            pub(super) fn permute_states(states: &mut [State1600; $n]) {
                let mut a = load(states);
                permute(&mut a);
                store(&a, states);
            }
        }
    };
}

permutation!(
    avx2,
    "avx2",
    4,
    __m256i,
    _mm256_xor_si256,
    _mm256_set1_epi64x,
    rotate4
);
permutation!(
    avx512f,
    "avx512f",
    8,
    __m512i,
    _mm512_xor_si512,
    _mm512_set1_epi64,
    rotate8
);

pub(crate) mod perkey;

#[inline]
fn permute4(Array(states): &mut ParState1600<Avx2Backend>) {
    #[cfg(test)]
    tests::VECTOR_CALLS.with(|calls| calls.set(calls.get() + 1));
    debug_assert!(std::is_x86_feature_detected!("avx2"));
    // SAFETY: `Avx2Backend` is selected only after runtime AVX2 detection.
    unsafe { avx2::permute_states(states) };
}

#[inline]
fn permute8(Array(states): &mut ParState1600<Avx512Backend>) {
    #[cfg(test)]
    tests::VECTOR_CALLS.with(|calls| calls.set(calls.get() + 1));
    debug_assert!(std::is_x86_feature_detected!("avx512f"));
    // SAFETY: `Avx512Backend` is selected only after runtime AVX-512F detection.
    unsafe { avx512f::permute_states(states) };
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        pub(super) static VECTOR_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn customized_leaves_use_ordinary_vector_permutations() {
        let requested = if cfg!(feature = "test-hooks") {
            std::env::var("DOVETAIL_KECCAK_BACKEND").ok()
        } else {
            None
        };
        let expected = match requested.as_deref() {
            Some("platform") => "platform",
            Some("avx2") => "avx2",
            Some("avx512") => "avx512",
            _ if std::is_x86_feature_detected!("avx512f") => "avx512",
            _ if std::is_x86_feature_detected!("avx2") => "avx2",
            _ => "platform",
        };
        assert_eq!(crate::backend_name(), expected);
        let block = [0x5a; 2 * crate::SHAKE256_RATE_BYTES];
        let inputs = [block.as_slice(); 8];
        VECTOR_CALLS.set(0);
        let leaves = crate::customized_chaining_values(&inputs, b"", b"leaves");
        assert_eq!(leaves.len(), inputs.len());
        // One prefix, two input blocks and one squeeze per vector group.
        let groups = match expected {
            "avx512" => 1,
            "avx2" => 2,
            _ => 0,
        };
        assert_eq!(VECTOR_CALLS.get(), 4 * groups);
    }

    fn deterministic_states<const N: usize>() -> [State1600; N] {
        array::from_fn(|lane| {
            array::from_fn(|word| {
                let lane = u64::try_from(lane).expect("lane index fits u64");
                let word = u64::try_from(word).expect("word index fits u64");
                lane.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(word.wrapping_mul(0x0101_0101_0101_0101))
            })
        })
    }

    fn scalar_expected<const N: usize>(mut states: [State1600; N]) -> [State1600; N] {
        let permutation = platform_p1600::<ROUNDS>();
        states.iter_mut().for_each(permutation);
        states
    }

    #[test]
    fn avx2_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut actual = deterministic_states::<4>();
        let expected = scalar_expected(actual);
        // SAFETY: the feature check above proves AVX2 availability.
        unsafe { avx2::permute_states(&mut actual) };
        assert_eq!(actual, expected);
    }

    #[test]
    fn avx512_matches_scalar() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        let mut actual = deterministic_states::<8>();
        let expected = scalar_expected(actual);
        // SAFETY: the feature check above proves AVX-512F availability.
        unsafe { avx512f::permute_states(&mut actual) };
        assert_eq!(actual, expected);
    }
}
