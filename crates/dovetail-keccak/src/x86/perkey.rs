//! Repeated Keccak-f for matrix expansion, packed `t1` decoding and dot
//! products for the public-key verifier. The key hash `tr` uses the ordinary
//! SHAKE256 batch path at every kernel level.

use super::State1600;
use std::arch::x86_64::{
    __m256i, __m512i, _mm256_add_epi64, _mm256_and_si256, _mm256_cvtepu32_epi64,
    _mm256_loadu_si256, _mm256_mul_epu32, _mm256_set1_epi64x, _mm256_srlv_epi64, _mm512_add_epi64,
    _mm512_and_si512, _mm512_cvtepu32_epi64, _mm512_mul_epu32, _mm512_set1_epi64, _mm512_set_epi64,
    _mm512_srlv_epi64, _mm_loadu_si128,
};

type Planes = [[u32; 256]; 6];

#[derive(Clone, Copy)]
enum Input<'a> {
    Matrix(&'a [i32; 256]),
    Packed(&'a [u8; 320]),
}

enum Job<'a, const N: usize> {
    Dot(Input<'a>, &'a Planes, &'a mut [u64; 6]),
    Squeeze(&'a mut [State1600; N], &'a mut [[[u64; 21]; N]]),
}

/// One scalar state for the verifier's portable override, including
/// when the process-wide Keccak backend has selected a vector width.
pub struct ScalarBackend;

impl keccak::Backend for ScalarBackend {
    type ParSize1600 = hybrid_array::typenum::U1;

    fn get_p1600<const ROUNDS: usize>() -> keccak::Fn1600 {
        super::platform_p1600::<ROUNDS>()
    }
}

/// A checked x86 kernel for four or eight independent public-key streams.
#[derive(Clone, Copy)]
pub struct KeyBatch<const N: usize>(fn(Job<'_, N>));

impl KeyBatch<4> {
    /// Return the four-way kernel if the CPU and OS support AVX2.
    #[must_use]
    pub fn detect() -> Option<Self> {
        fn run(job: Job<'_, 4>) {
            // SAFETY: detect only returns this function after checking AVX2.
            unsafe { avx2::run(job) };
        }
        std::is_x86_feature_detected!("avx2").then_some(Self(run))
    }
}

impl KeyBatch<8> {
    /// Return the eight-way kernel if AVX2 and AVX-512F are available.
    #[must_use]
    pub fn detect() -> Option<Self> {
        fn run(job: Job<'_, 8>) {
            // SAFETY: detect checks AVX2 and AVX-512F before returning this function.
            unsafe { avx512f::run(job) };
        }
        (std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avx512f"))
            .then_some(Self(run))
    }
}

impl<const N: usize> KeyBatch<N> {
    /// Add the six unsigned dot products of a sampled polynomial. Use canonical
    /// ML-DSA coefficients and weights and sum at most 56 entries per key.
    pub fn dot_matrix(self, poly: &[i32; 256], weights: &Planes, sums: &mut [u64; 6]) {
        (self.0)(Job::Dot(Input::Matrix(poly), weights, sums));
    }

    /// Decode 256 little-endian ten-bit fields and accumulate their six dots.
    /// Use canonical ML-DSA weights and sum at most eight rows per key.
    pub fn dot_packed(self, packed: &[u8; 320], weights: &Planes, sums: &mut [u64; 6]) {
        (self.0)(Job::Dot(Input::Packed(packed), weights, sums));
    }

    /// Permute once per output block, returning each SHAKE128 rate and
    /// leaving the full final states in place for callers that need more.
    pub fn squeeze(self, states: &mut [State1600; N], blocks: &mut [[[u64; 21]; N]]) {
        (self.0)(Job::Squeeze(states, blocks));
    }
}

/// Load a 40-bit little-endian group at `bytes[off..off+5]` into the low 40 bits of a `u64`.
/// When `off + 8 <= 320`, reads one unaligned `u64` (top 24 bits are masked off after shifting).
#[inline]
fn load_group40(bytes: &[u8; 320], off: usize) -> i64 {
    if off + 8 <= 320 {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&bytes[off..off + 8]);
        u64::from_le_bytes(buf).cast_signed()
    } else {
        let g = &bytes[off..off + 5];
        u64::from_le_bytes([g[0], g[1], g[2], g[3], g[4], 0, 0, 0]).cast_signed()
    }
}

// Each 64-bit lane carries one zero-extended factor in its low half.
// All reads use fixed-size arrays. No packed load crosses the last byte.
macro_rules! products {
    ($isa:literal, $n:tt, $v:ty, $load_half:ident, $widen:ident, $load_packed:ident,
     $shift:ident, $and:ident, $mul:ident, $add:ident, $splat:ident) => {
        #[target_feature(enable = $isa)]
        #[inline]
        fn widen_slice(words: &[u32; $n]) -> $v {
            // SAFETY: `$n * 4` matches the unaligned half-width load `$load_half`.
            $widen(unsafe { $load_half(words.as_ptr().cast()) })
        }

        #[target_feature(enable = $isa)]
        fn dot(input: Input<'_>, weights: &Planes, sums: &mut [u64; 6]) {
            const Q: u32 = 8_380_417;
            debug_assert!(weights.iter().flatten().all(|&w| w < Q));
            let shifts = pack(std::array::from_fn(|i| [0, 10, 20, 30][i % 4]));
            let mask10 = $splat(1023);
            let mut acc = [$splat(0); 6];
            for chunk in 0..256 / $n {
                let values = match input {
                    Input::Matrix(poly) => {
                        let slice = &poly.as_chunks::<$n>().0[chunk];
                        debug_assert!(slice.iter().all(|&w| w >= 0 && w.cast_unsigned() < Q));
                        // SAFETY: `[i32; $n]` has identical layout to `[u32; $n]` and
                        // non-negative ML-DSA coefficients are already canonical `u32`.
                        $widen(unsafe { $load_half(slice.as_ptr().cast()) })
                    }
                    Input::Packed(bytes) => {
                        // Broadcast each 40-bit group to four adjacent lanes, then shift & mask.
                        $and($shift($load_packed(bytes, chunk), shifts), mask10)
                    }
                };
                for (dst, plane) in acc.iter_mut().zip(weights) {
                    let factors = widen_slice(&plane.as_chunks::<$n>().0[chunk]);
                    let products = $mul(values, factors);
                    // At most 64 products per lane before the horizontal sum.
                    debug_assert!(unpack(products).into_iter().all(|p| p < 1_u64 << 46));
                    *dst = $add(*dst, products);
                }
            }
            for (sum, vector) in sums.iter_mut().zip(acc) {
                let lanes = unpack(vector);
                // Check the per-key ML-DSA-87 bound before the wrapping fold.
                debug_assert!({
                    let max = u128::from(Q - 1);
                    let bound = match input {
                        Input::Matrix(_) => 56 * 256 * max * max,
                        Input::Packed(_) => 8 * 256 * 1023 * max,
                    };
                    u128::from(*sum) + lanes.into_iter().map(u128::from).sum::<u128>() <= bound
                });
                *sum = lanes.into_iter().fold(*sum, u64::wrapping_add);
            }
        }
    };
}

#[target_feature(enable = "avx2")]
#[inline]
fn load_packed_avx2(bytes: &[u8; 320], chunk: usize) -> __m256i {
    _mm256_set1_epi64x(load_group40(bytes, chunk * 5))
}

#[target_feature(enable = "avx512f")]
#[inline]
fn load_packed_avx512(bytes: &[u8; 320], chunk: usize) -> __m512i {
    let w0 = load_group40(bytes, chunk * 10);
    let w1 = load_group40(bytes, chunk * 10 + 5);
    _mm512_set_epi64(w1, w1, w1, w1, w0, w0, w0, w0)
}

macro_rules! kernel {
    ($module:ident, $isa:literal, $n:tt, $v:ty, $splat:ident,
     $load_half:ident, $widen:ident, $load_packed:ident,
     $shift:ident, $and:ident, $mul:ident, $add:ident) => {
        mod $module {
            use super::*;
            use crate::x86::$module::{load, pack, permute, store, unpack};

            products!(
                $isa,
                $n,
                $v,
                $load_half,
                $widen,
                $load_packed,
                $shift,
                $and,
                $mul,
                $add,
                $splat
            );

            #[target_feature(enable = $isa)]
            pub(super) fn run(job: Job<'_, $n>) {
                let (states, blocks) = match job {
                    Job::Dot(input, weights, sums) => return dot(input, weights, sums),
                    Job::Squeeze(states, blocks) => (states, blocks),
                };
                let mut a = load(states);
                for block in blocks {
                    permute(&mut a);
                    store(&a, block);
                }
                store(&a, states);
            }
        }
    };
}

kernel!(
    avx2,
    "avx2",
    4,
    __m256i,
    _mm256_set1_epi64x,
    _mm_loadu_si128,
    _mm256_cvtepu32_epi64,
    load_packed_avx2,
    _mm256_srlv_epi64,
    _mm256_and_si256,
    _mm256_mul_epu32,
    _mm256_add_epi64
);
kernel!(
    avx512f,
    "avx512f",
    8,
    __m512i,
    _mm512_set1_epi64,
    _mm256_loadu_si256,
    _mm512_cvtepu32_epi64,
    load_packed_avx512,
    _mm512_srlv_epi64,
    _mm512_and_si512,
    _mm512_mul_epu32,
    _mm512_add_epi64
);

#[cfg(test)]
mod tests {
    use super::*;

    fn check<const N: usize>(kernel: Option<KeyBatch<N>>) {
        let Some(kernel) = kernel else {
            assert_ne!(
                std::env::var("DOVETAIL_REQUIRE_X86_LEVELS").as_deref(),
                Ok("1")
            );
            return;
        };
        let scalar = super::super::platform_p1600::<24>();
        let mut rng = 0x9b18_9476_812a_b8cd_u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for case in 0..65 {
            let mut states = std::array::from_fn(|_| {
                std::array::from_fn(|_| if case == 0 { 0 } else { next() })
            });
            let mut reference = states;
            let mut blocks = [[[0; 21]; N]; 5];
            kernel.squeeze(&mut states, &mut blocks);
            if case == 0 {
                for lane in blocks[0] {
                    assert_eq!(lane[0], 0xf125_8f79_40e1_dde7);
                    assert_eq!(lane[1], 0x84d5_ccf9_33c0_478a);
                }
            }
            for block in blocks {
                for (lane, state) in block.iter().zip(&mut reference) {
                    scalar(state);
                    assert_eq!(lane, &state[..21]);
                }
            }
            assert_eq!(states, reference);
            kernel.squeeze(&mut states, &mut blocks[..1]);
            for state in &mut reference {
                scalar(state);
            }
            assert_eq!(states, reference);
        }
    }

    #[test]
    fn four_lanes_known_answer_and_random_states() {
        check(KeyBatch::<4>::detect());
    }

    #[test]
    fn eight_lanes_known_answer_and_random_states() {
        check(KeyBatch::<8>::detect());
    }
}
