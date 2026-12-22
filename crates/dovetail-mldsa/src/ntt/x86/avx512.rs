//! The AVX-512F form of the transforms and of the sums of products.
//!
//! Layers of distance 16 and more pair whole vectors. They run two at a time,
//! so that one pass over the polynomial takes the butterflies of both.
//!
//! The layers of distances 8, 4, 2 and 1 run in registers on two vectors, a
//! block of 32 coefficients. Before each of them two shuffles bring the low
//! coefficients of its 16 butterflies into one vector and the high ones into
//! another. The order of the lanes then depends on the layer. The tables
//! `FORWARD_LOW` and `INVERSE_LOW` state it, and the multipliers of every lane
//! and the permutation back to the order of the memory are computed from them.

#![allow(clippy::wildcard_imports)]

use super::*;

/// Coefficients per vector.
const LANES: usize = 16;
/// Coefficients of a block of the in-register layers.
const NEAR: usize = 2 * LANES;

/// The position in its block of the low coefficient of the butterfly in each
/// lane, for the forward layers of distances 8, 4, 2 and 1. The high
/// coefficient is one distance above.
const FORWARD_LOW: [[usize; LANES]; 4] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
    [0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11, 24, 25, 26, 27],
    [0, 1, 4, 5, 16, 17, 20, 21, 8, 9, 12, 13, 24, 25, 28, 29],
    [0, 4, 2, 6, 16, 20, 18, 22, 8, 12, 10, 14, 24, 28, 26, 30],
];

/// The same for the inverse layers of distances 1, 2, 4 and 8.
const INVERSE_LOW: [[usize; LANES]; 4] = [
    [0, 2, 16, 18, 4, 6, 20, 22, 8, 10, 24, 26, 12, 14, 28, 30],
    [0, 16, 1, 17, 4, 20, 5, 21, 8, 24, 9, 25, 12, 28, 13, 29],
    [0, 16, 1, 17, 8, 24, 9, 25, 2, 18, 3, 19, 10, 26, 11, 27],
    [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23],
];

/// A multiplier for every lane, with its product by `q^-1 mod 2^32`.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Multipliers {
    value: [i32; LANES],
    times_qinv: [i32; LANES],
}

/// The multipliers of the four in-register layers for every block. The layer
/// of distance `len` numbers its butterfly groups of `2 * len` coefficients
/// from 0: group `g` takes twiddle `128 / len + g` in the forward transform and
/// the negated twiddle `256 / len - 1 - g` in the inverse.
const fn near_multipliers(
    low: &[[usize; LANES]; 4],
    forward: bool,
) -> [[Multipliers; 4]; RING_DEGREE / NEAR] {
    let zero = Multipliers {
        value: [0; LANES],
        times_qinv: [0; LANES],
    };
    let mut out = [[zero; 4]; RING_DEGREE / NEAR];
    let mut block = 0;
    while block < RING_DEGREE / NEAR {
        let mut layer = 0;
        while layer < 4 {
            let len = if forward { 8 >> layer } else { 1 << layer };
            let mut lane = 0;
            while lane < LANES {
                let group = (block * NEAR + low[layer][lane]) / (2 * len);
                let value = if forward {
                    ZETAS[RING_DEGREE / 2 / len + group]
                } else {
                    -ZETAS[RING_DEGREE / len - 1 - group]
                };
                out[block][layer].value[lane] = value;
                out[block][layer].times_qinv[lane] = value.wrapping_mul(QINV);
                lane += 1;
            }
            layer += 1;
        }
        block += 1;
    }
    out
}

static FORWARD_NEAR: [[Multipliers; 4]; RING_DEGREE / NEAR] = near_multipliers(&FORWARD_LOW, true);
static INVERSE_NEAR: [[Multipliers; 4]; RING_DEGREE / NEAR] = near_multipliers(&INVERSE_LOW, false);

/// The two-vector permutations that put the results of the last in-register
/// layer, of distance `len` with the low coefficients at `low`, back into the
/// order of the memory: lane `i` of result `n` takes position `16 n + i`.
const fn restoring(low: [usize; LANES], len: usize) -> [[i32; LANES]; 2] {
    let mut out = [[0; LANES]; 2];
    let mut lane = 0;
    while lane < LANES {
        let (first, second) = (low[lane], low[lane] + len);
        out[first / LANES][first % LANES] = lane as i32;
        out[second / LANES][second % LANES] = (LANES + lane) as i32;
        lane += 1;
    }
    out
}

static FORWARD_RESTORE: [[i32; LANES]; 2] = restoring(FORWARD_LOW[3], 1);
static INVERSE_RESTORE: [[i32; LANES]; 2] = restoring(INVERSE_LOW[3], 8);

/// `montgomery_reduce(p)` in each lane, where `even` and `odd` hold the products
/// `p` of the lanes and `t` holds `p q^-1 mod 2^32` in every lane.
#[inline]
#[target_feature(enable = "avx512f")]
fn reduce(even: __m512i, odd: __m512i, t: __m512i, vq: __m512i) -> __m512i {
    let even = _mm512_sub_epi64(even, _mm512_mul_epi32(t, vq));
    let odd = _mm512_sub_epi64(odd, _mm512_mul_epi32(_mm512_srli_epi64::<32>(t), vq));
    _mm512_mask_mov_epi32(_mm512_srli_epi64::<32>(even), 0xaaaa, odd)
}

/// `montgomery_reduce(x * z)` in each lane for a multiplier `z` that all lanes
/// share.
#[inline]
#[target_feature(enable = "avx512f")]
fn mont_mul_const(x: __m512i, z: i32, vq: __m512i) -> __m512i {
    let t = _mm512_mullo_epi32(x, _mm512_set1_epi32(z.wrapping_mul(QINV)));
    let z = _mm512_set1_epi32(z);
    let odd = _mm512_mul_epi32(_mm512_srli_epi64::<32>(x), z);
    reduce(_mm512_mul_epi32(x, z), odd, t, vq)
}

/// `montgomery_reduce(x * z)` in each lane for the multiplier `z` of the lane.
#[inline]
#[target_feature(enable = "avx512f")]
fn mont_mul_lanes(x: __m512i, by: &Multipliers, vq: __m512i) -> __m512i {
    let t = _mm512_mullo_epi32(x, load(&by.times_qinv));
    let z = load(&by.value);
    let odd = _mm512_mul_epi32(_mm512_srli_epi64::<32>(x), _mm512_srli_epi64::<32>(z));
    reduce(_mm512_mul_epi32(x, z), odd, t, vq)
}

/// `montgomery_reduce(x * y)` in each lane.
#[inline]
#[target_feature(enable = "avx512f")]
fn mont_prod(x: __m512i, y: __m512i, vqinv: __m512i, vq: __m512i) -> __m512i {
    let x_odd = _mm512_srli_epi64::<32>(x);
    let y_odd = _mm512_srli_epi64::<32>(y);
    let p_even = _mm512_mul_epi32(x, y);
    let p_odd = _mm512_mul_epi32(x_odd, y_odd);
    let t_even = _mm512_mul_epi32(p_even, vqinv);
    let t_odd = _mm512_mul_epi32(p_odd, vqinv);
    let r_even = _mm512_sub_epi64(p_even, _mm512_mul_epi32(t_even, vq));
    let r_odd = _mm512_sub_epi64(p_odd, _mm512_mul_epi32(t_odd, vq));
    _mm512_mask_mov_epi32(_mm512_srli_epi64::<32>(r_even), 0xaaaa, r_odd)
}

#[inline]
#[target_feature(enable = "avx512f")]
fn load(from: &[i32; LANES]) -> __m512i {
    // SAFETY: `from` is 64 readable bytes, and the load needs no alignment.
    unsafe { _mm512_loadu_si512(from.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn store(to: &mut [i32; LANES], v: __m512i) {
    // SAFETY: `to` is 64 writable bytes, and the store needs no alignment.
    unsafe { _mm512_storeu_si512(to.as_mut_ptr().cast(), v) }
}

/// `(x + y z, x - y z)`.
#[inline]
#[target_feature(enable = "avx512f")]
fn forward_butterfly(x: __m512i, y: __m512i, z: i32, vq: __m512i) -> (__m512i, __m512i) {
    let t = mont_mul_const(y, z, vq);
    (_mm512_add_epi32(x, t), _mm512_sub_epi32(x, t))
}

/// `(x + y, (x - y) z)`.
#[inline]
#[target_feature(enable = "avx512f")]
fn inverse_butterfly(x: __m512i, y: __m512i, z: i32, vq: __m512i) -> (__m512i, __m512i) {
    let d = mont_mul_const(_mm512_sub_epi32(x, y), z, vq);
    (_mm512_add_epi32(x, y), d)
}

/// The even and the odd ones of the 128-bit lanes of `x` and `y`, in order.
#[inline]
#[target_feature(enable = "avx512f")]
fn split_quarters(x: __m512i, y: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_shuffle_i32x4::<0x88>(x, y),
        _mm512_shuffle_i32x4::<0xdd>(x, y),
    )
}

/// The even and the odd ones of the 32-bit lanes of `x` and `y`: in each group
/// of 128 bits, two of `x` and then two of `y`.
#[inline]
#[target_feature(enable = "avx512f")]
fn split_words(x: __m512i, y: __m512i) -> (__m512i, __m512i) {
    let (x, y) = (_mm512_castsi512_ps(x), _mm512_castsi512_ps(y));
    (
        _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(x, y)),
        _mm512_castps_si512(_mm512_shuffle_ps::<0xdd>(x, y)),
    )
}

/// The four quarters of a block of vectors.
#[inline]
fn quarters(block: &mut [[i32; LANES]]) -> [&mut [[i32; LANES]]; 4] {
    let quarter = block.len() / 4;
    let (low, high) = block.split_at_mut(2 * quarter);
    let (a, b) = low.split_at_mut(quarter);
    let (c, d) = high.split_at_mut(quarter);
    [a, b, c, d]
}

/// The forward layers that pair vectors `2 * APART` and then `APART` apart.
#[inline]
#[target_feature(enable = "avx512f")]
fn forward_two_layers<const APART: usize>(a: &mut [i32; RING_DEGREE], vq: __m512i) {
    let blocks = a.as_chunks_mut::<LANES>().0.chunks_exact_mut(4 * APART);
    let first = blocks.len();
    for (b, block) in blocks.enumerate() {
        let k = first + b;
        let (outer, low, high) = (TWIDDLES[k], TWIDDLES[2 * k], TWIDDLES[2 * k + 1]);
        let [a0, a1, a2, a3] = quarters(block);
        for (((a0, a1), a2), a3) in a0.iter_mut().zip(a1).zip(a2).zip(a3) {
            let (x0, x2) = forward_butterfly(load(a0), load(a2), outer, vq);
            let (x1, x3) = forward_butterfly(load(a1), load(a3), outer, vq);
            let (x0, x1) = forward_butterfly(x0, x1, low, vq);
            let (x2, x3) = forward_butterfly(x2, x3, high, vq);
            store(a0, x0);
            store(a1, x1);
            store(a2, x2);
            store(a3, x3);
        }
    }
}

/// The inverse layers that pair vectors `APART` and then `2 * APART` apart,
/// with `finish` applied to every result.
#[inline]
#[target_feature(enable = "avx512f")]
fn inverse_two_layers<const APART: usize>(
    a: &mut [i32; RING_DEGREE],
    vq: __m512i,
    finish: impl Fn(__m512i) -> __m512i,
) {
    let blocks = a.as_chunks_mut::<LANES>().0.chunks_exact_mut(4 * APART);
    let last = 2 * blocks.len() - 1;
    for (b, block) in blocks.enumerate() {
        let k = last - b;
        let (outer, low, high) = (-TWIDDLES[k], -TWIDDLES[2 * k + 1], -TWIDDLES[2 * k]);
        let [a0, a1, a2, a3] = quarters(block);
        for (((a0, a1), a2), a3) in a0.iter_mut().zip(a1).zip(a2).zip(a3) {
            let (x0, x1) = inverse_butterfly(load(a0), load(a1), low, vq);
            let (x2, x3) = inverse_butterfly(load(a2), load(a3), high, vq);
            let (x0, x2) = inverse_butterfly(x0, x2, outer, vq);
            let (x1, x3) = inverse_butterfly(x1, x3, outer, vq);
            store(a0, finish(x0));
            store(a1, finish(x1));
            store(a2, finish(x2));
            store(a3, finish(x3));
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(super) fn forward(a: &mut [i32; RING_DEGREE]) {
    let vq = _mm512_set1_epi32(QI);
    forward_two_layers::<4>(a, vq);
    forward_two_layers::<1>(a, vq);

    let butterfly = |(x, y), by| {
        let t = mont_mul_lanes(y, by, vq);
        (_mm512_add_epi32(x, t), _mm512_sub_epi32(x, t))
    };
    let restore = [load(&FORWARD_RESTORE[0]), load(&FORWARD_RESTORE[1])];
    let blocks = a.as_chunks_mut::<LANES>().0.as_chunks_mut::<2>().0;
    for ([v0, v1], by) in blocks.iter_mut().zip(&FORWARD_NEAR) {
        let (x, y) = (load(v0), load(v1));
        let halves = (
            _mm512_shuffle_i32x4::<0x44>(x, y),
            _mm512_shuffle_i32x4::<0xee>(x, y),
        );
        let (x, y) = butterfly(halves, &by[0]);
        let (x, y) = butterfly(split_quarters(x, y), &by[1]);
        let pairs = (_mm512_unpacklo_epi64(x, y), _mm512_unpackhi_epi64(x, y));
        let (x, y) = butterfly(pairs, &by[2]);
        let (x, y) = butterfly(split_words(x, y), &by[3]);
        store(v0, _mm512_permutex2var_epi32(x, restore[0], y));
        store(v1, _mm512_permutex2var_epi32(x, restore[1], y));
    }
}

#[target_feature(enable = "avx512f")]
pub(super) fn inverse(a: &mut [i32; RING_DEGREE]) {
    let vq = _mm512_set1_epi32(QI);

    let butterfly = |(x, y), by| {
        let d = mont_mul_lanes(_mm512_sub_epi32(x, y), by, vq);
        (_mm512_add_epi32(x, y), d)
    };
    let restore = [load(&INVERSE_RESTORE[0]), load(&INVERSE_RESTORE[1])];
    let blocks = a.as_chunks_mut::<LANES>().0.as_chunks_mut::<2>().0;
    for ([v0, v1], by) in blocks.iter_mut().zip(&INVERSE_NEAR) {
        let (x, y) = butterfly(split_words(load(v0), load(v1)), &by[0]);
        let (x, y) = butterfly(split_words(x, y), &by[1]);
        let (x, y) = butterfly(split_quarters(x, y), &by[2]);
        let (x, y) = butterfly(split_quarters(x, y), &by[3]);
        store(v0, _mm512_permutex2var_epi32(x, restore[0], y));
        store(v1, _mm512_permutex2var_epi32(x, restore[1], y));
    }

    inverse_two_layers::<1>(a, vq, |x| x);
    inverse_two_layers::<4>(a, vq, |x| mont_mul_const(x, F as i32, vq));
}

#[target_feature(enable = "avx512f")]
pub(super) fn add_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    let (vq, vqinv) = (_mm512_set1_epi32(QI), _mm512_set1_epi32(QINV));
    let factors = x.as_chunks().0.iter().zip(y.as_chunks().0);
    for (sum, (x, y)) in sum.as_chunks_mut().0.iter_mut().zip(factors) {
        let product = mont_prod(load(x), load(y), vqinv, vq);
        store(sum, _mm512_add_epi32(load(sum), product));
    }
}

#[target_feature(enable = "avx512f")]
pub(super) fn add_reversed_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    let (vq, vqinv) = (_mm512_set1_epi32(QI), _mm512_set1_epi32(QINV));
    let turn = _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let factors = x.as_chunks().0.iter().rev().zip(y.as_chunks().0);
    for (sum, (x, y)) in sum.as_chunks_mut().0.iter_mut().zip(factors) {
        let x = _mm512_permutexvar_epi32(turn, load(x));
        let product = mont_prod(x, load(y), vqinv, vq);
        store(sum, _mm512_add_epi32(load(sum), product));
    }
}
