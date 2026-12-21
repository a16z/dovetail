//! NEON form of the two transforms and of the sums of pointwise products,
//! four coefficients per instruction.
//!
//! This is the only module of the crate that contains `unsafe` code, and it
//! is compiled only for aarch64 builds with NEON enabled. Its four entry
//! points are safe functions on whole polynomials, and each
//! returns exactly what the scalar function of the parent module returns,
//! bit for bit and not merely modulo `q`: every butterfly reads the values
//! that the scalar loops give it, and the product below equals
//! `montgomery_reduce` as an integer.
//! The scalar functions remain the reference; the parent's tests compare
//! the two on random and edge inputs.
//!
//! # The product
//!
//! For 32-bit `x` and `y`, `montgomery_reduce(x * y)` is `(a - t q) / 2^32`
//! with `a = x y` and `t = a q^-1 mod 2^32` read as a signed word; the
//! division is exact. `SQDMULH` returns `floor(2 u v / 2^32)`. Because
//! `2 a` and `2 t q` agree modulo `2^33`, their low words are equal, so
//! `floor(2 a / 2^32) - floor(2 t q / 2^32) = 2 (a - t q) / 2^32`, and the
//! halving subtraction returns the scalar result. `SQDMULH` saturates only
//! when both operands are `-2^31`. In the transforms one operand is always a
//! twiddle or `q`, whose magnitudes are below `2^23`, so it never does: the
//! identity holds there for every 32-bit coefficient. In the sums of
//! products both factors are coefficients, and the identity holds for every
//! pair but `(-2^31, -2^31)`, which the bound of the scalar reduction,
//! `|x y| <= 2^31 q`, excludes. The lazy bounds of the scalar code carry
//! over unchanged: no reduction is added or removed.
//!
//! The additions and subtractions wrap where the scalar code would
//! overflow, which its documented input bounds exclude.
//!
//! # Layers
//!
//! Butterflies at distance 4 or more pair whole vectors and run here in
//! NEON. Distances 2 and 1 pair coefficients inside one vector. In the
//! forward transform they run as the same scalar loops as the reference. In
//! the inverse transform they run in NEON on two vectors at a time: the
//! coefficients of eight consecutive positions are regrouped so that the two
//! sides of every butterfly meet in the same lane of two registers, with one
//! twiddle per lane. A butterfly of these two layers stays inside its eight
//! positions, so the values are those of the scalar loops.

use core::arch::aarch64::{
    int32x4_t, vaddq_s32, vdupq_n_s32, vextq_s32, vhsubq_s32, vld1q_s32, vmulq_s32, vqdmulhq_s32,
    vrev64q_s32, vst1q_s32, vsubq_s32, vuzp1q_s32, vuzp2q_s32,
};

use super::{F, ZETAS};
use crate::params::RING_DEGREE;
use crate::reduce::{montgomery_reduce, QI, QINV};

/// The twiddle table at one address, so that a layer borrows a part of it
/// in the place of copying the constant.
static TWIDDLES: [i32; RING_DEGREE] = ZETAS;

/// Coefficients per vector.
const LANES: usize = 4;

// A polynomial is a whole number of vectors, so the splits into vectors
// below leave no coefficient out.
const _: () = assert!(RING_DEGREE.is_multiple_of(LANES));

/// Butterfly distances that pair whole vectors, in forward order.
const VECTOR_DISTANCES: [usize; 6] = [128, 64, 32, 16, 8, 4];

/// Butterfly distances inside one vector, in forward order.
const SCALAR_DISTANCES: [usize; 2] = [2, 1];

/// A fixed multiplier `c` with `c q^-1 mod 2^32`, so that the product needs
/// no multiplication to find the low word of `x c`.
#[derive(Clone, Copy)]
struct Multiplier {
    value: i32,
    times_qinv: i32,
}

impl Multiplier {
    const fn new(value: i32) -> Self {
        Self {
            value,
            times_qinv: value.wrapping_mul(QINV),
        }
    }
}

/// Positions that one step of the inverse layers of distances 1 and 2 reads
/// and writes: two vectors.
const NEAR: usize = 2 * LANES;

const _: () = assert!(RING_DEGREE.is_multiple_of(NEAR));

/// Multipliers of the inverse butterflies of distances 1 and 2 on the eight
/// positions `8 m .. 8 m + 8`, each with its product by `q^-1 mod 2^32`.
#[derive(Clone, Copy)]
struct NearTwiddles {
    /// Distance 1: lane `i` holds the multiplier of the pair of positions
    /// `8 m + 2 i` and `8 m + 2 i + 1`.
    pairs: [i32; LANES],
    pairs_times_qinv: [i32; LANES],
    /// Distance 2: lanes 0 and 2 hold the multiplier of the positions
    /// `8 m .. 8 m + 4`, lanes 1 and 3 that of `8 m + 4 .. 8 m + 8`.
    blocks: [i32; LANES],
    blocks_times_qinv: [i32; LANES],
}

/// The multipliers of [`NearTwiddles`] for every `m`. The scalar inverse
/// numbers the twiddles downwards from 255: the pair `b` of distance 1 reads
/// twiddle `255 - b`, the block `b` of distance 2 reads twiddle `127 - b`,
/// and each multiplies by the negated twiddle. Twiddles are centered, so the
/// negation cannot overflow.
const fn near_twiddles() -> [NearTwiddles; RING_DEGREE / NEAR] {
    let zero = [0_i32; LANES];
    let mut table = [NearTwiddles {
        pairs: zero,
        pairs_times_qinv: zero,
        blocks: zero,
        blocks_times_qinv: zero,
    }; RING_DEGREE / NEAR];
    let mut m = 0;
    while m < RING_DEGREE / NEAR {
        let mut lane = 0;
        while lane < LANES {
            let pair = Multiplier::new(-ZETAS[RING_DEGREE - 1 - (LANES * m + lane)]);
            let block = Multiplier::new(-ZETAS[RING_DEGREE / 2 - 1 - (2 * m + lane % 2)]);
            table[m].pairs[lane] = pair.value;
            table[m].pairs_times_qinv[lane] = pair.times_qinv;
            table[m].blocks[lane] = block.value;
            table[m].blocks_times_qinv[lane] = block.times_qinv;
            lane += 1;
        }
        m += 1;
    }
    table
}

static NEAR_TWIDDLES: [NearTwiddles; RING_DEGREE / NEAR] = near_twiddles();

/// In-place forward transform; equal to the scalar forward transform.
pub(super) fn forward(a: &mut [i32; RING_DEGREE]) {
    for len in VECTOR_DISTANCES {
        // The scalar loop numbers the twiddles from 1 across the layers: the
        // layer of distance `len` starts at `128 / len`.
        let first = RING_DEGREE / 2 / len;
        for (block, &zeta) in a.chunks_exact_mut(2 * len).zip(&TWIDDLES[first..]) {
            let (low, high) = block.split_at_mut(len);
            let zeta = Multiplier::new(zeta);
            let (low, _) = low.as_chunks_mut::<LANES>();
            let (high, _) = high.as_chunks_mut::<LANES>();
            for (low, high) in low.iter_mut().zip(high) {
                forward_step(low, high, zeta);
            }
        }
    }
    for len in SCALAR_DISTANCES {
        let first = RING_DEGREE / 2 / len;
        for (block, &zeta) in a.chunks_exact_mut(2 * len).zip(&TWIDDLES[first..]) {
            let (low, high) = block.split_at_mut(len);
            for (x, y) in low.iter_mut().zip(high) {
                let t = montgomery_reduce(i64::from(zeta) * i64::from(*y));
                *y = *x - t;
                *x += t;
            }
        }
    }
}

/// In-place inverse transform with the scaling of the scalar inverse; equal
/// to the scalar inverse transform.
pub(super) fn inverse(a: &mut [i32; RING_DEGREE]) {
    let (vectors, _) = a.as_chunks_mut::<LANES>();
    for (pair, twiddles) in vectors
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(&NEAR_TWIDDLES)
    {
        let [first, second] = pair;
        inverse_near_step(first, second, twiddles);
    }
    // The scalar loop numbers the twiddles downwards from 255 across the
    // layers: the layer of distance `len` reads `256 / len - 1` first.
    for len in VECTOR_DISTANCES.into_iter().rev() {
        let twiddles = TWIDDLES[..RING_DEGREE / len].iter().rev();
        for (block, &zeta) in a.chunks_exact_mut(2 * len).zip(twiddles) {
            let (low, high) = block.split_at_mut(len);
            // Twiddles are centered, so the negation cannot overflow.
            let zeta = Multiplier::new(-zeta);
            let (low, _) = low.as_chunks_mut::<LANES>();
            let (high, _) = high.as_chunks_mut::<LANES>();
            for (low, high) in low.iter_mut().zip(high) {
                inverse_step(low, high, zeta);
            }
        }
    }
    let scale = Multiplier::new(F as i32);
    let (vectors, _) = a.as_chunks_mut::<LANES>();
    for lanes in vectors {
        scale_step(lanes, scale);
    }
}

/// `sum[i] += montgomery_reduce(x[i] * y[i])`; equal to the scalar sum of
/// products.
pub(super) fn add_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    let (sum, _) = sum.as_chunks_mut::<LANES>();
    let (x, _) = x.as_chunks::<LANES>();
    let (y, _) = y.as_chunks::<LANES>();
    for ((sum, x), y) in sum.iter_mut().zip(x).zip(y) {
        add_products_step(sum, x, y);
    }
}

/// `sum[i] += montgomery_reduce(x[255 - i] * y[i])`; equal to the scalar
/// sum of products with one factor reversed.
pub(super) fn add_reversed_products(
    sum: &mut [i32; RING_DEGREE],
    x: &[i32; RING_DEGREE],
    y: &[i32; RING_DEGREE],
) {
    let (sum, _) = sum.as_chunks_mut::<LANES>();
    let (x, _) = x.as_chunks::<LANES>();
    let (y, _) = y.as_chunks::<LANES>();
    for ((sum, x), y) in sum.iter_mut().zip(x.iter().rev()).zip(y) {
        // The vectors of `x` are met from the last to the first, and the
        // lanes of each are turned in the step, so that lane `j` of vector
        // `v` meets coefficient `255 - (4 v + j)`.
        add_turned_products_step(sum, x, y);
    }
}

/// `montgomery_reduce(x * c)` in each lane, for every 32-bit `x`.
///
/// # Safety
///
/// The CPU must support NEON. The function reads and writes no memory: it
/// takes and returns vector values only.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn montgomery_mul(x: int32x4_t, c: Multiplier) -> int32x4_t {
    montgomery_mul_lanes(x, vdupq_n_s32(c.value), vdupq_n_s32(c.times_qinv))
}

/// `montgomery_reduce(x * c)` in each lane with a multiplier of its own in
/// every lane: `value` holds the multipliers and `times_qinv` their products
/// by `q^-1 mod 2^32`. It is exact for every 32-bit `x` when no multiplier
/// is `-2^31`.
///
/// # Safety
///
/// The CPU must support NEON. The function reads and writes no memory: it
/// takes and returns vector values only.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn montgomery_mul_lanes(x: int32x4_t, value: int32x4_t, times_qinv: int32x4_t) -> int32x4_t {
    let t = vmulq_s32(x, times_qinv);
    vhsubq_s32(vqdmulhq_s32(x, value), vqdmulhq_s32(t, vdupq_n_s32(QI)))
}

/// `montgomery_reduce(x * y)` in each lane, for every pair of 32-bit `x` and
/// `y` but `x = y = -2^31`, where the first `SQDMULH` saturates.
///
/// # Safety
///
/// The CPU must support NEON. The function reads and writes no memory: it
/// takes and returns vector values only.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn montgomery_product(x: int32x4_t, y: int32x4_t) -> int32x4_t {
    let t = vmulq_s32(vmulq_s32(x, y), vdupq_n_s32(QINV));
    vhsubq_s32(vqdmulhq_s32(x, y), vqdmulhq_s32(t, vdupq_n_s32(QI)))
}

/// Four products added to four sums: `sum` becomes `sum + x y`.
#[inline]
fn add_products_step(sum: &mut [i32; LANES], x: &[i32; LANES], y: &[i32; LANES]) {
    // SAFETY: this module is compiled only when NEON is enabled for the whole
    // build, which is all `montgomery_product` and the intrinsics require.
    // Each pointer comes from a reference to an array of four `i32`, which is
    // exactly the memory one load or store of four 32-bit lanes touches;
    // these loads and the store need no vector alignment. The store goes
    // through the exclusive borrow, after the three loads.
    unsafe {
        let product = montgomery_product(vld1q_s32(x.as_ptr()), vld1q_s32(y.as_ptr()));
        let total = vaddq_s32(vld1q_s32(sum.as_ptr()), product);
        vst1q_s32(sum.as_mut_ptr(), total);
    }
}

/// Four products added to four sums, with the lanes of `x` met from the last
/// to the first: lane `j` of `sum` becomes `sum[j] + x[3 - j] y[j]`.
#[inline]
fn add_turned_products_step(sum: &mut [i32; LANES], x: &[i32; LANES], y: &[i32; LANES]) {
    // SAFETY: this module is compiled only when NEON is enabled for the whole
    // build, which is all `montgomery_product` and the intrinsics require.
    // Each pointer comes from a reference to an array of four `i32`, which is
    // exactly the memory one load or store of four 32-bit lanes touches;
    // these loads and the store need no vector alignment. The store goes
    // through the exclusive borrow, after the three loads.
    unsafe {
        // Lanes (0, 1, 2, 3) become (1, 0, 3, 2), then the halves change
        // places: (3, 2, 1, 0).
        let swapped = vrev64q_s32(vld1q_s32(x.as_ptr()));
        let turned = vextq_s32::<2>(swapped, swapped);
        let product = montgomery_product(turned, vld1q_s32(y.as_ptr()));
        let total = vaddq_s32(vld1q_s32(sum.as_ptr()), product);
        vst1q_s32(sum.as_mut_ptr(), total);
    }
}

/// The inverse butterflies of distance 1 and then of distance 2 on eight
/// consecutive positions, `first` holding the first four: each pair
/// `(x, y)` becomes `(x + y, zeta (x - y))`, as in the scalar loops.
#[inline]
fn inverse_near_step(first: &mut [i32; LANES], second: &mut [i32; LANES], twiddles: &NearTwiddles) {
    // SAFETY: this module is compiled only when NEON is enabled for the whole
    // build, which is all `montgomery_mul_lanes` and the intrinsics require.
    // Each pointer comes from a reference to an array of four `i32`, which is
    // exactly the memory one load or store of four 32-bit lanes touches;
    // these loads and stores need no vector alignment. The two arrays that
    // are written are distinct exclusive borrows, and both are read before
    // either is written.
    unsafe {
        let a = vld1q_s32(first.as_ptr());
        let b = vld1q_s32(second.as_ptr());
        // Distance 1. With positions numbered 0 to 7, `x` holds positions
        // (0, 2, 4, 6) and `y` holds (1, 3, 5, 7): lane `i` is pair `i`.
        let x = vuzp1q_s32(a, b);
        let y = vuzp2q_s32(a, b);
        let sums = vaddq_s32(x, y);
        let scaled = montgomery_mul_lanes(
            vsubq_s32(x, y),
            vld1q_s32(twiddles.pairs.as_ptr()),
            vld1q_s32(twiddles.pairs_times_qinv.as_ptr()),
        );
        // Distance 2. `x` holds positions (0, 4, 1, 5) and `y` holds
        // (2, 6, 3, 7): lanes 0 and 2 are in the first four positions, lanes
        // 1 and 3 in the last four.
        let x = vuzp1q_s32(sums, scaled);
        let y = vuzp2q_s32(sums, scaled);
        let sums = vaddq_s32(x, y);
        let scaled = montgomery_mul_lanes(
            vsubq_s32(x, y),
            vld1q_s32(twiddles.blocks.as_ptr()),
            vld1q_s32(twiddles.blocks_times_qinv.as_ptr()),
        );
        // `sums` holds positions (0, 4, 1, 5) and `scaled` holds
        // (2, 6, 3, 7); the stores put them back in order.
        vst1q_s32(first.as_mut_ptr(), vuzp1q_s32(sums, scaled));
        vst1q_s32(second.as_mut_ptr(), vuzp2q_s32(sums, scaled));
    }
}

/// Four forward butterflies: `(x, y)` becomes `(x + zeta y, x - zeta y)`.
#[inline]
fn forward_step(low: &mut [i32; LANES], high: &mut [i32; LANES], zeta: Multiplier) {
    // SAFETY: this module is compiled only when NEON is enabled for the whole
    // build, which is all `montgomery_mul` and the intrinsics require. Each
    // pointer comes from a reference to an array of four `i32`, which is
    // exactly the memory one load or store of four 32-bit lanes touches;
    // these loads and stores need no vector alignment. The two arrays are
    // distinct exclusive borrows.
    unsafe {
        let x = vld1q_s32(low.as_ptr());
        let t = montgomery_mul(vld1q_s32(high.as_ptr()), zeta);
        vst1q_s32(low.as_mut_ptr(), vaddq_s32(x, t));
        vst1q_s32(high.as_mut_ptr(), vsubq_s32(x, t));
    }
}

/// Four inverse butterflies: `(x, y)` becomes `(x + y, zeta (x - y))`.
#[inline]
fn inverse_step(low: &mut [i32; LANES], high: &mut [i32; LANES], zeta: Multiplier) {
    // SAFETY: this module is compiled only when NEON is enabled for the whole
    // build, which is all `montgomery_mul` and the intrinsics require. Each
    // pointer comes from a reference to an array of four `i32`, which is
    // exactly the memory one load or store of four 32-bit lanes touches;
    // these loads and stores need no vector alignment. The two arrays are
    // distinct exclusive borrows.
    unsafe {
        let x = vld1q_s32(low.as_ptr());
        let y = vld1q_s32(high.as_ptr());
        vst1q_s32(low.as_mut_ptr(), vaddq_s32(x, y));
        vst1q_s32(high.as_mut_ptr(), montgomery_mul(vsubq_s32(x, y), zeta));
    }
}

/// Four coefficients multiplied by the final scaling factor.
#[inline]
fn scale_step(lanes: &mut [i32; LANES], scale: Multiplier) {
    // SAFETY: this module is compiled only when NEON is enabled for the whole
    // build, which is all `montgomery_mul` and the intrinsics require. The
    // pointer comes from a reference to an array of four `i32`, which is
    // exactly the memory one load or store of four 32-bit lanes touches; the
    // load and the store need no vector alignment.
    unsafe {
        let x = vld1q_s32(lanes.as_ptr());
        vst1q_s32(lanes.as_mut_ptr(), montgomery_mul(x, scale));
    }
}
