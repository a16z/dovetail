// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, dd51f0f5.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The bit-level kernels of the layer prover, over one block position at a time: the 32 packs of
//! one bit position of one block.
//!
//! Portable, NEON (PMULL) and x86-64 forms agree bit for bit. With AVX-512F/BW, VPCLMULQDQ
//! and GFNI enabled, x86-64 uses fixed kernels. Otherwise it selects a level at run time.

#[cfg(any(
    test,
    not(any(
        all(aarch64_neon_le, target_feature = "aes"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        )
    ))
))]
use crate::primitives::field::gf2_64::mul_wide;

use crate::primitives::field::FIELD_WORDS;
use crate::rmfe::RMFE;
use crate::witness::BLOCK_WORDS;

/// Packs in a block position.
pub const PACKS: usize = 2 * GROUP;
/// Packs the bit-level rounds fold together: half a block.
pub const GROUP: usize = 1 << SKIP;
/// Variables indexing the packs of a group.
pub const SKIP: usize = 4;
/// Points of `{0, 1, infinity}^SKIP`, and those of them with a coordinate at infinity.
pub const TERNARY: usize = 3usize.pow(4);
pub const MIXED: usize = TERNARY - GROUP;
/// The mixed points of a block position's two groups, rounded up to whole vectors.
pub const MIXED_PADDED: usize = (2 * MIXED).next_multiple_of(8);
/// Lanes in each vector of values on the low two Boolean variables.
const VECTOR_LANES: usize = 4;
/// New high-variable vectors, beyond the four Boolean assignments.
const NEW_VECTORS: usize = HIGH.len() - VECTOR_LANES;
/// Start of the low-variable mixed points after the new vectors' Boolean points.
const LOW_AT: usize = VECTOR_LANES * NEW_VECTORS;
/// Start of each high-variable vector's sum over all four low-variable lanes.
const SUMS_AT: usize = LOW_AT + VECTOR_LANES * HIGH.len();
/// Whole-vector outputs per group; the remaining lane sums share a final vector.
const VECTOR_OUTPUTS: usize = MIXED - 1;
/// Start of the last output of each group.
const LAST_AT: usize = 2 * VECTOR_OUTPUTS;
// The extension equations are fixed to four variables, split two by two.
const _: () = assert!(SKIP == 4 && SUMS_AT + HIGH.len() == MIXED);
const _: () = assert!(VECTOR_OUTPUTS.is_multiple_of(VECTOR_LANES) && LAST_AT + 2 <= MIXED_PADDED);

/// Sums of `value * weight word`, a 128-bit product each, laid out as the vector kernel leaves
/// them: entry `i` of a run of eight sits at `[2 * (i / 8) + i % 2][(i % 8) / 2]`.
#[cfg(not(aarch64_neon_le))]
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Lanes(pub [u128; 4]);

/// Per mixed point of each group, the sum over positions of `weight * product`, as two
/// partial products.
#[cfg(not(aarch64_neon_le))]
pub struct SkipAcc(pub [[Lanes; MIXED_PADDED / 4]; FIELD_WORDS]);

/// Per mixed point of each group, the sum over positions of `weight * product`, as two
/// partial products laid out contiguously per slot for paired NEON loads and stores.
#[cfg(aarch64_neon_le)]
#[repr(C, align(64))]
pub struct SkipAcc(pub [[u128; MIXED_PADDED]; FIELD_WORDS]);

impl SkipAcc {
    pub fn new() -> Box<Self> {
        #[cfg(not(aarch64_neon_le))]
        {
            Box::new(Self([[Lanes([0; 4]); MIXED_PADDED / 4]; FIELD_WORDS]))
        }
        #[cfg(aarch64_neon_le)]
        {
            Box::new(Self([[0u128; MIXED_PADDED]; FIELD_WORDS]))
        }
    }

    pub fn clear(&mut self) {
        #[cfg(not(aarch64_neon_le))]
        {
            self.0 = [[Lanes([0; 4]); MIXED_PADDED / 4]; FIELD_WORDS];
        }
        #[cfg(aarch64_neon_le)]
        {
            self.0 = [[0u128; MIXED_PADDED]; FIELD_WORDS];
        }
    }

    /// The two partial products of slot `i`.
    pub fn get(&self, i: usize) -> [u128; FIELD_WORDS] {
        #[cfg(not(aarch64_neon_le))]
        {
            std::array::from_fn(|k| self.0[k][2 * (i / 8) + i % 2].0[(i % 8) / 2])
        }
        #[cfg(aarch64_neon_le)]
        {
            std::array::from_fn(|k| self.0[k][i])
        }
    }
}

/// The points of `{0, 1, infinity}^2` of the high two variables, with infinity as 2, in the
/// order [`extend_group`] builds their values: the four binary points, then the mixed ones.
const HIGH: [(usize, usize); 9] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 0),
    (2, 1),
    (0, 2),
    (1, 2),
    (2, 2),
];
/// The mixed points of the low two variables, in the order their values fill a vector.
const LOW_MIXED: [(usize, usize); 4] = [(2, 0), (2, 1), (0, 2), (1, 2)];

/// The mixed slot of output `i` of group `half` of a block position: each group's first 64 outputs
/// are whole vectors, and their last outputs share a pair of slots.
#[inline(always)]
pub const fn mixed_slot(half: usize, i: usize) -> usize {
    if i < VECTOR_OUTPUTS {
        VECTOR_OUTPUTS * half + i
    } else {
        LAST_AT + half
    }
}

/// Extend one group's values on the binary cube to the mixed points of `{0, 1, infinity}^SKIP`:
/// along each variable, the value at infinity is the sum of the two others.
///
/// The values are four vectors of four, the high two variables across the vectors and the low
/// two within them. Across, there are nine vectors, five of them new. Within each of the nine,
/// the low variables have five mixed points: four filling a vector, and the sum of all four
/// lanes. The outputs are the new vectors' binary points, every vector's four low mixed points,
/// then every vector's lane sum; [`mixed_points`] names each by its ternary digits.
#[cfg(any(test, not(aarch64_neon_le)))]
#[inline(always)]
fn extend_into_half(v: &[u32; GROUP], out: &mut [u32; VECTOR_OUTPUTS]) -> u32 {
    let q0: [u32; 4] = v[0..4].try_into().unwrap();
    let q1: [u32; 4] = v[4..8].try_into().unwrap();
    let q2: [u32; 4] = v[8..12].try_into().unwrap();
    let q3: [u32; 4] = v[12..16].try_into().unwrap();
    let x = |a: [u32; 4], b: [u32; 4]| [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]];
    let (w4, w5) = (x(q0, q1), x(q2, q3));
    let w = [q0, q1, q2, q3, w4, w5, x(q0, q2), x(q1, q3), x(w4, w5)];
    for (k, wk) in w[4..].iter().enumerate() {
        out[4 * k..][..4].copy_from_slice(wk);
    }
    let mut last_sum = 0u32;
    for (k, wk) in w.iter().enumerate() {
        let m0 = wk[0] ^ wk[1];
        let m1 = wk[2] ^ wk[3];
        out[LOW_AT + VECTOR_LANES * k..][..4].copy_from_slice(&[
            m0,
            m1,
            wk[0] ^ wk[2],
            wk[1] ^ wk[3],
        ]);
        let sum = m0 ^ m1;
        if k < HIGH.len() - 1 {
            out[SUMS_AT + k] = sum;
        } else {
            last_sum = sum;
        }
    }
    last_sum
}

#[cfg(test)]
pub fn extend_group(v: &[u32; GROUP]) -> [u32; MIXED] {
    let mut out = [0u32; MIXED];
    let last = extend_into_half(v, (&mut out[..VECTOR_OUTPUTS]).try_into().unwrap());
    out[VECTOR_OUTPUTS] = last;
    out
}

/// The ternary index of each output of [`extend_group`]: variable `k`'s point is its `k`-th
/// digit, with infinity as 2.
pub fn mixed_points() -> [usize; MIXED] {
    let index = |(c0, c1): (usize, usize), (c2, c3): (usize, usize)| c0 + 3 * c1 + 9 * c2 + 27 * c3;
    std::array::from_fn(|i| match i {
        0..LOW_AT => index(((i % 4) & 1, (i % 4) >> 1), HIGH[4 + i / 4]),
        LOW_AT..SUMS_AT => index(LOW_MIXED[(i - LOW_AT) % 4], HIGH[(i - LOW_AT) / 4]),
        _ => index((2, 2), HIGH[i - SUMS_AT]),
    })
}

/// Both groups of a block position, at their [`mixed_slot`]s.
#[cfg(any(test, not(aarch64_neon_le)))]
#[inline(always)]
pub fn extend(packs: &[u32; PACKS], out: &mut [u32; MIXED_PADDED]) {
    let last0 = extend_into_half(
        packs[..GROUP].try_into().unwrap(),
        (&mut out[..VECTOR_OUTPUTS]).try_into().unwrap(),
    );
    let last1 = extend_into_half(
        packs[GROUP..].try_into().unwrap(),
        (&mut out[VECTOR_OUTPUTS..LAST_AT]).try_into().unwrap(),
    );
    out[LAST_AT] = last0;
    out[LAST_AT + 1] = last1;
}

/// [`extend`] of [`embed`].
#[inline(always)]
pub fn embed_extend(words: &[u64; BLOCK_WORDS], out: &mut [u32; MIXED_PADDED]) {
    #[cfg(aarch64_neon_le)]
    neon::embed_extend(words, out);
    #[cfg(not(aarch64_neon_le))]
    extend(&embed(words), out);
}

/// The 32 packs of a block position, embedded.
#[inline(always)]
pub fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))]
    // SAFETY: AVX-512/GFNI/VPCLMULQDQ are enabled by this cfg; the fixed-size
    // array references provide the complete input and exclusive output regions.
    unsafe {
        x86::embed(words)
    }
    #[cfg(aarch64_neon_le)]
    {
        neon::embed(words)
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        ),
        aarch64_neon_le
    )))]
    embed_portable(words)
}

#[cfg(any(
    test,
    not(any(
        aarch64_neon_le,
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        )
    ))
))]
pub fn embed_portable(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    std::array::from_fn(|q| RMFE.embed((words[q / 4] >> (16 * (q % 4))) as u16))
}

/// The unprojected `chi` of 32 packs: `ones * (a + c) + b * c`.
#[inline(always)]
pub fn products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))]
    // SAFETY: AVX-512/GFNI/VPCLMULQDQ are enabled by this cfg; the fixed-size
    // array references provide the complete input and exclusive output regions.
    unsafe {
        x86::products(a, b, c)
    }
    #[cfg(all(aarch64_neon_le, target_feature = "aes"))]
    {
        // SAFETY: AES/PMULL is enabled at compile time.
        unsafe { neon::products(a, b, c) }
    }
    #[cfg(all(aarch64_neon_le, not(target_feature = "aes")))]
    {
        if std::arch::is_aarch64_feature_detected!("aes") {
            // SAFETY: AES/PMULL was verified at runtime above.
            unsafe { neon::products(a, b, c) }
        } else {
            products_portable(a, b, c)
        }
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        ),
        aarch64_neon_le
    )))]
    products_portable(a, b, c)
}

#[cfg(any(
    test,
    not(any(
        all(aarch64_neon_le, target_feature = "aes"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        )
    ))
))]
pub fn products_portable(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
    let ones = u64::from(RMFE.ones);
    std::array::from_fn(|q| {
        (mul_wide(ones, u64::from(a[q] ^ c[q])) ^ mul_wide(u64::from(b[q]), u64::from(c[q]))) as u64
    })
}

/// One row of five positions, which `chi` mixes cyclically: for every pattern,
/// `acc[p] += sum over x of weights[x] * e[x + 1][p] * e[x + 2][p]`.
#[inline(always)]
pub fn skip_row(
    acc: &mut SkipAcc,
    e: &[[u32; MIXED_PADDED]; 5],
    weights: [&[u64; FIELD_WORDS]; 5],
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))]
    // SAFETY: AVX-512/GFNI/VPCLMULQDQ are enabled by this cfg; the fixed-size
    // array references provide the complete input and exclusive output regions.
    unsafe {
        x86::skip_row(acc, e, weights);
    }
    #[cfg(all(aarch64_neon_le, target_feature = "aes"))]
    {
        // SAFETY: AES/PMULL is enabled at compile time.
        unsafe { neon::skip_row(acc, e, weights) };
    }
    #[cfg(all(aarch64_neon_le, not(target_feature = "aes")))]
    {
        if std::arch::is_aarch64_feature_detected!("aes") {
            // SAFETY: AES/PMULL was verified at runtime above.
            unsafe { neon::skip_row(acc, e, weights) };
        } else {
            skip_row_portable(acc, e, weights);
        }
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        ),
        aarch64_neon_le
    )))]
    skip_row_portable(acc, e, weights);
}

#[cfg(any(
    test,
    not(any(
        all(aarch64_neon_le, target_feature = "aes"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        )
    ))
))]
pub fn skip_row_portable(
    acc: &mut SkipAcc,
    e: &[[u32; MIXED_PADDED]; 5],
    weights: [&[u64; FIELD_WORDS]; 5],
) {
    for x in 0..5 {
        let (b, c) = (&e[(x + 1) % 5], &e[(x + 2) % 5]);
        for p in 0..MIXED_PADDED {
            let product = mul_wide(u64::from(b[p]), u64::from(c[p])) as u64;
            for (k, &weight) in weights[x].iter().enumerate() {
                #[cfg(not(aarch64_neon_le))]
                {
                    acc.0[k][2 * (p / 8) + p % 2].0[(p % 8) / 2] ^= mul_wide(product, weight);
                }
                #[cfg(aarch64_neon_le)]
                {
                    acc.0[k][p] ^= mul_wide(product, weight);
                }
            }
        }
    }
}

/// `sum over a group's packs of weights[.][q] * e[q]`, as two partial products.
#[cfg(test)]
#[inline(always)]
pub fn fold_group(e: &[u32; GROUP], weights: &[[u64; GROUP]; FIELD_WORDS]) -> [u128; FIELD_WORDS] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))]
    // SAFETY: AVX-512/GFNI/VPCLMULQDQ are enabled by this cfg; the fixed-size
    // array references provide the complete input and exclusive output regions.
    unsafe {
        x86::fold_group(e, weights)
    }
    #[cfg(all(aarch64_neon_le, target_feature = "aes"))]
    {
        // SAFETY: AES/PMULL is enabled at compile time.
        unsafe { neon::fold_group(e, weights) }
    }
    #[cfg(all(aarch64_neon_le, not(target_feature = "aes")))]
    {
        if std::arch::is_aarch64_feature_detected!("aes") {
            // SAFETY: AES/PMULL was verified at runtime above.
            unsafe { neon::fold_group(e, weights) }
        } else {
            fold_group_portable(e, weights)
        }
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        ),
        aarch64_neon_le
    )))]
    fold_group_portable(e, weights)
}

#[cfg(test)]
pub fn fold_group_portable(
    e: &[u32; GROUP],
    weights: &[[u64; GROUP]; FIELD_WORDS],
) -> [u128; FIELD_WORDS] {
    std::array::from_fn(|k| {
        (0..GROUP).fold(0, |acc, q| acc ^ mul_wide(u64::from(e[q]), weights[k][q]))
    })
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq",
    target_feature = "gfni"
))]
mod x86 {
    use core::arch::x86_64::{
        __m512i, _mm256_loadu_si256, _mm512_and_si512, _mm512_clmulepi64_epi128,
        _mm512_cvtepu32_epi64, _mm512_gf2p8affine_epi64_epi8, _mm512_load_si512,
        _mm512_loadu_si512, _mm512_or_si512, _mm512_permutex2var_epi64, _mm512_set1_epi16,
        _mm512_set1_epi64, _mm512_setr_epi64, _mm512_setzero_si512, _mm512_slli_epi16,
        _mm512_srli_epi16, _mm512_store_si512, _mm512_storeu_si512, _mm512_unpackhi_epi16,
        _mm512_unpacklo_epi16, _mm512_unpacklo_epi64, _mm512_xor_si512,
    };

    #[cfg(test)]
    use super::GROUP;
    use super::{Lanes, SkipAcc, BLOCK_WORDS, FIELD_WORDS, MIXED_PADDED, PACKS, RMFE};

    /// The matrices sending a pack's low and high byte to each byte of its embedding. An affine
    /// byte map reads output bit `t` off matrix byte `7 - t`.
    const MATRICES: [[i64; 3]; 2] = {
        let mut out = [[0; 3]; 2];
        let mut half = 0;
        while half < 2 {
            let mut k = 0;
            while k < 3 {
                let mut matrix = 0u64;
                let mut t = 0;
                while t < 8 {
                    let mut row = 0u64;
                    let mut i = 0;
                    while i < 8 {
                        row |= ((RMFE.emb[8 * half + i] >> (8 * k + t) & 1) as u64) << i;
                        i += 1;
                    }
                    matrix |= row << (8 * (7 - t));
                    t += 1;
                }
                out[half][k] = matrix.cast_signed();
                k += 1;
            }
            half += 1;
        }
        out
    };

    #[inline(always)]
    pub unsafe fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
        // SAFETY: AVX-512/GFNI features are enabled at compile time; the input is 64 bytes
        // and the two unaligned output stores each cover 16 of PACKS u32s.
        unsafe {
            let m = &MATRICES;
            let v = _mm512_loadu_si512(words.as_ptr().cast());
            // Byte `k` of the embedding, in the low byte of each pack's 16 bits.
            let byte = |k: usize| {
                let lo = _mm512_gf2p8affine_epi64_epi8(v, _mm512_set1_epi64(m[0][k]), 0);
                let hi = _mm512_gf2p8affine_epi64_epi8(v, _mm512_set1_epi64(m[1][k]), 0);
                _mm512_and_si512(
                    _mm512_xor_si512(lo, _mm512_srli_epi16(hi, 8)),
                    _mm512_set1_epi16(0x00ff),
                )
            };
            let low = _mm512_or_si512(byte(0), _mm512_slli_epi16(byte(1), 8));
            let high = byte(2);
            // Interleaving the halves leaves each lane's four low packs, then its four high ones.
            let (first, second) = (
                _mm512_unpacklo_epi16(low, high),
                _mm512_unpackhi_epi16(low, high),
            );
            let mut out = [0u32; PACKS];
            let order = |from: i64| {
                _mm512_setr_epi64(
                    from,
                    from + 1,
                    8 + from,
                    9 + from,
                    from + 2,
                    from + 3,
                    10 + from,
                    11 + from,
                )
            };
            _mm512_storeu_si512(
                out.as_mut_ptr().cast(),
                _mm512_permutex2var_epi64(first, order(0), second),
            );
            _mm512_storeu_si512(
                out.as_mut_ptr().add(16).cast(),
                _mm512_permutex2var_epi64(first, order(4), second),
            );
            out
        }
    }

    /// Eight packs, a word each.
    #[inline(always)]
    unsafe fn load(p: *const u32) -> __m512i {
        // SAFETY: the caller provides eight readable u32s at p; the load is unaligned and
        // AVX-512 is enabled at compile time.
        unsafe { _mm512_cvtepu32_epi64(_mm256_loadu_si256(p.cast())) }
    }

    #[inline(always)]
    pub unsafe fn products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
        // SAFETY: each group reads eight of PACKS elements and writes eight outputs; all
        // required vector features are enabled at compile time.
        unsafe {
            let ones = _mm512_set1_epi64(i64::from(RMFE.ones));
            let mut out = [0u64; PACKS];
            for g in 0..4 {
                let (za, zb, zc) = (
                    load(a.as_ptr().add(8 * g)),
                    load(b.as_ptr().add(8 * g)),
                    load(c.as_ptr().add(8 * g)),
                );
                let linear = _mm512_xor_si512(za, zc);
                let even = _mm512_xor_si512(
                    _mm512_clmulepi64_epi128(zb, zc, 0x00),
                    _mm512_clmulepi64_epi128(linear, ones, 0x00),
                );
                let odd = _mm512_xor_si512(
                    _mm512_clmulepi64_epi128(zb, zc, 0x11),
                    _mm512_clmulepi64_epi128(linear, ones, 0x01),
                );
                _mm512_storeu_si512(
                    out.as_mut_ptr().add(8 * g).cast(),
                    _mm512_unpacklo_epi64(even, odd),
                );
            }
            out
        }
    }

    #[inline(always)]
    unsafe fn add(acc: &mut Lanes, x: __m512i) {
        // SAFETY: Lanes is 64-byte aligned and contains exactly 64 bytes; the load and store
        // use its exclusive reference.
        unsafe {
            let p = std::ptr::from_mut::<Lanes>(acc).cast();
            _mm512_store_si512(p, _mm512_xor_si512(_mm512_load_si512(p), x));
        }
    }

    /// The accumulators of a run of patterns stay in registers across the row.
    #[inline(always)]
    pub unsafe fn skip_row(
        acc: &mut SkipAcc,
        e: &[[u32; MIXED_PADDED]; 5],
        weights: [&[u64; FIELD_WORDS]; 5],
    ) {
        // SAFETY: MIXED_PADDED is a multiple of eight; each load covers one group, and each aligned
        // accumulator is a complete Lanes value. Required features are enabled at compile
        // time.
        unsafe {
            let w: [[__m512i; FIELD_WORDS]; 5] = std::array::from_fn(|x| {
                std::array::from_fn(|k| _mm512_set1_epi64(weights[x][k].cast_signed()))
            });
            for g in 0..MIXED_PADDED / 8 {
                let z: [__m512i; 5] = std::array::from_fn(|x| load(e[x].as_ptr().add(8 * g)));
                let mut sums = [[_mm512_setzero_si512(); 2]; FIELD_WORDS];
                for x in 0..5 {
                    let (zb, zc) = (z[(x + 1) % 5], z[(x + 2) % 5]);
                    let even = _mm512_clmulepi64_epi128(zb, zc, 0x00);
                    let odd = _mm512_clmulepi64_epi128(zb, zc, 0x11);
                    for k in 0..FIELD_WORDS {
                        sums[k][0] = _mm512_xor_si512(
                            sums[k][0],
                            _mm512_clmulepi64_epi128(even, w[x][k], 0x00),
                        );
                        sums[k][1] = _mm512_xor_si512(
                            sums[k][1],
                            _mm512_clmulepi64_epi128(odd, w[x][k], 0x00),
                        );
                    }
                }
                for (k, sum) in sums.iter().enumerate() {
                    add(&mut acc.0[k][2 * g], sum[0]);
                    add(&mut acc.0[k][2 * g + 1], sum[1]);
                }
            }
        }
    }

    #[cfg(test)]
    #[inline(always)]
    pub unsafe fn fold_group(
        e: &[u32; GROUP],
        weights: &[[u64; GROUP]; FIELD_WORDS],
    ) -> [u128; FIELD_WORDS] {
        // SAFETY: GROUP is a multiple of eight; vector reads stay within e and weights and
        // the final store fills the four-u128 lanes array. Required features are enabled at
        // compile time.
        unsafe {
            let mut out = [0u128; FIELD_WORDS];
            for k in 0..FIELD_WORDS {
                let mut acc = _mm512_setzero_si512();
                for g in 0..GROUP / 8 {
                    let ze = load(e.as_ptr().add(8 * g));
                    let zw = _mm512_loadu_si512(weights[k].as_ptr().add(8 * g).cast());
                    acc = _mm512_xor_si512(acc, _mm512_clmulepi64_epi128(ze, zw, 0x00));
                    acc = _mm512_xor_si512(acc, _mm512_clmulepi64_epi128(ze, zw, 0x11));
                }
                let mut lanes = [0u128; 4];
                _mm512_storeu_si512(lanes.as_mut_ptr().cast(), acc);
                out[k] = lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3];
            }
            out
        }
    }
}

#[cfg(aarch64_neon_le)]
pub(crate) mod neon;

/// The kernels chosen when the program runs: an `x86_64` build that does not enable the wide
/// kernels' features holds every level and takes one per pass.
#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))
))]
pub(crate) mod x86_rt;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::test_rng::Rng;

    #[test]
    fn extension_follows_the_ternary_digits() {
        let mut rng = Rng::new(31);
        let v: [u32; GROUP] = std::array::from_fn(|_| {
            u32::from_le_bytes(rng.next_u64().to_le_bytes()[..4].try_into().unwrap())
        });
        let out = extend_group(&v);
        let points = mixed_points();
        let mut seen = [false; TERNARY];
        for (mixed_slot, &p) in points.iter().enumerate() {
            // A digit at infinity sums both points of its variable.
            let digits: [usize; SKIP] =
                std::array::from_fn(|k| p / 3usize.pow(u32::try_from(k).unwrap()) % 3);
            assert!(digits.contains(&2) && !seen[p]);
            seen[p] = true;
            let expected = (0..GROUP)
                .filter(|q| (0..SKIP).all(|k| digits[k] == 2 || digits[k] == q >> k & 1))
                .fold(0, |acc, q| acc ^ v[q]);
            assert_eq!(out[mixed_slot], expected, "mixed_slot {mixed_slot}");
        }
    }

    #[test]
    fn mixed_slots_cover_both_groups_once() {
        let slots: std::collections::BTreeSet<usize> = (0..2)
            .flat_map(|h| (0..MIXED).map(move |i| mixed_slot(h, i)))
            .collect();
        assert_eq!(slots, (0..2 * MIXED).collect());
    }

    #[test]
    fn vector_kernels_match_the_portable_ones() {
        let mut rng = Rng::new(32);
        for _ in 0..20 {
            let words: [u64; BLOCK_WORDS] = std::array::from_fn(|_| rng.next_u64());
            let e = embed(&words);
            assert_eq!(e, embed_portable(&words));
            let (b, c) = (
                embed(&std::array::from_fn(|_| rng.next_u64())),
                embed(&std::array::from_fn(|_| rng.next_u64())),
            );
            assert_eq!(products(&e, &b, &c), products_portable(&e, &b, &c));

            let (mut xe, mut xp) = ([0u32; MIXED_PADDED], [0u32; MIXED_PADDED]);
            embed_extend(&words, &mut xe);
            extend(&embed_portable(&words), &mut xp);
            assert_eq!(xe[..2 * MIXED], xp[..2 * MIXED]);
            let (mut xb, mut xc) = ([0u32; MIXED_PADDED], [0u32; MIXED_PADDED]);
            extend(&b, &mut xb);
            extend(&c, &mut xc);
            let (mut fast, mut slow) = (SkipAcc::new(), SkipAcc::new());
            let row = [xb, xc, xb, xc, xb];
            for _ in 0..2 {
                let weights: [[u64; FIELD_WORDS]; 5] =
                    std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64()));
                let row_weights = std::array::from_fn(|i| &weights[i]);
                skip_row(&mut fast, &row, row_weights);
                skip_row_portable(&mut slow, &row, row_weights);
                assert!(
                    (0..MIXED_PADDED).any(|mixed_slot| slow.get(mixed_slot) != [0; FIELD_WORDS])
                );
                for mixed_slot in 0..MIXED_PADDED {
                    assert_eq!(fast.get(mixed_slot), slow.get(mixed_slot));
                }
            }
            let fold: [[u64; GROUP]; FIELD_WORDS] =
                std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64()));
            let group: &[u32; GROUP] = e[..GROUP].try_into().unwrap();
            assert_eq!(fold_group(group, &fold), fold_group_portable(group, &fold));
        }
    }

    #[cfg(aarch64_neon_le)]
    fn aarch64_test_word_cases(seed: u64) -> Vec<[u64; BLOCK_WORDS]> {
        let mut rng = Rng::new(seed);
        let mut word_cases: Vec<[u64; BLOCK_WORDS]> = vec![
            [0u64; BLOCK_WORDS],
            [u64::MAX; BLOCK_WORDS],
            [1u64; BLOCK_WORDS],
            [0x5555_5555_5555_5555; BLOCK_WORDS],
            [0xaaaa_aaaa_aaaa_aaaa; BLOCK_WORDS],
        ];
        for _ in 0..32 {
            word_cases.push(std::array::from_fn(|_| rng.next_u64()));
        }
        word_cases
    }

    #[cfg(aarch64_neon_le)]
    #[test]
    fn aarch64_neon_and_sha3_embed_kernels_match_portable() {
        let has_aes = std::arch::is_aarch64_feature_detected!("aes");
        let has_sha3 = std::arch::is_aarch64_feature_detected!("sha3");
        eprintln!("aarch64_kernels: has_aes={has_aes} has_sha3={has_sha3}");
        if std::env::var_os("DOVETAIL_REQUIRE_SHA3").as_deref() == Some("1".as_ref()) {
            assert!(
                has_sha3,
                "DOVETAIL_REQUIRE_SHA3=1 set but aarch64 sha3 feature was not detected"
            );
        }

        for (idx, words) in aarch64_test_word_cases(7733).iter().enumerate() {
            let expected_embed = embed_portable(words);
            assert_eq!(
                neon::embed_neon(words),
                expected_embed,
                "embed_neon case {idx}"
            );
            assert_eq!(embed(words), expected_embed, "embed dispatch case {idx}");

            let mut expected_ext = [0u32; MIXED_PADDED];
            extend(&expected_embed, &mut expected_ext);
            let mut got_ext_neon = [u32::MAX; MIXED_PADDED];
            neon::embed_extend_neon(words, &mut got_ext_neon);
            assert_eq!(
                got_ext_neon[..2 * MIXED],
                expected_ext[..2 * MIXED],
                "embed_extend_neon case {idx}"
            );

            if has_sha3 {
                // SAFETY: `sha3` was verified above.
                let got_embed_sha3 = unsafe { neon::embed_sha3(words) };
                assert_eq!(got_embed_sha3, expected_embed, "embed_sha3 case {idx}");
                let mut got_ext_sha3 = [u32::MAX; MIXED_PADDED];
                // SAFETY: `sha3` was verified above.
                unsafe { neon::embed_extend_sha3(words, &mut got_ext_sha3) };
                assert_eq!(
                    got_ext_sha3[..2 * MIXED],
                    expected_ext[..2 * MIXED],
                    "embed_extend_sha3 case {idx}"
                );
            }
        }
    }

    #[cfg(aarch64_neon_le)]
    #[test]
    fn aarch64_neon_and_sha3_pmull_kernels_match_portable() {
        let has_aes = std::arch::is_aarch64_feature_detected!("aes");
        let has_sha3 = std::arch::is_aarch64_feature_detected!("sha3");
        if !has_aes {
            return;
        }

        let mut rng = Rng::new(7739);
        let word_cases = aarch64_test_word_cases(7733);
        for (idx, words) in word_cases.iter().enumerate() {
            let expected_embed = embed_portable(words);
            let b = embed_portable(&word_cases[(idx + 1) % word_cases.len()]);
            let c = embed_portable(&word_cases[(idx + 2) % word_cases.len()]);
            let expected_prod = products_portable(&expected_embed, &b, &c);
            // SAFETY: `aes` was verified above.
            let got_prod = unsafe { neon::products(&expected_embed, &b, &c) };
            assert_eq!(got_prod, expected_prod, "products_neon case {idx}");
            assert_eq!(
                products(&expected_embed, &b, &c),
                expected_prod,
                "products dispatch case {idx}"
            );

            let row: [[u32; MIXED_PADDED]; 5] = std::array::from_fn(|k| {
                let e = embed_portable(&word_cases[(idx + k) % word_cases.len()]);
                let mut out = [0u32; MIXED_PADDED];
                extend(&e, &mut out);
                out
            });
            let weights: [[u64; FIELD_WORDS]; 5] = match idx {
                0 => [[0u64; FIELD_WORDS]; 5],
                1 => [[u64::MAX; FIELD_WORDS]; 5],
                2 => [[1, 0]; 5],
                _ => std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64())),
            };
            let row_w = std::array::from_fn(|k| &weights[k]);

            let (mut acc_port, mut acc_neon, mut acc_sha3) =
                (SkipAcc::new(), SkipAcc::new(), SkipAcc::new());
            // Exercise two consecutive accumulations on non-zero state.
            for _ in 0..2 {
                skip_row_portable(&mut acc_port, &row, row_w);
                // SAFETY: `aes` was verified above.
                unsafe { neon::skip_row_neon(&mut acc_neon, &row, row_w) };
                if has_sha3 {
                    // SAFETY: `aes` and `sha3` were verified above.
                    unsafe { neon::skip_row_sha3(&mut acc_sha3, &row, row_w) };
                }
            }
            for slot in 0..MIXED_PADDED {
                assert_eq!(
                    acc_neon.get(slot),
                    acc_port.get(slot),
                    "skip_row_neon case {idx} slot {slot}"
                );
                if has_sha3 {
                    assert_eq!(
                        acc_sha3.get(slot),
                        acc_port.get(slot),
                        "skip_row_sha3 case {idx} slot {slot}"
                    );
                }
            }

            let fold_w: [[u64; GROUP]; FIELD_WORDS] = match idx {
                0 => [[0u64; GROUP]; FIELD_WORDS],
                1 => [[u64::MAX; GROUP]; FIELD_WORDS],
                _ => std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64())),
            };
            let group: &[u32; GROUP] = expected_embed[..GROUP].try_into().unwrap();
            let expected_fold = fold_group_portable(group, &fold_w);
            // SAFETY: `aes` was verified above.
            let got_fold_neon = unsafe { neon::fold_group_neon(group, &fold_w) };
            assert_eq!(got_fold_neon, expected_fold, "fold_group_neon case {idx}");
            if has_sha3 {
                // SAFETY: `aes` and `sha3` were verified above.
                let got_fold_sha3 = unsafe { neon::fold_group_sha3(group, &fold_w) };
                assert_eq!(got_fold_sha3, expected_fold, "fold_group_sha3 case {idx}");
            }
        }
    }
}
