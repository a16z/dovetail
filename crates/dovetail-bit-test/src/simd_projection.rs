//! Multirow first-layer bit projection. Coefficient planes are disjoint signed
//! masks. A source vector is loaded once for each two/four-row tile.

/// Exact signed popcounts for a tile, with checked equal lengths and total
/// accumulator capacity. R=2 or4 selects the intended register-sized kernels.
#[must_use]
pub fn ternary_popcount_rows<const R: usize>(
    source: &[u64],
    positive: &[&[u64]; R],
    negative: &[&[u64]; R],
) -> [i64; R] {
    assert!(R == 2 || R == 4);
    assert!((source.len() as u128) * 64 <= i64::MAX as u128);
    for row in 0..R {
        assert_eq!(positive[row].len(), source.len());
        assert_eq!(negative[row].len(), source.len());
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64; shape and capacity checked above.
        unsafe { neon(source, positive, negative) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sums = [0i64; R];
        for (word, &x) in source.iter().enumerate() {
            for row in 0..R {
                sums[row] += i64::from((x & positive[row][word]).count_ones())
                    - i64::from((x & negative[row][word]).count_ones());
            }
        }
        sums
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon<const R: usize>(
    source: &[u64],
    positive: &[&[u64]; R],
    negative: &[&[u64]; R],
) -> [i64; R] {
    use std::arch::aarch64::{
        vaddlvq_u8, vaddq_u8, vandq_u64, vcntq_u8, vdupq_n_u8, vld1q_u64, vreinterpretq_u8_u64,
    };
    let mut sums = [0i64; R];
    let mut word = 0;
    // SAFETY: baseline AArch64 NEON needs only u64 alignment here. Caller
    // checks bound the i64 sum and match both masks to the source. Rounding
    // down to whole pairs leaves any final word for scalar indexing.
    unsafe {
        while word + 2 <= source.len() {
            // Each byte contributes at most8. At most31 vectors =>248,
            // hence byte additions cannot wrap. Widening horizontal sums
            // are at most16*248=3968 and safely fit u16.
            let vectors = ((source.len() - word) / 2).min(31);
            let mut pos = [vdupq_n_u8(0); R];
            let mut neg = [vdupq_n_u8(0); R];
            for _ in 0..vectors {
                let x = vld1q_u64(source.as_ptr().add(word));
                for row in 0..R {
                    let p = vld1q_u64(positive[row].as_ptr().add(word));
                    let n = vld1q_u64(negative[row].as_ptr().add(word));
                    pos[row] = vaddq_u8(pos[row], vcntq_u8(vreinterpretq_u8_u64(vandq_u64(x, p))));
                    neg[row] = vaddq_u8(neg[row], vcntq_u8(vreinterpretq_u8_u64(vandq_u64(x, n))));
                }
                word += 2;
            }
            for row in 0..R {
                sums[row] += i64::from(vaddlvq_u8(pos[row])) - i64::from(vaddlvq_u8(neg[row]));
            }
        }
    }
    if word < source.len() {
        for row in 0..R {
            sums[row] += i64::from((source[word] & positive[row][word]).count_ones())
                - i64::from((source[word] & negative[row][word]).count_ones());
        }
    }
    sums
}

#[must_use]
pub fn backend() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "neon-tiled-31-vector-byte-popcount"
    } else {
        "scalar-tiled-popcount"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use jolt_field::Ring as _;
    fn check<const R: usize>() {
        for len in [0, 1, 2, 3, 61, 62, 63, 64, 65, 123, 124, 125, 256, 257] {
            for source_mode in 0..3 {
                let source: Vec<u64> = (0..len)
                    .map(|i| match source_mode {
                        0 => 0,
                        1 => u64::MAX,
                        _ => (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                    })
                    .collect();
                let positive: [Vec<u64>; R] = std::array::from_fn(|row| {
                    (0..len)
                        .map(|i| match row {
                            0 => u64::MAX,
                            1 => 0,
                            _ => (i as u64 + row as u64).wrapping_mul(0xa5a5_a5a5_a5a5_a5a5),
                        })
                        .collect()
                });
                let negative: [Vec<u64>; R] =
                    std::array::from_fn(|row| positive[row].iter().map(|x| !x).collect());
                let pp = std::array::from_fn(|row| positive[row].as_slice());
                let nn = std::array::from_fn(|row| negative[row].as_slice());
                let expected: [i64; R] = std::array::from_fn(|row| {
                    source
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| {
                            i64::from((x & positive[row][i]).count_ones())
                                - i64::from((x & negative[row][i]).count_ones())
                        })
                        .sum()
                });
                assert_eq!(
                    ternary_popcount_rows(&source, &pp, &nn),
                    expected,
                    "R={R}, len={len}, mode={source_mode}"
                );
            }
        }
    }
    #[test]
    fn two_and_four_rows_match_signed_scalar_with_batch_boundaries() {
        check::<2>();
        check::<4>();
    }
}

/// Exact 2D tile using one popcount per row/source vector. For an active bit,
/// negative=0 encodes +1 and negative=1 encodes -1. Inactive bits encode zero.
/// `negative_counts` is the precomputed popcount of each whole negative plane.
/// The identity is popcount((x & active) XOR negative) - popcount(negative).
/// Counting negative once during matrix preparation amortizes its cost across
/// every source block, while a grid reuses each mask load across S sources.
#[must_use]
#[allow(clippy::cast_possible_wrap)] // Assertions enforce negative counts <= 64 * len <= i64::MAX.
pub fn centered_popcount_grid<const R: usize, const S: usize>(
    sources: &[&[u64]; S],
    active: &[&[u64]; R],
    negative: &[&[u64]; R],
    negative_counts: &[u64; R],
) -> [[i64; S]; R] {
    assert!(matches!(R, 1 | 2 | 4) && matches!(S, 1 | 2 | 4));
    let len = sources[0].len();
    assert!((len as u128) * 64 <= i64::MAX as u128);
    for source in sources {
        assert_eq!(source.len(), len);
    }
    for row in 0..R {
        assert_eq!(active[row].len(), len);
        assert_eq!(negative[row].len(), len);
        assert!(u128::from(negative_counts[row]) <= (len as u128) * 64);
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: baseline AArch64 NEON suffices. The caller checks that all
    // rows contain len u64s and both counts fit i64 before subtraction.
    let counts = unsafe { centered_grid_neon(sources, active, negative) };
    #[cfg(not(target_arch = "aarch64"))]
    let counts = {
        let mut counts = [[0i64; S]; R];
        for word in 0..len {
            for row in 0..R {
                let a = active[row][word];
                let n = negative[row][word];
                for source in 0..S {
                    counts[row][source] +=
                        i64::from(((sources[source][word] & a) ^ n).count_ones());
                }
            }
        }
        counts
    };
    std::array::from_fn(|row| {
        std::array::from_fn(|source| counts[row][source] - negative_counts[row] as i64)
    })
}

#[cfg(target_arch = "aarch64")]
unsafe fn centered_grid_neon<const R: usize, const S: usize>(
    sources: &[&[u64]; S],
    active: &[&[u64]; R],
    negative: &[&[u64]; R],
) -> [[i64; S]; R] {
    use std::arch::aarch64::{
        uint64x2_t, vaddlvq_u8, vaddq_u8, vandq_u64, vcntq_u8, vdupq_n_u8, veorq_u64, vld1q_u64,
        vreinterpretq_u8_u64,
    };
    let len = sources[0].len();
    let mut counts = [[0i64; S]; R];
    let mut word = 0;
    // SAFETY: the AArch64 baseline supplies NEON. Caller checks give all
    // slices the same length and bound the total. Each batch reads only
    // complete u64-aligned pairs and stops at 31 vectors (248 per byte).
    unsafe {
        while word + 2 <= len {
            let vectors = ((len - word) / 2).min(31);
            let mut bytes = [[vdupq_n_u8(0); S]; R];
            for _ in 0..vectors {
                let x: [uint64x2_t; S] =
                    std::array::from_fn(|source| vld1q_u64(sources[source].as_ptr().add(word)));
                for row in 0..R {
                    let a = vld1q_u64(active[row].as_ptr().add(word));
                    let n = vld1q_u64(negative[row].as_ptr().add(word));
                    for source in 0..S {
                        let signed_bits = veorq_u64(vandq_u64(x[source], a), n);
                        bytes[row][source] = vaddq_u8(
                            bytes[row][source],
                            vcntq_u8(vreinterpretq_u8_u64(signed_bits)),
                        );
                    }
                }
                word += 2;
            }
            // Same31*8=248 byte bound as the original tiled kernel.
            for row in 0..R {
                for source in 0..S {
                    counts[row][source] += i64::from(vaddlvq_u8(bytes[row][source]));
                }
            }
        }
    }
    if word < len {
        for row in 0..R {
            for source in 0..S {
                counts[row][source] += i64::from(
                    ((sources[source][word] & active[row][word]) ^ negative[row][word])
                        .count_ones(),
                );
            }
        }
    }
    counts
}

/// Runtime dispatch is performed once before traversing the first layer.
pub(crate) fn sha3_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("sha3")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Same centered counts, using pre-complemented active masks.
///
/// # Safety
/// Caller must establish that `AArch64` SHA3 instructions are available.
#[allow(clippy::cast_possible_wrap)] // Assertions enforce negative counts <= 64 * len <= i64::MAX.
pub(crate) unsafe fn centered_popcount_grid_sha3<const R: usize, const S: usize>(
    sources: &[&[u64]; S],
    inactive: &[&[u64]; R],
    negative: &[&[u64]; R],
    negative_counts: &[u64; R],
) -> [[i64; S]; R] {
    assert!(matches!(R, 1 | 2 | 4) && matches!(S, 1 | 2 | 4));
    let len = sources[0].len();
    assert!((len as u128) * 64 <= i64::MAX as u128);
    for source in sources {
        assert_eq!(source.len(), len);
    }
    for row in 0..R {
        assert_eq!(inactive[row].len(), len);
        assert_eq!(negative[row].len(), len);
        assert!(u128::from(negative_counts[row]) <= (len as u128) * 64);
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the caller established CPU support and lengths were checked.
        let counts = unsafe { centered_grid_sha3_neon(sources, inactive, negative) };
        std::array::from_fn(|row| {
            std::array::from_fn(|source| counts[row][source] - negative_counts[row] as i64)
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        panic!("SHA3 first-layer kernel requires AArch64");
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha3")]
unsafe fn centered_grid_sha3_neon<const R: usize, const S: usize>(
    sources: &[&[u64]; S],
    inactive: &[&[u64]; R],
    negative: &[&[u64]; R],
) -> [[i64; S]; R] {
    use std::arch::aarch64::{
        uint64x2_t, vaddlvq_u8, vaddq_u8, vbcaxq_u64, vcntq_u8, vdupq_n_u8, vld1q_u64,
        vreinterpretq_u8_u64,
    };
    let len = sources[0].len();
    let mut counts = [[0i64; S]; R];
    let mut word = 0;
    // SAFETY: the caller supplies SHA3 via sha3_available and baseline NEON.
    // The caller checks lengths and i64 capacity. Only whole u64-aligned
    // pairs enter the loop, with at most 31 * 8 bits per byte before widening.
    unsafe {
        while word + 2 <= len {
            let vectors = ((len - word) / 2).min(31);
            let mut bytes = [[vdupq_n_u8(0); S]; R];
            for _ in 0..vectors {
                let x: [uint64x2_t; S] =
                    std::array::from_fn(|source| vld1q_u64(sources[source].as_ptr().add(word)));
                for row in 0..R {
                    let a = vld1q_u64(inactive[row].as_ptr().add(word));
                    let n = vld1q_u64(negative[row].as_ptr().add(word));
                    for source in 0..S {
                        let signed_bits = vbcaxq_u64(n, x[source], a);
                        bytes[row][source] = vaddq_u8(
                            bytes[row][source],
                            vcntq_u8(vreinterpretq_u8_u64(signed_bits)),
                        );
                    }
                }
                word += 2;
            }
            // Same31*8=248 byte bound as the original tiled kernel.
            for row in 0..R {
                for source in 0..S {
                    counts[row][source] += i64::from(vaddlvq_u8(bytes[row][source]));
                }
            }
        }
    }
    if word < len {
        for row in 0..R {
            for source in 0..S {
                counts[row][source] += i64::from(
                    ((sources[source][word] & !inactive[row][word]) ^ negative[row][word])
                        .count_ones(),
                );
            }
        }
    }
    counts
}

/// These queries are made once when selecting the first-layer traversal, never
/// once per matrix tile. Explicit kernels fail before entering an unsupported ISA.
pub(crate) fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub(crate) fn avx512_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
            && std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub(crate) fn avx512vl_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx512_available() && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn check_grid_shape<const R: usize, const S: usize>(
    sources: &[&[u64]; S],
    active: &[&[u64]; R],
    negative: &[&[u64]; R],
    negative_counts: &[u64; R],
) {
    assert!(matches!(R, 1 | 2 | 4) && matches!(S, 1 | 2 | 4));
    let len = sources[0].len();
    assert!((len as u128) * 64 <= i64::MAX as u128);
    for source in sources {
        assert_eq!(source.len(), len);
    }
    for row in 0..R {
        assert_eq!(active[row].len(), len);
        assert_eq!(negative[row].len(), len);
        assert!(u128::from(negative_counts[row]) <= (len as u128) * 64);
    }
}

/// AVX2 centered counts using a Harley-Seal carry-save adder (CSA) network over
/// blocks of eight 256-bit vectors (32 `u64` words), with nibble-LUT popcount and
/// SAD widening for residual words.
/// # Safety
/// The caller must establish AVX2 support. Shape and accumulator bounds are checked.
#[allow(clippy::cast_possible_wrap)] // check_grid_shape bounds each negative count by i64::MAX.
pub(crate) unsafe fn centered_popcount_grid_avx2<const R: usize, const S: usize>(
    sources: &[&[u64]; S],
    active: &[&[u64]; R],
    negative: &[&[u64]; R],
    negative_counts: &[u64; R],
) -> [[i64; S]; R] {
    check_grid_shape(sources, active, negative, negative_counts);
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: runtime support is the caller's obligation; slices were checked.
        let counts = unsafe { centered_grid_avx2(sources, active, negative) };
        std::array::from_fn(|r| std::array::from_fn(|s| counts[r][s] - negative_counts[r] as i64))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        panic!("AVX2 first-layer kernel requires x86-64");
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_possible_wrap, clippy::too_many_lines)] // The caller checks the lane sum bound 64 * len <= i64::MAX.
unsafe fn centered_grid_avx2<const R: usize, const S: usize>(
    sources: &[&[u64]; S],
    active: &[&[u64]; R],
    negative: &[&[u64]; R],
) -> [[i64; S]; R] {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_add_epi8, _mm256_and_si256, _mm256_loadu_si256,
        _mm256_or_si256, _mm256_sad_epu8, _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_slli_epi64, _mm256_srli_epi16, _mm256_storeu_si256,
        _mm256_xor_si256,
    };

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn csa(a: __m256i, b: __m256i, c: __m256i) -> (__m256i, __m256i) {
        let u = _mm256_xor_si256(a, b);
        let l = _mm256_xor_si256(u, c);
        let h = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
        (h, l)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn popcnt_256(v: __m256i, table: __m256i, nibble: __m256i, zero: __m256i) -> __m256i {
        let lo = _mm256_and_si256(v, nibble);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), nibble);
        let pop = _mm256_add_epi8(
            _mm256_shuffle_epi8(table, lo),
            _mm256_shuffle_epi8(table, hi),
        );
        _mm256_sad_epu8(pop, zero)
    }

    // SAFETY: the target_feature contract requires AVX2. check_grid_shape checks equal
    // lengths and i64 capacity. Each unaligned load takes four whole words.
    unsafe {
        let table = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2,
            3, 3, 4,
        );
        let nibble = _mm256_set1_epi8(15);
        let zero = _mm256_setzero_si256();
        let len = sources[0].len();

        // Harley-Seal CSA popcount processes 8 AVX2 vectors (32 u64 words) per vpshufb/vpsadbw.
        let mut counts = [[0i64; S]; R];
        let mut totals = [[zero; S]; R];
        let mut ones = [[zero; S]; R];
        let mut twos = [[zero; S]; R];
        let mut fours = [[zero; S]; R];

        let mut word = 0;
        while word + 32 <= len {
            let mut x_blk = [[zero; S]; 8];
            for (k, slot) in x_blk.iter_mut().enumerate() {
                let off = word + 4 * k;
                for s in 0..S {
                    slot[s] = _mm256_loadu_si256(sources[s].as_ptr().add(off).cast());
                }
            }
            for r in 0..R {
                let mut a_blk = [zero; 8];
                let mut n_blk = [zero; 8];
                for k in 0..8 {
                    let off = word + 4 * k;
                    a_blk[k] = _mm256_loadu_si256(active[r].as_ptr().add(off).cast());
                    n_blk[k] = _mm256_loadu_si256(negative[r].as_ptr().add(off).cast());
                }
                for s in 0..S {
                    let b = |k: usize| {
                        _mm256_xor_si256(_mm256_and_si256(x_blk[k][s], a_blk[k]), n_blk[k])
                    };
                    let (t0, l) = csa(ones[r][s], b(0), b(1));
                    ones[r][s] = l;
                    let (t1, l) = csa(ones[r][s], b(2), b(3));
                    ones[r][s] = l;
                    let (f0, nt) = csa(twos[r][s], t0, t1);
                    twos[r][s] = nt;
                    let (t2, l) = csa(ones[r][s], b(4), b(5));
                    ones[r][s] = l;
                    let (t3, l) = csa(ones[r][s], b(6), b(7));
                    ones[r][s] = l;
                    let (f1, nt) = csa(twos[r][s], t2, t3);
                    twos[r][s] = nt;
                    let (eights, nf) = csa(fours[r][s], f0, f1);
                    fours[r][s] = nf;
                    totals[r][s] =
                        _mm256_add_epi64(totals[r][s], popcnt_256(eights, table, nibble, zero));
                }
            }
            word += 32;
        }

        for r in 0..R {
            for s in 0..S {
                let mut sum = _mm256_slli_epi64::<3>(totals[r][s]);
                sum = _mm256_add_epi64(
                    sum,
                    _mm256_slli_epi64::<2>(popcnt_256(fours[r][s], table, nibble, zero)),
                );
                sum = _mm256_add_epi64(
                    sum,
                    _mm256_slli_epi64::<1>(popcnt_256(twos[r][s], table, nibble, zero)),
                );
                totals[r][s] = _mm256_add_epi64(sum, popcnt_256(ones[r][s], table, nibble, zero));
            }
        }

        while word + 4 <= len {
            let x: [__m256i; S] =
                std::array::from_fn(|s| _mm256_loadu_si256(sources[s].as_ptr().add(word).cast()));
            for r in 0..R {
                let a = _mm256_loadu_si256(active[r].as_ptr().add(word).cast());
                let n = _mm256_loadu_si256(negative[r].as_ptr().add(word).cast());
                for s in 0..S {
                    let bits = _mm256_xor_si256(_mm256_and_si256(x[s], a), n);
                    totals[r][s] =
                        _mm256_add_epi64(totals[r][s], popcnt_256(bits, table, nibble, zero));
                }
            }
            word += 4;
        }

        for r in 0..R {
            for s in 0..S {
                let mut lanes = [0u64; 4];
                _mm256_storeu_si256(lanes.as_mut_ptr().cast(), totals[r][s]);
                counts[r][s] = lanes.into_iter().sum::<u64>() as i64;
                for i in word..len {
                    counts[r][s] +=
                        i64::from(((sources[s][i] & active[r][i]) ^ negative[r][i]).count_ones());
                }
            }
        }
        counts
    }
}

/// AVX512 uses one ternary logic instruction for `(source & active) ^ negative`
/// and one eight-lane 64-bit popcount. Full-width lane accumulators need no flush.
/// # Safety
/// The caller must establish AVX512F and AVX512VPOPCNTDQ support.
#[allow(clippy::cast_possible_wrap)] // check_grid_shape bounds each negative count by i64::MAX.
pub(crate) unsafe fn centered_popcount_grid_avx512<const R: usize, const S: usize>(
    sources: &[&[u64]; S],
    active: &[&[u64]; R],
    negative: &[&[u64]; R],
    negative_counts: &[u64; R],
) -> [[i64; S]; R] {
    check_grid_shape(sources, active, negative, negative_counts);
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: runtime support is the caller's obligation; slices were checked.
        let counts = unsafe { centered_grid_avx512(sources, active, negative) };
        std::array::from_fn(|r| std::array::from_fn(|s| counts[r][s] - negative_counts[r] as i64))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        panic!("AVX512 first-layer kernel requires x86-64");
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq,avx2")]
unsafe fn centered_grid_avx512<const R: usize, const S: usize>(
    sources: &[&[u64]; S],
    active: &[&[u64]; R],
    negative: &[&[u64]; R],
) -> [[i64; S]; R] {
    use std::arch::x86_64::{
        __m512i, _mm256_add_epi64, _mm256_castsi256_si128, _mm256_extracti128_si256,
        _mm512_add_epi64, _mm512_castsi512_si256, _mm512_extracti64x4_epi64, _mm512_loadu_si512,
        _mm512_popcnt_epi64, _mm512_setzero_si512, _mm512_ternarylogic_epi64, _mm_add_epi64,
        _mm_cvtsi128_si64, _mm_unpackhi_epi64,
    };
    // SAFETY: the target_feature contract requires AVX-512F, VPOPCNTDQ and AVX2.
    // check_grid_shape bounds each total by i64::MAX and matches
    // every row to len. The loop reads only full unaligned groups of eight
    // words and reduces the lanes in registers before the scalar tail.
    unsafe {
        let mut totals = [[_mm512_setzero_si512(); S]; R];
        let len = sources[0].len();
        let mut word = 0;
        while word + 8 <= len {
            let x: [__m512i; S] =
                std::array::from_fn(|s| _mm512_loadu_si512(sources[s].as_ptr().add(word).cast()));
            for r in 0..R {
                let a = _mm512_loadu_si512(active[r].as_ptr().add(word).cast());
                let n = _mm512_loadu_si512(negative[r].as_ptr().add(word).cast());
                for s in 0..S {
                    // Truth table (a & b) XOR c = 0x6a, indexed by 4*a+2*b+c.
                    let bits = _mm512_ternarylogic_epi64::<0x6a>(x[s], a, n);
                    totals[r][s] = _mm512_add_epi64(totals[r][s], _mm512_popcnt_epi64(bits));
                }
            }
            word += 8;
        }
        let mut counts = [[0i64; S]; R];
        for r in 0..R {
            for s in 0..S {
                let lo = _mm512_castsi512_si256(totals[r][s]);
                let hi = _mm512_extracti64x4_epi64::<1>(totals[r][s]);
                let s256 = _mm256_add_epi64(lo, hi);
                let lo128 = _mm256_castsi256_si128(s256);
                let hi128 = _mm256_extracti128_si256::<1>(s256);
                let s128 = _mm_add_epi64(lo128, hi128);
                let top = _mm_unpackhi_epi64(s128, s128);
                counts[r][s] = _mm_cvtsi128_si64(_mm_add_epi64(s128, top));
                for i in word..len {
                    counts[r][s] +=
                        i64::from(((sources[s][i] & active[r][i]) ^ negative[r][i]).count_ones());
                }
            }
        }
        counts
    }
}

/// The 256-bit AVX512VL variant uses one ternary logic instruction for `(source & active) ^ negative`
/// and one four-lane 64-bit popcount. Full-width lane accumulators need no flush.
/// # Safety
/// The caller must establish AVX512F, AVX512VL, and AVX512VPOPCNTDQ support.
#[allow(clippy::cast_possible_wrap)] // check_grid_shape bounds each negative count by i64::MAX.
pub(crate) unsafe fn centered_popcount_grid_avx512vl<const R: usize, const S: usize>(
    sources: &[&[u64]; S],
    active: &[&[u64]; R],
    negative: &[&[u64]; R],
    negative_counts: &[u64; R],
) -> [[i64; S]; R] {
    check_grid_shape(sources, active, negative, negative_counts);
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: runtime support is the caller's obligation; slices were checked.
        let counts = unsafe { centered_grid_avx512vl(sources, active, negative) };
        std::array::from_fn(|r| std::array::from_fn(|s| counts[r][s] - negative_counts[r] as i64))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        panic!("AVX512VL first-layer kernel requires x86-64");
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512vpopcntdq")]
#[allow(clippy::cast_possible_wrap)] // The caller checks the lane sum bound 64 * len <= i64::MAX.
unsafe fn centered_grid_avx512vl<const R: usize, const S: usize>(
    sources: &[&[u64]; S],
    active: &[&[u64]; R],
    negative: &[&[u64]; R],
) -> [[i64; S]; R] {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_loadu_si256, _mm256_popcnt_epi64, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm256_ternarylogic_epi64,
    };
    // SAFETY: the target_feature contract supplies AVX-512F, VL and VPOPCNTDQ
    // with AVX2 also checked by avx512vl_available. check_grid_shape
    // bounds totals and matches row lengths. Unaligned loads take
    // four whole words and each store fills the four-word local array.
    unsafe {
        let mut totals = [[_mm256_setzero_si256(); S]; R];
        let len = sources[0].len();
        let mut word = 0;
        while word + 4 <= len {
            let x: [__m256i; S] =
                std::array::from_fn(|s| _mm256_loadu_si256(sources[s].as_ptr().add(word).cast()));
            for r in 0..R {
                let a = _mm256_loadu_si256(active[r].as_ptr().add(word).cast());
                let n = _mm256_loadu_si256(negative[r].as_ptr().add(word).cast());
                for s in 0..S {
                    // Truth table (a & b) XOR c = 0x6a, indexed by 4*a+2*b+c.
                    let bits = _mm256_ternarylogic_epi64::<0x6a>(x[s], a, n);
                    totals[r][s] = _mm256_add_epi64(totals[r][s], _mm256_popcnt_epi64(bits));
                }
            }
            word += 4;
        }
        let mut counts = [[0i64; S]; R];
        for r in 0..R {
            for s in 0..S {
                let mut lanes = [0u64; 4];
                _mm256_storeu_si256(lanes.as_mut_ptr().cast(), totals[r][s]);
                counts[r][s] = lanes.into_iter().sum::<u64>() as i64;
                for i in word..len {
                    counts[r][s] +=
                        i64::from(((sources[s][i] & active[r][i]) ^ negative[r][i]).count_ones());
                }
            }
        }
        counts
    }
}

#[cfg(test)]
mod grid_tests {
    use super::*;
    fn check<const R: usize, const S: usize>() {
        for len in [0, 1, 2, 3, 61, 62, 63, 64, 65, 123, 124, 125, 256, 257] {
            let src: [Vec<u64>; S] = std::array::from_fn(|source| {
                (0..len)
                    .map(|i| match source {
                        0 => u64::MAX,
                        1 => 0,
                        _ => (i as u64 + source as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                    })
                    .collect()
            });
            let active: [Vec<u64>; R] = std::array::from_fn(|row| {
                (0..len)
                    .map(|i| match row {
                        0 | 1 => u64::MAX,
                        2 => 0,
                        _ => (i as u64 + row as u64).wrapping_mul(0xa5a5_a5a5_a5a5_a5a5),
                    })
                    .collect()
            });
            let negative: [Vec<u64>; R] = std::array::from_fn(|row| {
                (0..len)
                    .map(|i| match row {
                        0 => 0,
                        1 | 2 => u64::MAX,
                        _ => (i as u64).wrapping_mul(0x1234_5678_9abc_def1),
                    })
                    .collect()
            });
            let counts = std::array::from_fn(|row| {
                negative[row]
                    .iter()
                    .map(|x| u64::from(x.count_ones()))
                    .sum()
            });
            let actual = centered_popcount_grid(
                &std::array::from_fn(|s| src[s].as_slice()),
                &std::array::from_fn(|r| active[r].as_slice()),
                &std::array::from_fn(|r| negative[r].as_slice()),
                &counts,
            );
            let expected: [[i64; S]; R] = std::array::from_fn(|row| {
                std::array::from_fn(|source| {
                    (0..len)
                        .map(|i| {
                            i64::from(
                                (src[source][i] & active[row][i] & !negative[row][i]).count_ones(),
                            ) - i64::from(
                                (src[source][i] & active[row][i] & negative[row][i]).count_ones(),
                            )
                        })
                        .sum()
                })
            });
            assert_eq!(actual, expected, "R={R} S={S} len={len}");
            if sha3_available() {
                let inactive: [Vec<u64>; R] =
                    std::array::from_fn(|r| active[r].iter().map(|word| !word).collect());
                // SAFETY: checked runtime support above.
                let sha3 = unsafe {
                    centered_popcount_grid_sha3(
                        &std::array::from_fn(|s| src[s].as_slice()),
                        &std::array::from_fn(|r| inactive[r].as_slice()),
                        &std::array::from_fn(|r| negative[r].as_slice()),
                        &counts,
                    )
                };
                assert_eq!(sha3, expected, "sha3 R={R} S={S} len={len}");
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    fn check_x86<const R: usize, const S: usize>() {
        // Slice offsets cover 8-byte-aligned inputs that are not necessarily
        // 32/64-byte aligned. Lengths straddle SIMD and 31-vector flush boundaries.
        for len in [
            0, 1, 3, 4, 7, 8, 9, 31, 63, 123, 124, 125, 127, 128, 129, 247, 248, 249, 257,
        ] {
            for offset in [0, 1, 3, 7] {
                for mode in 0..3 {
                    let src: [Vec<u64>; S] = std::array::from_fn(|s| {
                        (0..len + offset)
                            .map(|i| match mode {
                                0 => 0,
                                1 => u64::MAX,
                                _ => (i as u64 + 17 * s as u64 + 1)
                                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                    .rotate_left((i % 64) as u32),
                            })
                            .collect()
                    });
                    let active: [Vec<u64>; R] = std::array::from_fn(|r| {
                        (0..len + offset)
                            .map(|i| {
                                (i as u64 + 7 * r as u64 + 1).wrapping_mul(0xa5a5_a5a5_1234_567b)
                            })
                            .collect()
                    });
                    let negative: [Vec<u64>; R] = std::array::from_fn(|r| {
                        (0..len + offset)
                            .map(|i| {
                                active[r][i]
                                    & (i as u64 + 11 * r as u64).wrapping_mul(0x1234_5678_9abc_def1)
                            })
                            .collect()
                    });
                    let xx = std::array::from_fn(|s| &src[s][offset..]);
                    let aa = std::array::from_fn(|r| &active[r][offset..]);
                    let nn = std::array::from_fn(|r| &negative[r][offset..]);
                    let nc = std::array::from_fn(|r| {
                        nn[r].iter().map(|n| u64::from(n.count_ones())).sum()
                    });
                    let expected: [[i64; S]; R] = std::array::from_fn(|r| {
                        std::array::from_fn(|s| {
                            (0..len)
                                .map(|i| {
                                    i64::from((xx[s][i] & aa[r][i] & !nn[r][i]).count_ones())
                                        - i64::from((xx[s][i] & nn[r][i]).count_ones())
                                })
                                .sum()
                        })
                    });
                    if avx2_available() {
                        assert_eq!(
                            // SAFETY: AVX2 detected above. The wrapper checks lengths
                            // and accepts offsets without vector alignment.
                            unsafe { centered_popcount_grid_avx2(&xx, &aa, &nn, &nc) },
                            expected,
                            "AVX2 R={R} S={S} len={len} offset={offset} mode={mode}"
                        );
                    }
                    if avx512_available() {
                        assert_eq!(
                            // SAFETY: the guard checks AVX-512F, VPOPCNTDQ and AVX2.
                            // The caller checks lengths before any unaligned load.
                            unsafe { centered_popcount_grid_avx512(&xx, &aa, &nn, &nc) },
                            expected,
                            "AVX512 R={R} S={S} len={len} offset={offset} mode={mode}"
                        );
                    }
                    if avx512vl_available() {
                        assert_eq!(
                            // SAFETY: the guard checks AVX-512F, VL and VPOPCNTDQ plus AVX2.
                            // The caller checks lengths before any unaligned load.
                            unsafe { centered_popcount_grid_avx512vl(&xx, &aa, &nn, &nc) },
                            expected,
                            "AVX512VL R={R} S={S} len={len} offset={offset} mode={mode}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_all_tiles_match_signed_scalar_with_unaligned_slices_and_tails() {
        crate::x86_level::check_required(&[
            ("avx2 grid", avx2_available()),
            ("avx512 grid", avx512_available()),
            ("avx512vl grid", avx512vl_available()),
        ]);
        check_x86::<1, 1>();
        check_x86::<1, 2>();
        check_x86::<1, 4>();
        check_x86::<2, 1>();
        check_x86::<2, 2>();
        check_x86::<2, 4>();
        check_x86::<4, 1>();
        check_x86::<4, 2>();
        check_x86::<4, 4>();
    }

    #[test]
    fn x86_wrappers_reject_malformed_shapes_and_counts() {
        for (available, kernel) in [
            (
                avx2_available(),
                centered_popcount_grid_avx2::<1, 1>
                    as unsafe fn(
                        &[&[u64]; 1],
                        &[&[u64]; 1],
                        &[&[u64]; 1],
                        &[u64; 1],
                    ) -> [[i64; 1]; 1],
            ),
            (
                avx512_available(),
                centered_popcount_grid_avx512::<1, 1>
                    as unsafe fn(
                        &[&[u64]; 1],
                        &[&[u64]; 1],
                        &[&[u64]; 1],
                        &[u64; 1],
                    ) -> [[i64; 1]; 1],
            ),
            (
                avx512vl_available(),
                centered_popcount_grid_avx512vl::<1, 1>
                    as unsafe fn(
                        &[&[u64]; 1],
                        &[&[u64]; 1],
                        &[&[u64]; 1],
                        &[u64; 1],
                    ) -> [[i64; 1]; 1],
            ),
        ] {
            if !available {
                continue;
            }
            assert!(
                // SAFETY: the paired feature guard passed. check_grid_shape
                // rejects the empty active row before any vector load.
                std::panic::catch_unwind(|| unsafe { kernel(&[&[1]], &[&[]], &[&[1]], &[1]) })
                    .is_err()
            );
            assert!(
                // SAFETY: the paired feature guard passed. check_grid_shape
                // rejects the empty negative row before any vector load.
                std::panic::catch_unwind(|| unsafe { kernel(&[&[1]], &[&[1]], &[&[]], &[1]) })
                    .is_err()
            );
            // SAFETY: the paired feature guard passed. With one word per row,
            // check_grid_shape rejects 65 before entering the kernel.
            assert!(std::panic::catch_unwind(|| unsafe {
                kernel(&[&[1]], &[&[1]], &[&[1]], &[65])
            })
            .is_err());
        }
    }

    #[test]
    fn centered_grid_identity_matches_signed_scalar_all_tiles_and_batch_tails() {
        check::<1, 1>();
        check::<1, 2>();
        check::<1, 4>();
        check::<2, 1>();
        check::<2, 2>();
        check::<2, 4>();
        check::<4, 1>();
        check::<4, 2>();
        check::<4, 4>();
    }
}

#[must_use]
pub fn streamed_backend() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "neon-grid-one-popcount"
    } else {
        "scalar-grid-one-popcount"
    }
}
