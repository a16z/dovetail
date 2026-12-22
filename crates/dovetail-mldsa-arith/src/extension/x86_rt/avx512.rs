//! Explicit AVX-512 (`W = 8` u64 lanes / 16 u32 lanes) table and wide-round kernels.
use super::super::{
    head, multiplication_matrix, reduce55, BaseGroupedSumTask, BaseGroupedTask, Ext6, FoldPairs,
    FoldSumTask, FoldTask, FoldedValues, Lazy, PlaneChunk, Planes, BARRETT, BLOCK, DEGREE, PRODUCT,
    Q,
};
use super::{PreparedLambda, MODULE_K, RING_DEGREE, WIDE_FOLD};
use std::arch::x86_64::{
    __m256i, __m512i, _mm256_add_epi32, _mm256_add_epi64, _mm256_castsi256_si128,
    _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_min_epu32, _mm256_set1_epi32,
    _mm256_storeu_si256, _mm256_sub_epi32, _mm512_add_epi32, _mm512_add_epi64, _mm512_and_si512,
    _mm512_castsi512_si256, _mm512_cvtepi64_epi32, _mm512_cvtepu32_epi64,
    _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_min_epu32, _mm512_mul_epu32,
    _mm512_or_si512, _mm512_set1_epi32, _mm512_set1_epi64, _mm512_setzero_si512, _mm512_slli_epi64,
    _mm512_srli_epi64, _mm512_storeu_si512, _mm512_sub_epi32, _mm512_sub_epi64, _mm_add_epi64,
    _mm_cvtsi128_si64, _mm_unpackhi_epi64,
};

const W: usize = 8;

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn load_widen8(ptr: *const u32) -> __m512i {
    // SAFETY: caller guarantees `ptr` is valid for reading 8 `u32` values.
    unsafe { _mm512_cvtepu32_epi64(_mm256_loadu_si256(ptr.cast())) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn store8(ptr: *mut u32, v: __m256i) {
    // SAFETY: caller guarantees `ptr` is valid for writing 8 `u32` values.
    unsafe { _mm256_storeu_si256(ptr.cast(), v) }
}

/// `reduce55` up to its last two subtractions of `Q`, on 8 `u64` lanes that are
/// each below `2^55`. Every result is below `3 Q`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn partly_reduce55_8(x: __m512i) -> __m512i {
    let high = _mm512_srli_epi64::<23>(x);
    let low = _mm512_and_si512(x, _mm512_set1_epi64(0x7f_ffff));
    let f = _mm512_add_epi64(_mm512_mul_epu32(high, _mm512_set1_epi64(8191)), low);
    let f_hi = _mm512_srli_epi64::<22>(f);
    let est = _mm512_srli_epi64::<24>(_mm512_mul_epu32(
        f_hi,
        _mm512_set1_epi64(BARRETT.cast_signed()),
    ));
    _mm512_sub_epi64(f, _mm512_mul_epu32(est, _mm512_set1_epi64(i64::from(Q))))
}

/// The 16 residues of the sums that `even` holds for the even lanes of the
/// result and `odd` for its odd lanes. Every sum is below `2^55`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn reduce55_halves(even: __m512i, odd: __m512i) -> __m512i {
    let odd = _mm512_slli_epi64::<32>(partly_reduce55_8(odd));
    let r0 = _mm512_or_si512(partly_reduce55_8(even), odd);
    let vq = _mm512_set1_epi32(Q as i32);
    let r1 = _mm512_min_epu32(r0, _mm512_sub_epi32(r0, vq));
    _mm512_min_epu32(r1, _mm512_sub_epi32(r1, vq))
}

/// Vectorized `reduce55` on 8 `u64` lanes (each `< 2^55`), returning 8 canonical `u32`s `< Q`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn reduce55_8(x: __m512i) -> __m256i {
    let rem = partly_reduce55_8(x);
    let r0 = _mm512_cvtepi64_epi32(rem);
    let vq = _mm256_set1_epi32(Q as i32);
    let r1 = _mm256_min_epu32(r0, _mm256_sub_epi32(r0, vq));
    _mm256_min_epu32(r1, _mm256_sub_epi32(r1, vq))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn hsum8_u64(v: __m512i) -> u64 {
    let lo256 = _mm512_castsi512_si256(v);
    let hi256 = _mm512_extracti64x4_epi64::<1>(v);
    let s256 = _mm256_add_epi64(lo256, hi256);
    let lo128 = _mm256_castsi256_si128(s256);
    let hi128 = _mm256_extracti128_si256::<1>(s256);
    let s128 = _mm_add_epi64(lo128, hi128);
    let s_hi = _mm_unpackhi_epi64(s128, s128);
    _mm_cvtsi128_si64(_mm_add_epi64(s128, s_hi)).cast_unsigned()
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn difference(high: &[u32], low: &[u32], out: &mut [u32; BLOCK]) {
    let n = high.len().min(low.len());
    assert!(n <= BLOCK, "cells of one block");
    let vq = _mm512_set1_epi32(Q as i32);
    let mut i = 0;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= high.len(), low.len(), BLOCK`.
        unsafe {
            let h = _mm512_loadu_si512(high.as_ptr().add(i).cast());
            let l = _mm512_loadu_si512(low.as_ptr().add(i).cast());
            let d = _mm512_sub_epi32(_mm512_add_epi32(h, vq), l);
            _mm512_storeu_si512(out.as_mut_ptr().add(i).cast(), d);
        }
        i += 16;
    }
    while i < n {
        out[i] = high[i] + Q - low[i];
        i += 1;
    }
}

/// Single-pass in-register 1-level Karatsuba (`p0`, `p1`, `p2` in 15 ZMM
/// accumulators): loads each of the 12 input planes ONCE per 8 cells with
/// zero stack buffers and 27 `vpmuludq` per 8 cells.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn add_products(left: [&[u32]; DEGREE], right: [&[u32]; DEGREE], sums: &mut [u64; PRODUCT]) {
    let count = left[0].len();
    assert!(
        count <= BLOCK
            && left.iter().all(|s| s.len() == count)
            && right.iter().all(|s| s.len() >= count),
        "cells of one block"
    );
    let vec_end = count & !(W - 1);

    let mut p0 = [0_u64; 5];
    let mut p1 = [0_u64; 5];
    let mut p2 = [0_u64; 5];

    if vec_end > 0 {
        let mut a0 = [_mm512_setzero_si512(); 5];
        let mut a1 = [_mm512_setzero_si512(); 5];
        let mut a2 = [_mm512_setzero_si512(); 5];

        let mut c = 0;
        while c < vec_end {
            // SAFETY: `c + 8 <= vec_end <= count <= left[i].len(), right[j].len()`.
            unsafe {
                let r0 = load_widen8(right[0].as_ptr().add(c));
                let r1 = load_widen8(right[1].as_ptr().add(c));
                let r2 = load_widen8(right[2].as_ptr().add(c));
                let r3 = load_widen8(right[3].as_ptr().add(c));
                let r4 = load_widen8(right[4].as_ptr().add(c));
                let r5 = load_widen8(right[5].as_ptr().add(c));
                let rs0 = _mm512_add_epi64(r0, r3);
                let rs1 = _mm512_add_epi64(r1, r4);
                let rs2 = _mm512_add_epi64(r2, r5);
                for i in 0..3 {
                    let la = load_widen8(left[i].as_ptr().add(c));
                    let lb = load_widen8(left[i + 3].as_ptr().add(c));
                    let ls = _mm512_add_epi64(la, lb);
                    a0[i] = _mm512_add_epi64(a0[i], _mm512_mul_epu32(la, r0));
                    a0[i + 1] = _mm512_add_epi64(a0[i + 1], _mm512_mul_epu32(la, r1));
                    a0[i + 2] = _mm512_add_epi64(a0[i + 2], _mm512_mul_epu32(la, r2));
                    a1[i] = _mm512_add_epi64(a1[i], _mm512_mul_epu32(lb, r3));
                    a1[i + 1] = _mm512_add_epi64(a1[i + 1], _mm512_mul_epu32(lb, r4));
                    a1[i + 2] = _mm512_add_epi64(a1[i + 2], _mm512_mul_epu32(lb, r5));
                    a2[i] = _mm512_add_epi64(a2[i], _mm512_mul_epu32(ls, rs0));
                    a2[i + 1] = _mm512_add_epi64(a2[i + 1], _mm512_mul_epu32(ls, rs1));
                    a2[i + 2] = _mm512_add_epi64(a2[i + 2], _mm512_mul_epu32(ls, rs2));
                }
            }
            c += W;
        }
        for k in 0..5 {
            p0[k] = hsum8_u64(a0[k]);
            p1[k] = hsum8_u64(a1[k]);
            p2[k] = hsum8_u64(a2[k]);
        }
    }

    // Scalar tail (0..7 elements)
    for c in vec_end..count {
        let ls = [
            u64::from(left[0][c] + left[3][c]),
            u64::from(left[1][c] + left[4][c]),
            u64::from(left[2][c] + left[5][c]),
        ];
        let rs = [
            u64::from(right[0][c] + right[3][c]),
            u64::from(right[1][c] + right[4][c]),
            u64::from(right[2][c] + right[5][c]),
        ];
        for i in 0..3 {
            let la = u64::from(left[i][c]);
            let lb = u64::from(left[i + 3][c]);
            let lsi = ls[i];
            for j in 0..3 {
                p0[i + j] += la * u64::from(right[j][c]);
                p1[i + j] += lb * u64::from(right[j + 3][c]);
                p2[i + j] += lsi * rs[j];
            }
        }
    }

    for k in 0..5 {
        sums[k] += p0[k];
        sums[k + 3] += p2[k] - p0[k] - p1[k];
        sums[k + 6] += p1[k];
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn fold_cells(
    pairs: &mut FoldPairs<'_>,
    matrix: &[[u64; DEGREE]; DEGREE],
    start: usize,
    end: usize,
    differences: &mut [[u32; BLOCK]; DEGREE],
) {
    let count = end - start;
    for (block, pair) in differences.iter_mut().zip(pairs.iter()) {
        difference(&pair.1[start..end], &pair.0[start..end], block);
    }
    let vec_end = count & !(W - 1);
    let mut cell = 0;
    while cell < vec_end {
        // SAFETY: `cell + 8 <= vec_end <= count`. `difference` asserts `count <= BLOCK`, and
        // the slices passed to it check `end <= pair.0.len()` for every pair.
        unsafe {
            let d0 = load_widen8(differences[0].as_ptr().add(cell));
            let d1 = load_widen8(differences[1].as_ptr().add(cell));
            let d2 = load_widen8(differences[2].as_ptr().add(cell));
            let d3 = load_widen8(differences[3].as_ptr().add(cell));
            let d4 = load_widen8(differences[4].as_ptr().add(cell));
            let d5 = load_widen8(differences[5].as_ptr().add(cell));
            for (pair, row) in pairs.iter_mut().zip(matrix) {
                let dst_ptr = pair.0.as_mut_ptr().add(start + cell);
                let mut acc = load_widen8(dst_ptr);
                acc = _mm512_add_epi64(
                    acc,
                    _mm512_mul_epu32(d0, _mm512_set1_epi64(row[0].cast_signed())),
                );
                acc = _mm512_add_epi64(
                    acc,
                    _mm512_mul_epu32(d1, _mm512_set1_epi64(row[1].cast_signed())),
                );
                acc = _mm512_add_epi64(
                    acc,
                    _mm512_mul_epu32(d2, _mm512_set1_epi64(row[2].cast_signed())),
                );
                acc = _mm512_add_epi64(
                    acc,
                    _mm512_mul_epu32(d3, _mm512_set1_epi64(row[3].cast_signed())),
                );
                acc = _mm512_add_epi64(
                    acc,
                    _mm512_mul_epu32(d4, _mm512_set1_epi64(row[4].cast_signed())),
                );
                acc = _mm512_add_epi64(
                    acc,
                    _mm512_mul_epu32(d5, _mm512_set1_epi64(row[5].cast_signed())),
                );
                store8(dst_ptr, reduce55_8(acc));
            }
        }
        cell += W;
    }
    for (pair, row) in pairs.iter_mut().zip(matrix) {
        let low = &mut pair.0[start..end];
        for c in vec_end..count {
            let value = u64::from(low[c])
                + row[0] * u64::from(differences[0][c])
                + row[1] * u64::from(differences[1][c])
                + row[2] * u64::from(differences[2][c])
                + row[3] * u64::from(differences[3][c])
                + row[4] * u64::from(differences[4][c])
                + row[5] * u64::from(differences[5][c]);
            low[c] = reduce55(value);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
fn fold_base_cells(
    low: &[u32],
    high: &[u32],
    out: &mut PlaneChunk<'_>,
    challenge: Ext6,
    start: usize,
    end: usize,
) {
    assert!(
        start <= end
            && end <= low.len().min(high.len())
            && out.iter().all(|plane| end <= plane.len()),
        "cells of the task"
    );
    let count = end - start;
    let vec_end = count & !(W - 1);
    let vq64 = _mm512_set1_epi64(i64::from(Q));
    let mut i = 0;
    while i < vec_end {
        // SAFETY: `start + i + 8 <= end`, and the assertion above bounds `end` by the length of
        // `low`, `high` and every plane of `out`.
        unsafe {
            let lo = load_widen8(low.as_ptr().add(start + i));
            let hi = load_widen8(high.as_ptr().add(start + i));
            let step = _mm512_sub_epi64(_mm512_add_epi64(hi, vq64), lo);
            for (coord, (plane, factor)) in out.iter_mut().zip(challenge.0).enumerate() {
                let prod = _mm512_mul_epu32(step, _mm512_set1_epi64(i64::from(factor)));
                let acc = if coord == 0 {
                    _mm512_add_epi64(lo, prod)
                } else {
                    prod
                };
                store8(plane.as_mut_ptr().add(start + i), reduce55_8(acc));
            }
        }
        i += W;
    }
    let (low_t, high_t) = (&low[start + vec_end..end], &high[start + vec_end..end]);
    for (coord, (plane, factor)) in out.iter_mut().zip(challenge.0).enumerate() {
        let factor = u64::from(factor);
        for ((word, &lo), &hi) in plane[start + vec_end..end]
            .iter_mut()
            .zip(low_t)
            .zip(high_t)
        {
            let step = u64::from(hi + Q - lo);
            let constant = if coord == 0 { u64::from(lo) } else { 0 };
            *word = reduce55(constant + factor * step);
        }
    }
}

#[must_use]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(in crate::extension) fn pair_sums(
    weights: &Planes,
    values: &Planes,
    start: usize,
    end: usize,
) -> [Ext6; 2] {
    assert_eq!(weights.len, values.len, "tables of one product");
    let half = weights.len / 2;
    assert!(start <= end && end <= half, "pairs of the top variable");
    let (mut constant, mut leading) = (Lazy::new(), Lazy::new());
    let mut weight_steps = [[0_u32; BLOCK]; DEGREE];
    let mut value_steps = [[0_u32; BLOCK]; DEGREE];
    let mut at = start;
    while at < end {
        let count = BLOCK.min(end - at);
        let (w0, w1) = (
            weights.range(at, at + count),
            weights.range(half + at, half + at + count),
        );
        let (f0, f1) = (
            values.range(at, at + count),
            values.range(half + at, half + at + count),
        );
        let mut sums = [0_u64; PRODUCT];
        add_products(w0, f0, &mut sums);
        constant.absorb(&sums);
        for k in 0..DEGREE {
            difference(w1[k], w0[k], &mut weight_steps[k]);
            difference(f1[k], f0[k], &mut value_steps[k]);
        }
        let mut sums = [0_u64; PRODUCT];
        add_products(
            head(&weight_steps, count),
            head(&value_steps, count),
            &mut sums,
        );
        leading.absorb(&sums);
        at += count;
    }
    [constant.finish(), leading.finish()]
}

#[must_use]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(in crate::extension) fn inner_product(weights: &Planes, values: &Planes) -> Ext6 {
    assert_eq!(weights.len, values.len, "tables of one product");
    let mut total = Lazy::new();
    let mut at = 0;
    while at < weights.len {
        let count = BLOCK.min(weights.len - at);
        let mut sums = [0_u64; PRODUCT];
        add_products(
            weights.range(at, at + count),
            values.range(at, at + count),
            &mut sums,
        );
        total.absorb(&sums);
        at += count;
    }
    total.finish()
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(in crate::extension) fn scale_plane_slices(
    src: &[&[u32]; DEGREE],
    factor: Ext6,
    dst: &mut [&mut [u32]; DEGREE],
) {
    let len = src[0].len();
    assert!(
        src.iter().all(|s| s.len() == len) && dst.iter().all(|d| d.len() == len),
        "planes of one length"
    );
    let matrix = multiplication_matrix(factor);
    let vec_end = len & !(W - 1);
    let mut i = 0;
    while i < vec_end {
        // SAFETY: `i + 8 <= vec_end <= len`, and the assertion above gives every plane of
        // `src` and `dst` that length.
        unsafe {
            let s0 = load_widen8(src[0].as_ptr().add(i));
            let s1 = load_widen8(src[1].as_ptr().add(i));
            let s2 = load_widen8(src[2].as_ptr().add(i));
            let s3 = load_widen8(src[3].as_ptr().add(i));
            let s4 = load_widen8(src[4].as_ptr().add(i));
            let s5 = load_widen8(src[5].as_ptr().add(i));
            for (out, row) in dst.iter_mut().zip(&matrix) {
                let mut acc = _mm512_mul_epu32(s0, _mm512_set1_epi64(row[0].cast_signed()));
                acc = _mm512_add_epi64(
                    acc,
                    _mm512_mul_epu32(s1, _mm512_set1_epi64(row[1].cast_signed())),
                );
                acc = _mm512_add_epi64(
                    acc,
                    _mm512_mul_epu32(s2, _mm512_set1_epi64(row[2].cast_signed())),
                );
                acc = _mm512_add_epi64(
                    acc,
                    _mm512_mul_epu32(s3, _mm512_set1_epi64(row[3].cast_signed())),
                );
                acc = _mm512_add_epi64(
                    acc,
                    _mm512_mul_epu32(s4, _mm512_set1_epi64(row[4].cast_signed())),
                );
                acc = _mm512_add_epi64(
                    acc,
                    _mm512_mul_epu32(s5, _mm512_set1_epi64(row[5].cast_signed())),
                );
                store8(out.as_mut_ptr().add(i), reduce55_8(acc));
            }
        }
        i += W;
    }
    for (out, row) in dst.iter_mut().zip(&matrix) {
        for j in vec_end..len {
            let acc = row[0] * u64::from(src[0][j])
                + row[1] * u64::from(src[1][j])
                + row[2] * u64::from(src[2][j])
                + row[3] * u64::from(src[3][j])
                + row[4] * u64::from(src[4][j])
                + row[5] * u64::from(src[5][j]);
            out[j] = reduce55(acc);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(in crate::extension) fn fold_task(task: FoldTask<'_>) {
    let FoldTask { mut pairs, matrix } = task;
    let cells = pairs[0].0.len();
    let mut differences = [[0_u32; BLOCK]; DEGREE];
    let mut start = 0;
    while start < cells {
        let end = start + BLOCK.min(cells - start);
        fold_cells(&mut pairs, &matrix, start, end, &mut differences);
        start = end;
    }
}

#[must_use]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(in crate::extension) fn fold_sum_task(task: FoldSumTask<'_>) -> [Ext6; 2] {
    let FoldSumTask {
        mut weights,
        mut values,
        matrix,
    } = task;
    let cells = weights[0][0].0.len();
    let (mut constant, mut leading) = (Lazy::new(), Lazy::new());
    let mut weight_steps = [[0_u32; BLOCK]; DEGREE];
    let mut value_steps = [[0_u32; BLOCK]; DEGREE];
    let mut start = 0;
    while start < cells {
        let count = BLOCK.min(cells - start);
        let end = start + count;
        for pairs in &mut weights {
            fold_cells(pairs, &matrix, start, end, &mut weight_steps);
        }
        match &mut values {
            FoldedValues::Bound(quarters) => {
                for pairs in quarters.iter_mut() {
                    fold_cells(pairs, &matrix, start, end, &mut value_steps);
                }
            }
            FoldedValues::Base {
                low,
                high,
                out,
                challenge,
            } => {
                for ((low, high), out) in low.iter().zip(high.iter()).zip(out.iter_mut()) {
                    fold_base_cells(low, high, out, *challenge, start, end);
                }
            }
        }
        let w0: [&[u32]; DEGREE] = core::array::from_fn(|k| &weights[0][k].0[start..end]);
        let w1: [&[u32]; DEGREE] = core::array::from_fn(|k| &weights[1][k].0[start..end]);
        let (f0, f1): ([&[u32]; DEGREE], [&[u32]; DEGREE]) = match &values {
            FoldedValues::Bound(quarters) => (
                core::array::from_fn(|k| &quarters[0][k].0[start..end]),
                core::array::from_fn(|k| &quarters[1][k].0[start..end]),
            ),
            FoldedValues::Base { out, .. } => (
                core::array::from_fn(|k| &out[0][k][start..end]),
                core::array::from_fn(|k| &out[1][k][start..end]),
            ),
        };
        let mut sums = [0_u64; PRODUCT];
        add_products(w0, f0, &mut sums);
        constant.absorb(&sums);
        for k in 0..DEGREE {
            difference(w1[k], w0[k], &mut weight_steps[k]);
            difference(f1[k], f0[k], &mut value_steps[k]);
        }
        let mut sums = [0_u64; PRODUCT];
        add_products(
            head(&weight_steps, count),
            head(&value_steps, count),
            &mut sums,
        );
        leading.absorb(&sums);
        start = end;
    }
    [constant.finish(), leading.finish()]
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(in crate::extension) fn grouped_task<const M: usize>(task: BaseGroupedTask<'_, M>) {
    let BaseGroupedTask {
        src,
        mut out,
        stride,
        weights,
    } = task;
    let blocks = out[0].len() / stride;
    let block_src = M * stride;
    assert!(blocks * block_src <= src.len(), "records of every block");
    let vec_end = stride & !(W - 1);
    for (coord, plane) in out.iter_mut().enumerate() {
        let w: [u64; M] = core::array::from_fn(|m| u64::from(weights[m].0[coord]));
        let wv: [__m512i; M] = core::array::from_fn(|m| _mm512_set1_epi64(w[m].cast_signed()));
        for b in 0..blocks {
            let s_base = b * block_src;
            let dst = &mut plane[b * stride..(b + 1) * stride];
            let mut i = 0;
            while i < vec_end {
                let mut acc = _mm512_setzero_si512();
                // SAFETY: `s_base + m * stride + i + 8 <= (b + 1) * block_src`, at most `src.len()`
                // by the assertion above, and `i + 8 <= stride == dst.len()`.
                unsafe {
                    for (m, &w_m) in wv.iter().enumerate() {
                        let sv = load_widen8(src.as_ptr().add(s_base + m * stride + i));
                        acc = _mm512_add_epi64(acc, _mm512_mul_epu32(w_m, sv));
                    }
                    store8(dst.as_mut_ptr().add(i), reduce55_8(acc));
                }
                i += W;
            }
            for j in vec_end..stride {
                let mut acc = 0_u64;
                for m in 0..M {
                    acc += w[m] * u64::from(src[s_base + m * stride + j]);
                }
                dst[j] = reduce55(acc);
            }
        }
    }
}

#[must_use]
#[allow(
    clippy::needless_range_loop,
    reason = "the loop is written over the index"
)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(in crate::extension) fn grouped_sum_task<const M: usize>(
    task: BaseGroupedSumTask<'_, M>,
) -> [Ext6; 2] {
    let BaseGroupedSumTask {
        src_lo,
        src_hi,
        out_lo,
        out_hi,
        w_lo,
        w_hi,
        stride,
        weights,
    } = task;
    let blocks = out_lo[0].len() / stride;
    let block_src = M * stride;
    assert!(
        blocks * block_src <= src_lo.len().min(src_hi.len()),
        "records of every block"
    );
    let w_coords: [[u64; M]; DEGREE] =
        core::array::from_fn(|coord| core::array::from_fn(|m| u64::from(weights[m].0[coord])));
    let w_vecs: [[__m512i; M]; DEGREE] = core::array::from_fn(|coord| {
        core::array::from_fn(|m| _mm512_set1_epi64(w_coords[coord][m].cast_signed()))
    });
    let (mut constant, mut leading) = (Lazy::new(), Lazy::new());
    let mut weight_steps = [[0_u32; BLOCK]; DEGREE];
    let mut value_steps = [[0_u32; BLOCK]; DEGREE];
    let vq256 = _mm256_set1_epi32(Q as i32);

    for b in 0..blocks {
        let s_base = b * block_src;
        let o_base = b * stride;
        let mut offset = 0;
        while offset < stride {
            let count = BLOCK.min(stride - offset);
            let vec_end = count & !(W - 1);
            let out_start = o_base + offset;
            let out_end = out_start + count;
            for coord in 0..DEGREE {
                let w = &w_coords[coord];
                let wv = &w_vecs[coord];
                let dst_lo = &mut out_lo[coord][out_start..out_end];
                let dst_hi = &mut out_hi[coord][out_start..out_end];
                let mut i = 0;
                while i < vec_end {
                    let cell = offset + i;
                    let mut lo_acc = _mm512_setzero_si512();
                    let mut hi_acc = _mm512_setzero_si512();
                    // SAFETY: `s_base + m * stride + cell + 8 <= (b + 1) * block_src`, at most the
                    // length of `src_lo` and `src_hi` by the assertion above. Both destinations hold
                    // `count <= BLOCK` cells and `i + 8 <= count`.
                    unsafe {
                        for m in 0..M {
                            let idx = s_base + m * stride + cell;
                            let sl = load_widen8(src_lo.as_ptr().add(idx));
                            let sh = load_widen8(src_hi.as_ptr().add(idx));
                            lo_acc = _mm512_add_epi64(lo_acc, _mm512_mul_epu32(wv[m], sl));
                            hi_acc = _mm512_add_epi64(hi_acc, _mm512_mul_epu32(wv[m], sh));
                        }
                        let vlo = reduce55_8(lo_acc);
                        let vhi = reduce55_8(hi_acc);
                        store8(dst_lo.as_mut_ptr().add(i), vlo);
                        store8(dst_hi.as_mut_ptr().add(i), vhi);
                        let diff = _mm256_sub_epi32(_mm256_add_epi32(vhi, vq256), vlo);
                        store8(value_steps[coord].as_mut_ptr().add(i), diff);
                    }
                    i += W;
                }
                for j in vec_end..count {
                    let cell = offset + j;
                    let mut lo_acc = 0_u64;
                    let mut hi_acc = 0_u64;
                    for m in 0..M {
                        let idx = s_base + m * stride + cell;
                        lo_acc += w[m] * u64::from(src_lo[idx]);
                        hi_acc += w[m] * u64::from(src_hi[idx]);
                    }
                    let vlo = reduce55(lo_acc);
                    let vhi = reduce55(hi_acc);
                    dst_lo[j] = vlo;
                    dst_hi[j] = vhi;
                    value_steps[coord][j] = vhi + Q - vlo;
                }
                difference(
                    &w_hi[coord][out_start..out_end],
                    &w_lo[coord][out_start..out_end],
                    &mut weight_steps[coord],
                );
            }
            let wl: [&[u32]; DEGREE] = core::array::from_fn(|k| &w_lo[k][out_start..out_end]);
            let fl: [&[u32]; DEGREE] = core::array::from_fn(|k| &out_lo[k][out_start..out_end]);
            let mut sums = [0_u64; PRODUCT];
            add_products(wl, fl, &mut sums);
            constant.absorb(&sums);
            let mut sums = [0_u64; PRODUCT];
            add_products(
                head(&weight_steps, count),
                head(&value_steps, count),
                &mut sums,
            );
            leading.absorb(&sums);
            offset += count;
        }
    }
    [constant.finish(), leading.finish()]
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(in crate::extension) fn init_backward_diffs(d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
    let vq = _mm512_set1_epi32(Q as i32);
    let mut i = 0;
    while i < RING_DEGREE {
        // SAFETY: `RING_DEGREE = 256` is divisible by 16; every row has 256 elements.
        unsafe {
            let mut vals = [
                _mm512_loadu_si512(d[0].as_ptr().add(i).cast()),
                _mm512_loadu_si512(d[1].as_ptr().add(i).cast()),
                _mm512_loadu_si512(d[2].as_ptr().add(i).cast()),
                _mm512_loadu_si512(d[3].as_ptr().add(i).cast()),
            ];
            for end in (1..WIDE_FOLD).rev() {
                for j in 0..end {
                    let diff = _mm512_sub_epi32(_mm512_add_epi32(vals[j + 1], vq), vals[j]);
                    vals[j] = _mm512_min_epu32(diff, _mm512_sub_epi32(diff, vq));
                }
            }
            for (row, v) in d.iter_mut().zip(vals) {
                _mm512_storeu_si512(row.as_mut_ptr().add(i).cast(), v);
            }
        }
        i += 16;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(in crate::extension) fn step_backward_diffs(d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
    let vq = _mm512_set1_epi32(Q as i32);
    let mut i = 0;
    while i < RING_DEGREE {
        // SAFETY: `RING_DEGREE = 256` is divisible by 16; every row has 256 elements.
        unsafe {
            let mut prev = _mm512_loadu_si512(d[0].as_ptr().add(i).cast());
            for row in &mut d[1..] {
                let sum = _mm512_add_epi32(prev, _mm512_loadu_si512(row.as_ptr().add(i).cast()));
                prev = _mm512_min_epu32(sum, _mm512_sub_epi32(sum, vq));
                _mm512_storeu_si512(row.as_mut_ptr().add(i).cast(), prev);
            }
        }
        i += 16;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(in crate::extension) fn fold_block_wide(
    polys: &[[[u32; RING_DEGREE]; MODULE_K]; WIDE_FOLD],
    lam_fold: &[PreparedLambda; WIDE_FOLD],
    eq_scale: Ext6,
    negate: bool,
    dst: &mut [&mut [u32]; DEGREE],
) {
    let mut raw = [[0_u32; RING_DEGREE]; DEGREE];
    let vq = _mm512_set1_epi32(Q as i32);
    for (k, out) in raw.iter_mut().enumerate() {
        let weights: [[&[u32; RING_DEGREE]; MODULE_K]; WIDE_FOLD] =
            core::array::from_fn(|m| core::array::from_fn(|r| lam_fold[m].row_plane(r, k)));
        let mut s = 0;
        while s < RING_DEGREE {
            // The sums of the slots `s, s + 2, ..` and of the slots `s + 1, s + 3, ..`.
            let mut even = _mm512_setzero_si512();
            let mut odd = _mm512_setzero_si512();
            // SAFETY: `RING_DEGREE = 256` is divisible by 16; all slices have length 256.
            unsafe {
                for m in 0..WIDE_FOLD {
                    for r in 0..MODULE_K {
                        let lv = _mm512_loadu_si512(weights[m][r].as_ptr().add(s).cast());
                        let pv = _mm512_loadu_si512(polys[m][r].as_ptr().add(s).cast());
                        even = _mm512_add_epi64(even, _mm512_mul_epu32(lv, pv));
                        let lv = _mm512_srli_epi64::<32>(lv);
                        let pv = _mm512_srli_epi64::<32>(pv);
                        odd = _mm512_add_epi64(odd, _mm512_mul_epu32(lv, pv));
                    }
                }
                let mut v = reduce55_halves(even, odd);
                if negate {
                    let neg = _mm512_sub_epi32(vq, v);
                    v = _mm512_min_epu32(neg, _mm512_sub_epi32(neg, vq));
                }
                _mm512_storeu_si512(out.as_mut_ptr().add(s).cast(), v);
            }
            s += 2 * W;
        }
    }
    let raw_refs: [&[u32]; DEGREE] = core::array::from_fn(|k| raw[k].as_slice());
    scale_plane_slices(&raw_refs, eq_scale, dst);
}
