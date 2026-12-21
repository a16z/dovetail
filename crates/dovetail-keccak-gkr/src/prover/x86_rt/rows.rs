// SPDX-License-Identifier: MIT OR Apache-2.0
//! Product's digit buckets and XOR folds, compiled for the features of the block's level.
//!
//! Uses explicit 512-bit AVX-512 `vpternlogq` (`0x96`, 3-way XOR in one instruction) and
//! 256-bit AVX2 `[__m256i; 2]` vector XORs for each 64-byte `ProductChunk`.

use super::{Groups, ProductChunk, DIGIT_BITS, FIELD_BITS, PAYLOADS};
use crate::kernels::x86_rt::Level;

type AddRowsChunk = unsafe fn(
    &Groups,
    &[ProductChunk; PAYLOADS],
    &mut [ProductChunk; FIELD_BITS],
    &mut [ProductChunk; 1 << DIGIT_BITS],
);

#[target_feature(enable = "pclmulqdq")]
unsafe fn pclmul(
    groups: &Groups,
    payloads: &[ProductChunk; PAYLOADS],
    rows: &mut [ProductChunk; FIELD_BITS],
    sums: &mut [ProductChunk; 1 << DIGIT_BITS],
) {
    groups.add_rows_portable(payloads, rows, sums);
}

#[allow(clippy::too_many_lines, clippy::cast_ptr_alignment)]
#[target_feature(enable = "avx2,pclmulqdq")]
unsafe fn avx2(
    groups: &Groups,
    payloads: &[ProductChunk; PAYLOADS],
    rows: &mut [ProductChunk; FIELD_BITS],
    sums: &mut [ProductChunk; 1 << DIGIT_BITS],
) {
    use core::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_xor_si256,
    };

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load(p: &ProductChunk) -> [__m256i; 2] {
        // SAFETY: `ProductChunk` is `[u64; 8]` = 64 bytes.
        unsafe {
            let ptr = p.0.as_ptr().cast::<__m256i>();
            [_mm256_loadu_si256(ptr), _mm256_loadu_si256(ptr.add(1))]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store(dst: &mut ProductChunk, v: [__m256i; 2]) {
        // SAFETY: `ProductChunk` is `[u64; 8]` = 64 bytes.
        unsafe {
            let ptr = dst.0.as_mut_ptr().cast::<__m256i>();
            _mm256_storeu_si256(ptr, v[0]);
            _mm256_storeu_si256(ptr.add(1), v[1]);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn xor2(a: [__m256i; 2], b: [__m256i; 2]) -> [__m256i; 2] {
        [_mm256_xor_si256(a[0], b[0]), _mm256_xor_si256(a[1], b[1])]
    }

    // SAFETY: AVX2 verified by caller; indices in `DigitBuckets` are in bounds (`p < BITS`, `v in 1..=255`).
    unsafe {
        let zero = [_mm256_setzero_si256(); 2];
        for (row_group, buckets) in rows
            .as_chunks_mut::<DIGIT_BITS>()
            .0
            .iter_mut()
            .zip(&groups.digits)
        {
            for &v in &buckets.len0 {
                store(sums.get_unchecked_mut(usize::from(v)), zero);
            }
            for &(v, p0) in &buckets.len1 {
                let a = load(payloads.get_unchecked(usize::from(p0)));
                store(sums.get_unchecked_mut(usize::from(v)), a);
            }
            for &(v, [p0, p1]) in &buckets.len2 {
                let r = xor2(
                    load(payloads.get_unchecked(usize::from(p0))),
                    load(payloads.get_unchecked(usize::from(p1))),
                );
                store(sums.get_unchecked_mut(usize::from(v)), r);
            }
            for &(v, [p0, p1, p2]) in &buckets.len3 {
                let t0 = xor2(
                    load(payloads.get_unchecked(usize::from(p0))),
                    load(payloads.get_unchecked(usize::from(p1))),
                );
                let r = xor2(t0, load(payloads.get_unchecked(usize::from(p2))));
                store(sums.get_unchecked_mut(usize::from(v)), r);
            }
            for &(v, [p0, p1, p2, p3]) in &buckets.len4 {
                let t0 = xor2(
                    load(payloads.get_unchecked(usize::from(p0))),
                    load(payloads.get_unchecked(usize::from(p1))),
                );
                let t1 = xor2(
                    load(payloads.get_unchecked(usize::from(p2))),
                    load(payloads.get_unchecked(usize::from(p3))),
                );
                store(sums.get_unchecked_mut(usize::from(v)), xor2(t0, t1));
            }
            for &(v, [p0, p1, p2, p3, p4]) in &buckets.len5 {
                let t0 = xor2(
                    load(payloads.get_unchecked(usize::from(p0))),
                    load(payloads.get_unchecked(usize::from(p1))),
                );
                let t1 = xor2(
                    load(payloads.get_unchecked(usize::from(p2))),
                    load(payloads.get_unchecked(usize::from(p3))),
                );
                let r = xor2(xor2(t0, t1), load(payloads.get_unchecked(usize::from(p4))));
                store(sums.get_unchecked_mut(usize::from(v)), r);
            }
            for &(v, [p0, p1, p2, p3, p4, p5]) in &buckets.len6 {
                let t0 = xor2(
                    xor2(
                        load(payloads.get_unchecked(usize::from(p0))),
                        load(payloads.get_unchecked(usize::from(p1))),
                    ),
                    xor2(
                        load(payloads.get_unchecked(usize::from(p2))),
                        load(payloads.get_unchecked(usize::from(p3))),
                    ),
                );
                let t1 = xor2(
                    load(payloads.get_unchecked(usize::from(p4))),
                    load(payloads.get_unchecked(usize::from(p5))),
                );
                store(sums.get_unchecked_mut(usize::from(v)), xor2(t0, t1));
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6]) in &buckets.len7 {
                let t0 = xor2(
                    xor2(
                        load(payloads.get_unchecked(usize::from(p0))),
                        load(payloads.get_unchecked(usize::from(p1))),
                    ),
                    xor2(
                        load(payloads.get_unchecked(usize::from(p2))),
                        load(payloads.get_unchecked(usize::from(p3))),
                    ),
                );
                let t1 = xor2(
                    xor2(
                        load(payloads.get_unchecked(usize::from(p4))),
                        load(payloads.get_unchecked(usize::from(p5))),
                    ),
                    load(payloads.get_unchecked(usize::from(p6))),
                );
                store(sums.get_unchecked_mut(usize::from(v)), xor2(t0, t1));
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6, p7]) in &buckets.len8 {
                let t0 = xor2(
                    xor2(
                        load(payloads.get_unchecked(usize::from(p0))),
                        load(payloads.get_unchecked(usize::from(p1))),
                    ),
                    xor2(
                        load(payloads.get_unchecked(usize::from(p2))),
                        load(payloads.get_unchecked(usize::from(p3))),
                    ),
                );
                let t1 = xor2(
                    xor2(
                        load(payloads.get_unchecked(usize::from(p4))),
                        load(payloads.get_unchecked(usize::from(p5))),
                    ),
                    xor2(
                        load(payloads.get_unchecked(usize::from(p6))),
                        load(payloads.get_unchecked(usize::from(p7))),
                    ),
                );
                store(sums.get_unchecked_mut(usize::from(v)), xor2(t0, t1));
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6, p7, p8]) in &buckets.len9 {
                let t0 = xor2(
                    xor2(
                        load(payloads.get_unchecked(usize::from(p0))),
                        load(payloads.get_unchecked(usize::from(p1))),
                    ),
                    xor2(
                        load(payloads.get_unchecked(usize::from(p2))),
                        load(payloads.get_unchecked(usize::from(p3))),
                    ),
                );
                let t1 = xor2(
                    xor2(
                        load(payloads.get_unchecked(usize::from(p4))),
                        load(payloads.get_unchecked(usize::from(p5))),
                    ),
                    xor2(
                        load(payloads.get_unchecked(usize::from(p6))),
                        load(payloads.get_unchecked(usize::from(p7))),
                    ),
                );
                let r = xor2(xor2(t0, t1), load(payloads.get_unchecked(usize::from(p8))));
                store(sums.get_unchecked_mut(usize::from(v)), r);
            }
            for &(v, p) in &buckets.extra {
                let slot = sums.get_unchecked_mut(usize::from(v));
                let cur = load(slot);
                store(
                    slot,
                    xor2(cur, load(payloads.get_unchecked(usize::from(p)))),
                );
            }
            for bit in (2..DIGIT_BITS).rev() {
                let half = 1usize << bit;
                let (low, high) = sums[..2 * half].split_at_mut(half);
                let h0 = load(high.get_unchecked(0));
                let h1 = load(high.get_unchecked(1));
                let mut acc = xor2(h0, h1);
                let l1 = load(low.get_unchecked(1));
                store(low.get_unchecked_mut(1), xor2(l1, h1));
                let mut idx = 2;
                while idx < half {
                    let hi_a = load(high.get_unchecked(idx));
                    let hi_b = load(high.get_unchecked(idx + 1));
                    acc = xor2(acc, xor2(hi_a, hi_b));
                    let lo_a = load(low.get_unchecked(idx));
                    let lo_b = load(low.get_unchecked(idx + 1));
                    store(low.get_unchecked_mut(idx), xor2(lo_a, hi_a));
                    store(low.get_unchecked_mut(idx + 1), xor2(lo_b, hi_b));
                    idx += 2;
                }
                store(row_group.get_unchecked_mut(bit), acc);
            }
            let s1 = load(sums.get_unchecked(1));
            let s2 = load(sums.get_unchecked(2));
            let s3 = load(sums.get_unchecked(3));
            store(row_group.get_unchecked_mut(1), xor2(s2, s3));
            store(row_group.get_unchecked_mut(0), xor2(s1, s3));
        }
    }
}

/// Explicit 512-bit AVX-512 bucket accumulation and fold using `_mm512_ternarylogic_epi64::<0x96>`
/// (3-way 512-bit XOR in one instruction).
#[allow(clippy::too_many_lines, clippy::cast_ptr_alignment)]
#[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,gfni,pclmulqdq")]
unsafe fn avx512(
    groups: &Groups,
    payloads: &[ProductChunk; PAYLOADS],
    rows: &mut [ProductChunk; FIELD_BITS],
    sums: &mut [ProductChunk; 1 << DIGIT_BITS],
) {
    use core::arch::x86_64::{
        __m512i, _mm512_loadu_si512, _mm512_setzero_si512, _mm512_storeu_si512,
        _mm512_ternarylogic_epi64, _mm512_xor_si512,
    };

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load(p: &ProductChunk) -> __m512i {
        // SAFETY: `ProductChunk` is `[u64; 8]` = 64 bytes.
        unsafe { _mm512_loadu_si512(p.0.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn store(dst: &mut ProductChunk, v: __m512i) {
        // SAFETY: `ProductChunk` is `[u64; 8]` = 64 bytes.
        unsafe { _mm512_storeu_si512(dst.0.as_mut_ptr().cast(), v) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        _mm512_ternarylogic_epi64::<0x96>(a, b, c)
    }

    // SAFETY: AVX-512F verified by caller; indices in `DigitBuckets` are in bounds.
    unsafe {
        let zero = _mm512_setzero_si512();
        for (row_group, buckets) in rows
            .as_chunks_mut::<DIGIT_BITS>()
            .0
            .iter_mut()
            .zip(&groups.digits)
        {
            for &v in &buckets.len0 {
                store(sums.get_unchecked_mut(usize::from(v)), zero);
            }
            for &(v, p0) in &buckets.len1 {
                store(
                    sums.get_unchecked_mut(usize::from(v)),
                    load(payloads.get_unchecked(usize::from(p0))),
                );
            }
            for &(v, [p0, p1]) in &buckets.len2 {
                store(
                    sums.get_unchecked_mut(usize::from(v)),
                    _mm512_xor_si512(
                        load(payloads.get_unchecked(usize::from(p0))),
                        load(payloads.get_unchecked(usize::from(p1))),
                    ),
                );
            }
            for &(v, [p0, p1, p2]) in &buckets.len3 {
                store(
                    sums.get_unchecked_mut(usize::from(v)),
                    xor3(
                        load(payloads.get_unchecked(usize::from(p0))),
                        load(payloads.get_unchecked(usize::from(p1))),
                        load(payloads.get_unchecked(usize::from(p2))),
                    ),
                );
            }
            for &(v, [p0, p1, p2, p3]) in &buckets.len4 {
                let t0 = xor3(
                    load(payloads.get_unchecked(usize::from(p0))),
                    load(payloads.get_unchecked(usize::from(p1))),
                    load(payloads.get_unchecked(usize::from(p2))),
                );
                store(
                    sums.get_unchecked_mut(usize::from(v)),
                    _mm512_xor_si512(t0, load(payloads.get_unchecked(usize::from(p3)))),
                );
            }
            for &(v, [p0, p1, p2, p3, p4]) in &buckets.len5 {
                let t0 = xor3(
                    load(payloads.get_unchecked(usize::from(p0))),
                    load(payloads.get_unchecked(usize::from(p1))),
                    load(payloads.get_unchecked(usize::from(p2))),
                );
                store(
                    sums.get_unchecked_mut(usize::from(v)),
                    xor3(
                        t0,
                        load(payloads.get_unchecked(usize::from(p3))),
                        load(payloads.get_unchecked(usize::from(p4))),
                    ),
                );
            }
            for &(v, [p0, p1, p2, p3, p4, p5]) in &buckets.len6 {
                let t0 = xor3(
                    load(payloads.get_unchecked(usize::from(p0))),
                    load(payloads.get_unchecked(usize::from(p1))),
                    load(payloads.get_unchecked(usize::from(p2))),
                );
                let t1 = xor3(
                    load(payloads.get_unchecked(usize::from(p3))),
                    load(payloads.get_unchecked(usize::from(p4))),
                    load(payloads.get_unchecked(usize::from(p5))),
                );
                store(
                    sums.get_unchecked_mut(usize::from(v)),
                    _mm512_xor_si512(t0, t1),
                );
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6]) in &buckets.len7 {
                let t0 = xor3(
                    load(payloads.get_unchecked(usize::from(p0))),
                    load(payloads.get_unchecked(usize::from(p1))),
                    load(payloads.get_unchecked(usize::from(p2))),
                );
                let t1 = xor3(
                    load(payloads.get_unchecked(usize::from(p3))),
                    load(payloads.get_unchecked(usize::from(p4))),
                    load(payloads.get_unchecked(usize::from(p5))),
                );
                store(
                    sums.get_unchecked_mut(usize::from(v)),
                    xor3(t0, t1, load(payloads.get_unchecked(usize::from(p6)))),
                );
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6, p7]) in &buckets.len8 {
                let t0 = xor3(
                    load(payloads.get_unchecked(usize::from(p0))),
                    load(payloads.get_unchecked(usize::from(p1))),
                    load(payloads.get_unchecked(usize::from(p2))),
                );
                let t1 = xor3(
                    load(payloads.get_unchecked(usize::from(p3))),
                    load(payloads.get_unchecked(usize::from(p4))),
                    load(payloads.get_unchecked(usize::from(p5))),
                );
                let t2 = _mm512_xor_si512(
                    load(payloads.get_unchecked(usize::from(p6))),
                    load(payloads.get_unchecked(usize::from(p7))),
                );
                store(sums.get_unchecked_mut(usize::from(v)), xor3(t0, t1, t2));
            }
            for &(v, [p0, p1, p2, p3, p4, p5, p6, p7, p8]) in &buckets.len9 {
                let t0 = xor3(
                    load(payloads.get_unchecked(usize::from(p0))),
                    load(payloads.get_unchecked(usize::from(p1))),
                    load(payloads.get_unchecked(usize::from(p2))),
                );
                let t1 = xor3(
                    load(payloads.get_unchecked(usize::from(p3))),
                    load(payloads.get_unchecked(usize::from(p4))),
                    load(payloads.get_unchecked(usize::from(p5))),
                );
                let t2 = xor3(
                    load(payloads.get_unchecked(usize::from(p6))),
                    load(payloads.get_unchecked(usize::from(p7))),
                    load(payloads.get_unchecked(usize::from(p8))),
                );
                store(sums.get_unchecked_mut(usize::from(v)), xor3(t0, t1, t2));
            }
            for &(v, p) in &buckets.extra {
                let slot = sums.get_unchecked_mut(usize::from(v));
                store(
                    slot,
                    _mm512_xor_si512(load(slot), load(payloads.get_unchecked(usize::from(p)))),
                );
            }
            for bit in (2..DIGIT_BITS).rev() {
                let half = 1usize << bit;
                let (low, high) = sums[..2 * half].split_at_mut(half);
                let h0 = load(high.get_unchecked(0));
                let h1 = load(high.get_unchecked(1));
                let mut acc = _mm512_xor_si512(h0, h1);
                let l1 = load(low.get_unchecked(1));
                store(low.get_unchecked_mut(1), _mm512_xor_si512(l1, h1));
                let mut idx = 2;
                while idx < half {
                    let hi_a = load(high.get_unchecked(idx));
                    let hi_b = load(high.get_unchecked(idx + 1));
                    acc = xor3(acc, hi_a, hi_b);
                    let lo_a = load(low.get_unchecked(idx));
                    let lo_b = load(low.get_unchecked(idx + 1));
                    store(low.get_unchecked_mut(idx), _mm512_xor_si512(lo_a, hi_a));
                    store(low.get_unchecked_mut(idx + 1), _mm512_xor_si512(lo_b, hi_b));
                    idx += 2;
                }
                store(row_group.get_unchecked_mut(bit), acc);
            }
            let s1 = load(sums.get_unchecked(1));
            let s2 = load(sums.get_unchecked(2));
            let s3 = load(sums.get_unchecked(3));
            store(row_group.get_unchecked_mut(1), _mm512_xor_si512(s2, s3));
            store(row_group.get_unchecked_mut(0), _mm512_xor_si512(s1, s3));
        }
    }
}

pub(super) fn kernel(level: Level) -> AddRowsChunk {
    assert!(level.supported(), "level {} on this CPU", level.name());
    match level {
        Level::Portable => unreachable!("the portable pass uses the layer directly"),
        Level::Pclmul => pclmul,
        Level::Avx2 => avx2,
        Level::Avx512 => avx512,
    }
}

#[cfg(test)]
mod tests {
    use super::super::CHUNKS;
    use super::*;
    use crate::keccak::BITS;
    use crate::primitives::field::F;
    use crate::primitives::test_rng::Rng;

    #[allow(
        clippy::large_stack_arrays,
        reason = "Fixed-size product scratch as in the pass."
    )]
    fn agrees(add: AddRowsChunk) -> bool {
        let mut rng = Rng::new(7762);
        let mut payloads = vec![[ProductChunk::ZERO; PAYLOADS]; CHUNKS];
        let mut fast = vec![[ProductChunk::ZERO; FIELD_BITS]; CHUNKS];
        let mut slow = fast.clone();
        let mut scratch = [ProductChunk([u64::MAX; 8]); 1 << DIGIT_BITS];
        let mut reference = scratch;
        let mut edge = vec![F::ZERO; BITS];
        let mut start = 0;
        for len in 1..=11 {
            let digit = u64::try_from(len).unwrap() * 0x0101_0101_0101_0101;
            edge[start..start + len].fill(F::new(digit, digit));
            start += len;
        }
        for weights in [
            rng.ext_vec(BITS),
            vec![F::new(u64::MAX, u64::MAX); BITS],
            edge,
            vec![F::ZERO; BITS],
        ] {
            let groups = Groups::new(&weights);
            for chunk in payloads.iter_mut().flatten() {
                *chunk = ProductChunk(std::array::from_fn(|_| rng.next_u64()));
            }
            for ((chunk, out_slow), out_fast) in payloads.iter().zip(&mut slow).zip(&mut fast) {
                groups.add_rows_portable(chunk, out_slow, &mut reference);
                // SAFETY: kernel checked support, or add is the feature-free control below.
                unsafe { add(&groups, chunk, out_fast, &mut scratch) };
            }
            if fast
                .iter()
                .flatten()
                .zip(slow.iter().flatten())
                .any(|(a, b)| a.0 != b.0)
                || scratch.iter().zip(&reference).any(|(a, b)| a.0 != b.0)
            {
                return false;
            }
        }
        true
    }

    #[test]
    fn digit_rows_match_at_every_supported_level_and_a_flip_fails() {
        fn wrong(
            groups: &Groups,
            payloads: &[ProductChunk; PAYLOADS],
            rows: &mut [ProductChunk; FIELD_BITS],
            sums: &mut [ProductChunk; 1 << DIGIT_BITS],
        ) {
            groups.add_rows_portable(payloads, rows, sums);
            rows[0].0[0] ^= 1;
        }
        assert!(!agrees(wrong));
        let mut checked = 0;
        for level in Level::ALL.into_iter().skip(1) {
            if !level.supported() {
                continue;
            }
            assert!(agrees(kernel(level)), "{}", level.name());
            checked += 1;
        }
        crate::kernels::x86_rt::check_level_count(checked, 3);
    }
}
