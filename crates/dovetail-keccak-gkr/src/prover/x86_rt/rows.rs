// SPDX-License-Identifier: MIT OR Apache-2.0
//! Product's digit buckets and XOR folds, compiled for the features of the block's level.
//!
//! The loop of `Groups::add_rows_portable` is written here a second time so that no file another
//! build compiles changes: each copy below is that loop over the chunks of one block, compiled
//! for one level's features, so the compiler may fold the eight words of a chunk in one or two
//! registers. The sums, their order and the scratch are those of the portable loop.

use super::{Groups, ProductChunk, DIGIT_BITS, FIELD_BITS, PAYLOADS};
use crate::kernels::x86_rt::Level;

type AddRows = unsafe fn(
    &Groups,
    &[[ProductChunk; PAYLOADS]],
    &mut [[ProductChunk; FIELD_BITS]],
    &mut [ProductChunk; 1 << DIGIT_BITS],
);

macro_rules! rows {
    ($name:ident, $features:literal) => {
        #[target_feature(enable = $features)]
        unsafe fn $name(
            groups: &Groups,
            chunks: &[[ProductChunk; PAYLOADS]],
            output: &mut [[ProductChunk; FIELD_BITS]],
            sums: &mut [ProductChunk; 1 << DIGIT_BITS],
        ) {
            for (payloads, rows) in chunks.iter().zip(output.iter_mut()) {
                for (row_group, buckets) in rows
                    .as_chunks_mut::<DIGIT_BITS>()
                    .0
                    .iter_mut()
                    .zip(&groups.digits)
                {
                    for &v in &buckets.len0 {
                        sums[usize::from(v)] = ProductChunk::ZERO;
                    }
                    for &(v, p0) in &buckets.len1 {
                        sums[usize::from(v)] = payloads[usize::from(p0)];
                    }
                    for &(v, [p0, p1]) in &buckets.len2 {
                        sums[usize::from(v)] =
                            payloads[usize::from(p0)].xor(payloads[usize::from(p1)]);
                    }
                    for &(v, [p0, p1, p2]) in &buckets.len3 {
                        sums[usize::from(v)] = payloads[usize::from(p0)]
                            .xor(payloads[usize::from(p1)])
                            .xor(payloads[usize::from(p2)]);
                    }
                    for &(v, [p0, p1, p2, p3]) in &buckets.len4 {
                        let t0 = payloads[usize::from(p0)].xor(payloads[usize::from(p1)]);
                        let t1 = payloads[usize::from(p2)].xor(payloads[usize::from(p3)]);
                        sums[usize::from(v)] = t0.xor(t1);
                    }
                    for &(v, [p0, p1, p2, p3, p4]) in &buckets.len5 {
                        let t0 = payloads[usize::from(p0)]
                            .xor(payloads[usize::from(p1)])
                            .xor(payloads[usize::from(p2)].xor(payloads[usize::from(p3)]));
                        sums[usize::from(v)] = t0.xor(payloads[usize::from(p4)]);
                    }
                    for &(v, [p0, p1, p2, p3, p4, p5]) in &buckets.len6 {
                        let t0 = payloads[usize::from(p0)]
                            .xor(payloads[usize::from(p1)])
                            .xor(payloads[usize::from(p2)].xor(payloads[usize::from(p3)]));
                        let t1 = payloads[usize::from(p4)].xor(payloads[usize::from(p5)]);
                        sums[usize::from(v)] = t0.xor(t1);
                    }
                    for &(v, [p0, p1, p2, p3, p4, p5, p6]) in &buckets.len7 {
                        let t0 = payloads[usize::from(p0)]
                            .xor(payloads[usize::from(p1)])
                            .xor(payloads[usize::from(p2)].xor(payloads[usize::from(p3)]));
                        let t1 = payloads[usize::from(p4)]
                            .xor(payloads[usize::from(p5)])
                            .xor(payloads[usize::from(p6)]);
                        sums[usize::from(v)] = t0.xor(t1);
                    }
                    for &(v, [p0, p1, p2, p3, p4, p5, p6, p7]) in &buckets.len8 {
                        let t0 = payloads[usize::from(p0)]
                            .xor(payloads[usize::from(p1)])
                            .xor(payloads[usize::from(p2)].xor(payloads[usize::from(p3)]));
                        let t1 = payloads[usize::from(p4)]
                            .xor(payloads[usize::from(p5)])
                            .xor(payloads[usize::from(p6)].xor(payloads[usize::from(p7)]));
                        sums[usize::from(v)] = t0.xor(t1);
                    }
                    for &(v, [p0, p1, p2, p3, p4, p5, p6, p7, p8]) in &buckets.len9 {
                        let t0 = payloads[usize::from(p0)]
                            .xor(payloads[usize::from(p1)])
                            .xor(payloads[usize::from(p2)].xor(payloads[usize::from(p3)]));
                        let t1 = payloads[usize::from(p4)]
                            .xor(payloads[usize::from(p5)])
                            .xor(payloads[usize::from(p6)].xor(payloads[usize::from(p7)]));
                        sums[usize::from(v)] = t0.xor(t1).xor(payloads[usize::from(p8)]);
                    }
                    for &(v, p) in &buckets.extra {
                        sums[usize::from(v)] = sums[usize::from(v)].xor(payloads[usize::from(p)]);
                    }
                    // Fold bits 7..=2 skipping `sums[0]`, then fuse bits 1 and 0 without writing `sums[1]`.
                    for bit in (2..DIGIT_BITS).rev() {
                        let half = 1usize << bit;
                        let (low, high) = sums[..2 * half].split_at_mut(half);
                        let mut acc = high[0].xor(high[1]);
                        low[1] = low[1].xor(high[1]);
                        let mut idx = 2;
                        while idx < half {
                            let hi_a = high[idx];
                            let hi_b = high[idx + 1];
                            acc = acc.xor(hi_a.xor(hi_b));
                            low[idx] = low[idx].xor(hi_a);
                            low[idx + 1] = low[idx + 1].xor(hi_b);
                            idx += 2;
                        }
                        row_group[bit] = acc;
                    }
                    let (s1, s2, s3) = (sums[1], sums[2], sums[3]);
                    row_group[1] = s2.xor(s3);
                    row_group[0] = s1.xor(s3);
                }
            }
        }
    };
}

rows!(pclmul, "pclmulqdq");
rows!(avx2, "avx2,pclmulqdq");
rows!(avx512, "avx512f,avx512bw,vpclmulqdq,gfni,pclmulqdq");

pub(super) fn kernel(level: Level) -> AddRows {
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
    fn agrees(add: AddRows) -> bool {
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
            for (chunk, output) in payloads.iter().zip(&mut slow) {
                groups.add_rows_portable(chunk, output, &mut reference);
            }
            // SAFETY: kernel checked support, or add is the feature-free control below.
            unsafe { add(&groups, &payloads, &mut fast, &mut scratch) };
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
            payloads: &[[ProductChunk; PAYLOADS]],
            output: &mut [[ProductChunk; FIELD_BITS]],
            sums: &mut [ProductChunk; 1 << DIGIT_BITS],
        ) {
            for (chunk, rows) in payloads.iter().zip(output.iter_mut()) {
                groups.add_rows_portable(chunk, rows, sums);
            }
            output[CHUNKS - 1][FIELD_BITS - 1].0[7] ^= 1;
        }
        assert!(!agrees(wrong));
        let mut checked = 0;
        for level in Level::ALL.into_iter().skip(1) {
            if !level.supported() {
                eprintln!("unsupported row level {}", level.name());
                continue;
            }
            assert!(agrees(kernel(level)), "{}", level.name());
            checked += 1;
        }
        eprintln!("product rows: {checked} levels checked");
        crate::kernels::x86_rt::check_level_count(checked, 3);
    }
}
