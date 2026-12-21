#[cfg(aarch64_neon_le)]
use super::aarch64_rows;
use super::{DigitBuckets, ProductChunk, DIGIT_BITS, F, FIELD_BITS, PAYLOADS};

/// The positions grouped by each byte digit of their weight, using exact-population buckets.
pub(super) struct Groups {
    pub(super) digits: Vec<DigitBuckets>,
}

impl Groups {
    pub(super) fn new(weights: &[F]) -> Self {
        Self {
            digits: DigitBuckets::build_all(weights),
        }
    }

    /// `sum over positions of weight[j] (x) payloads[j]` into `rows`: row `DIGIT_BITS * d + i`
    /// sums the payloads whose weight has that bit set. No row reads `sums[0]`.
    pub(super) fn add_rows(
        &self,
        payloads: &[ProductChunk; PAYLOADS],
        rows: &mut [ProductChunk; FIELD_BITS],
        sums: &mut [ProductChunk; 1 << DIGIT_BITS],
    ) {
        #[cfg(aarch64_neon_le)]
        {
            if std::arch::is_aarch64_feature_detected!("sha3") {
                // SAFETY: `sha3` feature was verified above; `DigitBuckets::build_all` only
                // records chunk indices `p < BITS` and `v in 1..=255`.
                unsafe {
                    aarch64_rows::add_rows_sha3(&self.digits, payloads, rows, sums);
                }
            } else {
                // SAFETY: the target enables NEON; `DigitBuckets::build_all` only records
                // chunk indices `p < BITS` and `v in 1..=255`.
                unsafe {
                    aarch64_rows::add_rows_neon(&self.digits, payloads, rows, sums);
                }
            }
        }
        #[cfg(not(aarch64_neon_le))]
        self.add_rows_portable(payloads, rows, sums);
    }

    #[cfg(any(test, not(aarch64_neon_le)))]
    pub(super) fn add_rows_portable(
        &self,
        payloads: &[ProductChunk; PAYLOADS],
        rows: &mut [ProductChunk; FIELD_BITS],
        sums: &mut [ProductChunk; 1 << DIGIT_BITS],
    ) {
        for (row_group, buckets) in rows
            .as_chunks_mut::<DIGIT_BITS>()
            .0
            .iter_mut()
            .zip(&self.digits)
        {
            for &v in &buckets.len0 {
                sums[usize::from(v)] = ProductChunk::ZERO;
            }
            for &(v, p0) in &buckets.len1 {
                sums[usize::from(v)] = payloads[usize::from(p0)];
            }
            for &(v, [p0, p1]) in &buckets.len2 {
                sums[usize::from(v)] = payloads[usize::from(p0)].xor(payloads[usize::from(p1)]);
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
