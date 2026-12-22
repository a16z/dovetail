//! Integer coefficients and packed row counts for the binary-to-prime lift.

use dovetail_proof::{
    binary_to_prime_lift::{
        equality_table, BridgeError, Shape, COEFFICIENTS, INNER_TERMS, LIFT_TERMS,
    },
    field::{Ext2, Fp, Gf128},
};
use jolt_field::{One, Ring as _};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(test)]
mod tests;

// Visit the exponents of the nonzero coefficients of the lift.
fn for_each_term(entry: Gf128, mut visit: impl FnMut(usize)) {
    for (half, mut limb) in entry.limbs().into_iter().enumerate() {
        while limb != 0 {
            visit(64 * half + limb.trailing_zeros() as usize);
            limb &= limb - 1;
        }
    }
}

// Mask `k` selects the first-chunk values whose lift has the term `X^k`.
fn column_masks(table: &[Gf128], row_words: usize) -> Vec<u64> {
    let mut masks = vec![0_u64; LIFT_TERMS * row_words];
    for (index, &entry) in table.iter().enumerate() {
        let (word, bit) = (index / 64, 1_u64 << (index % 64));
        for_each_term(entry, |term| masks[term * row_words + word] |= bit);
    }
    masks
}

// Count `k` is the number of one bits of the row whose lift has `X^k`.
#[cfg(any(test, not(target_arch = "aarch64")))]
fn row_counts_portable(row: &[u64], masks: &[u64], counts: &mut [u32]) {
    for (count, mask) in counts.iter_mut().zip(masks.chunks_exact(row.len())) {
        let mut ones = 0;
        for (&bits, &selected) in row.iter().zip(mask) {
            ones += (bits & selected).count_ones();
        }
        *count = ones;
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64_counts {
    use super::LIFT_TERMS;
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;

    // Sixteen-byte vectors accumulated per byte lane before horizontal reduction:
    // at most 31 * 8 = 248 <= u8::MAX.
    const BYTE_ACC_LIMIT: usize = 31;
    // Pairs of 64-bit words packed into one stack strip (4 KiB per row).
    const STRIP_BLOCKS: usize = 256;

    #[inline]
    fn pack_pairs(words: &[u64], dst: &mut [[u8; 16]]) {
        for (pair, block) in words.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
            let lo = pair[0].to_le_bytes();
            let hi = pair[1].to_le_bytes();
            block[..8].copy_from_slice(&lo);
            block[8..].copy_from_slice(&hi);
        }
    }

    #[inline]
    fn hsum16(acc: [u8; 16]) -> u32 {
        let mut sum = 0_u32;
        for byte in acc {
            sum += u32::from(byte);
        }
        sum
    }

    // Two rows against four masks over 16-byte blocks: each 16-byte block lowers
    // to NEON `and.16b + cnt.16b + add.16b` with deferred horizontal reduction.
    #[inline]
    fn tile_2x4(rows: [&[[u8; 16]]; 2], masks: [&[[u8; 16]]; 4]) -> [[u32; 4]; 2] {
        let n = rows[0]
            .len()
            .min(rows[1].len())
            .min(masks[0].len())
            .min(masks[1].len())
            .min(masks[2].len())
            .min(masks[3].len());
        let r0 = &rows[0][..n];
        let r1 = &rows[1][..n];
        let m0 = &masks[0][..n];
        let m1 = &masks[1][..n];
        let m2 = &masks[2][..n];
        let m3 = &masks[3][..n];
        let mut totals = [[0_u32; 4]; 2];
        let mut start = 0;
        while start < n {
            let end = (start + BYTE_ACC_LIMIT).min(n);
            let mut a00 = [0_u8; 16];
            let mut a01 = [0_u8; 16];
            let mut a02 = [0_u8; 16];
            let mut a03 = [0_u8; 16];
            let mut a10 = [0_u8; 16];
            let mut a11 = [0_u8; 16];
            let mut a12 = [0_u8; 16];
            let mut a13 = [0_u8; 16];
            for k in start..end {
                let x0 = r0[k];
                let x1 = r1[k];
                let v0 = m0[k];
                let v1 = m1[k];
                let v2 = m2[k];
                let v3 = m3[k];
                for lane in 0..16 {
                    a00[lane] = a00[lane].wrapping_add((x0[lane] & v0[lane]).count_ones() as u8);
                    a01[lane] = a01[lane].wrapping_add((x0[lane] & v1[lane]).count_ones() as u8);
                    a02[lane] = a02[lane].wrapping_add((x0[lane] & v2[lane]).count_ones() as u8);
                    a03[lane] = a03[lane].wrapping_add((x0[lane] & v3[lane]).count_ones() as u8);
                    a10[lane] = a10[lane].wrapping_add((x1[lane] & v0[lane]).count_ones() as u8);
                    a11[lane] = a11[lane].wrapping_add((x1[lane] & v1[lane]).count_ones() as u8);
                    a12[lane] = a12[lane].wrapping_add((x1[lane] & v2[lane]).count_ones() as u8);
                    a13[lane] = a13[lane].wrapping_add((x1[lane] & v3[lane]).count_ones() as u8);
                }
            }
            start = end;
            totals[0][0] += hsum16(a00);
            totals[0][1] += hsum16(a01);
            totals[0][2] += hsum16(a02);
            totals[0][3] += hsum16(a03);
            totals[1][0] += hsum16(a10);
            totals[1][1] += hsum16(a11);
            totals[1][2] += hsum16(a12);
            totals[1][3] += hsum16(a13);
        }
        totals
    }

    #[inline]
    fn tile_1x4(row: &[[u8; 16]], masks: [&[[u8; 16]]; 4]) -> [u32; 4] {
        let n = row
            .len()
            .min(masks[0].len())
            .min(masks[1].len())
            .min(masks[2].len())
            .min(masks[3].len());
        let r = &row[..n];
        let m0 = &masks[0][..n];
        let m1 = &masks[1][..n];
        let m2 = &masks[2][..n];
        let m3 = &masks[3][..n];
        let mut totals = [0_u32; 4];
        let mut start = 0;
        while start < n {
            let end = (start + BYTE_ACC_LIMIT).min(n);
            let mut a0 = [0_u8; 16];
            let mut a1 = [0_u8; 16];
            let mut a2 = [0_u8; 16];
            let mut a3 = [0_u8; 16];
            for k in start..end {
                let x = r[k];
                let v0 = m0[k];
                let v1 = m1[k];
                let v2 = m2[k];
                let v3 = m3[k];
                for lane in 0..16 {
                    a0[lane] = a0[lane].wrapping_add((x[lane] & v0[lane]).count_ones() as u8);
                    a1[lane] = a1[lane].wrapping_add((x[lane] & v1[lane]).count_ones() as u8);
                    a2[lane] = a2[lane].wrapping_add((x[lane] & v2[lane]).count_ones() as u8);
                    a3[lane] = a3[lane].wrapping_add((x[lane] & v3[lane]).count_ones() as u8);
                }
            }
            start = end;
            totals[0] += hsum16(a0);
            totals[1] += hsum16(a1);
            totals[2] += hsum16(a2);
            totals[3] += hsum16(a3);
        }
        totals
    }

    #[inline]
    fn tile_1x1(row: &[[u8; 16]], mask: &[[u8; 16]]) -> u32 {
        let n = row.len().min(mask.len());
        let r = &row[..n];
        let m = &mask[..n];
        let mut total = 0_u32;
        let mut start = 0;
        while start < n {
            let end = (start + BYTE_ACC_LIMIT).min(n);
            let mut acc = [0_u8; 16];
            for k in start..end {
                let x = r[k];
                let v = m[k];
                for lane in 0..16 {
                    acc[lane] = acc[lane].wrapping_add((x[lane] & v[lane]).count_ones() as u8);
                }
            }
            start = end;
            total += hsum16(acc);
        }
        total
    }

    struct PackedMasks {
        blocks: Vec<[u8; 16]>,
        tail: Vec<u64>,
        pairs: usize,
        num_masks: usize,
        has_tail: bool,
    }

    impl PackedMasks {
        fn new(masks: &[u64], row_words: usize, num_masks: usize) -> Self {
            let pairs = row_words / 2;
            let has_tail = row_words % 2 == 1;
            let mut blocks = vec![[0_u8; 16]; num_masks * pairs];
            let mut tail = if has_tail {
                Vec::with_capacity(num_masks)
            } else {
                Vec::new()
            };
            for (mask_idx, mask) in masks.chunks_exact(row_words).take(num_masks).enumerate() {
                if pairs > 0 {
                    pack_pairs(
                        &mask[..2 * pairs],
                        &mut blocks[mask_idx * pairs..(mask_idx + 1) * pairs],
                    );
                }
                if has_tail {
                    tail.push(mask[row_words - 1]);
                }
            }
            Self {
                blocks,
                tail,
                pairs,
                num_masks,
                has_tail,
            }
        }

        fn mask_slice(&self, mask_idx: usize, block_off: usize, len: usize) -> &[[u8; 16]] {
            let base = mask_idx * self.pairs + block_off;
            &self.blocks[base..base + len]
        }

        fn fill_pair(&self, row0: &[u64], row1: &[u64], out0: &mut [u32], out1: &mut [u32]) {
            out0.fill(0);
            out1.fill(0);
            let mut r0_buf = [[0_u8; 16]; STRIP_BLOCKS];
            let mut r1_buf = [[0_u8; 16]; STRIP_BLOCKS];
            let mut block_off = 0;
            while block_off < self.pairs {
                let len = (self.pairs - block_off).min(STRIP_BLOCKS);
                let word_off = 2 * block_off;
                pack_pairs(&row0[word_off..word_off + 2 * len], &mut r0_buf[..len]);
                pack_pairs(&row1[word_off..word_off + 2 * len], &mut r1_buf[..len]);
                let pair_blocks = [&r0_buf[..len], &r1_buf[..len]];
                let mut mask_idx = 0;
                while mask_idx + 4 <= self.num_masks {
                    let masks = [
                        self.mask_slice(mask_idx, block_off, len),
                        self.mask_slice(mask_idx + 1, block_off, len),
                        self.mask_slice(mask_idx + 2, block_off, len),
                        self.mask_slice(mask_idx + 3, block_off, len),
                    ];
                    let sums = tile_2x4(pair_blocks, masks);
                    for j in 0..4 {
                        out0[mask_idx + j] += sums[0][j];
                        out1[mask_idx + j] += sums[1][j];
                    }
                    mask_idx += 4;
                }
                while mask_idx < self.num_masks {
                    let mask = self.mask_slice(mask_idx, block_off, len);
                    out0[mask_idx] += tile_1x1(pair_blocks[0], mask);
                    out1[mask_idx] += tile_1x1(pair_blocks[1], mask);
                    mask_idx += 1;
                }
                block_off += len;
            }
            if self.has_tail {
                let w0 = row0[2 * self.pairs];
                let w1 = row1[2 * self.pairs];
                for ((c0, c1), &tm) in out0.iter_mut().zip(out1.iter_mut()).zip(&self.tail) {
                    *c0 += (w0 & tm).count_ones();
                    *c1 += (w1 & tm).count_ones();
                }
            }
        }

        fn fill_single(&self, row: &[u64], out: &mut [u32]) {
            out.fill(0);
            let mut r_buf = [[0_u8; 16]; STRIP_BLOCKS];
            let mut block_off = 0;
            while block_off < self.pairs {
                let len = (self.pairs - block_off).min(STRIP_BLOCKS);
                let word_off = 2 * block_off;
                pack_pairs(&row[word_off..word_off + 2 * len], &mut r_buf[..len]);
                let row_slice = &r_buf[..len];
                let mut mask_idx = 0;
                while mask_idx + 4 <= self.num_masks {
                    let masks = [
                        self.mask_slice(mask_idx, block_off, len),
                        self.mask_slice(mask_idx + 1, block_off, len),
                        self.mask_slice(mask_idx + 2, block_off, len),
                        self.mask_slice(mask_idx + 3, block_off, len),
                    ];
                    let sums = tile_1x4(row_slice, masks);
                    for j in 0..4 {
                        out[mask_idx + j] += sums[j];
                    }
                    mask_idx += 4;
                }
                while mask_idx < self.num_masks {
                    out[mask_idx] += tile_1x1(row_slice, self.mask_slice(mask_idx, block_off, len));
                    mask_idx += 1;
                }
                block_off += len;
            }
            if self.has_tail {
                let w = row[2 * self.pairs];
                for (c, &tm) in out.iter_mut().zip(&self.tail) {
                    *c += (w & tm).count_ones();
                }
            }
        }
    }

    pub(super) fn fill_rows(bits: &[u64], row_words: usize, masks: &[u64], counts: &mut [u32]) {
        #[cfg(all(target_os = "macos", target_endian = "little"))]
        if dovetail_keccak_gkr::sme2_counts::try_fill_rows_128(bits, row_words, masks, counts) {
            return;
        }
        fill_rows_with_stride(bits, row_words, masks, counts, LIFT_TERMS);
    }

    pub(super) fn fill_rows_with_stride(
        bits: &[u64],
        row_words: usize,
        masks: &[u64],
        counts: &mut [u32],
        num_masks: usize,
    ) {
        if bits.is_empty() || row_words == 0 || num_masks == 0 {
            counts.fill(0);
            return;
        }
        let num_rows = bits.len() / row_words;
        let even_rows = num_rows & !1;
        let packed = PackedMasks::new(masks, row_words, num_masks);
        let (even_counts, rem_counts) = counts.split_at_mut(even_rows * num_masks);
        let (even_bits, rem_bits) = bits.split_at(even_rows * row_words);
        let fill_pair = |(out_pair, row_pair): (&mut [u32], &[u64])| {
            let (out0, out1) = out_pair.split_at_mut(num_masks);
            let (row0, row1) = row_pair.split_at(row_words);
            packed.fill_pair(row0, row1, out0, out1);
        };
        #[cfg(feature = "parallel")]
        even_counts
            .par_chunks_exact_mut(2 * num_masks)
            .zip(even_bits.par_chunks_exact(2 * row_words))
            .for_each(fill_pair);
        #[cfg(not(feature = "parallel"))]
        even_counts
            .chunks_exact_mut(2 * num_masks)
            .zip(even_bits.chunks_exact(2 * row_words))
            .for_each(fill_pair);
        if even_rows < num_rows {
            packed.fill_single(&rem_bits[..row_words], &mut rem_counts[..num_masks]);
        }
    }
}
#[cfg(not(target_arch = "x86_64"))]
fn fill_row_counts(bits: &[u64], row_words: usize, masks: &[u64], counts: &mut [u32]) {
    #[cfg(target_arch = "aarch64")]
    aarch64_counts::fill_rows(bits, row_words, masks, counts);
    #[cfg(not(target_arch = "aarch64"))]
    {
        let fill = |(counts, row): (&mut [u32], &[u64])| row_counts_portable(row, masks, counts);
        #[cfg(feature = "parallel")]
        counts
            .par_chunks_exact_mut(LIFT_TERMS)
            .zip(bits.par_chunks_exact(row_words))
            .for_each(fill);
        #[cfg(not(feature = "parallel"))]
        counts
            .chunks_exact_mut(LIFT_TERMS)
            .zip(bits.chunks_exact(row_words))
            .for_each(fill);
    }
}

// A packed input can fit the host even when its expanded row counts do
// not. Check both the element count and the byte size before allocation.
fn count_entries(rows: usize) -> Result<usize, BridgeError> {
    let entries = rows.checked_mul(LIFT_TERMS).ok_or(BridgeError::Shape)?;
    core::alloc::Layout::array::<u32>(entries).map_err(|_| BridgeError::Shape)?;
    Ok(entries)
}

/// The prover row's tables for one binary point.
pub struct ProverTables {
    shape: Shape,
    masks: Vec<u64>,
    second: Vec<Gf128>,
    third: Vec<Gf128>,
}

impl ProverTables {
    /// Build the first chunk's column masks and the other chunks' factors.
    pub fn new(shape: Shape, point: &[Gf128]) -> Result<Self, BridgeError> {
        if point.len() != shape.variables() {
            return Err(BridgeError::Shape);
        }
        let (first, rest) = point.split_at(shape.first());
        let (second, third) = rest.split_at(shape.second());
        Ok(Self {
            shape,
            masks: column_masks(&equality_table(first), shape.row_words()),
            second: equality_table(second),
            third: equality_table(third),
        })
    }

    /// The counts of every row of a packed table: a row is the cube points
    /// with one value of the second and third chunks.
    pub fn row_counts(&self, bits: &[u64]) -> Result<RowCounts, BridgeError> {
        if bits.len() != self.shape.words() {
            return Err(BridgeError::Shape);
        }
        let row_words = self.shape.row_words();
        let mut counts = vec![0_u32; count_entries(bits.len() / row_words)?];
        fill_row_counts(bits, row_words, &self.masks, &mut counts);
        Ok(RowCounts { counts })
    }

    /// The integer coefficients of the true polynomial for a packed table.
    ///
    /// Every sum is an exact integer; see [`Shape::new`] for the bounds.
    pub fn coefficients(&self, bits: &[u64]) -> Result<Vec<u64>, BridgeError> {
        self.coefficients_of(&self.row_counts(bits)?)
    }

    /// The integer coefficients of the true polynomial of the table whose
    /// rows have the counts `rows`, as [`Self::row_counts`] returns them.
    pub fn coefficients_of(&self, rows: &RowCounts) -> Result<Vec<u64>, BridgeError> {
        let row_count = self
            .second
            .len()
            .checked_mul(self.third.len())
            .ok_or(BridgeError::Shape)?;
        if rows.counts.len() != count_entries(row_count)? {
            return Err(BridgeError::Shape);
        }
        let counts = rows.counts.as_slice();
        let zero = || vec![0_u64; COEFFICIENTS];
        #[cfg(feature = "parallel")]
        let total = (0..self.second.len())
            .into_par_iter()
            .fold(zero, |mut total, second| {
                self.add_second_chunk_value(counts, second, &mut total);
                total
            })
            .reduce(zero, |mut left, right| {
                for (sum, value) in left.iter_mut().zip(right) {
                    *sum += value;
                }
                left
            });
        #[cfg(not(feature = "parallel"))]
        let total = {
            let mut total = zero();
            for second in 0..self.second.len() {
                self.add_second_chunk_value(counts, second, &mut total);
            }
            total
        };
        Ok(total)
    }

    // Add the terms of all cube points with one second-chunk value, from the
    // counts of their rows. A lift is a 0/1 polynomial, so a product by it
    // is a sum of shifted copies.
    fn add_second_chunk_value(&self, counts: &[u32], second: usize, total: &mut [u64]) {
        let mut inner = [0_u32; INNER_TERMS];
        for (third, &factor) in self.third.iter().enumerate() {
            let row = (third << self.shape.second()) | second;
            let counts = &counts[row * LIFT_TERMS..(row + 1) * LIFT_TERMS];
            for_each_term(factor, |shift| {
                for (sum, &count) in inner[shift..shift + LIFT_TERMS].iter_mut().zip(counts) {
                    *sum += count;
                }
            });
        }
        for_each_term(self.second[second], |shift| {
            for (sum, &value) in total[shift..shift + INNER_TERMS].iter_mut().zip(&inner) {
                *sum += u64::from(value);
            }
        });
    }
}

/// The counts of the rows of one packed table under the column masks of one
/// binary point. Row `j` holds the cube points `x` with `x >> first == j`,
/// the order of [`dovetail_proof::binary_to_prime_lift::Weight::upper`].
/// Its count `k` is the number of one bits of the row whose first-chunk
/// factor has the term `X^k` in its lift.
/// A row has at most `2^first` bits, so a count fits 32 bits for every shape
/// that [`Shape::new`] admits.
pub struct RowCounts {
    // Count `k` of row `j` at `j * LIFT_TERMS + k`.
    counts: Vec<u32>,
}

impl RowCounts {
    /// For every row, `sum_k count_k xi^k`: the sum, over the one bits of the
    /// row, of the first-chunk factor of the weight at `xi`
    /// ([`dovetail_proof::binary_to_prime_lift::Weight::first`]),
    /// since that factor is the lift of the bit's first-chunk value
    /// evaluated at `xi`.
    ///
    /// A canonical coordinate of a power is below `2^64` and a count below
    /// `2^32`, so the 128 products of a row stay below `2^103` together and
    /// each coordinate is reduced once.
    #[must_use]
    pub fn lifted(&self, xi: Ext2) -> Vec<Ext2> {
        let mut powers = [[0_u64; 2]; LIFT_TERMS];
        let mut power = Ext2::one();
        for limbs in &mut powers {
            *limbs = [power.c0().to_canonical_u64(), power.c1().to_canonical_u64()];
            power *= xi;
        }
        let lift = |counts: &[u32; LIFT_TERMS]| {
            let mut sums = [0_u128; 2];
            for (&count, limbs) in counts.iter().zip(&powers) {
                sums[0] += u128::from(limbs[0]) * u128::from(count);
                sums[1] += u128::from(limbs[1]) * u128::from(count);
            }
            Ext2::new(Fp::from_u128(sums[0]), Fp::from_u128(sums[1]))
        };
        let (rows, _) = self.counts.as_chunks::<LIFT_TERMS>();
        #[cfg(feature = "parallel")]
        let rows = rows.par_iter();
        #[cfg(not(feature = "parallel"))]
        let rows = rows.iter();
        rows.map(lift).collect()
    }
}

impl ProverTables {
    /// Compute the integer coefficients of the true polynomial for a packed
    /// table whose trailing slices above `live_bits.len()` are zero, avoiding
    /// a padded full-cube copy.
    pub fn coefficients_live_prefix(&self, live_bits: &[u64]) -> Result<Vec<u64>, BridgeError> {
        let total_words = self.shape.words();
        let row_words = self.shape.row_words();
        if live_bits.len() > total_words || !live_bits.len().is_multiple_of(row_words) {
            return Err(BridgeError::Shape);
        }
        let total_rows = total_words / row_words;
        let live_rows = live_bits.len() / row_words;
        let mut counts = vec![0_u32; count_entries(total_rows)?];
        fill_row_counts(
            live_bits,
            row_words,
            &self.masks,
            &mut counts[..LIFT_TERMS * live_rows],
        );
        self.coefficients_of(&RowCounts { counts })
    }
}

// The row counts on x86_64 choose the best supported runtime SIMD kernel (including under
// compile-time `+avx2`/`+avx512` builds so native builds never fall back to scalar).
#[cfg(target_arch = "x86_64")]
mod x86_counts;
#[cfg(target_arch = "x86_64")]
use x86_counts::fill_rows as fill_row_counts;

#[cfg(all(test, target_arch = "aarch64"))]
mod aarch64_kernel_tests {
    use super::*;

    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (*state ^ (*state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn portable_fill(bits: &[u64], row_words: usize, masks: &[u64], num_masks: usize) -> Vec<u32> {
        if bits.is_empty() || row_words == 0 || num_masks == 0 {
            return vec![0_u32; (bits.len().checked_div(row_words).unwrap_or(0)) * num_masks];
        }
        let num_rows = bits.len() / row_words;
        let mut out = vec![0_u32; num_rows * num_masks];
        for (counts, row) in out
            .chunks_exact_mut(num_masks)
            .zip(bits.chunks_exact(row_words))
        {
            row_counts_portable(row, masks, counts);
        }
        out
    }

    #[test]
    fn aarch64_row_counts_matches_portable_on_random_and_edge_inputs() {
        let mut state = 0x51a7_3c91_d4b2_0e6f_u64;
        // Edge and multi-chunk / multi-strip widths.
        let widths = [
            0, 1, 2, 3, 5, 7, 31, 32, 33, 62, 63, 64, 65, 128, 256, 257, 512, 513,
        ];
        let row_counts_list = [0, 1, 2, 3, 5];
        let mask_counts = [0, 1, 2, 3, 4, 5, 7, LIFT_TERMS];

        for &row_words in &widths {
            for &num_rows in &row_counts_list {
                for &num_masks in &mask_counts {
                    if row_words > 128 && num_masks < LIFT_TERMS && num_masks != 5 {
                        continue;
                    }
                    let patterns: [(&str, Vec<u64>, Vec<u64>); 4] = [
                        (
                            "all_zeros",
                            vec![0_u64; num_rows * row_words],
                            vec![u64::MAX; num_masks * row_words],
                        ),
                        (
                            "all_ones",
                            vec![u64::MAX; num_rows * row_words],
                            vec![u64::MAX; num_masks * row_words],
                        ),
                        (
                            "alternating",
                            (0..num_rows * row_words)
                                .map(|i| {
                                    if i % 2 == 0 {
                                        0x5555_5555_5555_5555
                                    } else {
                                        0xaaaa_aaaa_aaaa_aaaa
                                    }
                                })
                                .collect(),
                            (0..num_masks * row_words)
                                .map(|i| {
                                    if i % 3 == 0 {
                                        u64::MAX
                                    } else {
                                        0x0f0f_0f0f_0f0f_0f0f
                                    }
                                })
                                .collect(),
                        ),
                        (
                            "random",
                            (0..num_rows * row_words)
                                .map(|_| next_u64(&mut state))
                                .collect(),
                            (0..num_masks * row_words)
                                .map(|_| next_u64(&mut state))
                                .collect(),
                        ),
                    ];
                    for (name, bits, masks) in patterns {
                        let expected = portable_fill(&bits, row_words, &masks, num_masks);
                        let mut actual = vec![u32::MAX; expected.len()];
                        aarch64_counts::fill_rows_with_stride(
                            &bits,
                            row_words,
                            &masks,
                            &mut actual,
                            num_masks,
                        );
                        assert_eq!(
                            actual, expected,
                            "mismatch pattern={name} row_words={row_words} num_rows={num_rows} num_masks={num_masks}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn aarch64_fill_rows_matches_portable_and_exercises_sme2() {
        #[cfg(all(target_os = "macos", target_endian = "little"))]
        let sme2 = {
            use std::io::Write as _;
            let available = dovetail_keccak_gkr::sme2_counts::available();
            match std::env::var("DOVETAIL_REQUIRE_SME2").as_deref() {
                Ok("1") => assert!(available, "SME2 BMOPA unavailable or disabled"),
                Ok("0") | Err(std::env::VarError::NotPresent) => {}
                _ => panic!("DOVETAIL_REQUIRE_SME2 must be 0, 1 or unset"),
            }
            if !available {
                // libtest hides `eprintln!` output of tests that pass.
                writeln!(
                    std::io::stderr(),
                    "skipped SME2 lift counts: unavailable or disabled"
                )
                .unwrap();
            }
            available
        };
        let mut state = 0x7f4a_7c15_9e37_79b9_u64;
        for &row_words in &[1, 63, 64, 511, 512, 513] {
            let masks: Vec<u64> = (0..LIFT_TERMS * row_words)
                .map(|_| next_u64(&mut state))
                .collect();
            for &num_rows in &[0, 1, 3, 4, 5, 15, 16, 17] {
                let bits: Vec<u64> = (0..num_rows * row_words)
                    .map(|_| next_u64(&mut state))
                    .collect();
                let expected = portable_fill(&bits, row_words, &masks, LIFT_TERMS);
                let mut got = vec![u32::MAX; num_rows * LIFT_TERMS];
                aarch64_counts::fill_rows(&bits, row_words, &masks, &mut got);
                assert_eq!(
                    got, expected,
                    "fill_rows mismatch row_words={row_words} num_rows={num_rows}"
                );
                #[cfg(all(target_os = "macos", target_endian = "little"))]
                if num_rows >= 4 && sme2 {
                    let mut sme_got = vec![u32::MAX; num_rows * LIFT_TERMS];
                    assert!(
                        dovetail_keccak_gkr::sme2_counts::try_fill_rows_128(
                            &bits,
                            row_words,
                            &masks,
                            &mut sme_got
                        ),
                        "SME2 should handle row_words={row_words} num_rows={num_rows}"
                    );
                    assert_eq!(sme_got, expected);
                }
            }
        }
    }
}
