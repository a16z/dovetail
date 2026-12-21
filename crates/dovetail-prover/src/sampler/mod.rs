//! `SampleInBall` witness preparation, read and slot checks for the prover.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::large_stack_arrays,
    clippy::similar_names
)]

mod hooks;
pub mod layout;
mod prover;
pub mod read;
mod slot;

pub use hooks::SamplerHooks;
#[cfg(feature = "test-support")]
pub use prover::prove_sampler;
pub use prover::{prove_sampler_after_arithmetic, BatchedReadCheckKernel};
pub use slot::Stage2Challenges;

use core::marker::PhantomData;
use dovetail_proof::field::Ext2;
use dovetail_protocol::sampler::layout::{
    COEFFICIENTS, COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_SIGN, COL_SLACK, COL_V_MINUS, COL_V_PLUS,
};
use dovetail_tables::challenge::derive::{layout::SamplerLayout, prover::SamplerTables};
use dovetail_types::{Error, MlDsa87, ParamSet};
use jolt_field::Zero;
use layout::PieceLayout;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Borrow the two validated sampler columns supplied by the existing lane writers.
pub trait Columns {
    fn columns(&self) -> (&[i16], &[i16]);
}

impl Columns for SamplerTables {
    fn columns(&self) -> (&[i16], &[i16]) {
        (self.a(), self.b())
    }
}

impl<A: AsRef<[i16]>, B: AsRef<[i16]>> Columns for (A, B) {
    fn columns(&self) -> (&[i16], &[i16]) {
        (self.0.as_ref(), self.1.as_ref())
    }
}

impl<T: Columns> Columns for &T {
    fn columns(&self) -> (&[i16], &[i16]) {
        T::columns(*self)
    }
}

/// The sampler has already accepted all steps before this slot.
pub const FLAG_INACTIVE: u64 = 1_u64 << 62;
/// Product bits were computed directly from the replayed byte and counter.
pub const FLAG_HONEST_PRODS: u64 = 1_u64 << 63;

// Every product depends exclusively on the byte or on the counter. Build
// each input word with its chained products once, including the 3-bit pieces.
struct ProductTables {
    bytes: [u64; 256],
    counters: [u64; 64],
}

impl ProductTables {
    fn new(layout: &PieceLayout) -> Self {
        let product_bits = |mut word: u64| {
            for rule in layout.product_rules() {
                let bit = ((word >> rule.left) & (word >> rule.right)) & 1;
                word |= bit << rule.product;
            }
            word
        };
        Self {
            bytes: core::array::from_fn(|b| product_bits((b as u64) << COL_BYTE)),
            counters: core::array::from_fn(|c| product_bits((c as u64) << COL_COUNTER)),
        }
    }
}

/// A batch of complete sampler rows with product lookups for one piece layout.
pub struct RecordEncoder<'a, P: ParamSet> {
    a: &'a [i16],
    b: &'a [i16],
    products: ProductTables,
    marker: PhantomData<fn() -> P>,
}

impl<'a, P: ParamSet> RecordEncoder<'a, P> {
    pub fn new(
        tables: &'a impl Columns,
        records: usize,
        layout: &PieceLayout,
    ) -> Result<Self, Error> {
        let (a, b) = tables.columns();
        if records.checked_mul(P::SAMPLER_TABLE_CELLS) != Some(a.len()) || a.len() != b.len() {
            return Err(Error::InvalidProof);
        }
        Ok(Self {
            a,
            b,
            products: ProductTables::new(layout),
            marker: PhantomData,
        })
    }

    /// Replay a row into chronological signs and slot words, returning the active prefix length.
    pub fn replay(
        &self,
        record: usize,
        sign_dst: &mut [u8],
        words: &mut [u64],
    ) -> Result<usize, Error> {
        self.replay_with_flags(record, sign_dst, words, 0, 0)
    }

    fn replay_with_flags(
        &self,
        record: usize,
        sign_dst: &mut [u8],
        words: &mut [u64],
        active_flags: u64,
        inactive_flags: u64,
    ) -> Result<usize, Error> {
        if record >= self.a.len() / P::SAMPLER_TABLE_CELLS
            || sign_dst.len() != P::TAU
            || words.len() != P::LIVE_DRAWS
        {
            return Err(Error::InvalidProof);
        }
        let range = record * P::SAMPLER_TABLE_CELLS..(record + 1) * P::SAMPLER_TABLE_CELLS;
        let block_a = &self.a[range.clone()];
        let block_b = &self.b[range];
        let products = &self.products;
        for (step, dst) in sign_dst.iter_mut().enumerate() {
            let s = block_b[SamplerLayout::B_SIGN + step];
            if s != 0 && s != 1 {
                return Err(Error::InvalidProof);
            }
            *dst = s as u8;
        }

        let mut memory = [0_i16; COEFFICIENTS];
        let mut accepted = 0_usize;
        let mut active_end = P::LIVE_DRAWS;

        for (slot, slot_word) in words.iter_mut().enumerate() {
            let byte_i16 = block_a[P::SAMPLER_TABLE.a_draw() + slot];
            if !(0..256).contains(&byte_i16) {
                return Err(Error::InvalidProof);
            }
            let byte = byte_i16 as usize;
            let counter = (P::TAU - 1 - accepted) as i32;
            let accept = (byte as i32) <= 255 - counter;
            let high = byte >= 192;
            let margin: i32 = if high {
                63 - (byte as i32 & 63) - counter
            } else {
                0
            };
            let slack: i32 = margin + 64 * i32::from(!accept);
            if !(0..64).contains(&slack) {
                return Err(Error::InvalidProof);
            }
            if i16::from(accept) != block_a[SamplerLayout::A_ACCEPT + slot] {
                return Err(Error::InvalidProof);
            }

            let mut word = active_flags
                | products.bytes[byte]
                | products.counters[counter as usize]
                | ((slack as u64) << COL_SLACK);

            if accept {
                let target = (255 - counter) as usize;
                let value = memory[byte];
                let neg = block_b[SamplerLayout::B_SIGN + accepted] == 1;
                if block_b[P::SAMPLER_TABLE.b_position() + accepted] != byte_i16
                    || block_b[P::SAMPLER_TABLE.b_v() + accepted] != value + 1
                {
                    return Err(Error::InvalidProof);
                }
                word |= 1_u64 << COL_ACCEPT;
                if value == 1 {
                    word |= 1_u64 << COL_V_PLUS;
                } else if value == -1 {
                    word |= 1_u64 << COL_V_MINUS;
                } else if value != 0 {
                    return Err(Error::InvalidProof);
                }
                if neg {
                    word |= 1_u64 << COL_SIGN;
                }
                let written: i16 = if neg { -1 } else { 1 };
                memory[target] += value;
                memory[byte] += written - value;
                accepted += 1;
            }

            *slot_word = word;
            if accepted == P::TAU {
                active_end = slot + 1;
                break;
            }
        }

        if accepted != P::TAU {
            return Err(Error::InvalidProof);
        }
        // After the last acceptance the counter stays at 63 and slack is
        // zero. The remaining draw bytes and accept cells still need checks.
        let inactive = inactive_flags | products.counters[63];
        for (slot, dst) in words.iter_mut().enumerate().skip(active_end) {
            let byte = block_a[P::SAMPLER_TABLE.a_draw() + slot];
            if !(0..256).contains(&byte) || block_a[SamplerLayout::A_ACCEPT + slot] != 0 {
                return Err(Error::InvalidProof);
            }
            *dst = inactive | products.bytes[byte as usize];
        }
        for coeff in 0..COEFFICIENTS {
            if block_a[SamplerLayout::A_CHALLENGE + coeff] != memory[coeff] + 1 {
                return Err(Error::InvalidProof);
            }
        }

        Ok(active_end)
    }
}

/// Slot words, transposed masks and chronological sign words for a batch.
pub struct PackedRows {
    pub slots: Vec<u64>,
    pub masks: Vec<u64>,
    pub signs: Vec<u64>,
}

impl PackedRows {
    #[allow(
        clippy::type_complexity,
        reason = "the zipped row type is local to the fill closure"
    )]
    pub fn from_sampler_tables<P: ParamSet>(
        tables: &impl Columns,
        records: usize,
    ) -> Result<Self, Error> {
        let encoder = RecordEncoder::<P>::new(tables, records, &PieceLayout::two_bit())?;
        let stride = PieceLayout::TWO_BIT_MASK_STRIDE;
        let mut masks = vec![0; P::SAMPLER_WORDS_PER_COLUMN * stride * records];
        let mut slots = vec![0; P::LIVE_DRAWS * records];
        let mut signs = vec![0; records];
        let fill = |(t, ((row, sign_word), planes)): (
            usize,
            ((&mut [u64], &mut u64), &mut [u64]),
        )|
         -> Result<(), Error> {
            let mut bits = [0_u8; MlDsa87::TAU];
            encoder.replay_with_flags(
                t,
                &mut bits[..P::TAU],
                row,
                FLAG_HONEST_PRODS,
                FLAG_HONEST_PRODS | FLAG_INACTIVE,
            )?;
            *sign_word = bits[..P::TAU]
                .iter()
                .copied()
                .enumerate()
                .fold(0, |w, (j, s)| w | (u64::from(s) << j));
            transpose_record(planes, row, stride);
            Ok(())
        };
        #[cfg(feature = "parallel")]
        slots
            .par_chunks_exact_mut(P::LIVE_DRAWS)
            .zip(signs.par_iter_mut())
            .zip(masks.par_chunks_exact_mut(P::SAMPLER_WORDS_PER_COLUMN * stride))
            .enumerate()
            .with_min_len(tile_size_for(records))
            .try_for_each(fill)?;
        #[cfg(not(feature = "parallel"))]
        slots
            .chunks_exact_mut(P::LIVE_DRAWS)
            .zip(signs.iter_mut())
            .zip(masks.chunks_exact_mut(P::SAMPLER_WORDS_PER_COLUMN * stride))
            .enumerate()
            .try_for_each(fill)?;
        Ok(Self {
            slots,
            masks,
            signs,
        })
    }
}

/// Return `s'` and the sum of the first `P::TAU` label weights. The sign stream
/// is chronological, so its bit j carries the weight for label `P::TAU - 1 - j`.
#[must_use]
pub fn sign_target<P: ParamSet>(signs: &[u64], eq_rho: &[Ext2], eq_e: &[Ext2]) -> (Ext2, Ext2) {
    let mask: Ext2 = eq_e[..P::TAU].iter().copied().sum();
    let mut subsets = [[Ext2::zero(); 256]; MlDsa87::TAU.div_ceil(8)];
    for j in 0..P::TAU {
        let size = 1 << (j % 8);
        let (lo, hi) = subsets[j / 8].split_at_mut(size);
        for (dst, &src) in hi.iter_mut().zip(lo.iter()) {
            *dst = src + eq_e[P::TAU - 1 - j];
        }
    }
    let weighted = |(&word, &wt): (&u64, &Ext2)| {
        let neg: Ext2 = word
            .to_le_bytes()
            .into_iter()
            .zip(&subsets[..P::TAU.div_ceil(8)])
            .map(|(byte, table)| table[usize::from(byte)])
            .sum();
        wt * neg
    };
    #[cfg(feature = "parallel")]
    let negative: Ext2 = signs
        .par_iter()
        .zip(eq_rho)
        .with_min_len(tile_size_for(signs.len()))
        .map(weighted)
        .sum();
    #[cfg(not(feature = "parallel"))]
    let negative: Ext2 = signs.iter().zip(eq_rho).map(weighted).sum();
    (mask - (negative + negative), mask)
}

/// Transpose each 64-slot half once for the remaining slot rounds. Keep
/// exactly the committed/draw columns and the old inactive flag plane.
pub fn transpose_half(dst: &mut [u64], src: &[u64]) {
    let cols = dst.len() - 1;
    let mut rows = {
        let mut rows = [0; 64];
        rows[..src.len()].copy_from_slice(src);
        rows
    };
    dovetail_keccak_gkr::transpose64(&mut rows);
    dst[..cols].copy_from_slice(&rows[..cols]);
    dst[cols] = rows[FLAG_INACTIVE.trailing_zeros() as usize];
}

/// Rebuild masks for complete packed records with `cols` data planes per group.
#[must_use]
pub fn slot_masks<P: ParamSet>(packed: &[u64], cols: usize) -> Vec<u64> {
    let stride = cols + 1;
    let records = packed.len() / P::LIVE_DRAWS;
    let mut masks = vec![0; records * P::SAMPLER_WORDS_PER_COLUMN * stride];
    let transpose = |(dst, src): (&mut [u64], &[u64])| transpose_record(dst, src, stride);
    #[cfg(feature = "parallel")]
    masks
        .par_chunks_exact_mut(stride * P::SAMPLER_WORDS_PER_COLUMN)
        .zip(packed.par_chunks_exact(P::LIVE_DRAWS))
        .with_min_len(64)
        .for_each(transpose);
    #[cfg(not(feature = "parallel"))]
    masks
        .chunks_exact_mut(stride * P::SAMPLER_WORDS_PER_COLUMN)
        .zip(packed.chunks_exact(P::LIVE_DRAWS))
        .for_each(transpose);
    masks
}

fn transpose_record(dst: &mut [u64], row: &[u64], stride: usize) {
    for (plane, group) in dst.chunks_exact_mut(stride).zip(row.chunks(64)) {
        transpose_half(plane, group);
    }
}

/// Maximum number of records per dynamic work tile.
pub const RECORD_TILE: usize = 256;

/// Dynamic record tile size for `records` across the active worker pool:
/// `min(256, ceil(records / threads))`, at least 1, so small batches still
/// distribute across workers while large batches cap tile size at 256.
#[must_use]
#[inline]
pub fn tile_size_for(records: usize) -> usize {
    RECORD_TILE.min(records.div_ceil(worker_count())).max(1)
}

/// Number of worker threads available in the current Rayon pool (or `1` when
/// built without `parallel`).
#[must_use]
#[inline]
pub fn worker_count() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads().max(1)
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dovetail_protocol::sampler::layout::COL_PRODUCTS;
    use dovetail_types::{MlDsa44, MlDsa65};

    #[test]
    fn inactive_draws_keep_their_bytes_and_require_zero_accepts() {
        check_tail::<MlDsa44>();
        check_tail::<MlDsa65>();
        check_tail::<MlDsa87>();
    }

    fn check_tail<P: ParamSet>() {
        let mut a = vec![0_i16; P::SAMPLER_TABLE_CELLS];
        let mut b = vec![0_i16; P::SAMPLER_TABLE_CELLS];
        // Draw distinct low positions with positive signs. Each read sees
        // zero and the final challenge has ones in exactly those positions.
        a[..COEFFICIENTS].fill(1);
        let draw = P::SAMPLER_TABLE.a_draw();
        for step in 0..P::TAU {
            a[step] = 2;
            a[draw + step] = step as i16;
            a[SamplerLayout::A_ACCEPT + step] = 1;
            b[P::SAMPLER_TABLE.b_position() + step] = step as i16;
            b[P::SAMPLER_TABLE.b_v() + step] = 1;
        }
        let last = P::LIVE_DRAWS - 1;
        a[draw + last] = 255;
        let rows = PackedRows::from_sampler_tables::<P>(&(&a, &b), 1).expect("valid sampler row");
        assert_eq!(rows.slots[P::TAU - 1] & FLAG_INACTIVE, 0);
        assert_ne!(rows.slots[P::TAU] & FLAG_INACTIVE, 0);
        // All byte and counter bits are set, hence so are all product bits.
        let products = (1_u64 << (PieceLayout::TWO_BIT_MASK_STRIDE - 1)) - (1_u64 << COL_PRODUCTS);
        assert_eq!(
            rows.slots[last],
            FLAG_HONEST_PRODS | FLAG_INACTIVE | products | (255 << COL_BYTE) | (63 << COL_COUNTER)
        );
        a[draw + last] = 256;
        assert!(PackedRows::from_sampler_tables::<P>(&(&a, &b), 1).is_err());
        a[draw + last] = 255;
        a[SamplerLayout::A_ACCEPT + last] = 1;
        assert!(PackedRows::from_sampler_tables::<P>(&(&a, &b), 1).is_err());
    }
}
