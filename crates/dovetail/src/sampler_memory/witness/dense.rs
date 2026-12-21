use super::PackedWitness;
use crate::sampler_memory::{
    field_ops::eq_table,
    layout::{PieceLayout, COL_ACCEPT, COL_BYTE, COL_PRODUCTS},
    parallel::{tile_size_for, try_for_each_tile_owned},
    slot_check::transpose_half,
    MlDsa87, ParamSet, Shape,
};
use crate::Error;
use core::marker::PhantomData;
use dovetail_proof::field::Ext2;
use dovetail_prover::sampler::{Columns, RecordEncoder};
use jolt_field::Zero;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

type WitnessChunkTask<'a> = (usize, (Vec<&'a mut [u8]>, &'a mut [u8]));

/// Per-slot bit columns, product bits, sign stream, and challenge seeds for a batch.
#[derive(Clone, Debug)]
pub struct DenseWitness<P: ParamSet, const SEED: usize> {
    marker: PhantomData<fn() -> P>,
    /// Number of records `N` (a power of two).
    pub records: usize,
    /// Address-piece layout.
    pub layout: PieceLayout,
    /// One bit per live draw in each column, indexed by
    /// `slot + P::LIVE_DRAWS * record`.
    pub bits: Vec<Vec<u8>>,
    /// SHAKE256 sign bits indexed by `step + P::TAU * record`.
    pub sign_bits: Vec<u8>,
    /// The first `P::SEED_BYTES` of each signature encode `c_tilde`.
    pub challenge_seeds: Vec<[u8; SEED]>,
}

pub(crate) trait RefreshSlotMasks {
    fn refresh_slot_masks(&mut self, slot: usize);
}

impl<P: ParamSet> RefreshSlotMasks for PackedWitness<P> {
    fn refresh_slot_masks(&mut self, slot: usize) {
        let stride = PieceLayout::TWO_BIT_MASK_STRIDE;
        let (half, start, end) = {
            let record = slot / P::LIVE_DRAWS;
            let group = (slot % P::LIVE_DRAWS) / 64;
            let start = record * P::LIVE_DRAWS + 64 * group;
            let end = (start + 64).min((record + 1) * P::LIVE_DRAWS);
            (record * P::GROUPS + group, start, end)
        };
        transpose_half(
            &mut self.masks[half * stride..(half + 1) * stride],
            &self.slots[start..end],
        );
    }
}

impl<P: ParamSet, const SEED: usize> DenseWitness<P, SEED> {
    /// Construct the per-slot columns and product bits from validated sampler
    /// tables and cross-check each cell by replaying the sampler.
    pub fn from_sampler_tables(
        tables: impl Columns,
        challenge_seeds: Vec<[u8; SEED]>,
        layout: PieceLayout,
    ) -> Result<Self, Error> {
        const { assert!(SEED == P::SEED_BYTES) };
        let records = challenge_seeds.len();
        let encoder = RecordEncoder::<P>::new(&tables, records, &layout)?;

        let total_cols = layout.total_columns();
        let total_cells = P::LIVE_DRAWS * records;
        #[cfg(feature = "parallel")]
        let mut bits: Vec<Vec<u8>> = (0..total_cols)
            .into_par_iter()
            .map(|_| vec![0_u8; total_cells])
            .collect();
        #[cfg(not(feature = "parallel"))]
        let mut bits = vec![vec![0_u8; total_cells]; total_cols];
        let mut sign_bits = vec![0_u8; P::TAU * records];
        let first_counter_prod = COL_PRODUCTS + layout.num_byte_products();

        let chunk_records = tile_size_for(records);
        let num_chunks = records.div_ceil(chunk_records);

        let mut worker_cols: Vec<Vec<&mut [u8]>> = (0..num_chunks)
            .map(|_| Vec::with_capacity(total_cols))
            .collect();
        for col in &mut bits {
            let chunks = col.chunks_mut(chunk_records * P::LIVE_DRAWS);
            for (worker, chunk) in worker_cols.iter_mut().zip(chunks) {
                worker.push(chunk);
            }
        }
        let sign_chunks: Vec<&mut [u8]> = sign_bits.chunks_mut(chunk_records * P::TAU).collect();

        let process_chunk = |(chunk_idx, (mut cols, sign_out)): (
            usize,
            (Vec<&mut [u8]>, &mut [u8]),
        )|
         -> Result<(), Error> {
            let start = chunk_idx * chunk_records;
            let end = (start + chunk_records).min(records);
            let mut words = [0_u64; MlDsa87::LIVE_DRAWS];

            for (local_r, record) in (start..end).enumerate() {
                let sign_dst = &mut sign_out[local_r * P::TAU..(local_r + 1) * P::TAU];

                let active_end = encoder.replay(record, sign_dst, &mut words[..P::LIVE_DRAWS])?;

                let base = local_r * P::LIVE_DRAWS;
                // Inactive slots (`active_end..P::LIVE_DRAWS`) have constant `1` in counter
                // and counter-product columns, constant `0` in accept/v+/v-/sign/slack
                // (already zero-initialized), and arbitrary bits only in byte columns.
                for (c, col_slice) in cols.iter_mut().enumerate() {
                    let dst = &mut col_slice[base..base + P::LIVE_DRAWS];
                    if c < COL_ACCEPT || c >= first_counter_prod {
                        for (d, &w) in dst[..active_end].iter_mut().zip(&words[..active_end]) {
                            *d = ((w >> c) & 1) as u8;
                        }
                        dst[active_end..].fill(1);
                    } else if c < COL_BYTE {
                        for (d, &w) in dst[..active_end].iter_mut().zip(&words[..active_end]) {
                            *d = ((w >> c) & 1) as u8;
                        }
                    } else {
                        for (d, &w) in dst.iter_mut().zip(&words) {
                            *d = ((w >> c) & 1) as u8;
                        }
                    }
                }
            }
            Ok(())
        };

        let tasks: Vec<WitnessChunkTask<'_>> = worker_cols
            .into_iter()
            .zip(sign_chunks)
            .enumerate()
            .collect();
        try_for_each_tile_owned(tasks, process_chunk)?;

        Ok(Self {
            marker: PhantomData,
            records,
            layout,
            bits,
            sign_bits,
            challenge_seeds,
        })
    }

    /// Compute the sign-read target `s'` from the hash-side sign bits:
    /// `sum_{t, e < tau} eq(rho, t) * eq(r_e, e) * (1 - 2 * sign_bits[t, tau - 1 - e])`.
    #[must_use]
    pub fn sign_target(&self, rho: &[Ext2], r_e: &[Ext2]) -> Ext2 {
        let eq_rho = eq_table(rho);
        let eq_e = eq_table(r_e);
        let one_rec = |(t, &wt): (usize, &Ext2)| -> Ext2 {
            let mut inner = Ext2::zero();
            for (e, &we) in eq_e.iter().enumerate().take(P::TAU) {
                let s = self.sign_bits[P::TAU * t + (P::TAU - 1 - e)];
                if s == 0 {
                    inner += we;
                } else {
                    inner -= we;
                }
            }
            wt * inner
        };
        #[cfg(feature = "parallel")]
        {
            eq_rho
                .par_iter()
                .enumerate()
                .with_min_len(tile_size_for(self.records))
                .map(one_rec)
                .reduce(Ext2::zero, |a, b| a + b)
        }
        #[cfg(not(feature = "parallel"))]
        {
            eq_rho
                .iter()
                .enumerate()
                .map(one_rec)
                .fold(Ext2::zero(), |a, b| a + b)
        }
    }

    /// Recompute every product bit column from the current base bit columns.
    pub fn recompute_products(&mut self) {
        let total_cells = P::LIVE_DRAWS * self.records;
        for cell in 0..total_cells {
            for rule in self.layout.product_rules() {
                self.bits[rule.product][cell] =
                    self.bits[rule.left][cell] & self.bits[rule.right][cell];
            }
        }
    }
}
