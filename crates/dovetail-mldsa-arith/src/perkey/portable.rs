use super::{
    consume_and_dot_shake128_words, init_matrix_entry_state, pk_split, rho_to_words, Backend,
    BackendClosure, Error, Ext6, ParState1600, Result, SharedVectors, State1600, Unsigned, DEGREE,
    MATRIX_BLOCKS_PER_ENTRY, RING_DEGREE, STREAM_TILE,
};
use dovetail_keccak::Array;

impl SharedVectors {
    /// Portable streamed fallback of [`Self::eval_keys_batch`]: folds every
    /// accepted `SHAKE128` matrix coefficient directly into 64-bit accumulators
    /// through `dovetail_keccak`'s active backend without storing matrices.
    ///
    /// On `Err`, `out` may hold partial results for tiles completed before
    /// the refusing tile and must be discarded by the caller.
    ///
    /// Panics if `pks.len() != out.len()`.
    pub fn eval_keys_batch_portable(&self, pks: &[&[u8]], out: &mut [[Ext6; 2]]) -> Result<()> {
        struct Run<'a> {
            shared: &'a SharedVectors,
            pks: &'a [&'a [u8]],
            out: &'a mut [[Ext6; 2]],
            result: &'a mut Result<()>,
        }
        impl BackendClosure for Run<'_> {
            fn call_once<B: Backend>(self) {
                *self.result = self.shared.eval_keys_batch_on::<B>(self.pks, self.out);
            }
        }
        let mut result = Ok(());
        dovetail_keccak::with_backend(Run {
            shared: self,
            pks,
            out,
            result: &mut result,
        });
        result
    }

    /// Streamed portable [`Self::eval_keys_batch`] on an explicit Keccak
    /// backend `B`: folds every accepted `SHAKE128` matrix coefficient into
    /// stack-resident 64-bit accumulators at the point of acceptance, with zero
    /// matrix storage, zero second pass, and zero heap allocation in the
    /// per-key loop.
    pub(crate) fn eval_keys_batch_on<B: Backend>(
        &self,
        pks: &[&[u8]],
        out: &mut [[Ext6; 2]],
    ) -> Result<()> {
        assert_eq!(pks.len(), out.len(), "output length matches key count");
        let cells = self.params.k() * self.params.l();
        let cols = self.params.l();
        let width = B::ParSize1600::USIZE;
        let permutation = B::get_par_f1600();

        let mut seeds = [[0_u64; 4]; STREAM_TILE];
        let mut states = ParState1600::<B>::default();

        for (pk_chunk, out_chunk) in pks.chunks(STREAM_TILE).zip(out.chunks_mut(STREAM_TILE)) {
            let count = pk_chunk.len();
            for (idx, &pk) in pk_chunk.iter().enumerate() {
                let (rho, _) = pk_split(self.params, pk)?;
                seeds[idx] = rho_to_words(&rho);
            }

            let mut sums = [[0_u64; DEGREE]; STREAM_TILE];
            let mut had_sixth = [false; STREAM_TILE];
            let full_keys = (count / width) * width;

            // Full backend-width key groups: walk entries in the outer loop so
            // the 6 KiB `phi[entry]` weight planes stay L1-resident across all
            // keys in the tile.
            if full_keys > 0 {
                for entry in 0..cells {
                    let (row, col) = (entry / cols, entry % cols);
                    let planes = &self.phi[entry];
                    for base_k in (0..full_keys).step_by(width) {
                        for lane in 0..width {
                            init_matrix_entry_state(
                                &mut states[lane],
                                &seeds[base_k + lane],
                                row,
                                col,
                            );
                        }
                        let mut filled = Array::<usize, B::ParSize1600>::default();
                        for _ in 0..MATRIX_BLOCKS_PER_ENTRY {
                            permutation(&mut states);
                            for lane in 0..width {
                                let [block @ .., _, _, _, _] = &states[lane];
                                consume_and_dot_shake128_words(
                                    block,
                                    planes,
                                    &mut sums[base_k + lane],
                                    &mut filled[lane],
                                );
                            }
                        }
                        if filled.iter().any(|&f| f < RING_DEGREE) {
                            permutation(&mut states);
                            for lane in 0..width {
                                if filled[lane] < RING_DEGREE {
                                    if had_sixth[base_k + lane] {
                                        return Err(Error::MatrixCapacity);
                                    }
                                    had_sixth[base_k + lane] = true;
                                    let [block @ .., _, _, _, _] = &states[lane];
                                    consume_and_dot_shake128_words(
                                        block,
                                        planes,
                                        &mut sums[base_k + lane],
                                        &mut filled[lane],
                                    );
                                    if filled[lane] < RING_DEGREE {
                                        return Err(Error::MatrixCapacity);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if full_keys < count {
                self.eval_remainder_keys_on::<B>(
                    &seeds[full_keys..count],
                    &mut sums[full_keys..count],
                    &mut had_sixth[full_keys..count],
                    &mut states,
                )?;
            }

            for (idx, (&pk, dst)) in pk_chunk.iter().zip(out_chunk.iter_mut()).enumerate() {
                let d_z = Ext6::reduced(sums[idx]);
                let d_c = self.dot_t1_packed(&pk[32..]);
                *dst = [d_z, d_c];
            }
        }
        Ok(())
    }

    /// Stream the `< width` tail keys across all `width` Keccak lanes so no
    /// permutation lane idles when the key count is not a multiple of `width`.
    fn eval_remainder_keys_on<B: Backend>(
        &self,
        seeds: &[[u64; 4]],
        sums: &mut [[u64; DEGREE]],
        had_sixth: &mut [bool],
        states: &mut ParState1600<B>,
    ) -> Result<()> {
        #[derive(Clone, Copy)]
        struct StreamSlot {
            key: usize,
            entry: usize,
            filled: usize,
            blocks: usize,
        }

        let cells = self.params.k() * self.params.l();
        let cols = self.params.l();
        let permutation = B::get_par_f1600();
        let total_streams = seeds.len() * cells;
        let mut next_stream = 0_usize;
        let mut lanes = Array::<Option<StreamSlot>, B::ParSize1600>::default();
        let start_next = |next: &mut usize, state: &mut State1600| -> Option<StreamSlot> {
            let s = *next;
            if s == total_streams {
                return None;
            }
            *next += 1;
            let key = s / cells;
            let entry = s % cells;
            init_matrix_entry_state(state, &seeds[key], entry / cols, entry % cols);
            Some(StreamSlot {
                key,
                entry,
                filled: 0,
                blocks: 0,
            })
        };
        for (lane, state) in lanes.iter_mut().zip(states.iter_mut()) {
            *lane = start_next(&mut next_stream, state);
        }
        while lanes.iter().any(Option::is_some) {
            permutation(states);
            for (lane, state) in lanes.iter_mut().zip(states.iter_mut()) {
                let Some(slot) = lane else { continue };
                slot.blocks += 1;
                if slot.blocks == MATRIX_BLOCKS_PER_ENTRY + 1 {
                    if had_sixth[slot.key] {
                        return Err(Error::MatrixCapacity);
                    }
                    had_sixth[slot.key] = true;
                }
                let [block @ .., _, _, _, _] = &*state;
                consume_and_dot_shake128_words(
                    block,
                    &self.phi[slot.entry],
                    &mut sums[slot.key],
                    &mut slot.filled,
                );
                if slot.filled == RING_DEGREE {
                    *lane = start_next(&mut next_stream, state);
                } else if slot.blocks > MATRIX_BLOCKS_PER_ENTRY {
                    return Err(Error::MatrixCapacity);
                }
            }
        }
        Ok(())
    }
}
