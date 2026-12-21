use super::{
    eq_table, Eval6, Ext2, One, ParamSet, Round0Acc, Round0ByteLut, Round1Acc, Round1ProdBasis,
    SlotCheckKernelFor, Zero, MAX_STAGE2_DEGREE, MAX_TOTAL_COLUMNS, WEIGHT_SIGN,
};

impl<P: ParamSet> SlotCheckKernelFor<P> {
    pub fn bounded_evals(&self) -> [Ext2; MAX_STAGE2_DEGREE + 1] {
        let state = &self.state;
        let cols = state.total_cols;
        let mut sums = [Ext2::zero(); MAX_STAGE2_DEGREE + 1];
        let nodes = &mut sums[..=state.degree];
        if self.bound_slot_len < P::SAMPLER_SLOT_BITS {
            let basis = eq_table(&self.bound_slot[..self.bound_slot_len]);
            let span = 2 * basis.len();
            for (t, row) in state.packed.chunks_exact(P::LIVE_DRAWS).enumerate() {
                for pair in 0..P::SAMPLER_SLOTS_PADDED / span {
                    // Project both halves directly, independently of the packed
                    // byte tables and the eight-node evaluator.
                    let mut lo = [Ext2::zero(); MAX_TOTAL_COLUMNS];
                    let mut hi = [Ext2::zero(); MAX_TOTAL_COLUMNS];
                    let start = pair * span;
                    state.project_half(row, start, &basis, &mut lo);
                    state.project_half(row, start + basis.len(), &basis, &mut hi);
                    let weights = core::array::from_fn(|k| {
                        let w = &state.weights[k];
                        let left = w.slot[2 * pair];
                        (
                            left * w.record[t],
                            (w.slot[2 * pair + 1] - left) * w.record[t],
                        )
                    });
                    state.add_pair(&lo[..cols], &hi[..cols], weights, nodes);
                }
            }
        } else {
            let stride = state.records / state.active_records * cols;
            for (i, pair) in state.tables.chunks_exact(2 * stride).enumerate() {
                let weights = core::array::from_fn(|k| state.weights[k].record_pair(i));
                let (lo, hi) = pair.split_at(stride);
                state.add_pair(&lo[..cols], &hi[..cols], weights, nodes);
            }
        }
        sums
    }

    pub fn assert_folded_rows(&self, expected: &[Vec<Ext2>]) {
        let state = &self.state;
        let cols = state.total_cols;
        let slots = P::SAMPLER_SLOTS_PADDED >> self.bound_slot_len;
        let basis = eq_table(&self.bound_slot[..self.bound_slot_len]);
        assert_eq!(expected.len(), state.active_records * slots);
        for (i, row) in expected.iter().enumerate() {
            let (t, s) = (i / slots, i % slots);
            if slots == 1 {
                let base = t * (state.records / state.active_records) * cols;
                assert_eq!(row[..cols], state.tables[base..base + cols]);
            } else {
                let d = P::LIVE_DRAWS;
                let mut x = [Ext2::zero(); MAX_TOTAL_COLUMNS];
                let record = &state.packed[t * d..(t + 1) * d];
                state.project_half(record, s * basis.len(), &basis, &mut x);
                assert_eq!(row[..cols], x[..cols]);
            }
            for (k, w) in state.weights.iter().enumerate() {
                assert_eq!(row[cols + k], w.slot[s] * w.record[t]);
            }
        }
    }

    pub fn record_tables(&self) -> &[Ext2] {
        &self.state.tables
    }

    pub fn assert_sign_class_bins(&self) {
        let state = &self.state;
        let weight = state.weights[WEIGHT_SIGN].record[0];
        assert_ne!(weight, Ext2::zero());
        let zero = Ext2::zero();
        let one = Ext2::one();
        let [twice, once] = [[weight + weight, zero, zero], [weight, zero, zero]];
        {
            let mut acc = Round0Acc::zero();
            let bytes = Round0ByteLut::build(&state.byte_pieces);
            let target = vec![Eval6::zero(); P::R0_COUNTER_CLASSES];
            state.accum_round0_record(0, &bytes, &target, &mut acc);
            assert_eq!(acc.sign_cls.first(), Some(&twice));
            assert_eq!(acc.sign_cls[..P::R0_COUNTER_CLASSES].last(), Some(&once));
            assert!(acc.sign_cls[P::R0_COUNTER_CLASSES..]
                .iter()
                .all(|bin| *bin == [zero; 3]));
        }

        // Only the two test quartets enter the end bins. Their accept and
        // sign bits use the actual Boolean r0=0 fold. Byte and target
        // tables contribute to other accumulators, independently of sign.
        let mut acc = Round1Acc::zero();
        let mut products = Round1ProdBasis::zero();
        let target = vec![Eval6::zero(); P::R1_COUNTER_CLASSES];
        let pieces = [[zero; 64]; 4];
        state.accum_round1_record(
            0,
            zero,
            &[zero, one, zero, one],
            &[[zero; 64]; 2],
            &pieces,
            None,
            &pieces,
            &pieces,
            &target,
            &mut acc,
            &mut products,
        );
        assert_eq!(products.sign_cls.first(), Some(&once));
        assert_eq!(
            products.sign_cls[..P::R1_COUNTER_CLASSES].last(),
            Some(&once)
        );
        assert!(products.sign_cls[P::R1_COUNTER_CLASSES..]
            .iter()
            .all(|bin| *bin == [zero; 3]));
    }
}
