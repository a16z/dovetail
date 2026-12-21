//! Record scales and the low equality table for the deferred key pass.

use dovetail_mldsa_arith::extension::{equality_table, Ext6};
use dovetail_mldsa_arith::quotient_bridge::MAX_RECORD_VARIABLES;
use dovetail_protocol::native::{NativeRoundOutput, WIDE_FOLD, WIDE_FOLD_LOG};
use dovetail_types::ParamSet;

/// The replay fixes the number of record blocks and the padded cell geometry.
/// Keep the owner and weight slices together after checking their lengths.
pub struct KeyWeights<'a> {
    owners: &'a [usize],
    weights: &'a [Ext6],
    eq_rho_tail: Vec<Ext6>,
    low: Vec<Ext6>,
}

impl<'a> KeyWeights<'a> {
    /// Derive both equality tables from the replay. Return `Err(false)` for
    /// inconsistent record or cell dimensions before expanding either table.
    pub fn new<P: ParamSet, D>(
        native: &'a NativeRoundOutput<D>,
        owners: &'a [usize],
    ) -> Result<Self, bool> {
        let tail_vars = native.draws.rho_tail.len();
        if tail_vars > MAX_RECORD_VARIABLES as usize - WIDE_FOLD_LOG {
            return Err(false);
        }
        let q_count = 1_usize << tail_vars;
        if owners.len() != q_count * WIDE_FOLD || native.record_weights.len() != owners.len() {
            return Err(false);
        }
        if native.r_low.len() != P::CELL_VARIABLES {
            return Err(false);
        }
        Ok(Self {
            owners,
            weights: &native.record_weights,
            eq_rho_tail: equality_table(&native.draws.rho_tail),
            low: equality_table(&native.r_low),
        })
    }

    /// One equality weight per record block, in replay order.
    #[must_use]
    pub fn eq_rho_tail(&self) -> &[Ext6] {
        &self.eq_rho_tail
    }

    /// Each record contributes its owner and weighted scale.
    pub fn records(&self) -> impl Iterator<Item = (usize, Ext6)> + '_ {
        self.owners
            .iter()
            .zip(self.weights)
            .enumerate()
            .map(|(rec, (&owner, &weight))| {
                let eq = self.eq_rho_tail[rec / WIDE_FOLD];
                (owner, eq * weight)
            })
    }

    /// Only the low table is needed once the key scales have been accumulated.
    #[must_use]
    pub fn into_low(self) -> Vec<Ext6> {
        self.low
    }
}
