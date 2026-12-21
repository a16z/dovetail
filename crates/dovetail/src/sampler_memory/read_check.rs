pub(crate) use dovetail_prover::sampler_memory::{validate_shape, ReadCheckKernelFor};

#[cfg(test)]
use super::{
    field_ops::eq_table,
    layout::{COL_V_MINUS, COL_V_PLUS},
    witness::DenseWitness,
    ParamSet, Shape,
};
#[cfg(test)]
use dovetail_proof::field::Ext2;
#[cfg(test)]
use jolt_field::Zero;
#[cfg(all(test, feature = "parallel"))]
use {super::parallel::tile_size_for, rayon::prelude::*};

#[cfg(test)]
/// Compute the claimed read-value sum `v_R = sum_{t, tau} eq(r_R, (t, tau)) * (v+ - v-)(t, tau)`.
/// Compact callers supply expanded weights. Full-cube callers supply the two points.
#[must_use]
pub fn read_value_claim<P: ParamSet, const SEED: usize>(
    witness: &DenseWitness<P, SEED>,
    r_slot: &[Ext2],
    r_record: &[Ext2],
) -> Ext2 {
    let expanded;
    let (eq_slot, eq_record) = if P::PADDED {
        assert_eq!(r_slot.len(), P::SLOTS);
        assert_eq!(r_record.len(), witness.records);
        (&r_slot[..P::LIVE_DRAWS], r_record)
    } else {
        expanded = (eq_table(r_slot), eq_table(r_record));
        (expanded.0.as_slice(), expanded.1.as_slice())
    };
    let v_plus = &witness.bits[COL_V_PLUS];
    let v_minus = &witness.bits[COL_V_MINUS];
    let one_rec = |(t, &wt): (usize, &Ext2)| -> Ext2 {
        let base = P::LIVE_DRAWS * t;
        let mut inner = Ext2::zero();
        for (s, &ws) in eq_slot.iter().enumerate() {
            let vp = v_plus[base + s];
            let vm = v_minus[base + s];
            if vp != vm {
                if vp > vm {
                    inner += ws;
                } else {
                    inner -= ws;
                }
            }
        }
        wt * inner
    };
    #[cfg(feature = "parallel")]
    {
        eq_record
            .par_iter()
            .enumerate()
            .with_min_len(tile_size_for(witness.records))
            .map(one_rec)
            .reduce(Ext2::zero, |a, b| a + b)
    }
    #[cfg(not(feature = "parallel"))]
    {
        eq_record
            .iter()
            .enumerate()
            .map(one_rec)
            .fold(Ext2::zero(), |a, b| a + b)
    }
}

#[cfg(test)]
mod first_pair_tests;

#[cfg(test)]
pub(crate) mod test_support;
