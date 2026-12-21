use crate::sampler::{self, Columns, PackedRows};
use core::marker::PhantomData;
use dovetail_proof::field::Ext2;
use dovetail_protocol::claims::eq_table_lsb as eq_table;
use dovetail_types::{Error, ParamSet};

/// The protocol kernels consume these words directly. The upper two bits
/// carry Stage 2's product and inactive fast-path flags.
pub struct PackedWitness<P: ParamSet> {
    pub(super) marker: PhantomData<fn() -> P>,
    pub slots: Vec<u64>,
    pub masks: Vec<u64>,
    pub(super) signs: Vec<u64>,
}

impl<P: ParamSet> PackedWitness<P> {
    #[cfg(feature = "test-support")]
    pub fn signs(&self) -> &[u64] {
        &self.signs
    }

    pub fn from_sampler_tables(tables: &impl Columns, records: usize) -> Result<Self, Error> {
        let PackedRows {
            slots,
            masks,
            signs,
        } = PackedRows::from_sampler_tables::<P>(tables, records)?;
        Ok(Self {
            marker: PhantomData,
            slots,
            masks,
            signs,
        })
    }

    /// Return `s'` and the sum of the first `P::TAU` label weights. The sign stream
    /// is chronological, so its bit j carries the weight for label `P::TAU - 1 - j`.
    pub fn sign_target(&self, rho: &[Ext2], r_e: &[Ext2]) -> (Ext2, Ext2) {
        sampler::sign_target::<P>(&self.signs, &eq_table(rho), &eq_table(r_e))
    }

    /// Each row carries exactly one word with no bits above the last step.
    pub fn valid_signs(&self, records: usize) -> bool {
        self.signs.len() == records && self.signs.iter().all(|word| word >> P::TAU == 0)
    }
}

/// Return the record count only for a whole number of compact rows.
pub fn compact_records<P: ParamSet>(words: &[u64]) -> Option<usize> {
    words
        .len()
        .is_multiple_of(P::LIVE_DRAWS)
        .then_some(words.len() / P::LIVE_DRAWS)
}

#[cfg(test)]
mod tests {
    use super::{PackedWitness, ParamSet};
    use dovetail_protocol::sampler::field_ops::ext_i64;
    use dovetail_types::{MlDsa44, MlDsa65, MlDsa87};

    #[test]
    fn packed_sign_target_uses_reverse_labels() {
        check_sign_target::<MlDsa44>();
        check_sign_target::<MlDsa65>();
        check_sign_target::<MlDsa87>();
    }

    fn check_sign_target<P: ParamSet>() {
        let last = P::TAU - 1;
        let words = [(1_u64 << last) | 0x85, 0x32];
        let witness = PackedWitness::<P> {
            marker: core::marker::PhantomData,
            slots: Vec::new(),
            masks: Vec::new(),
            signs: words.to_vec(),
        };
        let zero = ext_i64(0);
        let one = ext_i64(1);
        let rho = ext_i64(2);
        let vertex = |label: usize| {
            let masks = [1_usize, 2, 4, 8, 16, 32];
            masks.map(|mask| ext_i64(i64::from(label & mask != 0)))
        };
        for (case, point) in [
            ("largest live label", vertex(last)),
            ("last sign octet", vertex(0)),
            ("first absent label", vertex(P::TAU)),
            ("off cube", [2, 3, 4, 5, 6, 7].map(ext_i64)),
        ] {
            let mut target = zero;
            let mut mask = zero;
            for (step, label) in (0..P::TAU).rev().enumerate() {
                let mut mass = one;
                for (bit, &x) in point.iter().enumerate() {
                    mass *= if label & (1 << bit) == 0 { one - x } else { x };
                }
                mask += mass;
                for (word, weight) in words.into_iter().zip([one - rho, rho]) {
                    let signed = if word & (1 << step) == 0 { mass } else { -mass };
                    target += weight * signed;
                }
            }
            let (actual_target, actual_mask) = witness.sign_target(&[rho], &point);
            assert_eq!(actual_mask, mask, "completion mask at {case}");
            assert_eq!(actual_target, target, "signed target at {case}");
        }
    }

    #[test]
    fn packed_sign_guard_checks_count_and_unused_bits() {
        check_sign_guard::<MlDsa44>();
        check_sign_guard::<MlDsa65>();
        check_sign_guard::<MlDsa87>();
    }

    fn check_sign_guard<P: ParamSet>() {
        let mut witness = PackedWitness::<P> {
            marker: core::marker::PhantomData,
            slots: Vec::new(),
            masks: Vec::new(),
            signs: vec![1 << (P::TAU - 1)],
        };
        assert!(witness.valid_signs(1));
        assert!(!witness.valid_signs(2));
        witness.signs[0] |= 1 << P::TAU;
        assert!(!witness.valid_signs(1));
    }
}
