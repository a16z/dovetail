use super::{AkitaError, ArithmeticFault, Ext2, ParamSet, RecordRow};
use crate::protocol::prover::NoHooks;
use dovetail_prover::arithmetic::{folding, ArithmeticObserver};

// Both the ordinary and fault-injected test paths observe the same transcript
// and compare the padded fold with the independent integer implementation.
macro_rules! observe_arithmetic {
    ($hooks:ty) => {
        impl ArithmeticObserver for $hooks {
            fn event(&self, name: &'static str) {
                crate::protocol::prover::event(name);
            }

            fn check_fold<P: ParamSet>(
                &self,
                limbs: [&[u32]; 4],
                response: &[i32],
                low: &[i32],
                sums: ([u64; 4], [u64; 4]),
            ) -> Result<(), AkitaError> {
                debug_assert_eq!(
                    sums,
                    crate::integer_bounds::fold_record_limbs::<P>(limbs, response, low)?
                );
                Ok(())
            }
        }
    };
}

observe_arithmetic!(NoHooks);
observe_arithmetic!(ArithmeticFault);

pub(super) fn try_build_record_rows<P: ParamSet, const C: usize, const R: usize>(
    records: usize,
    eq_ij: &[Ext2],
    z: &[i32],
    low: &[i32],
    pack: impl Fn(usize, Ext2, Ext2) -> RecordRow<R> + Sync,
) -> Result<Vec<RecordRow<R>>, AkitaError> {
    folding::try_build_record_rows::<P, C, R>(records, eq_ij, z, low, NoHooks, pack)
}
