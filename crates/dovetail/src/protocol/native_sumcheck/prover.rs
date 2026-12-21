use super::{AkitaError, NativeRoundOutput, ParamSet};
pub use crate::protocol::arithmetic_stage::ArithmeticWitness as NativeWitness;
use dovetail_proof::transcript::ProverSession;
use dovetail_prover::native::NativeHooks;

impl NativeHooks for crate::protocol::prover::NoHooks {}

mod test_support;
pub(super) use dovetail_prover::native::test_support::{
    fold_block_wide, pack_keys, send_ext6, send_words, y_cell_residue, BIND_TASK_RECORDS,
};
#[cfg(all(test, target_arch = "x86_64", not(target_feature = "avx2")))]
pub(super) use dovetail_prover::native::test_support::{init_backward_diffs, step_backward_diffs};
pub(super) use test_support::run_native_rounds;

pub(crate) fn prove_native_sumcheck_for<'a, P: ParamSet, const K: usize, const CELLS: usize>(
    channel: &mut ProverSession,
    packed_keys: Vec<u8>,
    record_keys: &[usize],
    witness: impl Into<dovetail_prover::arithmetic::ArithmeticWitness<'a>>,
    hooks: impl NativeHooks,
) -> Result<NativeRoundOutput, AkitaError> {
    // Unit tests compare scalar folds with runtime-dispatched x86 kernels.
    dovetail_prover::native::test_support::prove_observed::<P, K, CELLS, false, _>(
        channel,
        packed_keys,
        record_keys,
        &witness.into(),
        hooks,
        test_support::Capture::default(),
    )
}
