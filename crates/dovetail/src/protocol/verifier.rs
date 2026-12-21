//! Facade invariants and the instrumented verifier used by unit tests.

#[cfg(test)]
pub(super) use dovetail_verifier::message_representatives;
#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_verifier::UNCHECKED;

#[cfg(test)]
const _: () = {
    use crate::bit_table::claims::{
        F3_OFFSET, F4_OFFSET, F5_INDEX, F6_INDEX, F7_INDEX, F8_INDEX, LINEAR_CLAIMS,
    };
    use crate::bit_table::layout::{LAYOUT_ROUNDS_12, OMEGA};
    use dovetail_mldsa::ParameterSet;

    assert!(crate::SELECTED_SET as isize == ParameterSet::MlDsa44 as isize);
    assert!(crate::SELECTED_QUOTIENT_SLICE == LAYOUT_ROUNDS_12.v_slice);
    assert!(crate::SELECTED_LINEAR_CLAIMS == LINEAR_CLAIMS);
    assert!(crate::SELECTED_HIGH_PLANES == 6);
    assert!(crate::SELECTED_F3_OFFSET == F3_OFFSET);
    assert!(crate::SELECTED_F4_OFFSET == F4_OFFSET);
    assert!(crate::SELECTED_F5_INDEX == F5_INDEX);
    assert!(crate::SELECTED_F6_INDEX == F6_INDEX);
    assert!(crate::SELECTED_OMEGA == OMEGA);
    assert!(crate::SELECTED_F7_INDEX == F7_INDEX);
    assert!(crate::SELECTED_F8_INDEX == F8_INDEX);
};

// The public ML-DSA-44 setup must retain the engine's byte accounting type.
const _: fn(&crate::mldsa44::VerifierSetup) -> dovetail_proof::mldsa44::opening::HeldMatrixBytes =
    |setup| setup.held_matrix_bytes();

const _: () = assert!(
    crate::parameter_set_byte(crate::SELECTED_SET) == crate::commitment::protocol::MANIFEST_SET_TAG
);

#[cfg(all(test, feature = "prover"))]
mod instrumented;
#[cfg(all(test, feature = "prover"))]
pub use instrumented::VerificationReport;
#[cfg(all(test, feature = "prover"))]
pub(crate) use instrumented::{VerifierSetupFor, Verify};
#[cfg(all(test, feature = "prover"))]
mod test_support;
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) use test_support::with_independent_root_row_opening;
#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::{last_fail_stage, with_setup_on_this_thread};

#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::verify_admitting_with_key_override;

#[cfg(all(test, feature = "prover"))]
#[cfg(feature = "test-hooks")]
pub(crate) use test_support::{verify_admitting_with_statement_seam, StatementBindingSeam};
