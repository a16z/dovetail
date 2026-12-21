//! Private dependencies of the cross-role suites, shared by all three sets.

use crate::protocol::prover::TestProve;
use crate::{Error, StatementFor};

// Prover instrumentation and recorded proof positions.
#[cfg(feature = "test-hooks")]
pub(super) use crate::protocol::{
    arithmetic_stage::ArithmeticFault,
    bit_test_stage::{
        last_bit_test_offsets, last_projection_retry_reason, last_projection_seeds,
        with_forced_projection_failures, CapOverflowMode, ForcedRetryKind,
    },
    sampler_stage::SamplerFault,
};
pub(super) use crate::protocol::{
    bit_test_stage::{last_seed_offset, with_forced_cap_failures},
    hash_stage::{last_hash_stage_offsets, HashFault},
    native_sumcheck::NativeFault,
    prover::{last_v_and_clear_offsets, prove_inner, with_alt_hash_source_for, ProverAttack},
};

// Verifier checks, observations and overrides.
#[cfg(any(feature = "parallel-verifier", feature = "test-hooks"))]
pub(super) use crate::protocol::verifier::message_representatives;
pub(super) use crate::protocol::{
    arithmetic_stage::with_skip_arithmetic_terminal,
    bit_test_stage::{
        last_bit_test_substage, verify_bit_test_for, with_bit_test_verify_mutation,
        BitTestVerifyMutation,
    },
    hash_stage::with_skip_bridge_parity,
    native_sumcheck::{with_native_mutations, NativeVerifyMutations},
    verifier::{last_fail_stage, verify_admitting_with_key_override, with_setup_on_this_thread},
    UNCHECKED,
};
#[cfg(feature = "test-hooks")]
pub(super) use crate::protocol::{
    arithmetic_stage::{
        last_arithmetic_substage, with_arithmetic_verify_mutations, ArithmeticVerifyMutations,
    },
    bit_test_stage::with_projection_seed_work_bits,
    hash_stage::{last_hash_substage, with_skip_bridge_canonical},
    native_sumcheck::NativeDrawTarget,
    sampler_stage::{with_sampler_verify_mutations, SamplerCodec, SamplerVerifyMutations},
    verifier::{
        verify_admitting_with_statement_seam, with_independent_root_row_opening,
        StatementBindingSeam,
    },
};

// Shared fixtures, transcript operations and proof inspection.
#[cfg(feature = "test-hooks")]
pub(super) use crate::protocol::{
    hash_stage::hash_work_offsets,
    native_sumcheck::{native_work_offsets, observed_pair_rounds},
    sampler_stage::sampler_work_offsets,
};
pub(super) use crate::protocol::{
    native_sumcheck::draw_native_for,
    take_transcript_events,
    test_rows::{admitted_key_pair, admitted_signature},
};

/// Honest controls need the same stage observations as the instrumented comparisons.
pub(super) fn prove<P: TestProve>(
    statement: &StatementFor<P>,
    signatures: &[&[u8]],
) -> Result<Vec<u8>, Error> {
    prove_inner(statement, signatures, None, ProverAttack::Honest)
}
