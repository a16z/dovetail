//! SampleInBall memory checks. The read check batches the challenge functional
//! `S_c = sum_{a,t} W_c(a,t) c(a,t)`. The slot check shares its record point.
//!
//! The degree-seven slot check has 31 leaves, one per sampler column and draw-byte bit.

#[cfg(test)]
use crate::params::ParamSet;
#[cfg(all(test, feature = "test-hooks"))]
use akita_error::AkitaError;
#[cfg(all(test, feature = "test-hooks"))]
use akita_transcript::ProtocolSiteId;
#[cfg(all(test, any(feature = "prover", feature = "test-hooks")))]
use dovetail_proof::field::Ext2;
#[cfg(all(test, feature = "test-hooks"))]
use dovetail_proof::{
    transcript::{bind_draw_list, challenge_extension_prebound, WorkChannel, DRAW_KIND_EXTENSION},
    work::WorkClass,
};
#[cfg(all(test, feature = "prover"))]
use dovetail_prover::sampler::read::ChallengeFactors;
#[cfg(all(test, feature = "prover"))]
use jolt_field::Zero;

#[cfg(test)]
pub use dovetail_protocol::sampler::SamplerStageOutput;
#[cfg(test)]
use dovetail_protocol::sampler::SAMPLER_COLS;
#[cfg(all(test, feature = "test-hooks"))]
use dovetail_protocol::sampler::{draw_point, STAGE1_DEGREE};
#[cfg(all(test, any(feature = "prover", feature = "test-hooks")))]
use dovetail_protocol::sampler::{draw_site, ADDRESS_VARIABLES};
#[cfg(all(test, any(feature = "prover", feature = "test-hooks")))]
use dovetail_protocol::sampler::{read_check_id, COUNTER_BITS};
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
use dovetail_protocol::sampler::{NUM_PRODUCTS, STAGE2_DEGREE, TOTAL_STAGE2_COLS};
#[cfg(all(test, feature = "prover"))]
use dovetail_protocol::sampler::{READ_CHECK_NS, SLOT_CHECK_NS};

// Keep test spans under the original stage path used by production filters.
#[cfg(all(test, any(feature = "prover", feature = "test-hooks")))]
const TRACE_TARGET: &str = module_path!();
#[cfg(all(test, any(feature = "prover", feature = "test-hooks")))]
mod verifier;

#[cfg(all(test, feature = "prover"))]
use super::arithmetic_stage::ChallengeProduct;
#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_prover::sampler::prove_sampler;
#[cfg(all(test, feature = "prover"))]
use dovetail_prover::sampler::BatchedReadCheckKernel;
#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_prover::sampler::SamplerHooks;
#[cfg(all(test, any(feature = "prover", feature = "test-hooks")))]
use dovetail_verifier::sampler::PendingSamplerCheck;
#[cfg(all(test, any(feature = "prover", feature = "test-hooks")))]
pub(super) use verifier::verify_sampler_for;

// The stage's own copies of the sampler constants are those of the bit-table
// layout.
#[cfg(test)]
const _: () = {
    use crate::bit_table::layout::{
        mldsa44::{SAMPLER_SLOT_BITS, TAU_C},
        SAMPLER_COLUMNS,
    };
    use crate::params::{MlDsa44, MlDsa65, MlDsa87};
    const fn check<P: ParamSet>(tau: usize, bits: usize) {
        assert!(P::TAU == tau);
        assert!(P::SAMPLER_SLOT_BITS == bits);
    }
    check::<MlDsa44>(39, 7);
    check::<MlDsa65>(49, 9);
    check::<MlDsa87>(60, 9);

    assert!(MlDsa44::TAU == TAU_C);
    assert!(MlDsa44::SAMPLER_SLOT_BITS == SAMPLER_SLOT_BITS);
    assert!(SAMPLER_COLS == SAMPLER_COLUMNS);
};

// These memory layout aliases still describe the package's engine.
#[cfg(all(test, feature = "prover"))]
const _: () = {
    use crate::params::MlDsa44;
    use crate::sampler_memory::layout as memory;
    assert!(ADDRESS_VARIABLES == memory::ADDRESS_VARIABLES);
    assert!(MlDsa44::SAMPLER_SLOT_BITS == memory::SLOT_VARIABLES);
    assert!(COUNTER_BITS == memory::COUNTER_BITS);
    assert!(MlDsa44::TAU == memory::STEPS);
    assert!(memory::SLOTS == crate::bit_table::layout::SAMPLER_SLOTS);
};

#[cfg(all(test, feature = "prover"))]
mod test_support;

#[cfg(all(test, feature = "prover"))]
impl SamplerHooks for crate::protocol::prover::NoHooks {
    fn event(self, name: &'static str) {
        crate::protocol::prover::event(name);
    }
}

#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(in crate::protocol) use test_support::{
    sampler_work_offsets, with_sampler_verify_mutations, SamplerCodec,
};

#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::{SamplerFault, SamplerVerifyMutations};

#[cfg(all(test, feature = "prover"))]
mod tests;

#[cfg(all(test, feature = "test-hooks"))]
mod replay;
