//! Production stage defaults. The facade supplies its own observers in unit tests.
use crate::{
    arithmetic::{ArithmeticHooks, ArithmeticObserver},
    bit_test::{BitHooks, ProjectionTrial},
    hash::HashHooks,
    native::NativeHooks,
    sampler::SamplerHooks,
};
use akita_error::AkitaError;
use dovetail_bit_test::projection::Forward;
use dovetail_proof::{field::Fp, transcript::ProverSession, work::WorkClass};
use dovetail_types::ParamSet;

#[derive(Default, Clone, Copy)]
pub struct NoHooks;

impl ArithmeticObserver for NoHooks {}
impl ArithmeticHooks for NoHooks {}
impl HashHooks for NoHooks {}
impl NativeHooks for NoHooks {}
impl SamplerHooks for NoHooks {}

/// Section 6.2 and Appendix C, Table 14. Count every nonce, including work misses.
/// Maximum projection work-nonce candidates ($0 \le n < 256$).
pub const PROJECTION_SEED_MAX_CANDIDATES: u32 = 256;

impl<P: ParamSet> BitHooks<P> for NoHooks {
    type Retries = ();
    type Wire = ();
    fn begin_trials(self, _: &mut ProverSession) -> (u32, u32, ()) {
        (
            WorkClass::ProjectionSeed.bits(),
            PROJECTION_SEED_MAX_CANDIDATES,
            (),
        )
    }
    fn prepare_outputs(self, (): &mut (), _: &ProjectionTrial<'_>) -> Result<(), AkitaError> {
        Ok(())
    }
    fn outputs<'a>(self, forward: &'a Forward, (): &'a ()) -> &'a [Fp] {
        &forward.outputs
    }
}
