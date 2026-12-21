//! Input-preparation diagnostics shared by the one-point prover and its tests.

use dovetail_proof::diagnostics::{self, Component, Phase};
use dovetail_types::Error;

pub fn invalid<E: std::error::Error + Send + Sync + 'static>(
    step: Step,
) -> impl FnOnce(E) -> Error {
    move |error| {
        let (phase, component, operation) = step.site();
        diagnostics::record(phase, component, operation, error);
        Error::InvalidProof
    }
}

#[derive(Clone, Copy)]
pub enum Step {
    NativeSignature,
    WitnessRow,
    HashRecord,
    PreparedBatch,
    SamplerTables,
    IntegerBatch,
    HashSourcePreparation,
}

impl Step {
    const fn site(self) -> (Phase, Component, &'static str) {
        match self {
            Self::NativeSignature => (Phase::Preparation, Component::Input, "native signature"),
            Self::WitnessRow => (Phase::Preparation, Component::Input, "witness row"),
            Self::HashRecord => (Phase::Preparation, Component::Input, "hash record"),
            Self::PreparedBatch => (Phase::Preparation, Component::Input, "prepared batch"),
            Self::SamplerTables => (Phase::Preparation, Component::Input, "sampler tables"),
            Self::IntegerBatch => (Phase::Preparation, Component::Input, "integer batch"),
            Self::HashSourcePreparation => (
                Phase::Preparation,
                Component::Input,
                "hash source preparation",
            ),
        }
    }
}
