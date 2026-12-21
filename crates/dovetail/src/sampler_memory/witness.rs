#[cfg(test)]
pub(crate) use dovetail_prover::sampler_memory::compact_records;
#[cfg(test)]
pub(crate) use dovetail_prover::sampler_memory::PackedWitness;

#[cfg(test)]
pub(crate) use dense::{DenseWitness, RefreshSlotMasks};

#[cfg(test)]
mod dense;
