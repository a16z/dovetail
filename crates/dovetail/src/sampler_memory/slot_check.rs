pub(crate) use dovetail_prover::sampler::Stage2Challenges;
pub(crate) use dovetail_prover::sampler_memory::slot_check::SlotCheckKernelFor;

#[cfg(test)]
use super::{
    field_ops::ext_i64,
    layout::{
        PieceLayout, COL_ACCEPT, COL_BYTE, COL_COUNTER, COL_PRODUCTS, COL_SIGN, COL_SLACK,
        COL_V_MINUS, COL_V_PLUS,
    },
    ParamSet, Shape,
};
#[cfg(test)]
use dovetail_proof::{
    field::{Ext2, Fp},
    sumcheck::SumcheckKernel,
};
#[cfg(all(test, feature = "parallel"))]
use dovetail_prover::sampler::tile_size_for;
#[cfg(test)]
pub(crate) use dovetail_prover::sampler::{transpose_half, FLAG_HONEST_PRODS, FLAG_INACTIVE};
#[cfg(test)]
use dovetail_prover::{
    sampler::slot_masks,
    sampler_memory::slot::{bounded_polynomial, PieceLinear},
};
#[cfg(test)]
use jolt_field::{One, Ring, Zero};

#[cfg(test)]
mod bounded_tests;
#[cfg(test)]
mod test_support;

#[cfg(test)]
pub use test_support::evaluate_stage2_summand;
#[cfg(test)]
pub(super) use test_support::{pack_witness, FromDenseWitness};
