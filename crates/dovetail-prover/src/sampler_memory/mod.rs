//! Packed sampler witnesses, read rounds and slot arithmetic.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::inline_always,
    clippy::large_stack_arrays,
    clippy::large_types_passed_by_value,
    clippy::many_single_char_names,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::needless_range_loop,
    clippy::redundant_closure,
    clippy::similar_names,
    clippy::single_match_else,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref,
    clippy::wrong_self_convention
)]

mod field_ops;
mod parallel;
mod read_check;
pub mod slot;
pub mod slot_check;
mod witness;

pub use field_ops::{
    eq_table_into, fold_in_place, lt_table_into, scale_i64, Eval6, Eval8, Reduced,
};
pub use parallel::for_each_tile_with_scratches;
pub use read_check::{validate_shape, ReadCheckKernelFor};
pub use witness::{compact_records, PackedWitness};

#[cfg(feature = "test-support")]
pub mod test_support {
    #[cfg(feature = "parallel")]
    pub use super::parallel::{leaves_the_rest, UNTIMED};
    pub use super::parallel::{map_reduce_with_scratches, map_tiles_ordered};
    pub use super::read_check::{SparseTrace, TraceStep};
}

/// Stable Rust requires a concrete array length. Only the active prefix belongs to P.
pub const MAX_SLOTS: usize =
    <dovetail_types::MlDsa87 as dovetail_types::ParamSet>::SAMPLER_SLOTS_PADDED;
