//! Bit table layouts and linear claims for the batched sum-check.
//!
//! The aggregate runs the [bit test](crate::protocol::bit_test_stage) and opens both commitments together.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::large_const_arrays,
    clippy::many_single_char_names,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::redundant_closure,
    clippy::similar_names,
    clippy::too_many_lines
)]

pub mod claims;
pub mod live_support;
#[cfg(test)]
pub(crate) mod witness;

pub use dovetail_types::bit_table::{draw_addresses, layout, set_roster};
#[cfg(test)]
pub(crate) use dovetail_types::bit_table::{test_layout, HashSchedule};
