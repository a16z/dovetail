//! Read-write memory check for `SampleInBall` with piece-wise
//! one-hot address decomposition and no fraction tree.
//!
//! Each record uses 256 memory cells and the selected padded draw domain.
//! The challenge polynomial `c` is the final memory and is never
//! committed. Each slot commits 16 base bit columns (`ibar[0..6]`, `acc`,
//! `v_plus`, `v_minus`, `sign`, `slk[0..6]`) plus one product bit per
//! non-linear subset of each address piece (`7` products for `2+2+2+2 / 2+2+2`,
//! `12` products for `3+3+2 / 2+2+2`). Each piece's one-hot vector is then
//! linear in committed columns, reducing Stage-2 degree from 11 to 7 (2-bit
//! pieces) or 6 (`3+3+2 / 2+2+2`).
//!
//! All verifiers use the public slot weights and field operations.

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

#[cfg(test)]
pub(crate) mod field_ops;
#[cfg(feature = "prover")]
pub mod layout;
#[cfg(all(test, feature = "prover"))]
pub(crate) mod parallel;
#[cfg(all(test, feature = "prover"))]
pub(crate) mod read_check;

#[cfg(feature = "prover")]
use crate::params::{MlDsa87, ParamSet, Selected};
#[cfg(feature = "prover")]
use dovetail_tables::challenge::derive::layout::SamplerLayout;

#[cfg(feature = "prover")]
pub(crate) trait Shape: ParamSet {
    const SLOTS: usize = Self::SAMPLER_SLOTS_PADDED;
    const BITS: usize = Self::SAMPLER_SLOT_BITS;
    #[cfg(test)]
    const GROUPS: usize = Self::SAMPLER_WORDS_PER_COLUMN;
    const SEED_BYTES: usize = Self::CHALLENGE_SEED_BYTES;
    const PADDED: bool = dovetail_protocol::sampler::layout::has_padding::<Self>();
}
#[cfg(feature = "prover")]
impl<P: ParamSet> Shape for P {}

// The packed rounds consume complete octets. A compact row ends with
// exactly one live octet in its last mask word.
#[cfg(feature = "prover")]
const _: () = {
    use crate::params::{MlDsa44, MlDsa65};
    const fn check<P: ParamSet>() {
        assert!(P::TAU > 0 && P::TAU < 63 && P::TAU <= MlDsa87::TAU);
        assert!(P::LIVE_DRAWS <= MlDsa87::LIVE_DRAWS);
        assert!(P::LIVE_DRAWS == P::SAMPLER_TABLE.cap());
        assert!(P::SLOTS == P::LIVE_DRAWS.next_power_of_two());
        assert!(P::BITS == P::SLOTS.ilog2() as usize);
        assert!(P::LIVE_DRAWS % 64 == if P::PADDED { 8 } else { 0 });
    }
    check::<MlDsa44>();
    check::<MlDsa65>();
    check::<MlDsa87>();
    assert!(MlDsa44::TAU == 39 && MlDsa44::LIVE_DRAWS == 128);
    assert!(MlDsa44::SEED_BYTES == 32 && MlDsa44::SET.params().signature_bytes() == 2420);
    let layout = MlDsa44::SAMPLER_TABLE;
    assert!(layout.cells_per_table() == 1024);
    assert!(
        SamplerLayout::A_CHALLENGE == 0 && SamplerLayout::A_ACCEPT == 512 && layout.a_draw() == 896
    );
    assert!(SamplerLayout::B_SIGN == 0 && layout.b_v() == 64 && layout.b_position() == 192);
};

#[cfg(all(test, feature = "prover"))]
pub(crate) mod slot_check;
#[cfg(all(test, feature = "prover"))]
pub mod witness;

#[cfg(all(test, feature = "prover"))]
mod tests;

#[cfg(test)]
mod live_weights;

#[cfg(test)]
pub(crate) use dovetail_protocol::sampler::fixed_slot_terminal;
