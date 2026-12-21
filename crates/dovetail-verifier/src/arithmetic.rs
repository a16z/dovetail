//! Arithmetic sum-check replay and terminal equation.

mod replay;
mod terminal;

use dovetail_proof::field::Ext2;
use dovetail_protocol::arithmetic::ArithmeticStageOutput;
pub use replay::{
    draw_record_point, draw_usehint_point, receive_ext2, receive_row_claim,
    verify_arithmetic_rounds_for, Quartic, QuarticRounds,
};
pub use terminal::{
    eval_combined_summand, eval_sampler_w_c, finish_verify_arithmetic_for, PackedWeights,
    PACKED_BLOCK,
};

/// Verifier state from replaying the combined first reduction and `UseHint` rounds.
pub struct PendingArithmeticCheck<const H: usize> {
    pub output: ArithmeticStageOutput<H>,
    terminal: ArithmeticTerminal,
}

/// The final quartic claim and the point and scalars for its `UseHint` terms.
pub struct ArithmeticTerminal {
    pub running_claim: Ext2,
    pub r_uh: Vec<Ext2>,
    pub varsigma: Ext2,
    pub alpha_uh: Ext2,
}
