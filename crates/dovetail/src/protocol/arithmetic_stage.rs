//! First reduction and `UseHint`.
//!
//! The prover computes the quotient and residue slices independently of
//! the keys. It folds the witness in tiles and combines the first reduction
//! and both `UseHint` identities in one degree-four sum-check. The round
//! weights factor into linear and equality terms. The verifier evaluates
//! the weights `W_z`, `W_y` and `W_c` here without reading the keys.

#[cfg(all(test, feature = "prover"))]
use crate::bit_table::claims::eq_table_lsb;
#[cfg(test)]
use crate::bit_table::layout::QUOTIENT_ROWS as LIVE_ROWS;
#[cfg(all(test, feature = "prover"))]
use crate::bit_table::layout::{
    COEFF_BITS, Q_MODULUS, RING_COEFFICIENTS, V_HALF_SHIFT, V_RESIDUE_HALF_SHIFT,
};
#[cfg(test)]
use crate::params::ParamSet;
#[cfg(test)]
use akita_error::AkitaError;
#[cfg(test)]
use dovetail_mldsa::params::Q;
#[cfg(test)]
use dovetail_mldsa_arith::quotient_bridge::ColumnWeights;
#[cfg(test)]
use dovetail_proof::field::Fp;
#[cfg(all(test, feature = "prover"))]
use dovetail_proof::{
    field::encode_ext2,
    transcript::{absorb_event, challenge_extension_prebound, ProverSession, VerifierSession},
    work::WorkClass,
};
#[cfg(test)]
use dovetail_proof::{
    field::Ext2,
    transcript::{bind_draw_list, WorkChannel, DRAW_KIND_EXTENSION},
};
#[cfg(all(test, feature = "prover"))]
use dovetail_types::labels::{arithmetic_leaves_label, arithmetic_start_label};
#[cfg(all(test, feature = "prover"))]
use jolt_field::Ring;
#[cfg(all(test, feature = "prover"))]
use jolt_field::{ExtField, One, Zero};

#[cfg(all(test, feature = "prover"))]
use dovetail_protocol::arithmetic::draw_ext2_vec_worked;
#[cfg(test)]
use dovetail_protocol::arithmetic::response_shift;
#[cfg(test)]
pub use dovetail_protocol::arithmetic::ArithmeticStageOutput;
#[cfg(test)]
use dovetail_protocol::arithmetic::{arithmetic_site, draw_quartic};
#[cfg(test)]
use dovetail_protocol::arithmetic::{compute_kappa_for, quotient_and_residue_offset};

#[cfg(all(test, feature = "prover"))]
mod folding;
// Keep test spans under the original stage path used by production filters.
#[cfg(all(test, feature = "prover"))]
const TRACE_TARGET: &str = module_path!();
#[cfg(test)]
mod verifier;
#[cfg(all(test, feature = "prover"))]
mod witness;

#[cfg(all(test, feature = "prover"))]
pub(super) use dovetail_prover::arithmetic::test_support::contract_challenge_records;
#[cfg(all(test, feature = "prover"))]
pub use dovetail_prover::arithmetic::test_support::{pack_v_quot_record, pack_v_res_record};
#[cfg(all(test, feature = "prover"))]
pub(super) use dovetail_prover::arithmetic::{compute_slices_for, prove_arithmetic_for};
#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_prover::arithmetic::{ArithmeticHooks, ChallengeProduct};
#[cfg(all(test, feature = "prover"))]
impl ArithmeticHooks for crate::protocol::prover::NoHooks {}

#[cfg(test)]
pub use verifier::eval_sampler_w_c;
#[cfg(test)]
pub(super) use verifier::finish_verify_arithmetic_for;
#[cfg(all(test, feature = "prover"))]
pub(super) use verifier::verify_arithmetic_rounds_for;
#[cfg(test)]
use verifier::PendingArithmeticCheck;
#[cfg(all(test, feature = "prover"))]
pub use witness::ArithmeticWitness;

#[cfg(test)]
mod test_support;
#[cfg(all(test, feature = "prover"))]
use dovetail_prover::arithmetic::folding::{
    accum_pair_deg4_0234, bind_witness_pair, build_octet_luts, eq_round_factor_0234,
    eval_deg2_inner, eval_slab_tile, fold_raw_tile, raw_round, FoldedWitness, LimbWeights,
    RecordRow, SuffixCubics, TILE_CELLS,
};
#[cfg(all(test, feature = "prover"))]
use dovetail_prover::arithmetic::test_support::{
    interpolate_deg4, quartet_terms, quartet_weights, send_arithmetic_round, send_ext2,
    QuartetCubic,
};
#[cfg(test)]
use dovetail_verifier::arithmetic::eval_combined_summand;
#[cfg(all(test, feature = "prover"))]
use dovetail_verifier::arithmetic::receive_ext2;
#[cfg(test)]
use dovetail_verifier::arithmetic::PACKED_BLOCK;
#[cfg(all(test, feature = "prover"))]
use folding::try_build_record_rows;
#[cfg(all(test, feature = "prover"))]
use test_support::try_compute_z_and_y_lin_agg;
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) use test_support::{
    last_arithmetic_substage, with_arithmetic_verify_mutations, ArithmeticVerifyMutations,
};
#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::{with_skip_arithmetic_terminal, ArithmeticFault};
#[cfg(test)]
use verifier::PackedWeights;

const TOP_HIGH_PART: i64 = 43;

const _: () = assert!(
    TOP_HIGH_PART
        == dovetail_mldsa::hint_tuple::top_high_part(dovetail_mldsa::ParameterSet::MlDsa44)
);

#[test]
fn quartic_rejects_a_two_bit_only_nonce() {
    use dovetail_proof::transcript::new_verifier_channel;
    let domain = b"quartic-work";
    for (start, expected) in [(512_u16, true), (1024, false)] {
        assert!((start..start + 512).any(|n| {
            let proof = [
                u8::try_from(n & 127).unwrap() | 128,
                u8::try_from(n >> 7).unwrap(),
            ];
            let mut reference = new_verifier_channel(domain, &[], &proof).unwrap();
            bind_draw_list(
                &mut reference,
                [(arithmetic_site(5, 0), DRAW_KIND_EXTENSION)],
            )
            .unwrap();
            if reference.work(4).is_err() {
                return false;
            }
            let mut v = new_verifier_channel(domain, &[], &proof).unwrap();
            assert_eq!(draw_quartic(&mut v, 0).is_ok(), expected);
            true
        }));
    }
    for nonce in 0..128_u8 {
        let proof = [nonce];
        let accepts = |bits| {
            let mut v = new_verifier_channel(domain, &[], &proof).expect("channel");
            bind_draw_list(&mut v, [(arithmetic_site(5, 0), DRAW_KIND_EXTENSION)]).expect("label");
            v.work(bits).is_ok()
        };
        if accepts(2) && !accepts(3) {
            let mut v = new_verifier_channel(domain, &[], &proof).expect("channel");
            assert!(draw_quartic(&mut v, 0).is_err());
            return;
        }
    }
    panic!("expected a two-bit witness");
}

#[cfg(all(test, feature = "prover"))]
mod tests;

// Run the marker-based cases once in the shared test package.
#[cfg(test)]
mod usehint_bit_form;
#[cfg(all(test, feature = "prover"))]
mod wide_records;
#[cfg(test)]
mod wide_reference;
#[cfg(test)]
mod wide_tests;
