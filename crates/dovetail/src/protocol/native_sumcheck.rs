//! Native module-congruence sum-check over `F_{q^6}`, clear quotients, and
//! verifier dot-form terminal check for the protocol wide-fold
//! linear-weights format.
//!
//! Replaces the first `k = log2(M)` multilinear record rounds with one
//! univariate round of degree `2M - 2` over the grid `D_M = {0, ..., M - 1}`
//! (`M = WIDE_FOLD`), partitioning the `N = 2^l` records into `Q = N / M`
//! contiguous blocks `Mq + m`. Because the module congruence vanishes on each
//! honest record individually, the univariate polynomial vanishes on all `M`
//! grid points, so the prover sends only the `M - 1` off-grid evaluations at
//! `{M, ..., 2M - 2}` computed in the base field `F_q`, and the verifier
//! imposes the `M` grid zeros by division-free Lagrange interpolation at
//! `r_top`, followed by the tail, block and slot quadratic rounds over `E`.

use crate::params::ParamSet;
#[cfg(all(test, feature = "prover"))]
use akita_error::AkitaError;
#[cfg(all(test, feature = "prover"))]
use akita_transcript::ProofChannel;
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
use akita_transcript::ProtocolSiteId;
#[cfg(all(test, feature = "prover"))]
use dovetail_mldsa::params::Q;
use dovetail_mldsa::params::RING_DEGREE;
#[cfg(all(test, feature = "prover"))]
use dovetail_mldsa_arith::extension::{equality_table, Ext6};
use dovetail_mldsa_arith::{extension::DEGREE, quotient_native::draw_blocks};
#[cfg(all(test, feature = "prover"))]
use dovetail_mldsa_arith::{
    quotient_bridge::MAX_RECORD_VARIABLES, quotient_native::sample_elements,
};
#[cfg(all(test, feature = "prover"))]
use dovetail_proof::transcript::{absorb_event, challenge_block, challenge_block_prebound};
#[cfg(all(test, feature = "prover"))]
use dovetail_types::labels::native_draw_label;

#[cfg(all(test, feature = "prover"))]
mod prover;
#[cfg(all(test, feature = "prover"))]
mod verifier;

#[cfg(all(test, feature = "prover"))]
const TRACE_TARGET: &str = module_path!();

#[cfg(all(test, feature = "prover"))]
pub(crate) use prover::prove_native_sumcheck_for;
#[cfg(all(test, feature = "prover"))]
pub(super) use prover::NativeWitness;
#[cfg(all(test, feature = "prover"))]
pub(crate) use verifier::{
    receive_clear_for, verify_native_rounds_for, verify_native_terminal_with_keys_for, KeyPass,
};

#[cfg(all(test, feature = "prover"))]
mod test_support;

#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(super) use test_support::observed_pair_rounds;
#[cfg(all(test, feature = "prover"))]
use test_support::send_noncanonical_ext6;
#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::NativeFault;
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) use test_support::{native_work_offsets, NativeDrawTarget};
#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::{
    snapshot_native_mutations, with_native_mutations, NativeVerifyMutations,
};

const _: () = {
    use crate::params::Selected;

    assert!(Selected::SET as isize == crate::SELECTED_SET as isize);
    assert!(Selected::K == crate::SELECTED_ROWS);
    assert!(Selected::L == crate::SELECTED_COLUMNS);
    assert!(Selected::MATRIX_POLYS == crate::SELECTED_MATRIX_POLYS);
    assert!(Selected::LIVE_ROW_CELLS == crate::SELECTED_LIVE_ROW_CELLS);
    assert!(Selected::CELLS_PER_RECORD == crate::SELECTED_CELLS_PER_RECORD);
    assert!(Selected::CELL_VARIABLES == crate::SELECTED_CELL_VARIABLES);
    assert!(Selected::BLOCK_VARIABLES == crate::SELECTED_BLOCK_VARIABLES);
};

#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_protocol::native::{eval_wide_round, lagrange_grid, wide_record_weights};

#[cfg(all(test, feature = "prover"))]
pub use dovetail_protocol::native::batched_target;
#[cfg(test)]
pub use dovetail_protocol::native::ClearQuotients;
#[cfg(all(test, feature = "prover"))]
pub use dovetail_protocol::native::NativeDraws;
#[cfg(all(test, feature = "prover"))]
use dovetail_protocol::native::CLEAR_WORDS;
#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_protocol::native::WIDE_EVALS;
#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_protocol::native::WIDE_FOLD;
#[cfg(test)]
pub(crate) use dovetail_protocol::native::WIDE_FOLD_LOG;
#[cfg(all(test, feature = "prover"))]
use dovetail_protocol::native::{native_site, SINGLE_ELEMENT_BYTES};
#[cfg(all(test, feature = "prover"))]
pub type NativeRoundOutput = dovetail_protocol::native::NativeRoundOutput<RoundDiagnostics>;
#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundDiagnostics {
    transformed: (Vec<u32>, Vec<u32>, Vec<Ext6>),
    coefficients: Vec<[u32; DEGREE]>,
    tables: [Vec<Ext6>; 6],
    factors: [Ext6; 3],
    off_grid: [Ext6; WIDE_EVALS],
}

#[cfg(all(test, feature = "prover"))]
pub(crate) use dovetail_prover::native::send_clear_for;
#[cfg(all(test, feature = "prover"))]
pub(super) use test_support::{send_canonical, send_for};
#[cfg(all(test, feature = "prover"))]
const Q64: u64 = Q as u64;
#[cfg(all(test, feature = "prover"))]
use dovetail_prover::native::test_support::OFF_GRID_MOD_Q;

#[cfg(all(test, feature = "prover"))]
pub(crate) fn draw_native_for<P: ParamSet, C: ProofChannel + ?Sized>(
    records: usize,
    channel: &mut C,
) -> Result<NativeDraws, AkitaError> {
    dovetail_protocol::native::draw_native_for::<P, C>(records, channel, |block| {
        test_support::alter_initial_block(block);
    })
}

#[cfg(all(test, feature = "prover"))]
fn draw_ext6_element_prebound<C: ProofChannel + ?Sized>(
    channel: &mut C,
    stage: u32,
    round: u32,
) -> Result<Ext6, AkitaError> {
    let mut block: [u8; SINGLE_ELEMENT_BYTES] =
        challenge_block_prebound(channel, native_site(stage, round))?;
    test_support::alter_prebound_block(stage, round, &mut block);
    Ext6::sample(&block).ok_or(AkitaError::InvalidProof)
}

#[cfg(all(test, feature = "prover"))]
pub(crate) fn draw_pair_for<P: ParamSet, C: ProofChannel + ?Sized>(
    channel: &mut C,
) -> Result<[Ext6; 2], AkitaError> {
    dovetail_protocol::native::draw_pair_for::<P, C>(channel, |stage, block| {
        test_support::alter_pair_block(stage, block);
    })
}

// Check every marker, including those outside the current engine. The
// four-row unroll is common to all sets and only ML-DSA-44 is square.
const fn check_native_geometry<P: ParamSet>() {
    use dovetail_mldsa::ParameterSet;
    use dovetail_mldsa_arith::{
        quotient_bridge::native_bounds_hold,
        quotient_native::{packed_key_bytes, MAX_ROWS, PACKED_POLY_BYTES},
    };

    let p = P::SET.params();
    assert!(native_bounds_hold(P::SET, P::K, P::L));
    assert!(P::K == p.k() && P::L == p.l());
    assert!(P::K >= 4 && P::K <= MAX_ROWS);
    // integer_bounds checks each marker's committed plane weights against
    // record_cell_limits. The square engine also uses the original bridge limits.
    match P::SET {
        ParameterSet::MlDsa44 => {
            use dovetail_mldsa_arith::quotient_bridge::{
                record_cell_limits, LIFTED_LIMIT, RESPONSE_LIMIT,
            };
            assert!(P::L == P::K && P::K == 4);
            let (response, lifted) = record_cell_limits(P::SET);
            assert!(response == RESPONSE_LIMIT && lifted <= LIFTED_LIMIT);
        }
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => assert!(P::L < P::K),
    }
    let blocks = p.k().next_power_of_two();
    assert!(P::ROSTER.padded_blocks == blocks && P::BLOCKS == blocks);
    assert!(1_usize << P::BLOCK_VARIABLES == blocks);
    assert!(P::CELLS_PER_RECORD == blocks * RING_DEGREE);
    assert!(P::CELL_VARIABLES == P::BLOCK_VARIABLES + crate::bit_table::layout::COEFF_BITS);
    assert!(1_usize << P::CELL_VARIABLES == blocks * RING_DEGREE);
    assert!(P::LIVE_ROW_CELLS == p.k() * RING_DEGREE);
    assert!(P::MATRIX_POLYS == p.k() * p.l());
    let key_bytes = (P::MATRIX_POLYS + P::K) * PACKED_POLY_BYTES;
    assert!(key_bytes == packed_key_bytes(P::SET));
    assert!(P::GAMMA2_I32 > 0 && P::TWO_GAMMA2 == 2 * P::GAMMA2_I32);
    // All admitted nonempty tails fit in one more block of candidates.
    let total = P::LIVE_ROW_CELLS + RING_DEGREE / DEGREE;
    assert!(draw_blocks(total) == DEGREE * P::K + 3);
}

const _: () = {
    use crate::bit_table::layout::{COEFF_BITS, V_BITS_PER_ROW, V_RESIDUE_BITS};
    use crate::params::{MlDsa44, MlDsa65, MlDsa87};
    use dovetail_mldsa_arith::quotient_bridge::{QUOTIENT_BITS, RESIDUE_BITS};
    use dovetail_mldsa_arith::{quotient_bridge::native_bounds_hold, quotient_native::MAX_ROWS};
    assert!(RING_DEGREE == 1 << 8 && RING_DEGREE == 1 << COEFF_BITS);
    assert!(V_BITS_PER_ROW == QUOTIENT_BITS as usize);
    assert!(V_RESIDUE_BITS == RESIDUE_BITS as usize);
    check_native_geometry::<MlDsa44>();
    check_native_geometry::<MlDsa65>();
    check_native_geometry::<MlDsa87>();
    assert!(native_bounds_hold(MlDsa87::SET, MAX_ROWS, MlDsa87::L));
};

// Run all three markers once across the private engine packages.
#[cfg(all(test, feature = "prover"))]
mod tests;
