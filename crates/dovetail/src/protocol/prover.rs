//! Protocol ML-DSA aggregate prover on signed records.
//!
//! Pipeline order (matching `verifier.rs` identically):
//! 1. Load the embedded profile, admit the keys and prepare
//!    record rows (`RecordRowsFor::write_slices`), build Akita PCS setup & backend.
//! 2. Witness preparation (`dovetail.witness`):
//!    - `RecordRowsFor::prepare_protocol_with`
//!    - `PackedWitness::from_sampler_tables` (`dovetail.witness.sample_in_ball`)
//!    - Fill `G` (282, 382 or 498 slices, including alignment)
//! 3. Commit `G` once as negated bits `{-1, 0}` via `NegatedBitDecoder` (zero
//!    byte-table allocation) and absorb `G`'s commitment into the transcript.
//! 4. Hash GKR (12-round) + binary batching + single-point binary-to-prime
//!    lift (9-bit work step, masked strictly to `H` slices), running
//!    directly after `G` is absorbed (paper stage order).
//! 5. Native degree-6 sum-check over `F_{q^6}` -> derive key-independent
//!    `ColumnWeights` -> compute integer quotients `V` and centered residues `v`
//!    -> fill two-slice `V` (quotient then residue) -> commit `V`
//!    as negated bits `{-1, 0}` and absorb -> send six clear quotients `V_{2,t}`.
//! 6. Arithmetic stage: combined degree-4 First-Reduction + UseHint (`U1..U2`)
//!    sum-check yielding F1 (5) + F2 (6 or 4) + shared `(rho, rho_r, tau_F7, S_c)`.
//! 7. Sampler read check with batched `beta_B W_c c` and slot check
//!    sharing `rho`, yielding F3 (23) + F4 (8) + F5 (1).
//! 8. Bit test and batched sum-check (46 or 44 `F1..F8` + 6
//!    second-reduction residue ties + 160 projection rows) over all `d_U` variables.
//! 9. Single embedded batched Akita PCS opening of `(G, V)` to `(-g_G, -g_V)`.
//! 10. Encode the Dovetail v1 proof envelope.

#[cfg(test)]
use super::arithmetic_stage::ArithmeticFault;
#[cfg(all(test, feature = "prover"))]
use super::binding;
#[cfg(test)]
use super::bit_test_stage::BitTestFault;
#[cfg(all(test, feature = "prover"))]
use super::bit_test_stage::{CapOverflowMode, NonBitCellShift};
#[cfg(test)]
use super::hash_stage;
#[cfg(test)]
use super::hash_stage::HashFault;
#[cfg(test)]
use super::native_sumcheck::ClearQuotients;
#[cfg(test)]
use super::native_sumcheck::NativeFault;
#[cfg(test)]
use super::sampler_stage::SamplerFault;
#[cfg(test)]
use super::{arithmetic_stage, bit_test_stage, note_transcript_event};
#[cfg(test)]
use crate::bit_table::claims::LinearPoints;
use crate::bit_table::layout::OPENING_LAYOUT;
#[cfg(all(test, feature = "prover"))]
use crate::bit_table::layout::{QUOTIENT_ROWS, RECORD_WORDS, RING_COEFFICIENTS, SAMPLER_COLUMNS};
use crate::commitment::{
    SELECTED_LOW as LOW, SELECTED_RESPONSE as RESPONSE, SELECTED_SLACK as SLACK,
};
#[cfg(test)]
use crate::params::ParamSet;
#[cfg(all(test, feature = "prover"))]
use crate::sampler_memory::layout::{PieceLayout, COL_PRODUCTS};
#[cfg(test)]
use crate::{statement::StatementViewFor, Error};
use crate::{
    SELECTED_LOW_PLANES, SELECTED_OMEGA, SELECTED_RESPONSE_PLANES, SELECTED_ROWS, SELECTED_SET,
};
#[cfg(test)]
use dovetail_commitment::mldsa::aggregate::range_bits::{FAMILY_LOW, FAMILY_RESPONSE};
#[cfg(test)]
use dovetail_mldsa_arith::{
    extension::{Ext6, DEGREE},
    quotient_bridge::clear_quotients,
};
#[cfg(test)]
use dovetail_proof::field::Ext2;
#[cfg(test)]
use dovetail_proof::field::Gf128;
#[cfg(test)]
use dovetail_prover::preparation::map_akita;
#[cfg(test)]
use dovetail_prover::preparation::test_support::{
    early_regions, fill_hash_slices, fill_range_module_slices, fill_sampler_slices,
    fill_usehint_and_slack_slices, pack_predicates, RANGE_TILE_RECORDS,
};
#[cfg(test)]
use dovetail_tables::public::StoredKeys;
#[cfg(test)]
use dovetail_tables::{batch_layout::Column, profile::LaneProfile};
#[cfg(test)]
use jolt_field::{ExtField, Ring};

const _: () = {
    let layout = &OPENING_LAYOUT;
    assert!(layout.h_slices == layout.off_z);
    assert!(layout.h_slices == crate::SELECTED_HASH_SLICES);
    assert!(layout.h_cube_slice_bits == crate::SELECTED_HASH_SLICE_VARIABLES);
    assert!(layout.off_misc - layout.off_sampler == crate::SELECTED_SAMPLER_SLICES);
    assert!(layout.v_slice == (layout.off_misc + 1).next_multiple_of(2));
    assert!(layout.off_l - layout.off_z == crate::SELECTED_COLUMNS * SELECTED_RESPONSE_PLANES);
    assert!(layout.off_uh - layout.off_l == SELECTED_ROWS * SELECTED_LOW_PLANES);
    assert!(layout.off_sampler - layout.off_uh == 3 * SELECTED_ROWS);
    assert!(layout.v_slice == crate::SELECTED_QUOTIENT_SLICE);
    assert!(layout.live_slices == layout.v_slice + 2);
    assert!(RESPONSE.bits as usize == SELECTED_RESPONSE_PLANES);
    assert!(LOW.bits as usize == SELECTED_LOW_PLANES);
    assert!(SLACK.top as u64 == SELECTED_OMEGA);
    assert!(
        super::binding::parameter_set_tag(SELECTED_SET)
            == crate::commitment::protocol::MANIFEST_SET_TAG
    );
};

#[cfg(all(test, feature = "prover"))]
mod test_support;

#[cfg(all(test, feature = "prover"))]
use test_support::LAST_V_AND_CLEAR_OFFSETS;
#[cfg(all(test, feature = "prover"))]
pub(crate) use test_support::{last_v_and_clear_offsets, with_alt_hash_source_for, ProverAttack};

#[cfg(test)]
mod hooks;

#[cfg(test)]
pub(crate) trait TestProve: dovetail_prover::Prove {
    fn prove_with_stored_keys(
        statement: StatementViewFor<'_, Self>,
        signatures: &[&[u8]],
        stored: Option<StoredKeys<'_>>,
    ) -> Result<dovetail_prover::ProverOutput, Error> {
        Self::prove_with_hooks(statement, signatures, stored, NoHooks)
    }

    fn prove_batch(
        statement: StatementViewFor<'_, Self>,
        signatures: &[&[u8]],
        stored: Option<StoredKeys<'_>>,
        attack: ProverAttack,
    ) -> Result<dovetail_prover::ProverOutput, Error>;
}

#[cfg(test)]
impl<P: dovetail_prover::Prove> TestProve for P
where
    hooks::TestHooks: dovetail_prover::pipeline::StageHooks<P>,
{
    fn prove_batch(
        statement: StatementViewFor<'_, Self>,
        signatures: &[&[u8]],
        stored: Option<StoredKeys<'_>>,
        attack: ProverAttack,
    ) -> Result<dovetail_prover::ProverOutput, Error> {
        P::prove_with_hooks(statement, signatures, stored, hooks::TestHooks::new(attack))
    }
}

// Unit tests observe ordinary arithmetic folds and sampler events too.
#[cfg(test)]
#[derive(Default, Clone, Copy)]
pub(super) struct NoHooks;

#[cfg(test)]
pub(crate) use super::note_transcript_event as event;

#[cfg(test)]
pub(crate) fn prove_inner<P: TestProve>(
    statement: &crate::statement::StatementFor<P>,
    signatures: &[&[u8]],
    stored: Option<StoredKeys<'_>>,
    attack: ProverAttack,
) -> Result<Vec<u8>, Error> {
    Ok(P::prove_batch(statement.into(), signatures, stored, attack)?.proof)
}

#[test]
fn marker_provers_reject_missing_signatures() {
    use crate::params::{MlDsa44, MlDsa65, MlDsa87};
    use crate::statement::{PublicRecordFor, StatementFor};

    fn check<P: TestProve>() {
        let key = vec![0; crate::public_key_bytes(P::SET)];
        let record = PublicRecordFor::<P>::new(&key, &[]).unwrap();
        let statement = StatementFor::new(vec![record; P::installed_record_counts()[0]]).unwrap();
        assert!(matches!(
            <P as TestProve>::prove_with_stored_keys((&statement).into(), &[], None),
            Err(Error::InvalidProof)
        ));
        assert!(matches!(
            <P as dovetail_prover::Prove>::prove_with_stored_keys((&statement).into(), &[], None),
            Err(Error::InvalidProof)
        ));
    }

    check::<MlDsa44>();
    check::<MlDsa65>();
    check::<MlDsa87>();
}

#[cfg(test)]
mod fill_hash_slices_tests;

#[cfg(test)]
mod signed_writer_tests;

#[cfg(test)]
mod packed_table_tests;
