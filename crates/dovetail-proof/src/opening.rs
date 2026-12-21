//! Protocol two-group (`G`, `V`) negated-bit Akita PCS verification.
//!
//! All committed cells live in `{-1, 0}` (`bit 1 -> -1`, `bit 0 -> 0`).
//! Group `G` commits the selected roster up to the quotient slice. Group `V`
//! commits the quotient and residue. Both groups open in one embedded batched
//! opening on the enclosing Fiat-Shamir channel.

use super::protocol::{self, Degree1024OpeningCfg, OpeningCatalog, OpeningConfig, ProofProfile};
use crate::field::{Ext2, PcsPrime};
use crate::transcript::{absorb_event, exchange_bytes, invalidate, receive_bytes, VerifierSession};
use akita_error::AkitaError;
use akita_params::{BasisMode, GroupCommitPhaseParams};
use akita_serialization::AkitaDeserialize;
use akita_types::opening_claims::GroupClaimKind;
use akita_types::proof::commitment::CommittedGroupKind;
use akita_types::{
    AkitaVerifierSetup, CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims,
};
use akita_verifier::{AkitaVerifier, SetupMode, SetupPolicy};

// Akita's ordinary v4 group has a 215-byte profile (including two 71-byte
// matrix descriptors), an optional u32 inner prime, and raw terminal rows.
const ORDINARY_COMMITMENT_BYTES: usize = 215 + akita_params::compression::COMPRESSION_TARGET_BYTES;
/// Maximum encoded group length for both sides of the channel.
pub const MAX_COMMITMENT_BYTES: usize = ORDINARY_COMMITMENT_BYTES + 4;

/// Domain for binding this set’s manifest to the embedded opening.
pub const OPENING_BIND_LABEL: &[u8] = match protocol::MANIFEST_SET_TAG {
    65 => b"dovetail/mldsa65/opening/v1",
    87 => b"dovetail/mldsa87/opening/v1",
    _ => b"dovetail/mldsa44/opening/v1",
};

/// Verify from public group geometry alone that the live prefix of `profile`
/// ends on an exact whole-block boundary (no partly live block) and covers
/// exactly `expected_live_cells` cells.
///
/// The Akita verifier's coefficient-packing point constructor admits a non-multiple
/// live position count and treats the remainder of the partial block as live;
/// enforcing this check on the verifier side guarantees that absent cells above
/// `expected_live_cells` consist strictly of whole absent blocks.
///
/// Akita truncates `live_block_weights` to `0..num_live_blocks`. The prepared
/// point and canonical challenges must agree with the group's live block count,
/// and the ambient challenge vector has length `k_g * num_live_blocks`.
/// Direct openings, affine terms and structured E/T/Z contributions therefore
/// give zero weight to every block outside that prefix.
pub fn check_whole_block_live_prefix(
    profile: &GroupCommitPhaseParams,
    expected_live_cells: usize,
) -> Result<(), AkitaError> {
    let d = profile.inner.matrix.ring_dimension();
    let live_rings = profile.blocks.live_ring_elements_per_claim;
    let pos_per_block = profile.blocks.positions_per_block;
    let live_blocks = profile.blocks.live_blocks;
    if d == 0
        || pos_per_block == 0
        || live_rings == 0
        || !live_rings.is_multiple_of(pos_per_block)
        || live_blocks.checked_mul(pos_per_block) != Some(live_rings)
        || live_rings.checked_mul(d) != Some(expected_live_cells)
    {
        return Err(AkitaError::InvalidSetup(
            "group live prefix is not a whole number of blocks matching expected live cells".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
std::thread_local! {
    static TEST_SKIP_COMMITMENT_LEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Receive and validate a group commitment on the verifier channel.
pub fn receive_commitment(
    channel: &mut VerifierSession<'_>,
    label: &[u8],
    expected_profile: &GroupCommitPhaseParams,
    expected_live_cells: usize,
) -> Result<CommittedGroup<PcsPrime>, AkitaError> {
    check_whole_block_live_prefix(expected_profile, expected_live_cells)?;
    absorb_event(channel, label, &[])?;
    let mut len_bytes = [0_u8; 4];
    exchange_bytes(channel, &mut len_bytes)?;
    let len = u32::from_le_bytes(len_bytes) as usize;
    let expected = if expected_profile
        .inner
        .matrix
        .commit_modulus()
        .small_prime()
        .is_some()
    {
        MAX_COMMITMENT_BYTES
    } else {
        ORDINARY_COMMITMENT_BYTES
    };
    #[cfg(test)]
    if !TEST_SKIP_COMMITMENT_LEN.with(std::cell::Cell::get) && len != expected {
        invalidate(channel);
        return Err(AkitaError::InvalidSize {
            expected,
            actual: len,
        });
    }
    #[cfg(not(test))]
    if len != expected {
        invalidate(channel);
        return Err(AkitaError::InvalidSize {
            expected,
            actual: len,
        });
    }
    let bytes = receive_bytes(channel, len).map_err(|_| {
        invalidate(channel);
        AkitaError::InvalidProof
    })?;
    let mut field = bytes.as_slice();
    let commitment =
        CommittedGroup::<PcsPrime>::deserialize_compressed(&mut field, &()).map_err(|_| {
            invalidate(channel);
            AkitaError::InvalidProof
        })?;
    if !field.is_empty()
        || commitment.profile() != expected_profile
        || !matches!(commitment.kind(), CommittedGroupKind::Ordinary)
    {
        invalidate(channel);
        return Err(AkitaError::InvalidProof);
    }
    Ok(commitment)
}

/// The opening verifier of a profile for an admitted setup: its schedule row
/// admitted and that row's terminal matrices prepared.
pub struct PreparedOpening {
    verifier: OpeningVerifier,
}

enum OpeningVerifier {
    Standard(AkitaVerifier<OpeningConfig>),
    Degree1024(AkitaVerifier<Degree1024OpeningCfg>),
}

// Apply the same operation to either concrete verifier, preserving its type.
macro_rules! with_verifier {
    ($verifier:expr, |$v:ident| $operation:expr) => {
        match $verifier {
            OpeningVerifier::Standard($v) => $operation,
            OpeningVerifier::Degree1024($v) => $operation,
        }
    };
}

/// Bytes of public matrix entries that a [`PreparedOpening`] holds in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldMatrixBytes {
    /// The materialised entries of the shared matrix.
    pub shared_matrix: usize,
    /// The entries of the small-modulus matrices, in every stored form.
    pub small_modulus_matrices: usize,
    /// The transformed terminal matrices of the admitted schedule row.
    pub terminal_matrices: usize,
}

impl HeldMatrixBytes {
    #[must_use]
    pub const fn total(&self) -> usize {
        self.shared_matrix + self.small_modulus_matrices + self.terminal_matrices
    }
}

impl PreparedOpening {
    /// Count the matrix entries this opening verifier holds, in bytes. The
    /// catalog, the prefix registry and the allocator's own overhead are not
    /// counted.
    #[must_use]
    pub fn held_matrix_bytes(&self) -> HeldMatrixBytes {
        let (expanded, terminal_matrices) = with_verifier!(&self.verifier, |v| (
            v.setup().expanded(),
            v.terminal_ntt_cache_bytes()
        ));
        let entry = std::mem::size_of::<PcsPrime>();
        HeldMatrixBytes {
            shared_matrix: expanded.shared_matrix().num_field_elements() * entry,
            small_modulus_matrices: expanded
                .small_modulus_matrices
                .iter()
                .map(|matrix| {
                    matrix.field().num_field_elements() * entry
                        + std::mem::size_of_val(matrix.centered())
                })
                .sum(),
            terminal_matrices,
        }
    }

    /// Test-only: clone the underlying verifier setup to construct an
    /// independent-root-row control verifier without re-expanding matrices.
    #[cfg(feature = "test-hooks")]
    #[must_use]
    pub fn cloned_setup(&self) -> AkitaVerifierSetup<PcsPrime> {
        with_verifier!(&self.verifier, |v| v.setup().clone())
    }
}

/// Test-only prepared opening verifier using the library's default independent
/// root-row batching rule (`IndependentOpeningCfg`).
#[cfg(feature = "test-hooks")]
pub struct PreparedIndependentOpening {
    verifier: IndependentOpeningVerifier,
}

#[cfg(feature = "test-hooks")]
enum IndependentOpeningVerifier {
    Standard(AkitaVerifier<protocol::IndependentOpeningCfg<false>>),
    Degree1024(AkitaVerifier<protocol::IndependentOpeningCfg<true>>),
}

/// Test-only: prepare an opening verifier with the library's default
/// independent root-row rule (`ROOT_ROW_BATCHING = Independent`).
#[cfg(feature = "test-hooks")]
pub fn prepare_opening_independent_root_row(
    profile: &ProofProfile,
    setup: AkitaVerifierSetup<PcsPrime>,
) -> Result<PreparedIndependentOpening, AkitaError> {
    use protocol::IndependentOpeningCatalog;
    let catalog = profile.independent_opening_catalog()?;
    let selection = profile
        .opening_catalog()
        .validated()
        .rows()
        .next()
        .ok_or(AkitaError::InvalidProof)?
        .selection();
    let verifier = match catalog {
        IndependentOpeningCatalog::Standard(cat) => IndependentOpeningVerifier::Standard(
            AkitaVerifier::for_selection(setup, cat, selection, None, SetupMode::Check)?,
        ),
        IndependentOpeningCatalog::Degree1024(cat) => IndependentOpeningVerifier::Degree1024(
            AkitaVerifier::for_selection(setup, cat, selection, None, SetupMode::Check)?,
        ),
    };
    Ok(PreparedIndependentOpening { verifier })
}

/// Test-only: verify the embedded batched opening of `(G, V)` under the
/// library's default independent root-row rule.
#[cfg(feature = "test-hooks")]
#[allow(clippy::too_many_arguments)]
pub fn verify_opening_independent_root_row(
    profile: &ProofProfile,
    opening: &PreparedIndependentOpening,
    g_commitment: &CommittedGroup<PcsPrime>,
    g_expected_live_cells: usize,
    g_point: Vec<Ext2>,
    g_value_neg: Ext2,
    v_commitment: &CommittedGroup<PcsPrime>,
    v_expected_live_cells: usize,
    v_point: Vec<Ext2>,
    v_value_neg: Ext2,
    channel: &mut VerifierSession<'_>,
) -> Result<(), AkitaError> {
    check_whole_block_live_prefix(g_commitment.profile(), g_expected_live_cells)?;
    check_whole_block_live_prefix(v_commitment.profile(), v_expected_live_cells)?;
    let row = profile
        .opening_catalog()
        .validated()
        .rows()
        .next()
        .ok_or(AkitaError::InvalidProof)?;
    let groups = vec![
        PolynomialGroupClaims::new(g_point, vec![g_value_neg], g_commitment)?,
        PolynomialGroupClaims::new(v_point, vec![v_value_neg], v_commitment)?,
    ];
    let expected_profiles = [profile.g_profile(), profile.v_profile()];
    for (claim, expected) in groups.iter().zip(&expected_profiles) {
        if claim.commitment().profile() != expected
            || !matches!(claim.commitment().kind(), CommittedGroupKind::Ordinary)
            || claim.kind() != &GroupClaimKind::Ordinary
            || claim.point().len() != expected.group.num_vars()
            || claim.evaluations().len() != expected.group.num_polynomials()
        {
            invalidate(channel);
            return Err(AkitaError::InvalidProof);
        }
    }
    let statement = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(groups)?)?;
    absorb_event(channel, OPENING_BIND_LABEL, profile.manifest_digest())?;
    let pending = match &opening.verifier {
        IndependentOpeningVerifier::Standard(v) => v.batched_verify_embedded(
            channel.native_mut(),
            statement,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        ),
        IndependentOpeningVerifier::Degree1024(v) => v.batched_verify_embedded(
            channel.native_mut(),
            statement,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        ),
    }?;
    consume_stateless_eof(pending);
    Ok(())
}

/// Admit the profile's schedule row for `setup` and prepare its terminal
/// matrices. A function of the profile and the setup alone: no commitment,
/// claim or channel byte enters it, so a caller may run it on a pool job
/// before the transcript reaches the opening. [`verify_opening`] reports its
/// refusal in the opening's own order.
pub fn prepare_opening(
    profile: &ProofProfile,
    setup: AkitaVerifierSetup<PcsPrime>,
) -> Result<PreparedOpening, AkitaError> {
    let _prepare = tracing::info_span!("dovetail.stage8_opening.ordinary_prepare").entered();
    let catalog = profile.opening_catalog();
    let selection = catalog
        .validated()
        .rows()
        .next()
        .ok_or(AkitaError::InvalidProof)?
        .selection();
    let verifier = match catalog {
        OpeningCatalog::Standard(cat) => OpeningVerifier::Standard(AkitaVerifier::for_selection(
            setup,
            cat.clone(),
            selection,
            None,
            SetupMode::Check,
        )?),
        OpeningCatalog::Degree1024(cat) => OpeningVerifier::Degree1024(
            AkitaVerifier::for_selection(setup, cat.clone(), selection, None, SetupMode::Check)?,
        ),
    };
    Ok(PreparedOpening { verifier })
}

/// Verify the embedded batched opening of `(G, V)` on the verifier channel
/// with the result of [`prepare_opening`]. A refusal of the preparation is
/// reported after the live-prefix checks of the two groups and before any
/// claim is built, where a verifier that prepares in place meets it.
///
/// The caller must pass the negated-bit claims `(-g_G, -g_V)` matching the
/// committed `{-1, 0}` encoding and check final channel EOF afterwards.
#[allow(clippy::too_many_arguments)]
pub fn verify_opening(
    profile: &ProofProfile,
    opening: Result<PreparedOpening, AkitaError>,
    g_commitment: &CommittedGroup<PcsPrime>,
    g_expected_live_cells: usize,
    g_point: Vec<Ext2>,
    g_value_neg: Ext2,
    v_commitment: &CommittedGroup<PcsPrime>,
    v_expected_live_cells: usize,
    v_point: Vec<Ext2>,
    v_value_neg: Ext2,
    channel: &mut VerifierSession<'_>,
) -> Result<(), AkitaError> {
    check_whole_block_live_prefix(g_commitment.profile(), g_expected_live_cells)?;
    check_whole_block_live_prefix(v_commitment.profile(), v_expected_live_cells)?;
    let opening = opening?;
    verify_checked_opening(
        profile,
        &opening,
        g_commitment,
        g_point,
        g_value_neg,
        v_commitment,
        v_point,
        v_value_neg,
        channel,
    )
}

/// [`verify_opening`] with an opening verifier that the caller keeps: it is
/// read, not consumed, so one [`PreparedOpening`] serves any number of
/// proofs of its profile. Every check of [`verify_opening`] runs in the same
/// order; the refusal of a failed preparation has no place here because the
/// caller holds a prepared value.
#[allow(
    clippy::too_many_arguments,
    reason = "the arguments of verify_opening, with the prepared value by reference"
)]
pub fn verify_opening_prepared(
    profile: &ProofProfile,
    opening: &PreparedOpening,
    g_commitment: &CommittedGroup<PcsPrime>,
    g_expected_live_cells: usize,
    g_point: Vec<Ext2>,
    g_value_neg: Ext2,
    v_commitment: &CommittedGroup<PcsPrime>,
    v_expected_live_cells: usize,
    v_point: Vec<Ext2>,
    v_value_neg: Ext2,
    channel: &mut VerifierSession<'_>,
) -> Result<(), AkitaError> {
    check_whole_block_live_prefix(g_commitment.profile(), g_expected_live_cells)?;
    check_whole_block_live_prefix(v_commitment.profile(), v_expected_live_cells)?;
    verify_checked_opening(
        profile,
        opening,
        g_commitment,
        g_point,
        g_value_neg,
        v_commitment,
        v_point,
        v_value_neg,
        channel,
    )
}

/// The opening after the live-prefix checks of the two groups: the claims,
/// their profile and kind checks, the binding event and the embedded batched
/// verification.
#[allow(
    clippy::too_many_arguments,
    reason = "two commitments, each with its live cells, point and value, beside the profile, the prepared value and the channel"
)]
fn verify_checked_opening(
    profile: &ProofProfile,
    opening: &PreparedOpening,
    g_commitment: &CommittedGroup<PcsPrime>,
    g_point: Vec<Ext2>,
    g_value_neg: Ext2,
    v_commitment: &CommittedGroup<PcsPrime>,
    v_point: Vec<Ext2>,
    v_value_neg: Ext2,
    channel: &mut VerifierSession<'_>,
) -> Result<(), AkitaError> {
    let PreparedOpening { verifier } = opening;
    let claims = tracing::info_span!("dovetail.stage8_opening.ordinary_claims").entered();
    let row = profile
        .opening_catalog()
        .validated()
        .rows()
        .next()
        .ok_or(AkitaError::InvalidProof)?;
    let groups = vec![
        PolynomialGroupClaims::new(g_point, vec![g_value_neg], g_commitment)?,
        PolynomialGroupClaims::new(v_point, vec![v_value_neg], v_commitment)?,
    ];
    let expected_profiles = [profile.g_profile(), profile.v_profile()];
    for (claim, expected) in groups.iter().zip(&expected_profiles) {
        if claim.commitment().profile() != expected
            || !matches!(claim.commitment().kind(), CommittedGroupKind::Ordinary)
            || claim.kind() != &GroupClaimKind::Ordinary
            || claim.point().len() != expected.group.num_vars()
            || claim.evaluations().len() != expected.group.num_polynomials()
        {
            invalidate(channel);
            return Err(AkitaError::InvalidProof);
        }
    }
    let statement = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(groups)?)?;
    absorb_event(channel, OPENING_BIND_LABEL, profile.manifest_digest())?;
    drop(claims);
    let _execute = tracing::info_span!("dovetail.stage8_opening.ordinary_execute").entered();
    let pending = with_verifier!(verifier, |v| v.batched_verify_embedded(
        channel.native_mut(),
        statement,
        BasisMode::Lagrange,
        SetupPolicy::Check(None),
    ))?;
    consume_stateless_eof(pending);
    Ok(())
}

const _: () = {
    assert!(std::mem::size_of::<akita_types::PendingEof>() == 0);
    assert!(!std::mem::needs_drop::<akita_types::PendingEof>());
};

#[allow(clippy::needless_pass_by_value)]
fn consume_stateless_eof(pending: akita_types::PendingEof) {
    let akita_types::PendingEof { .. } = pending;
}

#[cfg(test)]
const ROOT_POLICY_TEST_SIZES: [usize; 4] = [256, 1_024, 4_096, 32_768];

#[cfg(test)]
#[path = "opening/commitment_kind_tests.rs"]
mod commitment_kind_tests;
