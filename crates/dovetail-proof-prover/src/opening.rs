//! Protocol two-group (`G`, `V`) negated-bit Akita PCS commit and open.
//!
//! All committed cells live in `{-1, 0}` (`bit 1 -> -1`, `bit 0 -> 0`).
//! Group `G` commits the selected roster up to the quotient slice. Group `V`
//! commits the quotient and residue. Both groups open in one embedded batched
//! opening on the enclosing Fiat-Shamir channel.

use super::protocol::{OpeningCatalog, ProofProfile};
use super::shared::{MAX_COMMITMENT_BYTES, OPENING_BIND_LABEL};
use akita_cpu_backend::custom_source::{SignedBlockDecoder, SignedBlockPoly};
use akita_error::AkitaError;
use akita_params::BasisMode;
use akita_pcs::{
    BackendRegistry, CommitmentHandle, CpuBackend, FixedFoldRoute, GroupContext,
    PrecommittedGroupProfiles, SelectedProverOpeningData,
};
use akita_serialization::AkitaSerialize;
use akita_types::{AkitaVerifierSetup, CommittedGroup, OpeningClaims, PolynomialGroupClaims};
use dovetail_proof::field::{Ext2, PcsPrime};
use dovetail_proof::transcript::{
    absorb_event, exchange_bytes, send_bytes, ProverChannel, ProverSession,
};
use std::sync::Arc;

/// Serialize a group commitment and exchange it on the prover channel.
pub fn send_commitment(
    channel: &mut ProverSession,
    label: &[u8],
    commitment: &CommittedGroup<PcsPrime>,
) -> Result<(), AkitaError> {
    let mut bytes = Vec::new();
    commitment
        .serialize_compressed(&mut bytes)
        .map_err(|_| AkitaError::InvalidProof)?;
    if bytes.len() > MAX_COMMITMENT_BYTES {
        return Err(AkitaError::InvalidProof);
    }
    let len = u32::try_from(bytes.len()).map_err(|_| AkitaError::InvalidProof)?;
    absorb_event(channel, label, &[])?;
    let mut len_bytes = len.to_le_bytes();
    exchange_bytes(channel, &mut len_bytes)?;
    send_bytes(channel, &bytes);
    Ok(())
}

// Each arm uses the catalog's own configuration through the entire operation.
macro_rules! with_catalog {
    ($profile:expr, |$cat:ident| $operation:expr) => {
        match $profile.opening_catalog() {
            OpeningCatalog::Standard($cat) => $operation,
            OpeningCatalog::Degree1024($cat) => $operation,
        }
    };
}

/// Packed-bit decoder mapping logical bits `{0, 1}` directly to negated cells
/// `{-1, 0}` (`bit 1 -> -1`, `bit 0 -> 0`) without storing a byte per live bit.
struct NegatedBitDecoder {
    words: Arc<Vec<u64>>,
    word_offset: usize,
    live_bits: usize,
    overrides: Vec<(usize, i8)>,
}

// Each sign uses a 2 KiB table of little-endian bit expansions. The
// output for a set bit is -1 in signed rows and 1 in negated binary rows.
const fn byte_rows(one: i8) -> [[i8; 8]; 256] {
    let mut rows = [[0; 8]; 256];
    let mut byte = 0;
    while byte < rows.len() {
        let mut bit = 0;
        while bit < 8 {
            if byte & (1 << bit) != 0 {
                rows[byte][bit] = one;
            }
            bit += 1;
        }
        byte += 1;
    }
    rows
}

impl NegatedBitDecoder {
    /// Write the packed bits before overrides and report whether all are zero.
    #[inline]
    fn unpack<const ONE: i8>(&self, start: usize, out: &mut [i8]) -> bool {
        debug_assert!(start + out.len() <= self.live_bits);
        let rows = const { &byte_rows(ONE) };
        let words = &self.words[self.word_offset..];
        let mut any = 0_u64;
        let mut pos = 0;
        if start.is_multiple_of(64) {
            let (blocks, _) = out.as_chunks_mut::<64>();
            let first = start / 64;
            let packed = &words[first..first + blocks.len()];
            for (&word, dst) in packed.iter().zip(blocks) {
                if word == 0 {
                    dst.fill(0);
                } else {
                    any |= word;
                    let chunks = dst.as_chunks_mut::<8>().0;
                    for (byte, chunk) in word.to_le_bytes().into_iter().zip(chunks) {
                        *chunk = rows[usize::from(byte)];
                    }
                }
            }
            pos = packed.len() * 64;
        }
        for (idx, dst) in (start + pos..).zip(&mut out[pos..]) {
            let bit = (words[idx >> 6] >> (idx & 63)) & 1;
            any |= bit;
            *dst = ONE * bit as i8;
        }
        any == 0
    }
}

impl SignedBlockDecoder for NegatedBitDecoder {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        let end = start + out.len();
        self.unpack::<-1>(start, out);
        for &(cell_idx, val) in &self.overrides {
            if cell_idx >= start && cell_idx < end {
                out[cell_idx - start] = val;
            }
        }
    }

    fn decode_negated_binary_01_i8(
        &self,
        start: usize,
        out: &mut [i8],
    ) -> Option<Result<bool, AkitaError>> {
        let end = start + out.len();
        let all_zero = self.unpack::<1>(start, out);
        if !self.overrides.is_empty() {
            let mut touched = false;
            for &(cell_idx, val) in &self.overrides {
                if cell_idx >= start && cell_idx < end {
                    if val != 0 && val != -1 {
                        return Some(Err(AkitaError::InvalidInput(
                            "negated-bit plane contains coefficient outside {-1, 0}".into(),
                        )));
                    }
                    out[cell_idx - start] = -val;
                    touched = true;
                }
            }
            if touched {
                return Some(Ok(out.iter().all(|&b| b == 0)));
            }
        }
        Some(Ok(all_zero))
    }

    fn exact_extrema_i8(&self, len: usize) -> Option<(i8, i8)> {
        if !self.overrides.is_empty() || len > self.live_bits {
            return None;
        }
        let words = &self.words[self.word_offset..];
        let full_words = len / 64;
        if words[..full_words].iter().any(|&w| w != 0) {
            return Some((-1, 0));
        }
        let rem = len % 64;
        if rem > 0 {
            let mask = (1_u64 << rem) - 1;
            if words[full_words] & mask != 0 {
                return Some((-1, 0));
            }
        }
        Some((0, 0))
    }

    fn borrowed_negated_binary_u64(&self, start: usize, num_bits: usize) -> Option<&[u64]> {
        if !self.overrides.is_empty()
            || !start.is_multiple_of(64)
            || !num_bits.is_multiple_of(64)
            || start.checked_add(num_bits)? > self.live_bits
        {
            return None;
        }
        let word_start = self.word_offset + start / 64;
        let word_len = num_bits / 64;
        self.words.get(word_start..word_start + word_len)
    }
}

/// Prover-side Akita PCS backend and setup for the protocol two-group roster.
pub struct OpeningProver {
    backend: Arc<CpuBackend<PcsPrime, Ext2>>,
    setup: AkitaVerifierSetup<PcsPrime>,
}

impl OpeningProver {
    /// Build the expanded setup and CPU commitment backend for `profile`.
    pub fn new(profile: &ProofProfile) -> Result<Self, AkitaError> {
        let setup = profile.verifier_setup()?;
        let backend = Arc::new(CpuBackend::<PcsPrime, Ext2>::new(Arc::clone(
            setup.expanded(),
        ))?);
        Ok(Self { backend, setup })
    }

    /// Commit the admitted live prefix of `G` from packed `u64` words as negated bits.
    pub fn commit_g(
        &self,
        profile: &ProofProfile,
        words: Arc<Vec<u64>>,
        overrides: Vec<(usize, i8)>,
    ) -> Result<(CommittedGroup<PcsPrime>, CommitmentHandle<PcsPrime, Ext2>), AkitaError> {
        let g_profile = profile.g_profile();
        let num_vars = g_profile.group.num_vars();
        let live_bits =
            g_profile.blocks.live_ring_elements_per_claim * g_profile.inner.matrix.ring_dimension();
        if words.len() < live_bits.div_ceil(64) {
            return Err(AkitaError::InvalidInput(
                "G packed words shorter than live bits".into(),
            ));
        }
        let decoder = Arc::new(NegatedBitDecoder {
            words,
            word_offset: 0,
            live_bits,
            overrides,
        });
        let poly =
            SignedBlockPoly::decoded_i8_live_prefix(decoder, live_bits, live_bits, num_vars)?;
        let source = self.backend.import_source(vec![poly])?;
        let out = with_catalog!(profile, |cat| self.backend.commit(
            cat,
            &source,
            GroupContext::explicit(&g_profile),
        ))?;
        Ok((out.committed_group, out.private_handle))
    }

    /// Test-only: commit pre-challenge table `G` with Akita's prover-side signed
    /// coefficient bound relaxed on the calling thread, so a cell in `[-4, 3]`
    /// outside `[-1, 0]` (such as `-2` or `+1`) is genuinely committed and
    /// opened through Akita's real kernels.
    #[cfg(feature = "test-hooks")]
    pub fn commit_g_relaxed(
        &self,
        profile: &ProofProfile,
        words: Arc<Vec<u64>>,
        overrides: Vec<(usize, i8)>,
    ) -> Result<(CommittedGroup<PcsPrime>, CommitmentHandle<PcsPrime, Ext2>), AkitaError> {
        akita_pcs::false_claim_test_seam::with_relaxed_signed_bound(|| {
            self.commit_g(profile, words, overrides)
        })
    }

    /// Commit the late group `V` (its two slices, `2 * 256 * N` bits at
    /// `word_offset`) directly from packed `u64` words as negated bits, linked
    /// to `g_commitment`.
    pub fn commit_v(
        &self,
        profile: &ProofProfile,
        g_commitment: &CommittedGroup<PcsPrime>,
        words: Arc<Vec<u64>>,
        word_offset: usize,
        overrides: Vec<(usize, i8)>,
    ) -> Result<(CommittedGroup<PcsPrime>, CommitmentHandle<PcsPrime, Ext2>), AkitaError> {
        let v_profile = profile.v_profile();
        let num_vars = v_profile.group.num_vars();
        let live_bits =
            v_profile.blocks.live_ring_elements_per_claim * v_profile.inner.matrix.ring_dimension();
        if words.len().saturating_sub(word_offset) < live_bits.div_ceil(64) {
            return Err(AkitaError::InvalidInput(
                "V packed words shorter than live bits".into(),
            ));
        }
        let decoder = Arc::new(NegatedBitDecoder {
            words,
            word_offset,
            live_bits,
            overrides,
        });
        let poly = SignedBlockPoly::decoded_i8(decoder, live_bits, num_vars)?;
        let source = self.backend.import_source(vec![poly])?;
        let precommitteds =
            PrecommittedGroupProfiles::from_profiles(vec![*g_commitment.profile()])?;
        let out = with_catalog!(profile, |cat| self.backend.commit(
            cat,
            &source,
            GroupContext::scheduler_with_precommitted_groups(&precommitteds),
        ))?;
        Ok((out.committed_group, out.private_handle))
    }

    /// Prove the embedded batched opening of `(G, V)` on `channel`.
    ///
    /// Claims `g_value_neg` and `v_value_neg` are the evaluations of the
    /// committed negated-bit polynomials (`-g_G`, `-g_V`).
    #[allow(clippy::too_many_arguments)]
    pub fn prove_opening(
        &self,
        profile: &ProofProfile,
        g_commitment: CommittedGroup<PcsPrime>,
        g_handle: CommitmentHandle<PcsPrime, Ext2>,
        g_point: Vec<Ext2>,
        g_value_neg: Ext2,
        v_commitment: CommittedGroup<PcsPrime>,
        v_handle: CommitmentHandle<PcsPrime, Ext2>,
        v_point: Vec<Ext2>,
        v_value_neg: Ext2,
        channel: &mut ProverChannel,
    ) -> Result<(), AkitaError> {
        let prepare = tracing::info_span!("dovetail.stage8_opening.ordinary_prepare").entered();
        let slots = profile.prefix_slots();
        let empty = self.backend.export_setup_prefixes(&[])?;
        if empty.setup_seed() != &self.setup.expanded().descriptor().setup_seed {
            return Err(AkitaError::InvalidProof);
        }
        for slot in slots {
            self.backend.prepare_setup_prefix(slot)?;
        }
        let public = self.backend.export_setup_prefixes(slots)?;
        let prefixes = self.backend.import_setup_prefixes(&public, slots)?;
        let claims = OpeningClaims::from_groups(vec![
            PolynomialGroupClaims::new(g_point, vec![g_value_neg], g_commitment)?,
            PolynomialGroupClaims::new(v_point, vec![v_value_neg], v_commitment)?,
        ])?;
        with_catalog!(profile, |cat| {
            let data = SelectedProverOpeningData::from_committed_claims(
                claims,
                vec![g_handle, v_handle],
                cat,
            )?;
            let row = cat.resolve_selection(data.selection())?;
            let mut registry = BackendRegistry::new()?;
            let root = registry.register(self.backend.as_ref(), &prefixes)?;
            let mut route = FixedFoldRoute::new(vec![root; row.schedule().num_fold_levels()]);
            absorb_event(channel, OPENING_BIND_LABEL, profile.manifest_digest())?;
            drop(prepare);
            let _execute =
                tracing::info_span!("dovetail.stage8_opening.ordinary_execute").entered();
            channel.with_opening_prover(|native| {
                akita_pcs::batched_prove_embedded(
                    self.setup.expanded().descriptor(),
                    cat,
                    &registry,
                    data,
                    native,
                    BasisMode::Lagrange,
                    &mut route,
                )
            })?;
        });
        Ok(())
    }

    /// Test-only: prove the embedded batched opening of `(G, V)` using the
    /// library's default independent root-row batching rule
    /// (`IndependentOpeningCfg`).
    #[cfg(feature = "test-hooks")]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_opening_independent_root_row(
        &self,
        profile: &ProofProfile,
        g_commitment: CommittedGroup<PcsPrime>,
        g_handle: CommitmentHandle<PcsPrime, Ext2>,
        g_point: Vec<Ext2>,
        g_value_neg: Ext2,
        v_commitment: CommittedGroup<PcsPrime>,
        v_handle: CommitmentHandle<PcsPrime, Ext2>,
        v_point: Vec<Ext2>,
        v_value_neg: Ext2,
        channel: &mut ProverChannel,
    ) -> Result<(), AkitaError> {
        use super::protocol::IndependentOpeningCatalog;
        let slots = profile.prefix_slots();
        let empty = self.backend.export_setup_prefixes(&[])?;
        if empty.setup_seed() != &self.setup.expanded().descriptor().setup_seed {
            return Err(AkitaError::InvalidProof);
        }
        for slot in slots {
            self.backend.prepare_setup_prefix(slot)?;
        }
        let public = self.backend.export_setup_prefixes(slots)?;
        let prefixes = self.backend.import_setup_prefixes(&public, slots)?;
        let claims = OpeningClaims::from_groups(vec![
            PolynomialGroupClaims::new(g_point, vec![g_value_neg], g_commitment)?,
            PolynomialGroupClaims::new(v_point, vec![v_value_neg], v_commitment)?,
        ])?;
        let catalog = profile.independent_opening_catalog()?;
        match &catalog {
            IndependentOpeningCatalog::Standard(cat) => {
                let data = SelectedProverOpeningData::from_committed_claims(
                    claims,
                    vec![g_handle, v_handle],
                    cat,
                )?;
                let row = cat.resolve_selection(data.selection())?;
                let mut registry = BackendRegistry::new()?;
                let root = registry.register(self.backend.as_ref(), &prefixes)?;
                let mut route = FixedFoldRoute::new(vec![root; row.schedule().num_fold_levels()]);
                absorb_event(channel, OPENING_BIND_LABEL, profile.manifest_digest())?;
                channel.with_opening_prover(|native| {
                    akita_pcs::batched_prove_embedded(
                        self.setup.expanded().descriptor(),
                        cat,
                        &registry,
                        data,
                        native,
                        BasisMode::Lagrange,
                        &mut route,
                    )
                })?;
            }
            IndependentOpeningCatalog::Degree1024(cat) => {
                let data = SelectedProverOpeningData::from_committed_claims(
                    claims,
                    vec![g_handle, v_handle],
                    cat,
                )?;
                let row = cat.resolve_selection(data.selection())?;
                let mut registry = BackendRegistry::new()?;
                let root = registry.register(self.backend.as_ref(), &prefixes)?;
                let mut route = FixedFoldRoute::new(vec![root; row.schedule().num_fold_levels()]);
                absorb_event(channel, OPENING_BIND_LABEL, profile.manifest_digest())?;
                channel.with_opening_prover(|native| {
                    akita_pcs::batched_prove_embedded(
                        self.setup.expanded().descriptor(),
                        cat,
                        &registry,
                        data,
                        native,
                        BasisMode::Lagrange,
                        &mut route,
                    )
                })?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "opening/tests.rs"]
mod tests;
