//! Decode and validate the installed and caller-supplied opening profiles.

use super::{
    check_setup_budget, degree_1024_g, g_shape, installed_entry, prefix_header, protocol_seed,
    refuse_adopted_groups, validate_digit_source_profile, AkitaError, ChunkedWitnessCfg,
    CommitmentConfig, Degree1024OpeningCfg, GroupCommitPhaseParams, OpeningCatalog, OpeningConfig,
    OpeningSlices, ProofProfile, SetupRequirements, TrustedScheduleCatalog, BACKEND_REVISION,
    LINKED_BACKEND_REVISION, MANIFEST_DOMAIN, MANIFEST_SET_TAG, MAX_ARTIFACT_BYTES, MLDSA44_SLICES,
    PACKING_CHALLENGE_DIM, REVISION_BYTES, SMALL_PRIME, SMALL_PRIME_RING,
};
#[cfg(any(test, feature = "test-hooks"))]
use super::{IndependentOpeningCatalog, IndependentOpeningCfg};
use crate::mldsa::admission::{
    admit_canonical, check_work_steps_for, registry_for_seed, small_prime_admits,
};
use sha2::{Digest, Sha256};

pub(super) fn check_revisions<'a>(
    header: &'a [u8],
    declared: Option<&str>,
) -> Result<&'a [u8], AkitaError> {
    let mismatch = || AkitaError::InvalidSetup("ML-DSA commitment catalog mismatch".into());
    let linked = declared
        .filter(|&r| r == BACKEND_REVISION)
        .ok_or_else(mismatch)?;
    if header.get(..REVISION_BYTES) != Some(BACKEND_REVISION.as_bytes())
        || header.get(REVISION_BYTES..2 * REVISION_BYTES) != Some(linked.as_bytes())
    {
        return Err(mismatch());
    }
    Ok(&header[2 * REVISION_BYTES..])
}

pub(super) fn parse_prefix_registry(records: usize, bytes: &[u8]) -> Result<&[u8], AkitaError> {
    let revisions = bytes
        .strip_prefix(prefix_header(records).as_slice())
        .ok_or_else(|| {
            AkitaError::InvalidSetup("invalid protocol prefix registry header".into())
        })?;
    let registry_field = check_revisions(revisions, LINKED_BACKEND_REVISION)?;
    let (len_bytes, framed) = registry_field
        .split_at_checked(4)
        .ok_or_else(|| AkitaError::InvalidSetup("truncated prefix registry".into()))?;
    let len = u32::from_le_bytes(len_bytes.try_into().expect("four bytes")) as usize;
    if len == 0 {
        return Err(AkitaError::InvalidSetup("empty prefix registry".into()));
    }
    let payload = framed
        .get(..len)
        .ok_or_else(|| AkitaError::InvalidSetup("truncated prefix registry".into()))?;
    if framed.len() != len {
        return Err(AkitaError::InvalidSetup("trailing prefix bytes".into()));
    }
    Ok(payload)
}

pub(super) fn validate_g(
    records: usize,
    profile: &GroupCommitPhaseParams,
) -> Result<(), AkitaError> {
    if degree_1024_g(records) {
        return crate::mldsa::aggregate::validate_small_prime_at_degree(profile, 1_024)
            .ok_or_else(|| AkitaError::InvalidSetup("expected small-prime G".into()))?;
    }
    validate_digit_source_profile(profile)
}

/// Application policy for the two installed root roles. The table-key bound
/// stored by the small-prime G producer is 507,780 at every size that uses it.
pub(super) fn check_root_moduli(
    records: usize,
    g: &GroupCommitPhaseParams,
    v: &GroupCommitPhaseParams,
) -> Result<(), AkitaError> {
    let mismatch = || AkitaError::InvalidSetup("protocol root commitment policy mismatch".into());
    if v.inner.matrix.commit_modulus().small_prime().is_some() {
        return Err(mismatch());
    }
    let m = &g.inner.matrix;
    let (rank, width, degree) = g_shape(records);
    if degree_1024_g(records) {
        let prime = m.commit_modulus().small_prime().ok_or_else(mismatch)?;
        if prime.modulus() != SMALL_PRIME
            || m.output_rank() != rank
            || m.ring_dimension() != degree
            || m.input_width() != width
            || m.coeff_linf_bound() != Some(507_780)
            || akita_params::small_modulus_min_rank(prime, 1024, 507_780, width as u64)
                != Some(rank)
        {
            return Err(mismatch());
        }
        return Ok(());
    }
    match (records, m.commit_modulus().small_prime()) {
        (256, None) if MANIFEST_SET_TAG == 44 => Ok(()),
        (256 | 512 | 65_536, None)
            if m.ring_dimension() == degree
                && m.input_width() == width
                && m.output_rank() == rank
                && m.coeff_linf_bound() == Some(507_780) =>
        {
            Ok(())
        }
        (4_096, Some(prime))
            if prime.modulus() == SMALL_PRIME
                && m.output_rank() == rank
                && m.ring_dimension() == degree
                && m.input_width() == width
                && m.coeff_linf_bound() == Some(507_780)
                && small_prime_admits(m)? =>
        {
            Ok(())
        }
        _ => Err(mismatch()),
    }
}

pub(super) fn check_extended_opening(
    g: Option<(akita_params::OpeningMethod, usize)>,
    v_degree: usize,
    terminal_degree: usize,
    fold_degrees: impl IntoIterator<Item = usize>,
) -> Result<(), AkitaError> {
    let (method, digits) =
        g.ok_or_else(|| AkitaError::InvalidSetup("missing protocol G precommitment".into()))?;
    let packing = akita_params::OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension: PACKING_CHALLENGE_DIM,
    };
    if method != packing || digits != 4 || v_degree != SMALL_PRIME_RING {
        return Err(AkitaError::InvalidSetup("wrong G packing or V ring".into()));
    }
    if terminal_degree > SMALL_PRIME_RING || fold_degrees.into_iter().any(|d| d > SMALL_PRIME_RING)
    {
        return Err(AkitaError::InvalidSetup(
            "extended ring domain is exclusive to small-prime G".into(),
        ));
    }
    Ok(())
}

pub(super) fn one_row<Cfg: CommitmentConfig>(
    bytes: &[u8],
    chunking: ChunkedWitnessCfg,
) -> Result<TrustedScheduleCatalog<Cfg>, AkitaError> {
    // Both rows in the regression fixture pass canonical admission individually.
    // Catch an early call even if it would leave the refusal message unchanged.
    #[cfg(test)]
    let admit_canonical = |catalog: TrustedScheduleCatalog<Cfg>| {
        assert_eq!(catalog.len(), 1, "canonical admission before row check");
        admit_canonical(catalog)
    };
    let catalog = TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(bytes, chunking)?;
    if catalog.len() != 1 {
        return Err(AkitaError::InvalidSetup(
            "expected one protocol catalog row".into(),
        ));
    }
    admit_canonical(catalog)
}

impl ProofProfile {
    /// Load and validate the embedded protocol opening profile for `records`.
    pub fn load(records: usize) -> Result<Self, AkitaError> {
        let entry = installed_entry(records).ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "no protocol opening layout installed for {records} records"
            ))
        })?;
        let actual_cat: [u8; 32] = Sha256::digest(entry.catalog).into();
        if actual_cat != entry.catalog_sha256 {
            return Err(AkitaError::InvalidSetup(
                "embedded protocol catalog digest mismatch".into(),
            ));
        }
        let actual_pfx: [u8; 32] = Sha256::digest(entry.prefixes).into();
        if actual_pfx != entry.prefixes_sha256 {
            return Err(AkitaError::InvalidSetup(
                "embedded protocol prefix digest mismatch".into(),
            ));
        }
        Self::decode(records, entry.slices, entry.catalog, entry.prefixes)
    }

    /// Decode and validate a compiled catalog and prefix registry for `records`.
    pub fn from_bytes(
        records: usize,
        catalog_bytes: &[u8],
        prefix_bytes: &[u8],
    ) -> Result<Self, AkitaError> {
        // Only ML-DSA-44 admits its fixed roster at uninstalled sizes.
        let slices = if MANIFEST_SET_TAG == 44 {
            MLDSA44_SLICES
        } else {
            installed_entry(records)
                .ok_or_else(|| {
                    AkitaError::InvalidSetup("unsupported protocol record count".into())
                })?
                .slices
        };
        Self::decode(records, slices, catalog_bytes, prefix_bytes)
    }

    pub(super) fn decode(
        records: usize,
        slices: OpeningSlices,
        catalog_bytes: &[u8],
        prefix_bytes: &[u8],
    ) -> Result<Self, AkitaError> {
        if records < 256 || !records.is_power_of_two() {
            return Err(AkitaError::InvalidSetup(format!(
                "unsupported protocol record count {records}"
            )));
        }
        if catalog_bytes.is_empty()
            || catalog_bytes.len() > MAX_ARTIFACT_BYTES
            || prefix_bytes.is_empty()
            || prefix_bytes.len() > MAX_ARTIFACT_BYTES
        {
            return Err(AkitaError::InvalidSetup(
                "protocol artifact size out of bounds".into(),
            ));
        }
        let (g_vars, v_vars, g_cells, v_cells) = slices.dimensions(records)?;
        let payload = parse_prefix_registry(records, prefix_bytes)?;

        let chunking = ChunkedWitnessCfg::default_non_chunked();
        let catalog = if degree_1024_g(records) {
            OpeningCatalog::Degree1024(one_row::<Degree1024OpeningCfg>(catalog_bytes, chunking)?)
        } else {
            OpeningCatalog::Standard(one_row::<OpeningConfig>(catalog_bytes, chunking)?)
        };
        let row = catalog
            .validated()
            .rows()
            .next()
            .ok_or_else(|| AkitaError::InvalidSetup("empty protocol catalog".into()))?;
        refuse_adopted_groups(row.schedule())?;
        let profiles = row.profiles();
        if profiles.precommitteds.len() != 1 {
            return Err(AkitaError::InvalidSetup(
                "protocol catalog must have exactly one precommitted group (G)".into(),
            ));
        }
        let g_profile = profiles.precommitteds[0];
        let v_profile = profiles.final_group;
        validate_g(records, &g_profile)?;
        validate_digit_source_profile(&v_profile)?;
        if g_profile.group.num_vars() != g_vars
            || g_profile.group.num_polynomials() != 1
            || v_profile.group.num_vars() != v_vars
            || v_profile.group.num_polynomials() != 1
        {
            return Err(AkitaError::InvalidSetup(
                "protocol catalog dimensions mismatch record count".into(),
            ));
        }
        let g_live_cells = g_profile
            .blocks
            .live_ring_elements_per_claim
            .checked_mul(g_profile.inner.matrix.ring_dimension());
        let v_live_cells = v_profile
            .blocks
            .live_ring_elements_per_claim
            .checked_mul(v_profile.inner.matrix.ring_dimension());
        if g_live_cells != Some(g_cells) || v_live_cells != Some(v_cells) {
            return Err(AkitaError::InvalidSetup(
                "protocol catalog live cell count mismatch".into(),
            ));
        }
        check_root_moduli(records, &g_profile, &v_profile)?;
        if degree_1024_g(records) {
            let schedule = row.schedule();
            let root = &schedule.root.params;
            check_extended_opening(
                root.groups()
                    .first()
                    .map(|g| (g.opening.opening_method, g.opening.num_digits_fold)),
                v_profile.inner.matrix.ring_dimension(),
                schedule.terminal.d_a(),
                schedule.recursive_folds.iter().map(|fold| {
                    fold.params
                        .groups()
                        .iter()
                        .map(|g| g.profile.inner.matrix.ring_dimension())
                        .max()
                        .unwrap_or_default()
                }),
            )?;
        }
        let requirements = match &catalog {
            OpeningCatalog::Standard(cat) => {
                check_work_steps_for::<OpeningConfig>(row.schedule(), profiles)?;
                SetupRequirements::from_catalog(cat, g_vars, 2)?
            }
            OpeningCatalog::Degree1024(cat) => {
                check_work_steps_for::<Degree1024OpeningCfg>(row.schedule(), profiles)?;
                SetupRequirements::from_catalog(cat, g_vars, 2)?
            }
        };
        let matrix = requirements.matrix_capacity();
        check_setup_budget(g_vars, matrix.num_field_elements)?;
        let prefixes =
            registry_for_seed(payload, requirements.prefix_slot_ids(), &protocol_seed())?;

        let mut hasher = Sha256::new();
        hasher.update(MANIFEST_DOMAIN);
        hasher.update((records as u64).to_le_bytes());
        hasher.update((catalog_bytes.len() as u64).to_le_bytes());
        hasher.update(catalog_bytes);
        hasher.update((prefix_bytes.len() as u64).to_le_bytes());
        hasher.update(prefix_bytes);
        let digest: [u8; 32] = hasher.finalize().into();

        Ok(Self {
            records,
            catalog,
            g_profile,
            v_profile,
            requirements,
            matrix,
            prefixes,
            digest,
        })
    }

    /// Test-only: reload the same installed `.aks` catalog row under
    /// [`IndependentOpeningCfg`] (differing from [`OpeningCfg`](super::OpeningCfg) solely in
    /// `ROOT_ROW_BATCHING = RootRowBatching::Independent`).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn independent_opening_catalog(&self) -> Result<IndependentOpeningCatalog, AkitaError> {
        let entry = installed_entry(self.records).ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "no protocol opening layout installed for {} records",
                self.records
            ))
        })?;
        let chunking = ChunkedWitnessCfg::default_non_chunked();
        if degree_1024_g(self.records) {
            Ok(IndependentOpeningCatalog::Degree1024(one_row::<
                IndependentOpeningCfg<true>,
            >(
                entry.catalog,
                chunking,
            )?))
        } else {
            Ok(IndependentOpeningCatalog::Standard(one_row::<
                IndependentOpeningCfg<false>,
            >(
                entry.catalog,
                chunking,
            )?))
        }
    }
}
