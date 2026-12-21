//! Two-group negated-bit opening profile for the selected ML-DSA set.
//!
//! Group 0 (`G`): 282, 382 or 498 live 256-bit-per-record slices inside a 512-slice cube
//! (`num_vars = 17 + log2(N)`), committed before challenges as cells in `{-1, 0}`
//! (`log_commit_bound = 1`).
//! Group 1 (`V`): 2 live slices (`num_vars = 9 + log2(N)`), committed after the
//! native sum-check challenges as cells in `{-1, 0}` (`log_commit_bound = 1`).
//! Both groups open at one point `r*` (for `G`) and `(r*_i, r*_t, r*_slice[0])`
//! (for `V`) in one batched opening.
//!
//! # Dovetail prefix registry version 1
//!
//! All three ML-DSA sets use the same `.pfx` layout. Offsets start at zero.
//! Integers are unsigned and little-endian.
//!
//! | Offset | Bytes | Field |
//! | ---: | ---: | --- |
//! | 0 | 8 | ASCII `DOVETAIL` |
//! | 8 | 2 | Version 1 (`01 00`) |
//! | 10 | 1 | Set tag (decimal 44, 65 or 87) |
//! | 11 | 8 | Record count |
//! | 19 | 40 | Approved Akita revision in ASCII hex |
//! | 59 | 40 | Linked Akita revision in ASCII hex |
//! | 99 | 4 | Payload length in bytes |
//! | 103 | variable | Compressed Akita setup prefix verifier registry |
//!
//! The reader requires the selected set and requested count. Both revisions
//! must match the approved revision and the linked build. The nonempty payload
//! must end at EOF. The reader accepts only version 1.
//!
//! To compute the manifest, hash the ASCII domain `dovetail/mldsa44/profile/v1`,
//! `dovetail/mldsa65/profile/v1` or `dovetail/mldsa87/profile/v1` with SHA-256,
//! followed in the same hash by the record count, the complete `.aks` file and
//! the complete `.pfx` file. Encode the count and each file's preceding byte
//! length as little-endian u64 values.

use super::MANIFEST;
use crate::mldsa::admission::{refuse_adopted_groups, BACKEND_REVISION, LINKED_BACKEND_REVISION};
use crate::mldsa::aggregate::{validate_digit_source_profile, PcsChallenge, PcsPrime};
use akita_challenges::FoldChallengeDistribution;
use akita_config::proof_optimized::fp64::{Dense, BINARY_MIXED_ROOT_RING_DIMENSION_SCHEDULE};
use akita_config::{
    CommitmentConfig, RingDimensionSchedule, SetupRequirements, TrustedScheduleCatalog,
    VerifierSetupCapacities,
};
use akita_error::AkitaError;
use akita_params::sis::{CommittedSourceClass, SmallModulusMatrixKey};
use akita_params::{
    ChunkedWitnessCfg, DecompositionParams, FoldSchedule, GroupCommitPhaseParams,
    SetupMatrixCapacity, SisModulusProfileId,
};
use akita_schedules::SelectiveL2ResponseModelId;
use akita_types::{
    AkitaExpandedSetup, AkitaSetupDescriptor, AkitaVerifierSetup, SetupPrefixVerifierRegistry,
};
use std::sync::Arc;

/// Live slices in the pre-challenge group `G` (12-round Keccak schedule).
pub const G_LIVE_SLICES: usize = INSTALLED_ARTIFACTS[0].slices.early;
/// Total slices in the padded cube `U` (`2^9 = 512`).
pub const CUBE_SLICES: usize = 512;
/// Slice index of the late quotient group `V` inside `U`.
pub const V_SLICE: usize = G_LIVE_SLICES;
/// Live slices in the late quotient + residue group `V`.
pub const V_LIVE_SLICES: usize = INSTALLED_ARTIFACTS[0].slices.late;
/// Bits per record in one slice.
pub const SLICE_BITS_PER_RECORD: usize = 256;
/// Small prime modulus admitted for `G`.
pub const SMALL_PRIME: u32 = 8_404_993;
/// Default inner rank of the small-prime commitment matrix.
pub const SMALL_PRIME_RANK: usize = 4;
/// Default inner ring dimension, also used by V.
pub const SMALL_PRIME_RING: usize = 512;
// Only the early commitment G uses the larger ring at these sizes.
fn degree_1024_g(records: usize) -> bool {
    matches!(records, 1_024 | 2_048 | 8_192 | 16_384 | 32_768)
        || (records == 65_536 && MANIFEST_SET_TAG == 44)
}

fn g_shape(records: usize) -> (usize, usize, usize) {
    if degree_1024_g(records) {
        (2, if records <= 2_048 { 512 } else { 2_048 }, 1_024)
    } else if records == 65_536 {
        // The two larger rosters use the standard field and wider blocks.
        (2, 16_384, SMALL_PRIME_RING)
    } else if records <= 512 {
        (2, 256, SMALL_PRIME_RING)
    } else {
        (SMALL_PRIME_RANK, 4_096, SMALL_PRIME_RING)
    }
}

/// Packing challenge subring dimension used for the one-group negated-bit plan.
pub const PACKING_CHALLENGE_DIM: usize = 128;
/// Shared opening ring dimension for the large-final rule.
pub const LARGE_OPENING_DIM: usize = 256;
/// Maximum shared setup matrix size in field elements.
const MAX_MATRIX_FIELD_ELEMENTS: usize = 1 << 29;
/// Maximum byte length of a single compiled catalog or prefix artifact.
const MAX_ARTIFACT_BYTES: usize = 32 << 20;
/// Magic prefix for serialized prefix registries.
const PREFIX_MAGIC: &[u8; 8] = b"DOVETAIL";
const PREFIX_VERSION: u16 = 1;
const REVISION_BYTES: usize = 40;
#[cfg(test)]
const PREFIX_PAYLOAD_OFFSET: usize = 103;

fn check_setup_budget(max_vars: usize, num_field_elements: usize) -> Result<(), AkitaError> {
    if usize::BITS < 64
        || max_vars >= usize::BITS as usize
        || num_field_elements > MAX_MATRIX_FIELD_ELEMENTS
    {
        return Err(AkitaError::InvalidSetup(
            "protocol setup allocation ceiling exceeded".into(),
        ));
    }
    Ok(())
}

fn prefix_header(records: usize) -> Vec<u8> {
    let mut header = PREFIX_MAGIC.to_vec();
    header.extend_from_slice(&PREFIX_VERSION.to_le_bytes());
    header.push(MANIFEST_SET_TAG);
    header.extend_from_slice(&(records as u64).to_le_bytes());
    header
}

/// Projection of the selected 12-round roster carried by an installed pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpeningSlices {
    /// Pre-challenge slices, including any alignment slice before the quotient.
    pub early: usize,
    /// Slices from the quotient through the end of the used roster.
    pub late: usize,
}

impl OpeningSlices {
    fn dimensions(self, records: usize) -> Result<(usize, usize, usize, usize), AkitaError> {
        let group = |slices: usize| {
            if slices == 0 {
                return None;
            }
            let width = slices.checked_next_power_of_two()?;
            let vars = (width.ilog2() + SLICE_BITS_PER_RECORD.ilog2() + records.ilog2()) as usize;
            if usize::BITS < 64 || vars >= usize::BITS as usize {
                return None;
            }
            let cells = slices
                .checked_mul(SLICE_BITS_PER_RECORD)?
                .checked_mul(records)?;
            Some((vars, cells))
        };
        let overflow =
            || AkitaError::InvalidSetup("protocol record count exceeds host address width".into());
        let (g_vars, g_live) = group(self.early).ok_or_else(overflow)?;
        let (v_vars, v_live) = group(self.late).ok_or_else(overflow)?;
        Ok((g_vars, v_vars, g_live, v_live))
    }
}

const MLDSA44_SLICES: OpeningSlices = OpeningSlices {
    early: 282,
    late: 2,
};

struct InstalledArtifact {
    slices: OpeningSlices,
    records: usize,
    catalog: &'static [u8],
    catalog_sha256: [u8; 32],
    prefixes: &'static [u8],
    prefixes_sha256: [u8; 32],
}

// Bind each file to a parameter set, exact count and reviewed SHA-256 digest.
macro_rules! artifact {
    ($set:literal, $early:literal, $count:literal, $catalog:expr, $prefixes:expr) => {
        InstalledArtifact {
            slices: OpeningSlices {
                early: $early,
                late: 2,
            },
            records: $count,
            catalog: include_bytes!(concat!(
                stringify!($count),
                "/",
                $set,
                "_opening_negbit_v1.aks"
            )),
            catalog_sha256: $catalog,
            prefixes: include_bytes!(concat!(
                stringify!($count),
                "/",
                $set,
                "_opening_negbit_v1.pfx"
            )),
            prefixes_sha256: $prefixes,
        }
    };
}

const MLDSA44_ARTIFACTS: &[InstalledArtifact] = include!("catalogs/mldsa44/pins.rs");
const MLDSA65_ARTIFACTS: &[InstalledArtifact] = include!("catalogs/mldsa65/pins.rs");
const MLDSA87_ARTIFACTS: &[InstalledArtifact] = include!("catalogs/mldsa87/pins.rs");
const INSTALLED_ARTIFACTS: &[InstalledArtifact] = match MANIFEST_SET_TAG {
    44 => MLDSA44_ARTIFACTS,
    65 => MLDSA65_ARTIFACTS,
    87 => MLDSA87_ARTIFACTS,
    _ => panic!("unknown ML-DSA set"),
};

const INSTALLED_SIZES: [usize; INSTALLED_ARTIFACTS.len()] = {
    let mut counts = [0; INSTALLED_ARTIFACTS.len()];
    let mut i = 0;
    while i < counts.len() {
        counts[i] = INSTALLED_ARTIFACTS[i].records;
        i += 1;
    }
    counts
};

fn installed_entry(records: usize) -> Option<&'static InstalledArtifact> {
    INSTALLED_ARTIFACTS.iter().find(|a| a.records == records)
}

/// Record counts that carry an embedded protocol opening layout.
#[must_use]
pub const fn installed_sizes() -> &'static [usize] {
    &INSTALLED_SIZES
}

/// Producer config for negated-bit groups (`[-1, 0]`, one base-8 digit, ring <= 512).
#[derive(Clone, Copy, Debug, Default)]
pub struct NegatedBitProducerCfg;

impl CommitmentConfig for NegatedBitProducerCfg {
    type Field = PcsPrime;
    type ExtField = PcsChallenge;

    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule =
        BINARY_MIXED_ROOT_RING_DIMENSION_SCHEDULE;

    fn decomposition() -> DecompositionParams {
        DecompositionParams {
            log_basis: 3,
            log_commit_bound: 1,
            log_open_bound: Some(64),
        }
    }

    fn ring_challenge_config(dimension: usize) -> Result<FoldChallengeDistribution, AkitaError> {
        Dense::ring_challenge_config(dimension)
    }

    fn sis_modulus_profile() -> SisModulusProfileId {
        SisModulusProfileId::Q64Offset59
    }

    fn opening_basis_range() -> (u32, u32) {
        Dense::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        (3, 3)
    }

    fn committed_source_class() -> CommittedSourceClass {
        CommittedSourceClass::BalancedSignedDigit
    }

    fn recursive_setup_planning() -> bool {
        false
    }

    fn selective_l2_response_model() -> SelectiveL2ResponseModelId {
        SelectiveL2ResponseModelId::TypedProtocolMomentsV1
    }

    fn schedule_family_name() -> &'static str {
        match MANIFEST_SET_TAG {
            65 => "mldsa65_producer_negbit_v1",
            87 => "mldsa87_producer_negbit_v1",
            _ => "mldsa44_producer_negbit_v1",
        }
    }
}

/// Shared opening policy. Only a degree-1024 G selects the larger grid.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpeningCfg<const DEGREE_1024: bool>;

/// Original opening policy, including the two unchanged installed sizes.
pub type OpeningConfig = OpeningCfg<false>;

impl<const DEGREE_1024: bool> CommitmentConfig for OpeningCfg<DEGREE_1024> {
    type Field = PcsPrime;
    type ExtField = PcsChallenge;

    const ROOT_ROW_BATCHING: akita_config::RootRowBatching =
        akita_config::RootRowBatching::TwoSingletonPowers;
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = if DEGREE_1024 {
        akita_config::proof_optimized::fp64::SMALL_MODULUS_ROOT_RING_DIMENSION_SCHEDULE
    } else {
        BINARY_MIXED_ROOT_RING_DIMENSION_SCHEDULE
    };

    fn decomposition() -> DecompositionParams {
        DecompositionParams {
            log_basis: 3,
            log_commit_bound: 1,
            log_open_bound: Some(64),
        }
    }

    fn ring_challenge_config(dimension: usize) -> Result<FoldChallengeDistribution, AkitaError> {
        Dense::ring_challenge_config(dimension)
    }

    fn sis_modulus_profile() -> SisModulusProfileId {
        SisModulusProfileId::Q64Offset59
    }

    fn opening_basis_range() -> (u32, u32) {
        Dense::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        Dense::inner_basis_range()
    }

    fn committed_source_class() -> CommittedSourceClass {
        CommittedSourceClass::BalancedSignedDigit
    }

    fn recursive_setup_planning() -> bool {
        false
    }

    fn selective_l2_response_model() -> SelectiveL2ResponseModelId {
        SelectiveL2ResponseModelId::TypedProtocolMomentsUniversalLinfFoldDigitsV1
    }

    fn schedule_family_name() -> &'static str {
        match MANIFEST_SET_TAG {
            65 => "mldsa65_opening_negbit_v1",
            87 => "mldsa87_opening_negbit_v1",
            _ => "mldsa44_opening_negbit_v1",
        }
    }
}

/// Channel-free job that expands the shared opening matrix on a worker pool.
pub struct OpeningMatrixJob {
    manifest: [u8; 32],
    descriptor: Result<AkitaSetupDescriptor, AkitaError>,
    reused_prefix_len: usize,
}

/// Prepared shared opening matrix bound to its originating profile digest.
pub struct PreparedOpeningMatrix {
    manifest: [u8; 32],
    expanded: Result<Arc<AkitaExpandedSetup<PcsPrime>>, AkitaError>,
}

enum SetupMatrix {
    Expanded(Arc<AkitaExpandedSetup<PcsPrime>>),
    Described(AkitaSetupDescriptor),
}

/// Owned verifier setup job that derives small-modulus matrices from the setup seed.
pub struct OpeningVerifierSetupJob {
    manifest: [u8; 32],
    prefixes: Result<SetupPrefixVerifierRegistry<PcsPrime>, AkitaError>,
    matrix: Result<SetupMatrix, AkitaError>,
    keys: Vec<SmallModulusMatrixKey>,
    centered_small_modulus: bool,
}

/// Validated verifier setup bound to a [`ProofProfile`].
pub struct OpeningVerifierSetup {
    manifest: [u8; 32],
    setup: AkitaVerifierSetup<PcsPrime>,
}

impl OpeningVerifierSetup {
    pub fn admit(self, profile: &ProofProfile) -> Result<AkitaVerifierSetup<PcsPrime>, AkitaError> {
        if &self.manifest != profile.manifest_digest() {
            return Err(AkitaError::InvalidSetup(
                "protocol verifier setup manifest mismatch".into(),
            ));
        }
        Ok(self.setup)
    }
}

impl OpeningMatrixJob {
    #[must_use]
    pub fn prepare(self) -> PreparedOpeningMatrix {
        PreparedOpeningMatrix {
            manifest: self.manifest,
            expanded: self.descriptor.map(expand_descriptor),
        }
    }

    /// Derive only the reused shared-matrix prefix so the root Stage 2 scan
    /// streams the remaining tail directly into the ring dot while keeping
    /// the small-modulus matrix installer unchanged.
    #[must_use]
    pub fn prepare_streaming(self) -> PreparedOpeningMatrix {
        let reused_prefix_len = self.reused_prefix_len;
        PreparedOpeningMatrix {
            manifest: self.manifest,
            expanded: self.descriptor.and_then(|descriptor| {
                let prefix_len = reused_prefix_len.min(descriptor.num_field_elements);
                let prefix = akita_types::derive_public_matrix_prefix::<PcsPrime>(
                    prefix_len,
                    &descriptor.setup_seed,
                );
                AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
                    descriptor, prefix,
                )
                .map(Arc::new)
            }),
        }
    }
}

impl PreparedOpeningMatrix {
    #[must_use]
    pub fn setup_job(self, profile: &ProofProfile) -> OpeningVerifierSetupJob {
        let foreign = &self.manifest != profile.manifest_digest();
        let mut job = profile.setup_job_with(self.expanded.map(SetupMatrix::Expanded), true);
        if foreign {
            job.prefixes = Err(AkitaError::InvalidSetup(
                "foreign protocol verifier matrix".into(),
            ));
        }
        job
    }
}

impl OpeningVerifierSetupJob {
    pub fn run(self) -> Result<OpeningVerifierSetup, AkitaError> {
        let prefixes = self.prefixes?;
        let expanded = match self.matrix? {
            SetupMatrix::Expanded(expanded) => expanded,
            SetupMatrix::Described(descriptor) => expand_descriptor(descriptor),
        };
        let setup = AkitaVerifierSetup::from_parts(expanded, prefixes)?;
        let setup = if self.centered_small_modulus {
            setup.with_centered_small_modulus_matrices(&self.keys)?
        } else {
            setup.with_small_modulus_matrices(&self.keys)?
        };
        Ok(OpeningVerifierSetup {
            manifest: self.manifest,
            setup,
        })
    }
}

fn protocol_seed() -> akita_types::AkitaSetupSeed {
    akita_types::AkitaSetupSeed::shake128_paged_v1(akita_types::sample_akita_setup_seed().seed)
}

fn expand_descriptor(descriptor: AkitaSetupDescriptor) -> Arc<AkitaExpandedSetup<PcsPrime>> {
    let matrix = akita_types::derive_public_matrix_prefix::<PcsPrime>(
        descriptor.num_field_elements,
        &descriptor.setup_seed,
    );
    Arc::new(AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, matrix))
}

/// Opening policy of record counts with degree-1024 G.
pub type Degree1024OpeningCfg = OpeningCfg<true>;

/// Test-only opening policy identical to [`OpeningCfg`] except that it retains
/// the library's default independent root-row batching rule.
#[cfg(any(test, feature = "test-hooks"))]
#[derive(Clone, Copy, Debug, Default)]
pub struct IndependentOpeningCfg<const DEGREE_1024: bool>;

#[cfg(any(test, feature = "test-hooks"))]
impl<const DEGREE_1024: bool> CommitmentConfig for IndependentOpeningCfg<DEGREE_1024> {
    type Field = <OpeningCfg<DEGREE_1024> as CommitmentConfig>::Field;
    type ExtField = <OpeningCfg<DEGREE_1024> as CommitmentConfig>::ExtField;

    const ROOT_ROW_BATCHING: akita_config::RootRowBatching =
        akita_config::RootRowBatching::Independent;
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule =
        <OpeningCfg<DEGREE_1024> as CommitmentConfig>::RING_DIMENSION_SCHEDULE;

    fn decomposition() -> DecompositionParams {
        <OpeningCfg<DEGREE_1024> as CommitmentConfig>::decomposition()
    }

    fn ring_challenge_config(dimension: usize) -> Result<FoldChallengeDistribution, AkitaError> {
        <OpeningCfg<DEGREE_1024> as CommitmentConfig>::ring_challenge_config(dimension)
    }

    fn sis_modulus_profile() -> SisModulusProfileId {
        <OpeningCfg<DEGREE_1024> as CommitmentConfig>::sis_modulus_profile()
    }

    fn opening_basis_range() -> (u32, u32) {
        <OpeningCfg<DEGREE_1024> as CommitmentConfig>::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        <OpeningCfg<DEGREE_1024> as CommitmentConfig>::inner_basis_range()
    }

    fn committed_source_class() -> CommittedSourceClass {
        <OpeningCfg<DEGREE_1024> as CommitmentConfig>::committed_source_class()
    }

    fn recursive_setup_planning() -> bool {
        <OpeningCfg<DEGREE_1024> as CommitmentConfig>::recursive_setup_planning()
    }

    fn selective_l2_response_model() -> SelectiveL2ResponseModelId {
        <OpeningCfg<DEGREE_1024> as CommitmentConfig>::selective_l2_response_model()
    }

    fn schedule_family_name() -> &'static str {
        <OpeningCfg<DEGREE_1024> as CommitmentConfig>::schedule_family_name()
    }
}

/// Test-only typed catalog loaded from the same installed `.aks` row under the
/// library's default independent root-row batching rule.
#[cfg(any(test, feature = "test-hooks"))]
#[derive(Debug)]
pub enum IndependentOpeningCatalog {
    /// Degree-512 root `G` opening under the default independent root-row rule.
    Standard(TrustedScheduleCatalog<IndependentOpeningCfg<false>>),
    /// Degree-1024 root `G` opening under the default independent root-row rule.
    Degree1024(TrustedScheduleCatalog<IndependentOpeningCfg<true>>),
}

/// Retain the exact typed policy through commitment, proving and verification.
#[derive(Debug)]
pub enum OpeningCatalog {
    Standard(TrustedScheduleCatalog<OpeningConfig>),
    Degree1024(TrustedScheduleCatalog<Degree1024OpeningCfg>),
}

impl OpeningCatalog {
    #[must_use]
    pub fn validated(&self) -> &akita_config::ValidatedScheduleCatalog {
        match self {
            Self::Standard(catalog) => catalog.catalog(),
            Self::Degree1024(catalog) => catalog.catalog(),
        }
    }
}

#[path = "protocol/profile.rs"]
mod profile;

#[cfg(test)]
use profile::{
    check_extended_opening, check_revisions, check_root_moduli, one_row, parse_prefix_registry,
    validate_g,
};

/// Validated two-group (`G`, `V`) opening profile for one record count.
#[derive(Debug)]
pub struct ProofProfile {
    records: usize,
    catalog: OpeningCatalog,
    g_profile: GroupCommitPhaseParams,
    v_profile: GroupCommitPhaseParams,
    requirements: SetupRequirements<PcsPrime>,
    matrix: SetupMatrixCapacity,
    prefixes: SetupPrefixVerifierRegistry<PcsPrime>,
    digest: [u8; 32],
}

impl ProofProfile {
    #[must_use]
    pub const fn records(&self) -> usize {
        self.records
    }

    #[must_use]
    pub const fn manifest_digest(&self) -> &[u8; 32] {
        &self.digest
    }

    #[must_use]
    pub const fn opening_catalog(&self) -> &OpeningCatalog {
        &self.catalog
    }

    #[must_use]
    pub const fn g_profile(&self) -> GroupCommitPhaseParams {
        self.g_profile
    }

    #[must_use]
    pub const fn v_profile(&self) -> GroupCommitPhaseParams {
        self.v_profile
    }

    #[must_use]
    pub fn schedule(&self) -> &FoldSchedule {
        self.catalog
            .validated()
            .rows()
            .next()
            .expect("validated non-empty catalog")
            .schedule()
    }

    #[must_use]
    pub fn small_modulus_keys(&self) -> Vec<SmallModulusMatrixKey> {
        let mut keys = Vec::new();
        for profile in [self.g_profile, self.v_profile] {
            if let Some(key) = profile.small_modulus_matrix_key() {
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
        keys
    }

    fn setup_descriptor(&self) -> AkitaSetupDescriptor {
        let max_vars = self
            .g_profile
            .group
            .num_vars()
            .max(self.v_profile.group.num_vars());
        AkitaSetupDescriptor {
            max_num_vars: max_vars,
            max_num_batched_polys: 2,
            num_field_elements: self.matrix.num_field_elements,
            setup_seed: protocol_seed(),
        }
    }

    fn verifier_setup_capacities(&self) -> Result<VerifierSetupCapacities, AkitaError> {
        let vars = self.requirements.max_num_vars();
        let polys = self.requirements.max_num_batched_polys();
        match &self.catalog {
            OpeningCatalog::Standard(cat) => {
                VerifierSetupCapacities::from_catalog(cat, vars, polys)
            }
            OpeningCatalog::Degree1024(cat) => {
                VerifierSetupCapacities::from_catalog(cat, vars, polys)
            }
        }
    }

    #[must_use]
    pub fn verifier_matrix_job(&self) -> OpeningMatrixJob {
        let capacities = self.verifier_setup_capacities();
        let max_vars = self
            .g_profile
            .group
            .num_vars()
            .max(self.v_profile.group.num_vars());
        let reused_prefix_len = capacities
            .as_ref()
            .map_or(0, |c| c.reused_prefix_capacity().num_field_elements);
        let descriptor = capacities.and_then(|c| {
            check_setup_budget(max_vars, c.matrix_capacity().num_field_elements)?;
            Ok(AkitaSetupDescriptor {
                max_num_vars: max_vars,
                max_num_batched_polys: 2,
                num_field_elements: c.matrix_capacity().num_field_elements,
                setup_seed: protocol_seed(),
            })
        });
        OpeningMatrixJob {
            manifest: self.digest,
            descriptor,
            reused_prefix_len,
        }
    }

    #[must_use]
    pub fn verifier_setup_job(&self) -> OpeningVerifierSetupJob {
        self.setup_job_with(Ok(SetupMatrix::Described(self.setup_descriptor())), false)
    }

    /// Build a verifier setup job that reuses a shared setup matrix already
    /// derived by [`OpeningMatrixJob::prepare`].
    pub fn verifier_setup_job_from_matrix(
        &self,
        prepared: PreparedOpeningMatrix,
    ) -> Result<OpeningVerifierSetupJob, AkitaError> {
        if prepared.manifest != self.digest {
            return Err(AkitaError::InvalidSetup(
                "prepared protocol setup matrix does not match profile manifest".into(),
            ));
        }
        Ok(self.setup_job_with(prepared.expanded.map(SetupMatrix::Expanded), true))
    }

    /// Prefix slots required by this profile.
    #[must_use]
    pub fn prefix_slots(&self) -> &[akita_params::SetupPrefixSlotId] {
        self.requirements.prefix_slot_ids()
    }

    fn setup_job_with(
        &self,
        matrix: Result<SetupMatrix, AkitaError>,
        centered_small_modulus: bool,
    ) -> OpeningVerifierSetupJob {
        OpeningVerifierSetupJob {
            manifest: self.digest,
            prefixes: Ok(self.prefixes.clone()),
            matrix,
            keys: self.small_modulus_keys(),
            centered_small_modulus,
        }
    }

    pub fn verifier_setup(&self) -> Result<AkitaVerifierSetup<PcsPrime>, AkitaError> {
        self.verifier_setup_job().run()?.admit(self)
    }

    /// Build a streaming verifier setup that materializes only the reused
    /// shared-matrix prefix (terminal, compression maps, and recursive folds
    /// below the root) and derives the root tail and small-modulus matrices
    /// page by page during L0 Stage 2.
    pub fn verifier_setup_streaming(&self) -> Result<AkitaVerifierSetup<PcsPrime>, AkitaError> {
        let capacities = self.verifier_setup_capacities()?;
        let max_vars = self
            .g_profile
            .group
            .num_vars()
            .max(self.v_profile.group.num_vars());
        check_setup_budget(max_vars, capacities.matrix_capacity().num_field_elements)?;
        let descriptor = AkitaSetupDescriptor {
            max_num_vars: max_vars,
            max_num_batched_polys: 2,
            num_field_elements: capacities.matrix_capacity().num_field_elements,
            setup_seed: protocol_seed(),
        };
        let prefix_len = capacities
            .reused_prefix_capacity()
            .num_field_elements
            .min(descriptor.num_field_elements);
        let prefix = akita_types::derive_public_matrix_prefix::<PcsPrime>(
            prefix_len,
            &descriptor.setup_seed,
        );
        let expanded = Arc::new(
            AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
                descriptor, prefix,
            )?,
        );
        AkitaVerifierSetup::from_parts(expanded, self.prefixes.clone())?
            .with_streaming_small_modulus_matrices(&self.small_modulus_keys())
    }

    #[must_use]
    pub fn requirements(&self) -> &SetupRequirements<PcsPrime> {
        &self.requirements
    }

    #[must_use]
    pub fn matrix_capacity(&self) -> SetupMatrixCapacity {
        self.matrix
    }

    pub fn verifier_matrix_capacity(&self) -> Result<SetupMatrixCapacity, AkitaError> {
        Ok(self.verifier_setup_capacities()?.matrix_capacity())
    }
}

/// Wire set byte paired with the domain used to hash the kept-setup manifest.
pub const MANIFEST_SET_TAG: u8 = MANIFEST.0;
const MANIFEST_DOMAIN: &[u8; 27] = MANIFEST.1;

const _: () = {
    assert!(match MANIFEST_SET_TAG {
        44 => matches!(MANIFEST_DOMAIN, b"dovetail/mldsa44/profile/v1"),
        65 => matches!(MANIFEST_DOMAIN, b"dovetail/mldsa65/profile/v1"),
        87 => matches!(MANIFEST_DOMAIN, b"dovetail/mldsa87/profile/v1"),
        _ => false,
    });
};

/// Shared format and setup operations for the offline catalog tool.
#[doc(hidden)]
#[path = "protocol/catalog_support.rs"]
pub mod catalog_support;

#[cfg(test)]
#[path = "protocol/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "protocol/manifest_tests.rs"]
mod manifest_tests;

#[cfg(test)]
#[path = "protocol/root_bounds.rs"]
mod root_bounds;

#[cfg(test)]
mod cross_set_tests {
    use super::*;

    const OTHER: &[InstalledArtifact] = match MANIFEST_SET_TAG {
        65 => MLDSA87_ARTIFACTS,
        _ => MLDSA65_ARTIFACTS,
    };

    #[test]
    fn selected_dimensions_and_foreign_pair_refusal() {
        let early = match MANIFEST_SET_TAG {
            44 => 282,
            65 => 382,
            87 => 498,
            _ => unreachable!(),
        };
        let slices = OpeningSlices { early, late: 2 };
        assert_eq!(
            (G_LIVE_SLICES, V_SLICE, V_LIVE_SLICES, CUBE_SLICES),
            (early, early, 2, 512)
        );
        for entry in INSTALLED_ARTIFACTS {
            assert_eq!(entry.slices, slices);
        }
        for (records, g_vars, v_vars) in [
            (256, 25, 17),
            (512, 26, 18),
            (1_024, 27, 19),
            (2_048, 28, 20),
            (4_096, 29, 21),
            (8_192, 30, 22),
            (16_384, 31, 23),
            (32_768, 32, 24),
            (65_536, 33, 25),
        ] {
            let stride = 256 * records;
            assert_eq!(
                slices.dimensions(records).unwrap(),
                (g_vars, v_vars, early * stride, 2 * stride)
            );
        }
        let foreign = if MANIFEST_SET_TAG == 44 {
            &OTHER[0]
        } else {
            &MLDSA44_ARTIFACTS[0]
        };
        assert!(ProofProfile::decode(256, slices, foreign.catalog, foreign.prefixes,).is_err());
    }

    #[test]
    fn pinned_pairs_refuse_crossed_catalog_prefix_count_and_setup() {
        assert_eq!(
            installed_sizes(),
            INSTALLED_ARTIFACTS
                .iter()
                .map(|a| a.records)
                .collect::<Vec<_>>()
        );
        let small = ProofProfile::load(256).unwrap();
        for (i, &records) in installed_sizes().iter().enumerate() {
            let own = installed_entry(records).unwrap();
            let foreign = &OTHER[i];
            assert_eq!(foreign.records, records);
            let profile = ProofProfile::load(records).expect("both digests and full admission");
            if records != 256 {
                let ready = small.verifier_setup_job().run().unwrap();
                assert!(ready.admit(&profile).is_err());
            }
            let decode = |catalog: &[u8], prefixes: &[u8]| {
                ProofProfile::from_bytes(records, catalog, prefixes)
            };
            assert!(decode(foreign.catalog, foreign.prefixes).is_err());
            assert!(decode(foreign.catalog, own.prefixes).is_err());
            assert!(decode(own.catalog, foreign.prefixes).is_err());
            for other in INSTALLED_ARTIFACTS.iter().filter(|a| a.records != records) {
                assert!(decode(other.catalog, other.prefixes).is_err());
                assert!(decode(other.catalog, own.prefixes).is_err());
                assert!(decode(own.catalog, other.prefixes).is_err());
            }
            // The ordinary seed tag in the place of the protocol one is refused.
            let tag = PREFIX_PAYLOAD_OFFSET;
            assert_eq!(own.prefixes[tag], 2);
            let mut ordinary = own.prefixes.to_vec();
            ordinary[tag] = 1;
            assert!(decode(own.catalog, &ordinary).is_err());
            // Keep both raw bytes and their embedded identity. Equal padded
            // arities across sets must still check the live ring count.
            let wrong = ProofProfile::decode(records, foreign.slices, own.catalog, own.prefixes);
            assert!(matches!(
                wrong,
                Err(AkitaError::InvalidSetup(ref message))
                    if message == "protocol catalog live cell count mismatch"
            ));
        }
    }

    #[test]
    fn root_policy_checks_selected_shape_count_and_role() {
        let profiles = installed_sizes()
            .iter()
            .map(|&records| (records, ProofProfile::load(records).unwrap()))
            .collect::<Vec<_>>();
        for (records, profile) in &profiles {
            let g = profile.g_profile();
            let v = profile.v_profile();
            let m = &g.inner.matrix;
            let expected = super::tests::expected_g_shape(*records);
            assert_eq!(
                (m.output_rank(), m.input_width(), m.ring_dimension()),
                expected
            );
            check_root_moduli(*records, &g, &v).unwrap();
            if m.commit_modulus().small_prime().is_some() {
                assert!(check_root_moduli(*records, &g, &g).is_err());
            }
            for (other, wrong) in &profiles {
                if super::tests::expected_g_shape(*other) != expected {
                    assert!(matches!(
                        check_root_moduli(*records, &wrong.g_profile(), &v),
                        Err(AkitaError::InvalidSetup(message))
                            if message == "protocol root commitment policy mismatch"
                    ));
                }
            }
        }
    }
}
