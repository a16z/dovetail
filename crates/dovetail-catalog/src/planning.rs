#![allow(clippy::items_after_statements, clippy::too_many_lines)]

use super::protocol::{
    catalog_support::{
        catalog_setup, encode_prefix_registry, geometry, installed_artifacts, Geometry,
    },
    NegatedBitProducerCfg, OpeningCfg, OpeningConfig, OpeningSlices, ProofProfile,
    LARGE_OPENING_DIM, PACKING_CHALLENGE_DIM, SMALL_PRIME, SMALL_PRIME_RING,
};
use akita_config::{
    policy_of, CommitmentConfig, SetupRequirements, TrustedScheduleCatalog,
    ValidatedScheduleCatalog,
};
use akita_error::AkitaError;
use akita_params::sis::small_modulus::small_modulus_admitted_cell;
use akita_params::sis::{
    rounded_up_role_a_inf_norm, sis_table_key_for_linf_bound, small_modulus_outer_depth,
    CommittedSourceContract, FoldFailureTarget, HonestFoldPolicy, HonestFoldSizingQuery,
    SmallCommitPrime,
};
use akita_params::{
    BlockGeometry, ChunkedWitnessCfg, CommitmentSliceCount, CommitmentSliceGeometry,
    CommittedGroupBatchProfile, CommittedGroupParams, GadgetDigits, InnerCommitMatrixParams,
    OpenCommitMatrixParams, OpeningMethod, OuterCommitMatrixParams, PolynomialGroupLayout,
    RelationWitnessGeometry, ScheduleLookupKey, SetupContributionMode, SisMatrixRole,
};
use akita_schedules::PlannerPolicy;
use akita_types::SetupPrefixVerifierRegistry;
use dovetail_commitment::mldsa::aggregate::{PcsChallenge, PcsPrime};
use jolt_field::ExtField;

#[derive(Clone, Copy)]
struct SizePlanSpec {
    records: usize,
    g_small_prime: bool,
    g_challenge_subring: Option<usize>,
    v_width: usize,
    v_large_final: bool,
}

impl SizePlanSpec {
    fn for_records(records: usize) -> Result<Self, AkitaError> {
        // Adjacent sizes can share a matrix shape. The planner still derives
        // each schedule and prefix registry for the exact number of records.
        let v_width = match records {
            256 | 512 => 64,
            1_024 | 2_048 => 256,
            4_096 => 512,
            8_192 | 16_384 | 32_768 | 65_536 => 1_024,
            _ => {
                return Err(AkitaError::InvalidInput(
                    "unsupported protocol plan size".into(),
                ))
            }
        };
        Ok(Self {
            records,
            g_small_prime: records >= 1_024
                && (records != 65_536 || super::protocol::MANIFEST_SET_TAG == 44),
            g_challenge_subring: Some(PACKING_CHALLENGE_DIM),
            v_width,
            v_large_final: records >= 4_096,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn reblock(
    mut params: CommittedGroupParams,
    policy: &PlannerPolicy,
    contract: CommittedSourceContract,
    live_cells: usize,
    width: usize,
    small_prime_rank: Option<usize>,
    degree: usize,
    large_final: bool,
    challenge_subring: Option<usize>,
) -> Result<CommittedGroupParams, AkitaError> {
    let hook = OpeningConfig::ring_challenge_config;
    let chunks = params.witness_chunk.num_chunks;
    if let Some(subring_dim) = challenge_subring.or(large_final.then_some(PACKING_CHALLENGE_DIM)) {
        let own = params.own_group_mut();
        own.opening.opening_method = OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension: subring_dim,
        };
        own.opening.fold_challenge_config = hook(subring_dim)?;
    }
    let own = params.own_group_mut();
    // The seed supplies the digit and opening templates. Recompute all A
    // geometry and its table key at the requested producer degree below.
    if !policy
        .ring_dimension_schedule
        .potential_a_dimensions
        .contains(&degree)
    {
        return Err(AkitaError::InvalidInput(
            "A degree outside producer grid".into(),
        ));
    }
    if !live_cells.is_multiple_of(degree) {
        return Err(AkitaError::InvalidInput(
            "partial protocol live ring".into(),
        ));
    }
    let live_rings = live_cells / degree;
    let polynomials = own.profile.group.num_polynomials();
    let cube_rings = (1_usize << own.profile.group.num_vars()) / degree;
    if live_rings > cube_rings || live_rings.checked_next_power_of_two() != Some(cube_rings) {
        return Err(AkitaError::InvalidInput(
            "live ring count does not pad to cube".into(),
        ));
    }
    if !live_rings.is_multiple_of(width) {
        return Err(AkitaError::InvalidInput(format!(
            "live_rings={live_rings} not divisible by width={width}"
        )));
    }
    let live_blocks = live_rings / width;
    own.profile.blocks = BlockGeometry::new(live_rings, width, live_blocks);
    if own.profile.outer_slice_count.get() > live_blocks {
        let best = [8_usize, 4, 2, 1]
            .into_iter()
            .find(|&s| s <= live_blocks)
            .unwrap_or(1);
        own.profile.outer_slice_count = CommitmentSliceCount::try_new(best)?;
    }
    let input_width = width * own.profile.inner.digits.num_digits;
    let logical_len = cube_rings * degree * polynomials;
    let challenge_dimension = match own.opening.opening_method {
        OpeningMethod::EvaluationTrace => degree,
        OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension,
        } => challenge_subring_dimension,
    };
    let challenge_config = own.opening.fold_challenge_config;
    let depth = contract
        .class()
        .honest_fold_policy(contract.decomposition().field_bits())
        .num_digits_fold(HonestFoldSizingQuery {
            ring_dimension: degree,
            challenge_dimension,
            num_claims: polynomials,
            num_live_ring_elements_per_claim: live_rings,
            num_positions_per_block: width,
            num_live_blocks: live_blocks,
            num_chunks: chunks,
            num_inner_digit_planes: own.profile.inner.digits.num_digits,
            num_fold_coeffs: input_width * degree * chunks,
            witness_norms: contract
                .source_norms(
                    own.profile.inner.digits.log_basis,
                    own.profile.inner.digits.num_digits,
                    degree,
                    logical_len,
                )?
                .fold_witness,
            log_basis_response: own.opening.log_basis_open,
            challenge_config: &challenge_config,
            failure_target: FoldFailureTarget::PerAttempt,
        })?;
    own.opening.num_digits_fold = depth;
    let bound = rounded_up_role_a_inf_norm(
        policy.sis_security_policy,
        policy.sis_table_digest,
        policy.sis_modulus_profile,
        degree,
        own.opening.log_basis_open,
        &challenge_config,
        depth,
        chunks,
    )
    .ok_or_else(|| AkitaError::InvalidInput("no audited A bound".into()))?;
    let ring_u32 = u32::try_from(degree).expect("ring fits u32");
    let key = sis_table_key_for_linf_bound(
        policy.sis_security_policy,
        policy.sis_table_digest,
        policy.sis_modulus_profile,
        SisMatrixRole::Inner,
        ring_u32,
        bound,
    )
    .ok_or_else(|| AkitaError::InvalidInput("no audited A key".into()))?;
    if let Some(rank) = small_prime_rank {
        let prime = SmallCommitPrime::try_new(SMALL_PRIME)?;
        let cell =
            small_modulus_admitted_cell(prime, ring_u32, key.coeff_linf_bound, input_width as u64);
        println!(
            "SMALL_MODULUS_CELL modulus={} ring={degree} width={input_width} fold_digits={depth} coeff_linf_bound={} requested_rank={} admitted_cell={}",
            prime.modulus(),
            key.coeff_linf_bound,
            rank,
            cell.map_or_else(
                || "none".to_string(),
                |c| format!("width={},cap={},min_rank={}", c.input_width, c.coeff_linf_bound_cap, c.min_rank)
            )
        );
        own.profile.inner.matrix =
            InnerCommitMatrixParams::try_new_small_modulus(key, input_width, prime, rank)?;
        let log_basis_outer = own.profile.outer.digits.log_basis;
        own.profile.outer.digits = GadgetDigits::new(
            log_basis_outer,
            small_modulus_outer_depth(prime, log_basis_outer),
        );
    } else {
        own.profile.inner.matrix =
            InnerCommitMatrixParams::try_new_with_min_rank(key, input_width)?;
    }
    let slices = CommitmentSliceGeometry::try_new(
        own.profile.outer_slice_count,
        live_blocks,
        polynomials,
        own.profile.inner.matrix.output_rank(),
        own.profile.outer.digits.num_digits,
        degree,
        own.profile.outer.matrix.ring_dimension(),
    )?;
    own.profile.outer.matrix = OuterCommitMatrixParams::try_new_with_min_rank(
        own.profile.outer.matrix.sis_table_key(),
        slices.physical_input_width(),
    )?;
    if large_final {
        let own = params.own_group();
        let d_width = akita_params::opening_d_segment_width(
            own.opening.opening_method,
            policy.claim_ext_degree,
            own.profile.inner.matrix.ring_dimension(),
            LARGE_OPENING_DIM,
            own.opening.num_digits_open,
            own.profile.blocks.live_blocks,
            own.profile.group.num_polynomials(),
        )?;
        let (d_key, d_width) = akita_schedules::planner_support::projected_collision_role_price(
            policy,
            SisMatrixRole::Open,
            LARGE_OPENING_DIM,
            LARGE_OPENING_DIM,
            d_width,
            own.opening.log_basis_open,
        )
        .ok_or_else(|| AkitaError::InvalidInput("no audited D matrix".into()))?;
        params.open_matrix = OpenCommitMatrixParams::try_new_with_min_rank(d_key, d_width)?;
    }
    Ok(params)
}

/// Compare both generated files with the installed bytes without replacing either pin.
pub fn verify_installed_artifacts(
    records: usize,
    catalog: &[u8],
    prefixes: &[u8],
) -> Result<(), AkitaError> {
    let (_, installed_catalog, installed_prefixes) = installed_artifacts(records)?;
    if catalog != installed_catalog {
        return Err(AkitaError::InvalidSetup(
            "generated catalog differs from installed bytes".into(),
        ));
    }
    if prefixes != installed_prefixes {
        return Err(AkitaError::InvalidSetup(
            "generated prefix registry differs from installed bytes".into(),
        ));
    }
    Ok(())
}

/// Plan the two groups and round-trip the catalog, registry and fresh setup.
pub fn generate(records: usize, slices: OpeningSlices) -> Result<(Vec<u8>, Vec<u8>), AkitaError> {
    let spec = SizePlanSpec::for_records(records)?;
    let layout = geometry(records, slices)?;
    if layout.degree_1024 {
        plan_size::<true>(spec, &layout)
    } else {
        plan_size::<false>(spec, &layout)
    }
}

fn plan_size<const DEGREE_1024: bool>(
    spec: SizePlanSpec,
    layout: &Geometry,
) -> Result<(Vec<u8>, Vec<u8>), AkitaError> {
    assert_eq!(DEGREE_1024, layout.degree_1024);
    let records = spec.records;
    let (g_vars, v_vars, g_cells, v_cells) = layout.dimensions;
    let (rank, width, degree) = layout.g_shape;

    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let prod_policy = policy_of::<NegatedBitProducerCfg>(chunking);
    let prod_contract = NegatedBitProducerCfg::committed_source_contract()?;
    let shared_policy = policy_of::<OpeningCfg<DEGREE_1024>>(chunking);
    let shared_contract = OpeningConfig::committed_source_contract()?;
    let hook = OpeningConfig::ring_challenge_config;

    let mut seed_policy = prod_policy;
    seed_policy.ring_dimension_schedule.potential_a_dimensions = &[64, 512];

    // Plan G seed and reblock to live prefix.
    let g_key = ScheduleLookupKey::single(PolynomialGroupLayout::new(g_vars, 1));
    let mut g_policy = prod_policy;
    g_policy.ring_dimension_schedule = shared_policy.ring_dimension_schedule;
    let mut g_seed_policy = seed_policy;
    if DEGREE_1024 {
        g_seed_policy.ring_dimension_schedule.potential_a_dimensions = &[64, 128, 1024];
    }
    let g_seed = akita_planner::find_schedule(&g_key, prod_contract, &[], &g_seed_policy, hook)?;
    let mut template = g_seed.schedule.root.params;
    if DEGREE_1024 {
        // Preserve G's installed outer slicing while repricing its matrix.
        let slices = if spec.records <= 2_048 { 4 } else { 8 };
        template.own_group_mut().profile.outer_slice_count = CommitmentSliceCount::try_new(slices)?;
    }
    let g_forced = reblock(
        template,
        &g_policy,
        prod_contract,
        g_cells,
        width,
        spec.g_small_prime.then_some(rank),
        degree,
        false,
        spec.g_challenge_subring,
    )?;
    let g_profile = g_forced.own_group().profile;

    // Plan V seed and reblock to full cube.
    let v_key = ScheduleLookupKey::single(PolynomialGroupLayout::new(v_vars, 1));
    let v_seed = akita_planner::find_schedule(&v_key, prod_contract, &[], &seed_policy, hook)?;
    let v_forced = reblock(
        v_seed.schedule.root.params,
        &prod_policy,
        prod_contract,
        v_cells,
        spec.v_width,
        None,
        SMALL_PRIME_RING,
        spec.v_large_final,
        None,
    )?;
    let v_replanned = akita_planner::find_schedule_with_root_setup_mode(
        &v_key,
        prod_contract,
        &[],
        &prod_policy,
        hook,
        SetupContributionMode::Direct,
        Some(&v_forced),
    )?;
    let v_root = v_replanned.schedule.root.params;
    let v_profile = v_root.own_group().profile;

    // Plan grouped root opening (G, V).
    let batch = CommittedGroupBatchProfile {
        precommitteds: vec![g_profile],
        final_group: v_profile,
    };
    let grouped_key = ScheduleLookupKey {
        root_accumulated_setup_prefix_len: 0,
        final_group: v_profile.group,
        precommitteds: vec![g_profile],
    };
    let planned = akita_planner::find_schedule_with_root_setup_mode(
        &grouped_key,
        shared_contract,
        &[prod_contract],
        &shared_policy,
        hook,
        SetupContributionMode::Direct,
        Some(&v_root),
    )?;
    let validated = ValidatedScheduleCatalog::try_new(
        OpeningConfig::schedule_family_name(),
        [(batch.clone(), planned.schedule.clone())],
        &shared_policy,
        hook,
    )?;
    let catalog_bytes = validated.to_artifact_bytes()?;

    let est_bytes = planned
        .estimate
        .estimated_proof_payload_bytes()
        .unwrap_or(0);
    let layout = batch.opening_layout()?;
    let geom = RelationWitnessGeometry::for_level(
        &planned.schedule.root.params,
        &layout,
        <PcsChallenge as ExtField<PcsPrime>>::DEGREE,
    )
    .ok();
    println!(
        "PLAN_VERDICT records={} admitted=true groups=2 fold_levels={} estimated_proof_bytes={} \
         estimated_setup_field_elements={} root_live_cells={} root_padded_cells={} \
         root_ring={} root_d_ring={} root_d_width={}",
        spec.records,
        planned.schedule.num_fold_levels(),
        est_bytes,
        planned.estimate.estimated_num_setup_field_elements,
        planned.schedule.root.input_witness_len,
        planned.schedule.root.output_witness_len,
        planned.schedule.root.params.d_a(),
        planned.schedule.root.params.open_matrix.ring_dimension(),
        planned.schedule.root.params.open_matrix.input_width(),
    );
    for (idx, (name, group)) in ["G", "V"]
        .into_iter()
        .zip(planned.schedule.root.params.groups().iter())
        .enumerate()
    {
        let p = group.profile;
        let modulus = p
            .small_modulus_matrix_key()
            .map_or_else(|| "field".to_string(), |k| k.prime.modulus().to_string());
        let bound = p
            .inner
            .matrix
            .coeff_linf_bound()
            .map_or_else(|| "none".to_string(), |b| b.to_string());
        let challenge_dim = match group.opening.opening_method {
            OpeningMethod::EvaluationTrace => p.inner.matrix.ring_dimension(),
            OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => challenge_subring_dimension,
        };
        let q_info = geom
            .as_ref()
            .and_then(|g| {
                g.rhs_layout()
                    .groups
                    .iter()
                    .find(|r| r.group_index == idx)
                    .and_then(|r| r.integer_quotient)
            })
            .map_or_else(
                || "none".to_string(),
                |q| {
                    format!(
                        "depth={},num_abs={},admitted_abs={}",
                        q.depth.get(),
                        q.numerator_abs,
                        q.admitted_abs
                    )
                },
            );
        println!(
            "PLAN_GROUP records={} name={name} num_vars={} polys={} ring={} width={} live_blocks={} \
             live_rings={} modulus={modulus} rank={} coeff_linf_bound={bound} outer_digits={} \
             fold_digits={} open_digits={} challenge_dim={challenge_dim} quotient={q_info}",
            spec.records,
            p.group.num_vars(),
            p.group.num_polynomials(),
            p.inner.matrix.ring_dimension(),
            p.blocks.positions_per_block,
            p.blocks.live_blocks,
            p.blocks.live_ring_elements_per_claim,
            p.inner.matrix.output_rank(),
            p.outer.digits.num_digits,
            group.opening.num_digits_fold,
            group.opening.num_digits_open,
        );
    }

    // Build public prefix registry.
    let trusted = TrustedScheduleCatalog::<OpeningCfg<DEGREE_1024>>::from_artifact_bytes(
        &catalog_bytes,
        chunking,
    )?;
    let req = SetupRequirements::<PcsPrime>::from_catalog(&trusted, g_vars, 2)?;
    let (seed, expanded) = catalog_setup(g_vars, req.matrix_capacity().num_field_elements)?;
    let backend = akita_pcs::CpuBackend::<PcsPrime, PcsChallenge>::new(expanded)?;
    let mut registry = SetupPrefixVerifierRegistry::new(seed);
    for slot in req.prefix_slot_ids() {
        registry.insert(backend.prepare_setup_prefix(slot)?.public)?;
    }
    let prefix_bytes = encode_prefix_registry(records, &registry)?;

    // Verify decode + verifier setup round-trip.
    let loaded = ProofProfile::from_bytes(records, &catalog_bytes, &prefix_bytes)?;
    let _vs = loaded.verifier_setup()?;
    println!(
        "PLAN_ARTIFACT records={} catalog_bytes={} prefix_bytes={} manifest_sha256={:02x?}",
        spec.records,
        catalog_bytes.len(),
        prefix_bytes.len(),
        &loaded.manifest_digest()[..8]
    );
    Ok((catalog_bytes, prefix_bytes))
}
