use super::{
    check_setup_budget, degree_1024_g, expand_descriptor, g_shape, installed_entry, prefix_header,
    protocol_seed, AkitaError, AkitaExpandedSetup, AkitaSetupDescriptor, Arc, OpeningSlices,
    PcsPrime, SetupPrefixVerifierRegistry, BACKEND_REVISION, LINKED_BACKEND_REVISION,
};

/// Return the installed roster and both pinned files without copying them.
pub fn installed_artifacts(
    records: usize,
) -> Result<(OpeningSlices, &'static [u8], &'static [u8]), AkitaError> {
    let entry = installed_entry(records)
        .ok_or_else(|| AkitaError::InvalidInput("unsupported protocol plan size".into()))?;
    Ok((entry.slices, entry.catalog, entry.prefixes))
}

/// Group dimensions and early commitment matrix shape used by profile admission.
pub struct Geometry {
    pub dimensions: (usize, usize, usize, usize),
    pub g_shape: (usize, usize, usize),
    pub degree_1024: bool,
}

/// Restrict offline generation to the roster pinned for this record count.
pub fn geometry(records: usize, slices: OpeningSlices) -> Result<Geometry, AkitaError> {
    let (installed, _, _) = installed_artifacts(records)?;
    if slices != installed {
        return Err(AkitaError::InvalidInput(
            "unexpected protocol roster".into(),
        ));
    }
    Ok(Geometry {
        dimensions: slices.dimensions(records)?,
        g_shape: g_shape(records),
        degree_1024: degree_1024_g(records),
    })
}

pub type CatalogSetup = (
    akita_types::AkitaSetupSeed,
    Arc<AkitaExpandedSetup<PcsPrime>>,
);

/// Check the allocation budget and descriptor before expanding the protocol seed.
pub fn catalog_setup(g_vars: usize, num_field_elements: usize) -> Result<CatalogSetup, AkitaError> {
    let seed = protocol_seed();
    check_setup_budget(g_vars, num_field_elements)?;
    let descriptor = AkitaSetupDescriptor {
        max_num_vars: g_vars,
        max_num_batched_polys: 2,
        num_field_elements,
        setup_seed: seed.clone(),
    };
    akita_serialization::Valid::check(&descriptor)
        .map_err(|e| AkitaError::InvalidSetup(format!("invalid planner setup: {e}")))?;
    Ok((seed, expand_descriptor(descriptor)))
}

/// Encode the same versioned header that the installed profile reader checks.
pub fn encode_prefix_registry(
    records: usize,
    registry: &SetupPrefixVerifierRegistry<PcsPrime>,
) -> Result<Vec<u8>, AkitaError> {
    use akita_serialization::AkitaSerialize;

    let mut payload = Vec::new();
    registry
        .serialize_compressed(&mut payload)
        .map_err(|error| AkitaError::InvalidSetup(format!("prefix serialize: {error}")))?;
    let linked = LINKED_BACKEND_REVISION
        .filter(|&revision| revision == BACKEND_REVISION)
        .ok_or_else(|| AkitaError::InvalidSetup("ML-DSA commitment catalog mismatch".into()))?;
    let length = u32::try_from(payload.len())
        .map_err(|_| AkitaError::InvalidSetup("prefix registry too large".into()))?;
    let mut bytes = prefix_header(records);
    bytes.extend_from_slice(BACKEND_REVISION.as_bytes());
    bytes.extend_from_slice(linked.as_bytes());
    bytes.extend_from_slice(&length.to_le_bytes());
    bytes.extend_from_slice(&payload);
    Ok(bytes)
}
