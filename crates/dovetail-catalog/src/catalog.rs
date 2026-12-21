use super::planning::{generate, verify_installed_artifacts};
use super::protocol::{OpeningSlices, MANIFEST_SET_TAG, SLICE_BITS_PER_RECORD};
use super::Set;
use dovetail_mldsa::ParameterSet;
use dovetail_types::{bit_table::layout::RING_COEFFICIENTS, ParamSet};
use std::error::Error;

const SLICES: OpeningSlices = OpeningSlices {
    early: Set::ROSTER.quotient,
    late: Set::ROSTER.used - Set::ROSTER.quotient,
};

const _: () = {
    let tag = match Set::SET {
        ParameterSet::MlDsa44 => 44,
        ParameterSet::MlDsa65 => 65,
        ParameterSet::MlDsa87 => 87,
    };
    assert!(tag == MANIFEST_SET_TAG);
    assert!(RING_COEFFICIENTS == SLICE_BITS_PER_RECORD);
    assert!(SLICES.early.next_power_of_two() == Set::ROSTER.cube);
};

const _: () = {
    use super::protocol::{G_LIVE_SLICES, V_LIVE_SLICES};
    assert!(SLICES.early == G_LIVE_SLICES && SLICES.late == V_LIVE_SLICES);
};

pub fn run(records: usize) -> Result<(), Box<dyn Error>> {
    let (catalog, prefixes) = generate(records, SLICES)?;
    verify_installed_artifacts(records, &catalog, &prefixes)?;
    println!(
        "ML-DSA-{MANIFEST_SET_TAG} {records}: {} catalog bytes and {} prefix bytes match the installed files",
        catalog.len(),
        prefixes.len(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::protocol::{
        catalog_support::installed_artifacts, installed_sizes, ProofProfile,
    };
    use super::*;
    use dovetail_commitment::mldsa::aggregate::AggregateSize;

    #[test]
    fn installed_geometry_matches_selected_roster() {
        assert_eq!(installed_sizes(), AggregateSize::RECORD_COUNTS);
        for &records in installed_sizes() {
            let profile = ProofProfile::load(records).unwrap();
            let stride = RING_COEFFICIENTS * records;
            for (group, live, padded) in [
                (profile.g_profile(), Set::ROSTER.quotient, Set::ROSTER.cube),
                (
                    profile.v_profile(),
                    SLICES.late,
                    SLICES.late.next_power_of_two(),
                ),
            ] {
                assert_eq!(1_usize << group.group.num_vars(), padded * stride);
                assert_eq!(
                    group.blocks.live_ring_elements_per_claim * group.inner.matrix.ring_dimension(),
                    live * stride
                );
            }
        }
    }

    /// Check both generated artifacts without modifying the source tree.
    #[test]
    #[ignore = "replan every installed size"]
    fn regenerate_installed_catalogs() {
        for &records in installed_sizes() {
            let (slices, installed_catalog, installed_prefixes) =
                installed_artifacts(records).expect("installed size");
            let (catalog, prefixes) = generate(records, slices).expect("plan installed layout");
            assert!(
                catalog == installed_catalog,
                "ML-DSA-{MANIFEST_SET_TAG} catalog drift at {records} records"
            );
            assert!(
                prefixes == installed_prefixes,
                "ML-DSA-{MANIFEST_SET_TAG} prefix registry drift at {records} records"
            );
        }
    }
}
