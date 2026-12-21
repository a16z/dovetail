use super::*;
use crate::mldsa::aggregate::AggregateSize;

// Dovetail, lem:plus-small-prime-unique. Check the authenticated row
// geometry computed by Akita, including the quotient digit depth.
#[test]
fn protocol_dovetail_root_bounds() -> Result<(), AkitaError> {
    let base_blocks = match MANIFEST_SET_TAG {
        44 => 141,
        65 => 191,
        87 => 249,
        _ => panic!("unexpected parameter set"),
    };
    assert_eq!(installed_sizes(), AggregateSize::RECORD_COUNTS);
    for &records in installed_sizes() {
        let profile = ProofProfile::load(records)?;
        let catalog = profile.opening_catalog().validated();
        let layout = catalog.rows().next().unwrap().profiles().opening_layout()?;
        let policy = catalog.policy();
        let plan = akita_params::derive_transcript_grinding_plan_from_public_shape(
            profile.schedule(),
            &layout,
            policy.transcript_grinding_order()?,
            policy.claim_ext_degree,
            None,
        )?;
        let root_batch = akita_params::GrindingSite::EvaluationBatch { level: 0 };
        assert!(plan
            .runs()
            .iter()
            .any(|run| run.site() == root_batch && run.grind_bits() >= 1));
        let root = &profile.schedule().root.params;
        let geometry = akita_params::RelationWitnessGeometry::for_level(
            root,
            &layout,
            catalog.policy().claim_ext_degree,
        )?;
        let rows = &geometry.rhs_layout().groups;
        assert_eq!(rows.len(), 2);
        // Akita orders the RHS by geometry. Identify G and V by group index.
        let group = |index| rows.iter().find(|row| row.group_index == index).unwrap();
        assert!(group(1).integer_quotient.is_none());
        let row = group(0);
        let g = root.groups().iter().next().unwrap();
        // Counts sharing an inner matrix width grow by adding live blocks.
        let blocks = base_blocks
            * match records {
                256 | 1_024 | 4_096 => 1,
                512 | 2_048 | 8_192 => 2,
                16_384 => 4,
                65_536 if MANIFEST_SET_TAG != 44 => 4,
                32_768 => 8,
                65_536 => 16,
                _ => panic!("unexpected installed size {records}"),
            };
        assert_eq!(g.profile.blocks.live_blocks, blocks);
        if matches!(records, 256 | 512) || (records == 65_536 && MANIFEST_SET_TAG != 44) {
            assert!(row.integer_quotient.is_none());
            continue;
        }
        let quotient = row.integer_quotient.expect("G uses the small prime");
        assert_eq!(quotient.depth.get(), 11);
        assert_eq!(quotient.admitted_abs, 4_908_534_052);
        assert_eq!(g.profile.outer.digits.log_basis, 3);
        assert_eq!(g.profile.outer.digits.num_digits, 8);
        assert_eq!(g.opening.log_basis_open, 3);
        assert_eq!(g.opening.num_digits_fold, 4);
        assert_eq!(
            g.opening.opening_method,
            akita_params::OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: 128
            }
        );
        let FoldChallengeDistribution::SignedSparse(challenge) = g.opening.fold_challenge_config
        else {
            panic!("expected sparse fold challenges");
        };
        assert_eq!((challenge.count_pm1, challenge.count_pm2), (31, 0));
        let matrix = g.profile.inner.matrix;
        assert_eq!(matrix.coeff_linf_bound(), Some(2 * 62 * 4_095));
        let bound = g.profile.blocks.live_blocks as u128 * 31 * 9_586_980
            + matrix.input_width() as u128 * matrix.ring_dimension() as u128 * 4_202_496 * 2_340
            + u128::from(SMALL_PRIME) * 4_908_534_052;
        assert!(bound < 1_u128 << 56);
    }
    Ok(())
}
