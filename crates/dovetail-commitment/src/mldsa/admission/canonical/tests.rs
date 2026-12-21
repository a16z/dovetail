use super::*;
use akita_config::{policy_of, proof_optimized::fp128, RecursiveCommitmentConfig};
use akita_params::{ChunkedWitnessCfg, CommittedGroupBatchProfile, FoldSchedule};

#[derive(serde::Deserialize)]
struct Counterexample {
    profiles: CommittedGroupBatchProfile,
    schedule: FoldSchedule,
    native_transition: Transition,
}

#[derive(serde::Deserialize)]
struct Transition {
    physical_cells: usize,
    log_digit_bound: u32,
    setup_prefix_natural_cells: usize,
}

#[test]
fn complete_native_counterexample_is_refused_by_the_added_comparison() {
    type Config = RecursiveCommitmentConfig<fp128::Dense>;
    // Decode directly into typed fields, preserving all u128 schedule literals.
    let bundle: Counterexample = serde_json::from_str(include_str!("counterexample.json")).unwrap();
    let transition = bundle.native_transition;
    let transition = akita_schedules::native_root::NativeRootTransition::new(
        transition.physical_cells,
        transition.log_digit_bound,
        transition.setup_prefix_natural_cells,
    )
    .unwrap();
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<Config>(chunking);
    // This must first pass the unchanged library, including its challenge hook.
    let catalog = akita_config::ValidatedScheduleCatalog::try_new_native_root(
        Config::schedule_family_name(),
        [],
        [(bundle.profiles, bundle.schedule, transition)],
        &policy,
        Config::ring_challenge_config,
    )
    .unwrap();
    let catalog = TrustedScheduleCatalog::<Config>::new(catalog, chunking).unwrap();
    let row = catalog.rows().next().unwrap();
    let group = &row.schedule().recursive_folds[0].params.groups()[0];
    assert_eq!(group.profile.inner.matrix.coeff_linf_bound(), Some(3060));
    let opening = &group.opening;
    let exponent = opening.log_basis_open * u32::try_from(opening.num_digits_fold).unwrap();
    let chunks = row.schedule().recursive_folds[0]
        .params
        .witness_chunk
        .num_chunks;
    let delta = ((1_i128 << exponent) - 1) * i128::try_from(chunks).unwrap();
    let challenge = opening.fold_challenge_config.signed_sparse().unwrap();
    let kappa = (challenge.count_pm2 as u128)
        .checked_mul(2)
        .and_then(|twice| twice.checked_add(challenge.count_pm1 as u128))
        .unwrap();
    let kappa = i128::try_from(kappa).unwrap();
    let b0 = 1_i128 << group.profile.inner.digits.log_basis;
    assert_eq!(3060 - delta - kappa * b0, -10_011);
    // Same admission wrapper as both loader paths and the generator. Deleting
    // its check makes this test fail, independently of digest/policy rejection.
    assert!(
        matches!(admit(catalog), Err(AkitaError::InvalidSetup(message))
        if message == REJECTION)
    );
}

#[test]
fn checked_comparison_includes_equality_and_refuses_overflow() {
    assert_eq!(comparison_slack(1, 1, 4, 191, 4, 3060).unwrap(), 0);
    assert!(comparison_slack(4, 1, 1, 51, 8, 3060).is_err());
    // Exponent, diameter, chunk product, inner base, kappa product, and sum.
    for (log, digits, chunks, kappa, inner) in [
        (u32::MAX, usize::MAX, 1, 1, 1),
        (1, 129, 1, 1, 1),
        (1, 128, 2, 1, 1),
        (1, 1, 1, 1, 128),
        (1, 1, 1, u128::MAX, 1),
        (1, 128, 1, 1, 1),
    ] {
        assert!(comparison_slack(log, digits, chunks, kappa, inner, u128::MAX).is_err());
    }
    assert_eq!(comparison_slack(1, 128, 1, 0, 1, u128::MAX).unwrap(), 0);
}
