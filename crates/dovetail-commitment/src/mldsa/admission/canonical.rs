//! Conservative canonical A comparison, additional to Akita's diagonal audit.

use akita_challenges::FoldChallengeDistribution;
use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::GroupOpenPhaseParams;
use akita_schedules::ResolvedScheduleRow;

const REJECTION: &str = "commitment matrix A differs from the canonical expansion";

fn invalid() -> AkitaError {
    AkitaError::InvalidSetup(REJECTION.into())
}

pub(crate) fn admit<C: CommitmentConfig>(
    catalog: TrustedScheduleCatalog<C>,
) -> Result<TrustedScheduleCatalog<C>, AkitaError> {
    for row in catalog.rows() {
        check_row(row)?;
    }
    Ok(catalog)
}

fn check_row(row: &ResolvedScheduleRow) -> Result<(), AkitaError> {
    for fold in &row.schedule().recursive_folds {
        for group in fold.params.groups() {
            if group.setup_natural_len.is_some() {
                slack(group, fold.params.witness_chunk.num_chunks)?;
            }
        }
    }
    Ok(())
}

// Use the setup group's A view and the consuming fold's chunk count. Root
// application sources and terminal own sources are not canonical occurrences.
fn slack(group: &GroupOpenPhaseParams, chunks: usize) -> Result<u128, AkitaError> {
    let opening = &group.opening;
    let challenge = &opening.fold_challenge_config;
    // Same L1 mass as FoldChallengeNorms, without saturating sparse usize sums.
    // Keep this exhaustive: a new family needs an explicit conservative bound.
    let kappa = match challenge {
        FoldChallengeDistribution::SignedSparse(sparse) => (sparse.count_pm2 as u128)
            .checked_mul(2)
            .and_then(|twice| twice.checked_add(sparse.count_pm1 as u128))
            .ok_or_else(invalid)?,
        FoldChallengeDistribution::BinaryRoot => return Err(invalid()),
    };
    let eta_a = group
        .profile
        .inner
        .matrix
        .coeff_linf_bound()
        .ok_or_else(invalid)?;
    comparison_slack(
        opening.log_basis_open,
        opening.num_digits_fold,
        chunks,
        kappa,
        group.profile.inner.digits.log_basis,
        eta_a,
    )
}

fn comparison_slack(
    log_basis_response: u32,
    fold_decomposed_digits: usize,
    num_response_chunks: usize,
    kappa: u128,
    log_basis_inner: u32,
    eta_a: u128,
) -> Result<u128, AkitaError> {
    if log_basis_response == 0 || fold_decomposed_digits == 0 || num_response_chunks == 0 {
        return Err(invalid());
    }
    let exponent = u128::from(log_basis_response)
        .checked_mul(fold_decomposed_digits as u128)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(invalid)?;
    // 2^128 - 1 is representable; larger diameters are not. Never saturate.
    let diameter = if exponent == u128::BITS {
        u128::MAX
    } else {
        1_u128.checked_shl(exponent).ok_or_else(invalid)? - 1
    };
    let delta = diameter
        .checked_mul(num_response_chunks as u128)
        .ok_or_else(invalid)?;
    let b0 = 1_u128.checked_shl(log_basis_inner).ok_or_else(invalid)?;
    let lhs = kappa
        .checked_mul(b0)
        .and_then(|term| delta.checked_add(term))
        .ok_or_else(invalid)?;
    eta_a.checked_sub(lhs).ok_or_else(invalid)
}

#[cfg(test)]
mod tests;
