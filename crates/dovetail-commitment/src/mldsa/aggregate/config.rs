//! Native fields and digit profile admission for the two-group opening.

use akita_params::SisModulusProfileId;

/// The native commitment and opening field, distinct from application GF128.
pub type PcsPrime = jolt_field::Prime64Offset59;
/// Native transcript challenges use the quadratic extension of the source field.
pub type PcsChallenge = jolt_field::Ext2<PcsPrime>;

/// Admit one balanced base-eight digit per expanded source slot.
pub fn validate_digit_source_profile(
    profile: &akita_params::GroupCommitPhaseParams,
) -> Result<(), akita_error::AkitaError> {
    validate_one_digit_source_profile(profile, || {
        akita_error::AkitaError::InvalidSetup(
            "ML-DSA source requires a one-digit base-eight Q64 profile".into(),
        )
    })
}

/// Check the one-digit base-eight source profile before admitting a commitment.
/// The small-prime form reduces the inner matrix modulo a small prime.
/// The field form requires 22 outer digits and an inner ring dimension
/// of at most 512. The caller supplies `refusal` for an invalid field profile.
pub fn validate_one_digit_source_profile(
    profile: &akita_params::GroupCommitPhaseParams,
    refusal: impl FnOnce() -> akita_error::AkitaError,
) -> Result<(), akita_error::AkitaError> {
    if let Some(result) = validate_small_prime_source_profile(profile) {
        return result;
    }
    if profile.inner.matrix.sis_modulus_profile() != SisModulusProfileId::Q64Offset59
        || profile.outer.matrix.sis_modulus_profile() != SisModulusProfileId::Q64Offset59
        || profile.inner.digits.log_basis != 3
        || profile.inner.digits.num_digits != 1
        || profile.outer.digits.log_basis != 3
        || profile.outer.digits.num_digits != 22
        || profile.inner.matrix.ring_dimension() > 512
        || profile.outer.matrix.ring_dimension() != 64
    {
        return Err(refusal());
    }
    profile.validate_frozen_precommit(64)
}

/// Admit a ring-512 source whose inner matrix is taken modulo a small prime:
/// the one-digit base-eight profile of [`validate_digit_source_profile`] with
/// the outer depth of the prime in the place of the 22 digits of a field
/// image. `None` for a profile whose inner matrix is over the field.
#[must_use]
pub fn validate_small_prime_source_profile(
    profile: &akita_params::GroupCommitPhaseParams,
) -> Option<Result<(), akita_error::AkitaError>> {
    validate_small_prime_at_degree(profile, 512)
}

pub(crate) fn validate_small_prime_at_degree(
    profile: &akita_params::GroupCommitPhaseParams,
    degree: usize,
) -> Option<Result<(), akita_error::AkitaError>> {
    let prime = profile.inner.matrix.commit_modulus().small_prime()?;
    if profile.inner.matrix.sis_modulus_profile() != SisModulusProfileId::Q64Offset59
        || profile.outer.matrix.sis_modulus_profile() != SisModulusProfileId::Q64Offset59
        || profile.inner.digits.log_basis != 3
        || profile.inner.digits.num_digits != 1
        || profile.outer.digits.log_basis != 3
        || profile.outer.digits.num_digits != akita_params::small_modulus_outer_depth(prime, 3)
        || profile.inner.matrix.ring_dimension() != degree
        || profile.outer.matrix.ring_dimension() != 64
    {
        return Some(Err(akita_error::AkitaError::InvalidSetup(format!(
            "ML-DSA small-prime source requires a one-digit base-eight ring-{degree} profile"
        ))));
    }
    Some(profile.validate_frozen_precommit(64))
}

/// Family selector of the producer of the hash bits.
pub const HASH_BITS_FAMILY: u32 = 1;
