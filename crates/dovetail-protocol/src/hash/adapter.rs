//! Bind each parameter set to its hash relation and convert its ordered claims for batching.

use super::{AkitaError, Gf128, SHARED_BIT_VARS};
use dovetail_types::wire::ProofSet;

pub type ExtractedBinaryClaims = (Vec<Gf128>, Vec<(Vec<Gf128>, Gf128)>);

// Each hash module defines distinct profile, owner and claim types. Keep them
// paired with the wire proof until we have checked the ordered bit points.
pub trait HashAdapter: ProofSet {
    type Profile: Copy;
    type Owner;
    type Claims;
    const DENSE_LABEL: &'static [u8];

    fn log_records(profile: Self::Profile) -> usize;
    fn draw_counts(profile: Self::Profile) -> [u32; 2];
    fn extract(
        claims: &Self::Claims,
        profile: Self::Profile,
    ) -> Result<ExtractedBinaryClaims, AkitaError>;
}

macro_rules! impl_hash_adapter {
    ($set:ident, $module:ident) => {
        impl HashAdapter for dovetail_types::$set {
            type Profile = dovetail_hash::$module::Profile;
            type Owner = dovetail_hash::$module::claims::BinarySourceOwner;
            type Claims = dovetail_hash::$module::claims::BinaryClaimSet;
            const DENSE_LABEL: &'static [u8] = Self::HashProof::DENSE_LABEL;

            fn log_records(profile: Self::Profile) -> usize {
                profile.log_records()
            }

            fn draw_counts(profile: Self::Profile) -> [u32; 2] {
                Self::HashProof::draw_counts(profile)
            }

            fn extract(
                claims: &Self::Claims,
                profile: Self::Profile,
            ) -> Result<ExtractedBinaryClaims, AkitaError> {
                let claims = claims.claims();
                let ordered = dovetail_hash::$module::claims::ClaimId::ordered();
                let total_vars = profile.log_bits();
                if claims.len() != ordered.len() || total_vars <= SHARED_BIT_VARS {
                    return Err(AkitaError::InvalidProof);
                }

                // low_point validates all 128 weights. Only the remaining claims
                // need to match that table to share its seven low coordinates.
                let (first, rest) = claims.split_first().ok_or(AkitaError::InvalidProof)?;
                let common = first.weights();
                let shared = common.low_point().ok_or(AkitaError::InvalidProof)?;
                if rest.iter().any(|claim| claim.weights() != common) {
                    return Err(AkitaError::InvalidProof);
                }

                let mut items = Vec::with_capacity(claims.len());
                for (claim, id) in claims.iter().zip(ordered) {
                    let point = claim.point().coordinates();
                    if claim.id() != id || point.len() != total_vars - SHARED_BIT_VARS {
                        return Err(AkitaError::InvalidProof);
                    }
                    items.push((point.to_vec(), claim.value()));
                }
                Ok((shared, items))
            }
        }
    };
}
impl_hash_adapter!(MlDsa44, mldsa44);
impl_hash_adapter!(MlDsa65, mldsa65);
impl_hash_adapter!(MlDsa87, mldsa87);
