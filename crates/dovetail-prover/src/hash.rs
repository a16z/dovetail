//! Bind each prepared hash source to its parameter set and prove in the bound session.

mod bridge;

mod hooks;
mod prover;
mod prover_bridge;

#[cfg(not(feature = "test-support"))]
pub(crate) use hooks::HashSession;
#[cfg(feature = "test-support")]
pub use hooks::HashSession;
pub use hooks::{BoundSession, HashHooks};
pub use prover::prove_hash_and_bridge_for;

use akita_error::AkitaError;
use dovetail_keccak_gkr::{Challenger, F as Gf128};
use dovetail_protocol::hash::HashAdapter;

pub trait HashProver:
    HashAdapter + crate::input::RecordSet<Profile = <Self as HashAdapter>::Profile>
{
    fn bind_source(
        source: &Self::Source,
        records: usize,
        commitment: Vec<u8>,
    ) -> Result<(<Self as HashAdapter>::Profile, Self::Owner), AkitaError>;
    fn prove_hash(
        source: &Self::Source,
        owner: &Self::Owner,
        ch: &mut dyn Challenger,
    ) -> dovetail_hash::mldsa44::Result<(Self::HashProof, Self::Claims)>;
    fn into_words(source: Self::Source) -> Vec<Gf128>;
}

macro_rules! impl_hash_prover {
    ($set:ident, $module:ident) => {
        impl HashProver for dovetail_types::$set {
            fn bind_source(
                source: &Self::Source,
                records: usize,
                commitment: Vec<u8>,
            ) -> Result<(dovetail_hash::$module::Profile, Self::Owner), AkitaError> {
                let profile = *source.profile();
                if profile.records() != records || source.words().len() != profile.words() {
                    return Err(AkitaError::InvalidProof);
                }
                let owner =
                    Self::Owner::new(&profile, commitment).map_err(|_| AkitaError::InvalidProof)?;
                Ok((profile, owner))
            }

            fn prove_hash(
                source: &Self::Source,
                owner: &Self::Owner,
                ch: &mut dyn Challenger,
            ) -> dovetail_hash::mldsa44::Result<(Self::HashProof, Self::Claims)> {
                dovetail_hash::$module::prove_in_bound_session(source, owner, ch)
            }

            fn into_words(source: Self::Source) -> Vec<Gf128> {
                source.into_words()
            }
        }
    };
}
impl_hash_prover!(MlDsa44, mldsa44);
impl_hash_prover!(MlDsa65, mldsa65);
impl_hash_prover!(MlDsa87, mldsa87);
