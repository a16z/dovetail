//! The binary hash relation for the challenge hash and sampler.
//!
//! The chain reduces to the committed tops, the sponge boundaries and the
//! remaining bottoms. Each becomes a dense query. The reduction returns one
//! source evaluation per query at a shared within-record point.
//!
//! # Transcript
//!
//! Every entry point borrows the caller's session as `&mut dyn Challenger`.
//! This crate creates no child transcript, derives no seed, and samples nothing
//! outside that session.

use super::{
    claims::{
        BinaryClaimSet, BinarySourceOwner, BitWeights128, ClaimId, PackedBitEvaluation,
        PackedWordPoint, SourceShape, MAX_CLAIMS, PACKING,
    },
    error::{Error, Result},
    layout::{MU_BYTES, SELECTED},
    profile::Profile,
    query::{self, Query},
    reduce,
};
use dovetail_keccak_gkr::chain::{self, ChainClaims};
pub use dovetail_keccak_gkr::Challenger;
use dovetail_keccak_gkr::F;

/// Binds the statement before the first challenge.
const LABEL: &[u8] = hash_label!("binary-hash-relation");
/// Low bit coordinates carried as the 128 packed bit weights.
const LOW_VARS: usize = 7;

pub(crate) const DENSE_SAMPLES: u32 =
    (MAX_CLAIMS + SELECTED.log_bits() + reduce::PADDING_DRAWS) as u32;

pub(crate) fn permutation_samples(profile: Profile) -> u32 {
    const INSTANCE: usize = 4;
    const LANE: usize = 5;
    const LOCAL: usize = 11;
    let l = profile.log_records();
    let params = profile.shape().params();
    let piece = params.piece_vars();
    // Product point, pack and piece rounds, local rounds, then the layer batch.
    let layer = 1 + (l - INSTANCE + piece) + LOCAL + 1;
    let closings = (params.boundaries() + 1) * INSTANCE;
    let count = l + piece + LANE + chain::LAYERS * layer + closings;
    u32::try_from(count).expect("bounded hash profile draw count")
}

/// The relation's proof messages. The aggregate owns the wire encoding; this
/// type is the decoded, bounded message set the verifier replays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashProof {
    /// The chain reduction's messages, the uncommitted lane values first.
    pub permutation: Vec<F>,
    /// The dense map reduction's messages.
    pub reduction: Vec<F>,
}

impl HashProof {
    /// Phase marker emitted immediately before the dense reduction's first draw.
    pub const DENSE_LABEL: &'static [u8] = reduce::LABEL;

    /// Draw quotas derived by the hash relation for its permutation and dense maps.
    #[must_use]
    pub fn draw_counts(profile: Profile) -> [u32; 2] {
        [permutation_samples(profile), DENSE_SAMPLES]
    }

    /// The exact message counts of a proof for `profile`: the chain reduction, then the
    /// dense sumcheck messages and one source value per query.
    #[must_use]
    pub fn lengths(profile: &Profile) -> [usize; 2] {
        [profile.shape().proof_len(), reduce::message_len(MAX_CLAIMS)]
    }

    fn check_lengths(&self, profile: Profile) -> Result<()> {
        if [self.permutation.len(), self.reduction.len()] != Self::lengths(&profile) {
            return Err(Error::ProofLength);
        }
        Ok(())
    }
}

/// What the caller's session has fixed when the relation starts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Inputs {
    /// Nothing: the relation binds its commitment and every message
    /// representative itself.
    Unbound,
    /// The complete binding encoding of the commitment to the source and
    /// data that determine every message representative: the relation
    /// absorbs neither a second time.
    BoundBySession,
}

/// Bind the statement before any challenge of this relation: profile identity, the shape
/// of the reduction (layers, pieces), the layout (record width, live prefix), the claim
/// count, source geometry and the ordered claim identities, and for [`Inputs::Unbound`]
/// the owner's commitment and the message representatives. Labels alone do not bind, so
/// the identifying numbers are observed as field elements.
fn bind(
    ch: &mut dyn Challenger,
    profile: Profile,
    owner: &BinarySourceOwner,
    mus: &[[u8; MU_BYTES]],
    inputs: Inputs,
) {
    ch.observe_label(LABEL);
    ch.observe_label(owner.profile_id());
    ch.observe(F::new(profile.records() as u64, 0));
    for number in [
        chain::LAYERS,
        profile.shape().params().pieces(),
        SELECTED.log_bits(),
        SELECTED.useful_bits(),
        MAX_CLAIMS,
        profile.log_words(),
    ] {
        ch.observe(F::new(number as u64, 0));
    }
    if super::WIDE {
        ch.observe(F::new(profile.shape().params().piece_slots() as u64, 0));
    }
    if inputs == Inputs::Unbound {
        ch.observe_label(owner.commitment());
    }
    for id in ClaimId::ordered() {
        ch.observe_label(id.label());
    }
    if inputs == Inputs::Unbound {
        ch.observe_label(hash_label!("public-mu"));
        ch.observe(F::new(mus.len() as u64, 0));
        for mu in mus {
            for chunk in mu.as_chunks::<16>().0 {
                ch.observe(F::from_le_bytes(*chunk));
            }
        }
    }
}

/// The public queries of the chain, in their bound order.
fn build_queries(claims: &ChainClaims, mus: &[[u8; MU_BYTES]]) -> Result<Vec<Query>> {
    let queries = query::chain_queries(claims, mus)?;
    if queries.len() != MAX_CLAIMS {
        return Err(Error::OpeningShape);
    }
    Ok(queries)
}

/// Sample the instance point of the chain reduction: one coordinate per record variable.
fn instance_point(ch: &mut dyn Challenger, profile: Profile) -> Vec<F> {
    (0..profile.log_records()).map(|_| ch.sample()).collect()
}

/// Turn one reduction into its typed claim.
pub(crate) fn claim_from_reduction(
    shape: SourceShape,
    id: ClaimId,
    reduction: &reduce::Reduction,
    outer: &[F],
) -> Result<PackedBitEvaluation> {
    let (low, word) = reduction.bit_point.split_at(LOW_VARS);
    debug_assert_eq!(PACKING.trailing_zeros() as usize, LOW_VARS);
    let coordinates: Vec<F> = word.iter().chain(outer).copied().collect();
    Ok(PackedBitEvaluation::new(
        id,
        PackedWordPoint::new(shape, coordinates)?,
        BitWeights128::from_low_point(low)?,
        reduction.source_value,
    ))
}

fn assemble(
    owner: &BinarySourceOwner,
    queries: &[Query],
    reductions: &[reduce::Reduction],
) -> Result<BinaryClaimSet> {
    if queries.len() != MAX_CLAIMS || reductions.len() != MAX_CLAIMS {
        return Err(Error::ClaimSet);
    }
    let shape = owner.shape();
    let claims = ClaimId::ordered()
        .into_iter()
        .zip(reductions)
        .zip(queries)
        .map(|((id, reduction), q)| claim_from_reduction(shape, id, reduction, &q.outer))
        .collect::<Result<Vec<_>>>()?;
    BinaryClaimSet::new(owner.clone(), claims)
}

/// Prove the hash relation against a committed source, in the caller's session.
///
/// Returns the proof and the typed claims the aggregate must open. The
/// claims are **not** opened here, and this function reports no success for
/// any of them.
///
/// Precondition: `owner.commitment()` is the complete binding encoding of the
/// commitment to `prepared`'s source, fixed before this call (see
/// [`BinarySourceOwner`]). This function absorbs it before its first challenge.
///
/// # Errors
/// [`Error::PublicShape`] when the owner's geometry does not match the source,
/// and the reduction's own errors.
#[cfg(feature = "prover")]
pub fn prove(
    prepared: &super::source::PreparedSource,
    owner: &BinarySourceOwner,
    ch: &mut dyn Challenger,
) -> Result<(HashProof, BinaryClaimSet)> {
    prove_with(prepared, owner, ch, Inputs::Unbound)
}

/// [`prove`] in a session that has already fixed the relation's inputs: the
/// prover of [`verify_in_bound_session`], with its two preconditions.
///
/// # Errors
/// Those of [`prove`].
#[cfg(feature = "prover")]
pub fn prove_in_bound_session(
    prepared: &super::source::PreparedSource,
    owner: &BinarySourceOwner,
    ch: &mut dyn Challenger,
) -> Result<(HashProof, BinaryClaimSet)> {
    prove_with(prepared, owner, ch, Inputs::BoundBySession)
}

#[cfg(feature = "prover")]
fn prove_with(
    prepared: &super::source::PreparedSource,
    owner: &BinarySourceOwner,
    ch: &mut dyn Challenger,
    inputs: Inputs,
) -> Result<(HashProof, BinaryClaimSet)> {
    let profile = *prepared.profile();
    if owner.shape() != SourceShape::of(&profile) {
        return Err(Error::PublicShape);
    }
    bind(ch, profile, owner, prepared.mus(), inputs);
    let instance = instance_point(ch, profile);
    let (permutation, claims) =
        chain::prove_chain(ch, prepared.witness(), &instance).map_err(|_| Error::Permutation)?;
    let queries = build_queries(&claims, prepared.mus())?;
    let outers: Vec<&[F]> = queries.iter().map(|q| q.outer.as_slice()).collect();
    let folded = prepared.fold(&outers)?;
    // Catch noncanonical prover input even at 44, whose transcript leaves
    // zero support to the aggregate filler check and zero extension.
    let tail = &folded[0][SELECTED.useful_bits()..];
    if tail.iter().any(|&x| x != F::ZERO) {
        return Err(Error::WitnessShape);
    }
    let (reduction, reductions) = reduce::prove(&queries, &folded, ch)?;
    let set = assemble(owner, &queries, &reductions)?;
    set.bind(ch);
    Ok((
        HashProof {
            permutation,
            reduction,
        },
        set,
    ))
}

/// Replay the hash relation in the caller's session.
///
/// A successful return means the chain relation and the dense maps reduce to exactly
/// these obligations, not that any of them holds: the caller must open every
/// claim against the committed source, including a claim whose weights are all
/// zero.
///
/// Precondition: `owner.commitment()` is the complete binding encoding of the
/// commitment to the source, fixed before this call (see
/// [`BinarySourceOwner`]). This function absorbs it before its first challenge;
/// if those bytes did not bind the source, a prover could pick the source after
/// the challenges and the returned claims would not constrain it.
///
/// # Errors
/// [`Error::PublicShape`], [`Error::ProofLength`], [`Error::Permutation`] and
/// the reduction's own errors.
pub fn verify(
    profile: &Profile,
    owner: &BinarySourceOwner,
    mus: &[[u8; MU_BYTES]],
    proof: &HashProof,
    ch: &mut dyn Challenger,
) -> Result<BinaryClaimSet> {
    verify_with(*profile, owner, mus, proof, ch, Inputs::Unbound)
}

/// [`verify`] in a session that has already fixed the relation's inputs.
///
/// The replay and every check are those of [`verify`]: the public term of
/// the query of the bottoms is computed from `mus`, the caller's own message
/// representatives, and a proof made for another representative fails the
/// final check of the dense reduction. What differs is the binding in front
/// of the first challenge, which absorbs neither the commitment nor a
/// representative.
///
/// Preconditions, both on the session `ch` borrows, before this call:
///
/// 1. it has absorbed the complete binding encoding of the
///    commitment to the source, the bytes of `owner.commitment()`;
/// 2. it has absorbed, or was opened on, data that determine every entry of
///    `mus`, so that the representatives are fixed before the instance point
///    is drawn.
///
/// Without the first a prover could pick the source after the challenges;
/// without the second it could pick the representatives after them.
///
/// # Errors
/// Those of [`verify`].
pub fn verify_in_bound_session(
    profile: &Profile,
    owner: &BinarySourceOwner,
    mus: &[[u8; MU_BYTES]],
    proof: &HashProof,
    ch: &mut dyn Challenger,
) -> Result<BinaryClaimSet> {
    verify_with(*profile, owner, mus, proof, ch, Inputs::BoundBySession)
}

fn verify_with(
    profile: Profile,
    owner: &BinarySourceOwner,
    mus: &[[u8; MU_BYTES]],
    proof: &HashProof,
    ch: &mut dyn Challenger,
    inputs: Inputs,
) -> Result<BinaryClaimSet> {
    if owner.shape() != SourceShape::of(&profile) || mus.len() != profile.records() {
        return Err(Error::PublicShape);
    }
    proof.check_lengths(profile)?;
    bind(ch, profile, owner, mus, inputs);
    let instance = instance_point(ch, profile);
    let claims = chain::verify_chain(ch, profile.shape(), &instance, &proof.permutation)
        .map_err(|_| Error::Permutation)?;
    let queries = build_queries(&claims, mus)?;
    let reductions = reduce::verify(&queries, &proof.reduction, ch)?;
    let set = assemble(owner, &queries, &reductions)?;
    set.bind(ch);
    Ok(set)
}

#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
mod obligation_tests;
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
super::super::tests_44! { mod replay_tests; }
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
mod tests;
