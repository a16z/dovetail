//! Typed binary claim records with checked constructors.
//!
//! Each claim names a source and an evaluation over GF(2^128).
//! [`PackedBitEvaluation::bit_point`] orders coordinates least significant
//! first, starting with the seven bit-in-word coordinates, followed by the
//! word and record coordinates. The aggregate batches these evaluations
//! and ties the result to the committed bits through the parity bridge.

use super::{
    error::{Error, Result},
    layout::SELECTED,
    profile::Profile,
};
use dovetail_keccak_gkr::{Challenger, F};

pub use crate::weights::{BitWeights128, PACKING};

const BOUNDARIES: usize = SELECTED.chain().boundaries();
/// Number of original obligations, including the tops and bottoms.
pub const MAX_CLAIMS: usize = SELECTED.max_claims();

const _: () = assert!(MAX_CLAIMS == BOUNDARIES + 2);

/// The ordered claim identities this relation fixes. The order is bound into
/// the transcript, so it is part of the statement, not a presentation detail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ClaimId {
    /// The committed top lanes of every active piece.
    ChainTops,
    /// Block introduced before permutation `k + 1`. The last also carries sampler input.
    ChainBoundary(u8),
    /// Block zero, all challenge cuts and all sampler cuts.
    ChainBottoms,
}

impl ClaimId {
    /// The selected identities in their bound order.
    #[must_use]
    pub fn ordered() -> [ClaimId; MAX_CLAIMS] {
        std::array::from_fn(|index| match index {
            0 => ClaimId::ChainTops,
            index if index <= BOUNDARIES => ClaimId::ChainBoundary(index as u8 - 1),
            _ => ClaimId::ChainBottoms,
        })
    }

    /// The stable label bound into the transcript.
    ///
    /// # Panics
    /// Panics for an out-of-range boundary index, which [`Self::ordered`] never yields.
    #[must_use]
    pub fn label(self) -> &'static [u8] {
        const BOUNDARY: [&[u8]; 8] = [
            hash_label!("chain-boundary-0"),
            hash_label!("chain-boundary-1"),
            hash_label!("chain-boundary-2"),
            hash_label!("chain-boundary-3"),
            hash_label!("chain-boundary-4"),
            hash_label!("chain-boundary-5"),
            hash_label!("chain-boundary-6"),
            hash_label!("chain-boundary-7"),
        ];
        match self {
            ClaimId::ChainTops => hash_label!("chain-tops"),
            ClaimId::ChainBoundary(k) => BOUNDARY[..BOUNDARIES][usize::from(k)],
            ClaimId::ChainBottoms => hash_label!("chain-bottoms"),
        }
    }
}

/// The source geometry every claim of a set shares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceShape {
    log_words: usize,
    records: usize,
}

impl SourceShape {
    /// The shape of `profile`'s packed source.
    #[must_use]
    pub fn of(profile: &Profile) -> Self {
        Self {
            log_words: profile.log_words(),
            records: profile.records(),
        }
    }

    /// Coordinates of a packed-word point.
    #[must_use]
    pub fn log_words(self) -> usize {
        self.log_words
    }

    /// Records in the batch.
    #[must_use]
    pub fn records(self) -> usize {
        self.records
    }
}

/// The source profile, geometry and commitment identity supplied by the caller.
/// The protocol aggregate supplies the commitment to G. Its parity bridge
/// and joint opening authenticate the logical source bits against G.
///
/// # Binding precondition
///
/// The caller must supply the complete binding encoding of the commitment.
/// Standalone proving and verification absorb it before their first challenge.
/// In a bound session the caller must have already absorbed it. A label or
/// index alone would let the prover choose the source after the challenges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinarySourceOwner {
    profile_id: &'static [u8],
    shape: SourceShape,
    commitment: Vec<u8>,
}

impl BinarySourceOwner {
    /// Bind a committed source to this relation's profile.
    ///
    /// `commitment` must be the complete binding encoding of the source commitment.
    /// See the binding precondition on [`BinarySourceOwner`].
    ///
    /// # Errors
    /// [`Error::ClaimGeometry`] when the commitment identity is empty.
    pub fn new(profile: &Profile, commitment: Vec<u8>) -> Result<Self> {
        if commitment.is_empty() {
            return Err(Error::ClaimGeometry);
        }
        Ok(Self {
            profile_id: super::PROFILE_ID,
            shape: SourceShape::of(profile),
            commitment,
        })
    }

    /// The source geometry.
    #[must_use]
    pub fn shape(&self) -> SourceShape {
        self.shape
    }

    /// The admitted profile identity.
    #[must_use]
    pub fn profile_id(&self) -> &'static [u8] {
        self.profile_id
    }

    /// The opaque commitment identity. Both roles absorb these bytes, whole,
    /// before their first challenge.
    #[must_use]
    pub fn commitment(&self) -> &[u8] {
        &self.commitment
    }
}

/// A packed-word point: exactly `log_words` coordinates, LSB first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedWordPoint {
    coordinates: Vec<F>,
}

impl PackedWordPoint {
    /// Admit `coordinates` as a packed-word point of `shape`.
    ///
    /// # Errors
    /// [`Error::PointLength`] when the coordinate count is not `log_words`.
    pub fn new(shape: SourceShape, coordinates: Vec<F>) -> Result<Self> {
        if coordinates.len() != shape.log_words() {
            return Err(Error::PointLength);
        }
        Ok(Self { coordinates })
    }

    /// The LSB-first coordinates.
    #[must_use]
    pub fn coordinates(&self) -> &[F] {
        &self.coordinates
    }
}

/// One typed obligation on the packed binary source:
/// `value = sum_x eq(point, x) * sum_b weights[b] * bit_b(source_word_x)`.
///
/// Holding this value is not evidence that it holds. Only the opening layer can
/// establish it, and it must, including when every weight is zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedBitEvaluation {
    id: ClaimId,
    point: PackedWordPoint,
    weights: BitWeights128,
    value: F,
}

impl PackedBitEvaluation {
    /// Record one obligation.
    #[must_use]
    pub fn new(id: ClaimId, point: PackedWordPoint, weights: BitWeights128, value: F) -> Self {
        Self {
            id,
            point,
            weights,
            value,
        }
    }

    /// The claim identity.
    #[must_use]
    pub fn id(&self) -> ClaimId {
        self.id
    }

    /// The packed-word point.
    #[must_use]
    pub fn point(&self) -> &PackedWordPoint {
        &self.point
    }

    /// The 128 bit weights.
    #[must_use]
    pub fn weights(&self) -> &BitWeights128 {
        &self.weights
    }

    /// The claimed value.
    #[must_use]
    pub fn value(&self) -> F {
        self.value
    }

    /// The claim's full bit point, least significant first: the seven
    /// bit-in-word coordinates, then the packed-word point's coordinates (word
    /// within the record, then record). At this point the claim is the plain
    /// multilinear evaluation of the source bits, `value = source(bit_point)`.
    ///
    /// Every claim the relation's `prove` and `verify` return has one.
    /// `None` means the weights are not the equality weights of any low point,
    /// so the record is not a single evaluation and cannot be handed to the
    /// opening in that form.
    #[must_use]
    pub fn bit_point(&self) -> Option<Vec<F>> {
        let mut point = self.weights.low_point()?;
        point.extend_from_slice(self.point.coordinates());
        Some(point)
    }
}

/// A nonempty, bounded, ordered claim set against one owner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryClaimSet {
    owner: BinarySourceOwner,
    claims: Vec<PackedBitEvaluation>,
}

impl BinaryClaimSet {
    /// Admit `claims` against `owner`.
    ///
    /// # Errors
    /// [`Error::ClaimSet`] for an empty or oversized set, or a repeated
    /// identity; [`Error::ClaimGeometry`] when a point does not match the
    /// owner's geometry.
    pub fn new(owner: BinarySourceOwner, claims: Vec<PackedBitEvaluation>) -> Result<Self> {
        if claims.is_empty() || claims.len() > MAX_CLAIMS {
            return Err(Error::ClaimSet);
        }
        for (i, claim) in claims.iter().enumerate() {
            if claim.point().coordinates().len() != owner.shape().log_words() {
                return Err(Error::ClaimGeometry);
            }
            if claims[..i].iter().any(|other| other.id() == claim.id()) {
                return Err(Error::ClaimSet);
            }
        }
        Ok(Self { owner, claims })
    }

    /// The owner every claim is against.
    #[must_use]
    pub fn owner(&self) -> &BinarySourceOwner {
        &self.owner
    }

    /// The claims in their bound order.
    #[must_use]
    pub fn claims(&self) -> &[PackedBitEvaluation] {
        &self.claims
    }

    /// Bind the complete ordered obligation list before any consumer mixes it.
    ///
    /// This absorbs the owner, geometry, identities, points, all 128 weights
    /// and values into the caller's session without drawing a challenge. It
    /// neither authenticates the source nor creates an opening receipt. The
    /// aggregate must still authenticate these claims against the commitment.
    pub fn bind(&self, ch: &mut dyn Challenger) {
        ch.observe_label(hash_label!("binary-claim-set"));
        ch.observe_label(self.owner.profile_id());
        ch.observe(F::new(self.owner.shape().records() as u64, 0));
        ch.observe(F::new(self.owner.shape().log_words() as u64, 0));
        ch.observe_label(self.owner.commitment());
        ch.observe(F::new(self.claims.len() as u64, 0));
        for claim in &self.claims {
            ch.observe_label(claim.id().label());
            ch.observe(F::new(claim.point().coordinates().len() as u64, 0));
            for &coordinate in claim.point().coordinates() {
                ch.observe(coordinate);
            }
            for &weight in claim.weights().weights() {
                ch.observe(weight);
            }
            ch.observe(claim.value());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owner(records: usize) -> BinarySourceOwner {
        let profile = Profile::new(records).unwrap();
        BinarySourceOwner::new(&profile, vec![7; 32]).unwrap()
    }

    fn point(shape: SourceShape, seed: u64) -> PackedWordPoint {
        let coordinates = (0..shape.log_words())
            .map(|i| F::new(seed + i as u64 + 1, 0))
            .collect();
        PackedWordPoint::new(shape, coordinates).unwrap()
    }

    fn weights() -> BitWeights128 {
        BitWeights128::new(vec![F::ONE; PACKING]).unwrap()
    }

    #[test]
    fn owner_requires_a_commitment_identity() {
        let profile = Profile::new(64).unwrap();
        assert_eq!(
            BinarySourceOwner::new(&profile, Vec::new()),
            Err(Error::ClaimGeometry)
        );
    }

    #[test]
    fn wrong_point_length_rejected() {
        let o = owner(64);
        assert_eq!(
            PackedWordPoint::new(o.shape(), vec![F::ONE; 3]),
            Err(Error::PointLength)
        );
    }

    #[test]
    fn wrong_weight_count_rejected() {
        assert_eq!(
            BitWeights128::new(vec![F::ONE; 127]),
            Err(Error::WeightCount)
        );
        assert_eq!(
            BitWeights128::new(vec![F::ONE; 129]),
            Err(Error::WeightCount)
        );
        assert_eq!(
            BitWeights128::from_low_point(&[F::ONE; 6]),
            Err(Error::PointLength)
        );
    }

    #[test]
    fn low_point_weights_are_the_equality_weights() {
        let low: Vec<F> = (0..7).map(|i| F::new(3 + i, 11)).collect();
        let w = BitWeights128::from_low_point(&low).unwrap();
        for (bit, &actual) in w.weights().iter().enumerate() {
            let mut expected = F::ONE;
            for (j, &x) in low.iter().enumerate() {
                expected *= if (bit >> j) & 1 == 1 { x } else { F::ONE + x };
            }
            assert_eq!(actual, expected);
        }
        // The equality weights sum to one over the cube.
        let total = w.weights().iter().fold(F::ZERO, |a, &b| a + b);
        assert_eq!(total, F::ONE);
    }

    #[test]
    fn equality_weights_give_back_their_low_point() {
        let lows: [Vec<F>; 4] = [
            vec![F::ZERO; 7],
            vec![F::ONE; 7],
            (0..7)
                .map(|i| if i % 2 == 0 { F::ONE } else { F::ZERO })
                .collect(),
            (0..7).map(|i| F::new(3 + i, 11 * i + 5)).collect(),
        ];
        for low in lows {
            let w = BitWeights128::from_low_point(&low).unwrap();
            assert_eq!(w.low_point(), Some(low));
        }
    }

    #[test]
    fn other_weights_have_no_low_point() {
        assert_eq!(weights().low_point(), None);
        let zero = BitWeights128::new(vec![F::ZERO; PACKING]).unwrap();
        assert_eq!(zero.low_point(), None);
        let low: Vec<F> = (0..7).map(|i| F::new(5 + i, 2)).collect();
        let mut perturbed = BitWeights128::from_low_point(&low)
            .unwrap()
            .weights()
            .to_vec();
        perturbed[37] += F::ONE;
        assert_eq!(BitWeights128::new(perturbed).unwrap().low_point(), None);
    }

    #[test]
    fn bit_point_is_the_low_point_then_the_word_point() {
        let o = owner(64);
        let low: Vec<F> = (0..7).map(|i| F::new(9 + i, 4)).collect();
        let word = point(o.shape(), 3);
        let claim = PackedBitEvaluation::new(
            ClaimId::ChainBottoms,
            word.clone(),
            BitWeights128::from_low_point(&low).unwrap(),
            F::ONE,
        );
        let expected: Vec<F> = low.iter().chain(word.coordinates()).copied().collect();
        assert_eq!(claim.bit_point(), Some(expected));
        let flat = PackedBitEvaluation::new(ClaimId::ChainBottoms, word, weights(), F::ONE);
        assert_eq!(flat.bit_point(), None);
    }

    #[test]
    fn empty_duplicated_and_oversized_sets_rejected() {
        let o = owner(64);
        assert_eq!(
            BinaryClaimSet::new(o.clone(), Vec::new()),
            Err(Error::ClaimSet)
        );
        let duplicate = vec![
            PackedBitEvaluation::new(ClaimId::ChainTops, point(o.shape(), 1), weights(), F::ONE),
            PackedBitEvaluation::new(ClaimId::ChainTops, point(o.shape(), 2), weights(), F::ONE),
        ];
        assert_eq!(
            BinaryClaimSet::new(o.clone(), duplicate),
            Err(Error::ClaimSet)
        );
        let oversized: Vec<_> = (0..=MAX_CLAIMS)
            .map(|i| {
                PackedBitEvaluation::new(
                    ClaimId::ordered()[i % MAX_CLAIMS],
                    point(o.shape(), i as u64),
                    weights(),
                    F::ONE,
                )
            })
            .collect();
        assert_eq!(BinaryClaimSet::new(o, oversized), Err(Error::ClaimSet));
    }

    #[test]
    fn a_point_from_another_geometry_is_rejected() {
        let small = owner(64);
        let large = owner(128);
        let claim = PackedBitEvaluation::new(
            ClaimId::ChainBottoms,
            point(large.shape(), 5),
            weights(),
            F::ONE,
        );
        assert_eq!(
            BinaryClaimSet::new(small, vec![claim]),
            Err(Error::ClaimGeometry)
        );
    }

    #[test]
    fn repeated_points_and_zero_weights_are_legal() {
        let o = owner(64);
        let zero = BitWeights128::new(vec![F::ZERO; PACKING]).unwrap();
        let claims = vec![
            PackedBitEvaluation::new(
                ClaimId::ChainTops,
                point(o.shape(), 9),
                zero.clone(),
                F::ZERO,
            ),
            PackedBitEvaluation::new(ClaimId::ChainBottoms, point(o.shape(), 9), zero, F::ZERO),
        ];
        let set = BinaryClaimSet::new(o, claims).unwrap();
        assert_eq!(set.claims().len(), 2);
    }
}
