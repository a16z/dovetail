//! Borrowed-channel adapters for Akita's compressed sumcheck driver.
//!
//! The caller chooses the degree, round order, initial claim, and terminal
//! polynomial identity. Replaying rounds produces an unauthenticated
//! [`EvaluationClaim`]; the caller must check its value against its relation and
//! discharge every resulting source evaluation through the opening protocol.
//! These adapters neither construct a transcript nor perform a PCS opening.

use crate::claims::{EvaluationClaim, PolynomialId, MAX_VARIABLES};
use crate::field::Ext2;
use crate::transcript::VerifierSession;
use akita_error::AkitaError;
use akita_transcript::{ext_challenge, ChallengeCodec, ProofChannel, ProtocolSiteId};
use jolt_field::{CanonicalEncoding, ExtField, Field};
use std::marker::PhantomData;

pub use akita_sumcheck::SumcheckRole;
#[cfg(feature = "prover")]
pub use akita_sumcheck::{EqFactoredSumcheckKernel, SumcheckKernel};

#[cfg(feature = "prover")]
pub use jolt_poly::UnivariatePoly;

mod channel;
#[cfg(feature = "prover")]
pub use channel::SumcheckProverChannel;
pub use channel::{SumcheckVerifierChannel, WorkedRounds};

#[cfg(feature = "prover")]
mod prover;
#[cfg(feature = "prover")]
pub use prover::{
    prove_equality_factored, prove_product, BorrowedExt2ProverChannel16, BorrowedProverChannel,
};

/// Verifier-selected compressed-round grammar.
///
/// For product rounds `degree_bound` bounds the full round polynomial. For
/// equality-factored rounds it bounds the inner polynomial after removing the
/// current linear equality factor. Both encodings send exactly `degree_bound`
/// extension coefficients per round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SumcheckShape(akita_sumcheck::SumcheckShape);

impl SumcheckShape {
    /// Check the native grammar and the evaluation-claim dimension limit.
    pub fn new(num_rounds: usize, degree_bound: usize) -> Result<Self, AkitaError> {
        if num_rounds > MAX_VARIABLES {
            return Err(AkitaError::InvalidSetup(
                "sumcheck dimension exceeds evaluation-claim limit".into(),
            ));
        }
        akita_sumcheck::SumcheckShape::new(num_rounds, degree_bound).map(Self)
    }

    /// Number of variables, in the order chosen by the caller's kernel.
    #[must_use]
    pub fn num_rounds(self) -> usize {
        self.0.num_rounds()
    }

    /// Number of transmitted extension coefficients per round.
    #[must_use]
    pub fn degree_bound(self) -> usize {
        self.0.degree_bound()
    }

    /// The checked shape in Akita's native form, for a prover that drives
    /// Akita's sumcheck directly after [`bind_product_shape`].
    #[must_use]
    pub fn native(self) -> akita_sumcheck::SumcheckShape {
        self.0
    }
}

/// Native verifier-channel adapter borrowing the enclosing proof session.
///
/// The supplied site retains its family, level, stage, and group coordinates;
/// the driver supplies invocation, round, and role. Challenges use Akita's
/// joint v8 extension codec. Rounds that carry work wrap this channel in
/// [`WorkedRounds`] and use the same replay functions.
pub struct BorrowedVerifierChannel<'channel, 'proof, F, E> {
    channel: &'channel mut VerifierSession<'proof>,
    site: ProtocolSiteId,
    fields: PhantomData<(F, E)>,
}

impl<'channel, 'proof, F, E> BorrowedVerifierChannel<'channel, 'proof, F, E> {
    /// Borrow the caller's channel without resetting or forking its state.
    #[must_use]
    pub fn new(channel: &'channel mut VerifierSession<'proof>, site: ProtocolSiteId) -> Self {
        Self {
            channel,
            site,
            fields: PhantomData,
        }
    }
}

fn round_site(
    mut site: ProtocolSiteId,
    invocation: u32,
    round: u32,
    role: SumcheckRole,
) -> ProtocolSiteId {
    site.invocation = invocation;
    site.round = round;
    site.detail = role as u32;
    site.limb = 0;
    site
}

/// Preserve the native squeeze and context while testing a pooled round at one site.
#[cfg(any(test, feature = "test-hooks"))]
fn ext_challenge_with_override<E: ChallengeCodec, C: ProofChannel>(
    channel: &mut C,
    site: ProtocolSiteId,
) -> Result<E, AkitaError> {
    let forced = if E::challenge_bytes(1) == Some(32) {
        crate::transcript::take_site_ext2_override(site)
    } else {
        None
    };
    if let Some(forced) = forced {
        channel.context(akita_transcript::ProtocolContextRecord::new(
            site.to_bytes(),
            akita_transcript::ProtocolMessageKind::Challenge as u32,
            0,
            0,
            32,
        ));
        let drawn = channel.challenge_message(32, |_| {
            let mut elems = E::decode_challenges(&forced, 1).ok_or(AkitaError::InvalidProof)?;
            elems.pop().ok_or(AkitaError::InvalidProof)
        });
        return channel.guard(drawn);
    }
    ext_challenge::<E, _>(channel, site)
}

impl<'proof, F, E> SumcheckVerifierChannel<'proof, E> for BorrowedVerifierChannel<'_, 'proof, F, E>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + ChallengeCodec,
{
    fn state_mut(&mut self) -> &mut VerifierSession<'proof> {
        self.channel
    }

    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        round_site(self.site, invocation, round, role)
    }

    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<E, AkitaError> {
        let site = self.sumcheck_site(invocation, round, SumcheckRole::Challenge);
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.channel
                .note(|| crate::work::census::Event::Round(site.to_bytes()));
            ext_challenge_with_override::<E, _>(self.channel.native_mut(), site)
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        ext_challenge::<E, _>(self.channel.native_mut(), site)
    }
}

/// Dedicated `Ext2` verifier-channel adapter reading each round challenge from
/// 16 squeezed bytes with rejection when either limb is at or above the prime
/// modulus, preserving [`WorkedRounds`], context length 16, and uninterrupted
/// reads without touching `jolt-transcript` or Akita openings.
pub struct BorrowedExt2VerifierChannel16<'channel, 'proof> {
    channel: &'channel mut VerifierSession<'proof>,
    site: ProtocolSiteId,
}

impl<'channel, 'proof> BorrowedExt2VerifierChannel16<'channel, 'proof> {
    /// Borrow the caller's verifier session without resetting or forking its state.
    #[must_use]
    pub fn new(channel: &'channel mut VerifierSession<'proof>, site: ProtocolSiteId) -> Self {
        Self { channel, site }
    }
}

impl<'proof> SumcheckVerifierChannel<'proof, Ext2> for BorrowedExt2VerifierChannel16<'_, 'proof> {
    fn state_mut(&mut self) -> &mut VerifierSession<'proof> {
        self.channel
    }

    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        round_site(self.site, invocation, round, role)
    }

    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<Ext2, AkitaError> {
        let site = self.sumcheck_site(invocation, round, SumcheckRole::Challenge);
        #[cfg(any(test, feature = "test-hooks"))]
        self.channel
            .note(|| crate::work::census::Event::Round(site.to_bytes()));
        crate::transcript::challenge_extension_prebound(self.channel.native_mut(), site)
    }
}

fn bind_shape<F, E, C>(
    channel: &mut C,
    site: ProtocolSiteId,
    shape: SumcheckShape,
    polynomial: PolynomialId,
    equality_point: Option<&[E]>,
) -> Result<(), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: ProofChannel + ?Sized,
{
    // Every variable-length component has an explicit fixed-width count. The
    // event mechanism also binds the label and payload lengths. In particular,
    // diagnostic native context() records are not relied on for shape binding.
    let mut payload = Vec::new();
    payload.extend_from_slice(&site.to_bytes());
    payload.push(u8::from(equality_point.is_some()));
    payload.extend_from_slice(
        &u32::try_from(shape.num_rounds())
            .map_err(|_| AkitaError::InvalidSetup("sumcheck round count overflows u32".into()))?
            .to_le_bytes(),
    );
    payload.extend_from_slice(
        &u64::try_from(shape.degree_bound())
            .map_err(|_| AkitaError::InvalidSetup("sumcheck degree overflows u64".into()))?
            .to_le_bytes(),
    );
    payload.extend_from_slice(&F::MODULUS_BITS.to_le_bytes());
    payload.extend_from_slice(
        &u64::try_from(F::NUM_BYTES)
            .map_err(|_| AkitaError::InvalidSetup("sumcheck field width overflows u64".into()))?
            .to_le_bytes(),
    );
    payload.extend_from_slice(
        &u64::try_from(E::DEGREE)
            .map_err(|_| {
                AkitaError::InvalidSetup("sumcheck extension degree overflows u64".into())
            })?
            .to_le_bytes(),
    );
    payload.extend_from_slice(polynomial.namespace());
    payload.extend_from_slice(&polynomial.group().to_le_bytes());
    payload.extend_from_slice(&polynomial.polynomial().to_le_bytes());
    if let Some(point) = equality_point {
        if point.is_empty() || point.len() != shape.num_rounds() {
            return Err(AkitaError::InvalidSetup(
                "equality point disagrees with sumcheck round count".into(),
            ));
        }
        let bytes = point
            .len()
            .checked_mul(E::DEGREE)
            .and_then(|count| count.checked_mul(F::NUM_BYTES))
            .ok_or_else(|| AkitaError::InvalidSetup("sumcheck equality point overflows".into()))?;
        payload
            .try_reserve_exact(bytes)
            .map_err(|_| AkitaError::InvalidSetup("sumcheck equality point is too large".into()))?;
        for coordinate in point {
            for coefficient in coordinate.to_base_vec() {
                payload.extend_from_slice(&coefficient.to_bytes_le_vec());
            }
        }
    }
    crate::transcript::absorb_event(channel, b"dovetail/sumcheck-shape/v1", &payload)
}

/// Absorb the shape record of compressed product rounds at `site`, byte for
/// byte the record that [`replay_product`] (and the `prover` feature's
/// `prove_product`) absorbs before its rounds.
///
/// `site` is the claim site of round zero of the rounds' invocation. A prover
/// that drives Akita's native sumcheck itself, without this crate's `prover`
/// feature, calls this and then runs its rounds on [`SumcheckShape::native`],
/// so the record has one encoder.
pub fn bind_product_shape<F, E, C>(
    channel: &mut C,
    site: ProtocolSiteId,
    shape: SumcheckShape,
    polynomial: PolynomialId,
) -> Result<(), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: ProofChannel + ?Sized,
{
    bind_shape::<F, E, C>(channel, site, shape, polynomial, None)
}

fn terminal<E>(
    polynomial: PolynomialId,
    shape: SumcheckShape,
    point: Vec<E>,
    value: E,
) -> Result<EvaluationClaim<E>, AkitaError> {
    EvaluationClaim::new(polynomial, shape.num_rounds(), point, value)
        .map_err(|error| AkitaError::InvalidInput(error.to_string()))
}

/// Replay compressed product rounds into a terminal evaluation obligation.
///
/// Akita reconstructs the omitted linear coefficient from the running claim,
/// using `c1 = claim - 2*c0 - sum(c2..)`, also in characteristic two. The
/// returned point keeps the kernel's round order unchanged. `shape` must come
/// from the verifier's profile; the caller must perform the terminal relation
/// check and finish the enclosing channel to reject unconsumed proof bytes.
pub fn replay_product<'proof, F, E, C>(
    channel: &mut C,
    invocation: u32,
    shape: SumcheckShape,
    polynomial: PolynomialId,
    input_claim: E,
) -> Result<EvaluationClaim<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckVerifierChannel<'proof, E>,
{
    let site = channel.sumcheck_site(invocation, 0, SumcheckRole::Claim);
    bind_shape::<F, E, _>(channel.state_mut(), site, shape, polynomial, None)?;
    let result = akita_sumcheck::verify_sumcheck_rounds::<F, E, _>(
        &mut channel::NativeVerifier(channel),
        invocation,
        input_claim,
        shape.0,
    )?;
    terminal(polynomial, shape, result.challenges, result.output_claim)
}

/// Replay normalized equality-factored rounds into a terminal obligation.
///
/// The equality point follows the caller's round order. Each message omits the
/// constant coefficient of the inner polynomial `q`; it is recovered as
/// `q0 = claim - tau * sum(q1..)`. Earlier equality factors are excluded from
/// the running claim. This division-free normalization is the fallback even
/// when an earlier equality factor is zero, so a zero prefix never discards
/// later constraints. The terminal value is the inner polynomial evaluation,
/// with all equality factors removed. The caller owns its terminal check.
pub fn replay_equality_factored<'proof, F, E, C>(
    channel: &mut C,
    invocation: u32,
    shape: SumcheckShape,
    polynomial: PolynomialId,
    equality_point: &[E],
    input_claim: E,
) -> Result<EvaluationClaim<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckVerifierChannel<'proof, E>,
{
    let site = channel.sumcheck_site(invocation, 0, SumcheckRole::Claim);
    bind_shape::<F, E, _>(
        channel.state_mut(),
        site,
        shape,
        polynomial,
        Some(equality_point),
    )?;
    let result = akita_sumcheck::verify_eq_factored_sumcheck_rounds::<F, E, _>(
        equality_point,
        input_claim,
        shape.0,
        &mut channel::NativeVerifier(channel),
        invocation,
    )?;
    terminal(polynomial, shape, result.challenges, result.output_claim)
}

#[cfg(test)]
mod shape_tests {
    use super::*;

    #[test]
    fn invalid_shapes_reject_before_any_channel_operation() {
        assert!(SumcheckShape::new(2, 0).is_err());
        assert_eq!(SumcheckShape::new(33, 3).unwrap().num_rounds(), 33);
        assert!(SumcheckShape::new(MAX_VARIABLES + 1, 2).is_err());
        assert!(SumcheckShape::new(2, usize::MAX).is_err());
        assert_eq!(SumcheckShape::new(3, 2).unwrap().num_rounds(), 3);
        assert_eq!(SumcheckShape::new(3, 2).unwrap().degree_bound(), 2);
    }
}

#[cfg(all(test, feature = "prover"))]
mod tests;
