//! Borrowed prover adapters and compressed-round drivers.

#[cfg(any(test, feature = "test-hooks"))]
use super::ext_challenge_with_override;
use super::{bind_shape, round_site, terminal, SumcheckProverChannel, SumcheckRole, SumcheckShape};
use crate::claims::{EvaluationClaim, PolynomialId};
use crate::field::Ext2;
use crate::transcript::ProverSession;
use akita_error::AkitaError;
use akita_sumcheck::{EqFactoredSumcheckKernel, SumcheckKernel};
#[cfg(not(any(test, feature = "test-hooks")))]
use akita_transcript::ext_challenge;
use akita_transcript::{ChallengeCodec, ProtocolSiteId};
use jolt_field::{CanonicalEncoding, ExtField, Field};
use std::marker::PhantomData;

struct NativeProver<'a, C>(&'a mut C);

impl<E, C: SumcheckProverChannel<E>> akita_sumcheck::SumcheckProverChannel<E>
    for NativeProver<'_, C>
{
    fn state_mut(&mut self) -> &mut akita_transcript::ProverChannel {
        self.0.state_mut().native_mut()
    }
    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        self.0.sumcheck_site(invocation, round, role)
    }
    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<E, AkitaError> {
        self.0.round_challenge(invocation, round)
    }
}

/// Native prover-channel adapter borrowing the enclosing proof session.
///
/// This uses the same site convention and certified sampler as
/// [`super::BorrowedVerifierChannel`]. Rounds that carry work wrap this channel in
/// [`super::WorkedRounds`].
pub struct BorrowedProverChannel<'channel, F, E> {
    channel: &'channel mut ProverSession,
    site: ProtocolSiteId,
    fields: PhantomData<(F, E)>,
}

impl<'channel, F, E> BorrowedProverChannel<'channel, F, E> {
    /// Borrow the caller's channel without resetting or forking its state.
    #[must_use]
    pub fn new(channel: &'channel mut ProverSession, site: ProtocolSiteId) -> Self {
        Self {
            channel,
            site,
            fields: PhantomData,
        }
    }
}

impl<F, E> SumcheckProverChannel<E> for BorrowedProverChannel<'_, F, E>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + ChallengeCodec,
{
    fn state_mut(&mut self) -> &mut ProverSession {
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

/// Dedicated `Ext2` prover-channel adapter reading each round challenge from
/// 16 squeezed bytes with rejection when either limb is at or above the prime
/// modulus, matching [`super::BorrowedExt2VerifierChannel16`].
pub struct BorrowedExt2ProverChannel16<'channel> {
    channel: &'channel mut ProverSession,
    site: ProtocolSiteId,
}

impl<'channel> BorrowedExt2ProverChannel16<'channel> {
    /// Borrow the caller's prover session without resetting or forking its state.
    #[must_use]
    pub fn new(channel: &'channel mut ProverSession, site: ProtocolSiteId) -> Self {
        Self { channel, site }
    }
}

impl SumcheckProverChannel<Ext2> for BorrowedExt2ProverChannel16<'_> {
    fn state_mut(&mut self) -> &mut ProverSession {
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

/// Prove compressed product rounds with a caller-owned arithmetic kernel.
///
/// The native driver checks that the kernel agrees with `shape`, that every
/// round polynomial satisfies its running claim, and that its degree fits.
/// The returned record has the same conditional meaning as [`super::replay_product`].
pub fn prove_product<F, E, C, P>(
    kernel: &mut P,
    channel: &mut C,
    invocation: u32,
    shape: SumcheckShape,
    polynomial: PolynomialId,
) -> Result<EvaluationClaim<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckProverChannel<E>,
    P: SumcheckKernel<E> + ?Sized,
{
    let site = channel.sumcheck_site(invocation, 0, SumcheckRole::Claim);
    bind_shape::<F, E, _>(channel.state_mut(), site, shape, polynomial, None)?;
    let (point, value) = akita_sumcheck::prove_sumcheck::<F, E, _, P>(
        kernel,
        &mut NativeProver(channel),
        shape.0,
        invocation,
    )?;
    terminal(polynomial, shape, point, value)
}

/// Prove normalized equality-factored rounds without dividing by a prefix.
///
/// `equality_point` is bound before the rounds and checked against each kernel
/// coordinate. The kernel supplies normalized inner polynomials even after a
/// zero equality prefix; it must not divide by the product of bound factors.
pub fn prove_equality_factored<F, E, C, P>(
    kernel: &mut P,
    channel: &mut C,
    invocation: u32,
    shape: SumcheckShape,
    polynomial: PolynomialId,
    equality_point: &[E],
) -> Result<EvaluationClaim<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckProverChannel<E>,
    P: EqFactoredSumcheckKernel<E> + ?Sized,
{
    let site = channel.sumcheck_site(invocation, 0, SumcheckRole::Claim);
    bind_shape::<F, E, _>(
        channel.state_mut(),
        site,
        shape,
        polynomial,
        Some(equality_point),
    )?;
    let mut checked = CheckedEqualityKernel {
        kernel,
        equality_point,
    };
    let (point, value) = akita_sumcheck::prove_eq_factored_sumcheck::<F, E, _, _>(
        &mut checked,
        &mut NativeProver(channel),
        shape.0,
        invocation,
    )?;
    terminal(polynomial, shape, point, value)
}

struct CheckedEqualityKernel<'a, E, P: ?Sized> {
    kernel: &'a mut P,
    equality_point: &'a [E],
}

impl<E: Field, P: EqFactoredSumcheckKernel<E> + ?Sized> EqFactoredSumcheckKernel<E>
    for CheckedEqualityKernel<'_, E, P>
{
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }
    fn degree_bound(&self) -> usize {
        self.kernel.degree_bound()
    }
    fn input_claim(&self) -> E {
        self.kernel.input_claim()
    }
    fn current_tau(&self) -> E {
        self.kernel.current_tau()
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<jolt_poly::OmittedConstantPoly<E>, AkitaError> {
        if self.equality_point.get(round) != Some(&self.kernel.current_tau()) {
            return Err(AkitaError::InvalidInput(
                "sumcheck kernel disagrees with equality point".into(),
            ));
        }
        self.kernel.round_polynomial(round, claim)
    }
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        self.kernel.bind_challenge(round, challenge)
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        self.kernel.finish()
    }
}
