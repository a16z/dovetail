//! Keep native v8 mutable owners behind the unsized application session seam.

use super::{AkitaError, ProtocolSiteId, SumcheckRole, VerifierSession};
use crate::transcript::WorkChannel;
use crate::work::WorkClass;

#[cfg(feature = "prover")]
mod prover;
#[cfg(feature = "prover")]
pub use prover::SumcheckProverChannel;

/// Caller-selected work and challenge schedule on a borrowed verifier session.
///
/// The adapter cannot reveal a replaceable native owner:
/// ```compile_fail,E0277
/// use dovetail_proof::field::{Ext2, Fp};
/// use dovetail_proof::sumcheck::{BorrowedVerifierChannel, SumcheckVerifierChannel};
/// use dovetail_proof::transcript::VerifierChannel;
/// fn replace<'p>(view: &mut BorrowedVerifierChannel<'_, 'p, Fp, Ext2>,
///                other: &mut VerifierChannel<'p>) {
///     std::mem::swap(view.state_mut(), &mut **other);
/// }
/// ```
pub trait SumcheckVerifierChannel<'proof, E> {
    /// Borrow the non-replaceable physical session view.
    fn state_mut(&mut self) -> &mut VerifierSession<'proof>;
    /// Return the complete public identity of a sumcheck record.
    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId;
    /// Check the scheduled work before drawing the round challenge.
    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<E, AkitaError>;
}

/// A caller's channel with one work step before every round challenge.
///
/// The nonce follows the round message, or the caller's own event when the
/// hook draws a batching coefficient, and precedes everything the wrapped
/// channel absorbs and squeezes for the challenge. The wrapped channel must
/// make no work call of its own.
pub struct WorkedRounds<'channel, C> {
    channel: &'channel mut C,
    bits: u32,
}

impl<'channel, C> WorkedRounds<'channel, C> {
    /// Borrow `channel` for rounds that each carry the work of `class`.
    #[must_use]
    pub fn new(channel: &'channel mut C, class: WorkClass) -> Self {
        Self {
            channel,
            bits: class.bits(),
        }
    }
}

impl<'proof, E, C: SumcheckVerifierChannel<'proof, E>> SumcheckVerifierChannel<'proof, E>
    for WorkedRounds<'_, C>
{
    fn state_mut(&mut self) -> &mut VerifierSession<'proof> {
        self.channel.state_mut()
    }
    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        self.channel.sumcheck_site(invocation, round, role)
    }
    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<E, AkitaError> {
        self.channel.state_mut().work(self.bits)?;
        self.channel.round_challenge(invocation, round)
    }
}

pub(super) struct NativeVerifier<'a, C>(pub(super) &'a mut C);

impl<'proof, E, C: SumcheckVerifierChannel<'proof, E>>
    akita_sumcheck::SumcheckVerifierChannel<'proof, E> for NativeVerifier<'_, C>
{
    fn state_mut(&mut self) -> &mut akita_transcript::VerifierChannel<'proof> {
        self.0.state_mut().native_mut()
    }
    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        self.0.sumcheck_site(invocation, round, role)
    }
    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<E, AkitaError> {
        self.0.round_challenge(invocation, round)
    }
}
