use super::WorkedRounds;
use crate::sumcheck::SumcheckRole;
use crate::transcript::{ProverSession, WorkChannel};
use akita_error::AkitaError;
use akita_transcript::ProtocolSiteId;

/// Caller-selected work and challenge schedule on a borrowed prover session.
///
/// The prover adapter also retains the non-replaceable view:
/// ```compile_fail,E0277
/// use dovetail_proof::field::{Ext2, Fp};
/// use dovetail_proof::sumcheck::{BorrowedProverChannel, SumcheckProverChannel};
/// use dovetail_proof::transcript::ProverChannel;
/// fn replace(view: &mut BorrowedProverChannel<'_, Fp, Ext2>,
///            other: &mut ProverChannel) {
///     std::mem::swap(view.state_mut(), &mut **other);
/// }
/// ```
pub trait SumcheckProverChannel<E> {
    /// Borrow the non-replaceable physical session view.
    fn state_mut(&mut self) -> &mut ProverSession;
    /// Return the complete public identity of a sumcheck record.
    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId;
    /// Perform the scheduled work before drawing the round challenge.
    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<E, AkitaError>;
}

impl<E, C: SumcheckProverChannel<E>> SumcheckProverChannel<E> for WorkedRounds<'_, C> {
    fn state_mut(&mut self) -> &mut ProverSession {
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
