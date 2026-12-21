use super::test_support::CountedChallenger;
use super::{AkitaError, ChannelChallenger};
use dovetail_proof::transcript::ProverSession;

impl super::HashHooks for crate::protocol::prover::NoHooks {}

pub(in crate::protocol) struct CountedSession;

impl dovetail_prover::hash::HashSession for CountedSession {
    type Challenger<'a> = CountedChallenger<'a, ProverSession>;

    fn challenger(channel: ChannelChallenger<'_, ProverSession>) -> Self::Challenger<'_> {
        CountedChallenger::new(channel)
    }

    fn finish(challenger: Self::Challenger<'_>, completed: bool) -> Result<(), AkitaError> {
        challenger.finish_prover(completed)
    }

    fn event(name: &'static str) {
        crate::protocol::prover::event(name);
    }
}
