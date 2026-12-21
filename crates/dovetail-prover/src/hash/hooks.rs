use super::{AkitaError, Challenger, Gf128};
use dovetail_proof::binary_to_prime_lift::{self, MESSAGE_BYTES};
use dovetail_proof::transcript::ProverSession;
use dovetail_protocol::hash::channel::HashChannel;

/// Production binding for the shared challenger.
pub struct BoundSession;

impl HashSession for BoundSession {
    type Challenger<'a> = HashChannel<'a, ProverSession>;

    fn challenger(channel: HashChannel<'_, ProverSession>) -> Self::Challenger<'_> {
        channel
    }

    fn finish(challenger: Self::Challenger<'_>, completed: bool) -> Result<(), AkitaError> {
        challenger.finish(completed)
    }
}

pub trait HashSession {
    type Challenger<'a>: Challenger;

    fn challenger(channel: HashChannel<'_, ProverSession>) -> Self::Challenger<'_>;
    fn finish(challenger: Self::Challenger<'_>, completed: bool) -> Result<(), AkitaError>;

    #[cfg(feature = "test-support")]
    fn event(_name: &'static str) {}
}

/// Static message hooks for the binary batch and parity bridge.
pub trait HashHooks: Copy {
    fn batch_message(self, _round: usize, _msg: &mut [u8; 32]) {}
    fn encode_bridge(self, coeffs: &[u64]) -> Vec<u8> {
        binary_to_prime_lift::encode(coeffs)
    }
    fn widths(self, widths: [u8; 12]) -> [u8; 12] {
        widths
    }
    fn check_bridge(self, bytes: &[u8; MESSAGE_BYTES], value: Gf128) -> Result<(), AkitaError> {
        binary_to_prime_lift::check_message(bytes, value).map_err(|_| AkitaError::InvalidProof)?;
        Ok(())
    }
}
