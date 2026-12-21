//! Application-owned v8 channels and fixed-size message conveniences.

#[cfg(any(test, feature = "prover"))]
use super::ProverChannel;
use super::{ProverSession, VerifierChannel, VerifierSession};
use akita_error::AkitaError;
use akita_transcript::{ChallengeCodec, ProofChannel, ProtocolSiteId};
use jolt_field::CanonicalEncoding;

const SESSION_TAG: [u8; 32] = jolt_transcript::protocol_tag(b"dovetail/native-channel/v1");

fn instance(session: &[u8], statement: &[u8]) -> Result<Vec<u8>, AkitaError> {
    if session.len() > super::MAX_EVENT_BYTES || statement.len() > super::MAX_EVENT_BYTES {
        return Err(AkitaError::InvalidInput(
            "channel instance exceeds bounds".into(),
        ));
    }
    let mut bytes = Vec::with_capacity(16 + session.len() + statement.len());
    bytes.extend_from_slice(&(session.len() as u64).to_le_bytes());
    bytes.extend_from_slice(session);
    bytes.extend_from_slice(&(statement.len() as u64).to_le_bytes());
    bytes.extend_from_slice(statement);
    Ok(bytes)
}

/// Initialize the application session. Embedded Akita binds its own descriptor
/// when the opening starts, after the application's staged commitments.
#[cfg(any(test, feature = "prover"))]
pub fn new_prover_channel(session: &[u8], statement: &[u8]) -> Result<ProverChannel, AkitaError> {
    Ok(ProverChannel::new(jolt_transcript::prover_transcript(
        &SESSION_TAG,
        &jolt_transcript::BytesMsg(instance(session, statement)?),
    )))
}

/// Initialize the matching verifier on the same application instance.
pub fn new_verifier_channel<'proof>(
    session: &[u8],
    statement: &[u8],
    proof: &'proof [u8],
) -> Result<VerifierChannel<'proof>, AkitaError> {
    Ok(VerifierChannel::new(jolt_transcript::verifier_transcript(
        &SESSION_TAG,
        &jolt_transcript::BytesMsg(instance(session, statement)?),
        proof,
    )))
}

/// Single-field convenience using the v8 pooled challenge codec.
pub trait FieldChannel: ProofChannel {
    /// Draw a fixed byte message, retaining verifier poisoning checks.
    fn challenge_bytes<const N: usize>(&mut self) -> Result<[u8; N], AkitaError> {
        self.challenge_message(N, |bytes| {
            bytes.try_into().map_err(|_| AkitaError::InvalidProof)
        })
    }

    /// Draw one field element without changing the caller's session.
    fn field_challenge<F: ChallengeCodec>(&mut self) -> Result<F, AkitaError> {
        let value = self
            .challenges(1)?
            .pop()
            .ok_or_else(|| AkitaError::Internal("empty field challenge message".into()));
        self.guard(value)
    }
}
impl<C: ProofChannel + ?Sized> FieldChannel for C {}

/// Poison a native verifier after an application-level rejection.
pub fn invalidate(channel: &mut VerifierSession<'_>) {
    let _ = akita_transcript::reject(channel.native_mut());
}

/// Emit one fixed-size field atom. The surrounding protocol fixes its position.
pub fn send_field<F: CanonicalEncoding>(channel: &mut ProverSession, value: F) {
    // A singleton has no count arithmetic that can overflow.
    akita_transcript::send_field_group(channel.native_mut(), ProtocolSiteId::default(), &[value])
        .expect("one canonical field atom has a representable size");
}

/// Read the corresponding canonical atom; malformed input poisons the channel.
pub fn receive_field<F: CanonicalEncoding>(
    channel: &mut VerifierSession<'_>,
) -> Result<F, AkitaError> {
    let value =
        akita_transcript::receive_field_group(channel.native_mut(), ProtocolSiteId::default(), 1)?
            .pop()
            .ok_or(AkitaError::InvalidProof);
    channel.guard(value)
}

/// Emit a byte group whose length is fixed by the enclosing protocol grammar.
pub fn send_bytes(channel: &mut ProverSession, bytes: &[u8]) {
    akita_transcript::send_byte_group(channel.native_mut(), ProtocolSiteId::default(), bytes)
        .expect("a slice length fits the native message count");
}

/// Read a byte group whose length comes from the enclosing trusted grammar.
pub fn receive_bytes(channel: &mut VerifierSession<'_>, len: usize) -> Result<Vec<u8>, AkitaError> {
    akita_transcript::receive_byte_group(channel.native_mut(), ProtocolSiteId::default(), len)
}

/// Exchange one fixed-size byte message using the native one-byte `u8` codec.
/// The enclosing protocol fixes `N`; native v8 absorbs one word-padded message.
pub fn exchange_bytes<const N: usize, C: ProofChannel + ?Sized>(
    channel: &mut C,
    bytes: &mut [u8; N],
) -> Result<(), AkitaError> {
    channel.exchange(bytes)
}
