//! Owned v8 state with an unsized, non-replaceable public session view.

use akita_error::AkitaError;
use akita_transcript::{ChallengeCodec, ProofChannel, ProtocolContextRecord};
use spongefish_v8::{Encoding, FromNarg, VerificationError};
use std::ops::{Deref, DerefMut};

/// Borrowed session view. The private unsized tail prevents `mem::swap` on a
/// scoped view. The verifier always keeps its native state private.
pub struct SessionView<C, Tail: ?Sized = [()]> {
    native: C,
    // The record of a test that observes this session; see `work::census`.
    #[cfg(any(test, feature = "test-hooks"))]
    census: Option<crate::work::census::Recorder>,
    _tail: Tail,
}

/// Owned session, with completion available only to its owner.
pub struct Channel<C> {
    session: Box<SessionView<C, [(); 0]>>,
}

/// Application-owned prover state.
pub type ProverChannel = Channel<akita_transcript::ProverChannel>;
/// Application-owned verifier state.
pub type VerifierChannel<'proof> = Channel<akita_transcript::VerifierChannel<'proof>>;
/// Unsized prover view exposed by scoped operations.
/// Only the channel owner can lend its native state to the opening prover.
///
/// ```compile_fail,E0599
/// use dovetail_proof::transcript::ProverSession;
/// fn open_from_borrowed_session(view: &mut ProverSession) {
///     view.with_opening_prover(|_| Ok(())).unwrap();
/// }
/// ```
pub type ProverSession = SessionView<akita_transcript::ProverChannel>;
/// Unsized verifier view exposed by scoped operations.
pub type VerifierSession<'proof> = SessionView<akita_transcript::VerifierChannel<'proof>>;

impl<C> Channel<C> {
    pub(super) fn new(native: C) -> Self {
        Self {
            session: Box::new(SessionView {
                native,
                #[cfg(any(test, feature = "test-hooks"))]
                census: crate::work::census::recorder(),
                _tail: [],
            }),
        }
    }
}

impl<C> Deref for Channel<C> {
    type Target = SessionView<C>;

    fn deref(&self) -> &Self::Target {
        self.session.as_ref()
    }
}

impl<C> DerefMut for Channel<C> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.session.as_mut()
    }
}

impl<C, Tail: ?Sized> SessionView<C, Tail> {
    pub(crate) fn native_mut(&mut self) -> &mut C {
        #[cfg(any(test, feature = "test-hooks"))]
        self.note(|| crate::work::census::Event::Native);
        &mut self.native
    }

    /// Add one operation to the record of an observing test, if there is one.
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn note(&self, event: impl FnOnce() -> crate::work::census::Event) {
        if let Some(census) = &self.census {
            census.note(event());
        }
    }
}

impl ProverChannel {
    /// Lend the native prover to Akita for one embedded opening. The adapter
    /// must continue the same transcript and leave the owner in place.
    #[cfg(feature = "prover")]
    #[doc(hidden)]
    pub fn with_opening_prover(
        &mut self,
        prove: impl FnOnce(&mut akita_transcript::ProverChannel) -> Result<(), AkitaError>,
    ) -> Result<(), AkitaError> {
        prove(self.native_mut())
    }

    /// Read the argument string after all prover messages have been emitted.
    #[must_use]
    pub fn narg_string(&self) -> &[u8] {
        self.session.native.narg_string()
    }
}

impl VerifierChannel<'_> {
    /// Consume the owner and reject trailing bytes or any earlier failure.
    pub fn check_eof(self) -> Result<(), AkitaError> {
        self.session
            .native
            .check_eof()
            .map_err(|_| AkitaError::InvalidProof)
    }
}

#[cfg(any(test, feature = "prover"))]
impl ProverSession {
    /// Execute the native v8 work transition on this physical session.
    pub fn grind(&mut self, bits: u32) -> Result<(), AkitaError> {
        use akita_transcript::ProverTranscript;
        #[cfg(any(test, feature = "test-hooks"))]
        let (asked, bits, start) = (
            bits,
            self.census
                .as_ref()
                .map_or(bits, |census| census.exponent(bits)),
            self.native.narg_string().len(),
        );
        #[cfg(any(test, feature = "test-hooks"))]
        if bits > 0
            && self
                .census
                .as_ref()
                .is_some_and(crate::work::census::Recorder::should_fail_prover_work)
        {
            let bound = 1_u32
                .checked_shl(bits + u32::from(akita_transcript::GRINDING_NONCE_SLACK_BITS))
                .unwrap_or(u32::MAX);
            let oracle = self.native.verifier_message_oracle();
            let failing = (0..bound)
                .find(|&candidate| {
                    let word = akita_transcript::NonceAtom::new(candidate).word();
                    let mut check = [0_u8; 8];
                    oracle(&word, &mut check);
                    u64::from_le_bytes(check).trailing_zeros() < bits
                })
                .ok_or(AkitaError::InvalidProof)?;
            akita_transcript::send_nonce(&mut self.native, failing);
            let () = self
                .native
                .verifier_message_as(usize::from(akita_transcript::GRINDING_CHECK_BYTES), |_| ());
            self.note(|| crate::work::census::Event::Work {
                bits: asked,
                accepted: true,
                nonce: Some([start, self.native.narg_string().len()]),
            });
            return Ok(());
        }
        // One span per nonce search: the spans count the work steps and
        // their durations are the time inside the search. A step of zero
        // bits searches nothing and has no span.
        #[cfg(feature = "trace")]
        let search = (bits > 0).then(|| {
            let span =
                tracing::info_span!("dovetail.work_step", bits, attempts = tracing::field::Empty);
            (span.entered(), self.native.narg_string().len())
        });
        let result = self
            .native
            .grind(bits)
            .map_err(|_| AkitaError::InvalidProof);
        #[cfg(feature = "trace")]
        if let (Some((span, sent)), Ok(())) = (search, &result) {
            span.record("attempts", attempts(&self.native.narg_string()[sent..]));
        }
        #[cfg(any(test, feature = "test-hooks"))]
        self.note(|| crate::work::census::Event::Work {
            bits: asked,
            accepted: result.is_ok(),
            nonce: Some([start, self.native.narg_string().len()]),
        });
        result
    }

    /// Search up to `max_candidates` work nonces in increasing order from zero,
    /// running `attempt` on a detached copy of this session for each nonce
    /// whose `bits`-bit proof-of-work check passes.
    ///
    /// `attempt` returns `Ok(Some(value))` to accept the candidate, `Ok(None)`
    /// to reject the candidate and continue searching, or `Err(err)` to abort
    /// immediately without retrying. Only the accepted candidate's work nonce
    /// is committed to the live session; on exhaustion or error the live
    /// session is left unchanged. When the first passing nonce is accepted, the
    /// committed wire bytes and post-work sponge state match [`Self::grind`].
    pub fn try_work_candidates<T>(
        &mut self,
        bits: u32,
        max_candidates: u32,
        mut attempt: impl FnMut(&mut Self) -> Result<Option<T>, AkitaError>,
    ) -> Result<T, AkitaError> {
        use akita_transcript::{
            send_nonce, NonceAtom, ProverTranscript, GRINDING_CHECK_BYTES,
            GRINDING_NONCE_SLACK_BITS, MAX_GRINDING_BITS,
        };
        const _: () = assert!(GRINDING_CHECK_BYTES == 8);

        // In tests the local predicate applies the same failure injection to
        // the detached and live checks. Both still call the ordinary predicate.
        #[cfg(any(test, feature = "test-hooks"))]
        let (bits, mut census, work_check_passes) = self.candidate_census(bits, max_candidates);

        if bits > u32::from(MAX_GRINDING_BITS) || max_candidates == 0 {
            return Err(AkitaError::InvalidProof);
        }

        if bits == 0 {
            return self.try_zero_bit_work(
                #[cfg(any(test, feature = "test-hooks"))]
                (census.asked, census.start),
                attempt,
            );
        }

        let bound = 1_u32
            .checked_shl(bits + u32::from(GRINDING_NONCE_SLACK_BITS))
            .map_or(max_candidates, |limit| limit.min(max_candidates));
        let check_len = usize::from(GRINDING_CHECK_BYTES);
        #[cfg(feature = "trace")]
        let mut active_span = Some((
            tracing::info_span!("dovetail.work_step", bits, attempts = tracing::field::Empty)
                .entered(),
            0_u64,
        ));

        let oracle = self.native.verifier_message_oracle();
        let mut trial: Option<ProverChannel> = None;
        for candidate in 0..bound {
            #[cfg(feature = "trace")]
            bump_work_span(&mut active_span, bits);
            let word = NonceAtom::new(candidate).word();
            let mut check = [0_u8; 8];
            oracle(&word, &mut check);
            #[cfg(any(test, feature = "test-hooks"))]
            if !census.try_candidate(candidate, check, bits) {
                continue;
            }
            #[cfg(not(any(test, feature = "test-hooks")))]
            if u64::from_le_bytes(check).trailing_zeros() < bits {
                continue;
            }
            #[cfg(feature = "trace")]
            close_work_span(&mut active_span);
            let detached = trial.get_or_insert_with(new_detached_trial);
            detached.session.native.duplex_sponge_state = self.native.duplex_sponge_state.clone();
            detached.session.native.public_message_as(&word[..], |b| b);
            if !detached
                .session
                .native
                .verifier_message_as(check_len, |bytes| work_check_passes(bytes, bits))
            {
                return Err(AkitaError::InvalidProof);
            }
            if let Some(accepted) = attempt(detached.session.as_mut())? {
                send_nonce(&mut self.native, candidate);
                if !self
                    .native
                    .verifier_message_as(check_len, |bytes| work_check_passes(bytes, bits))
                {
                    return Err(AkitaError::InvalidProof);
                }
                #[cfg(any(test, feature = "test-hooks"))]
                census.commit(self, candidate);
                return Ok(accepted);
            }
        }
        #[cfg(feature = "trace")]
        close_work_span(&mut active_span);
        #[cfg(any(test, feature = "test-hooks"))]
        self.note_work_candidate(census.asked, false, census.start);
        Err(AkitaError::InvalidProof)
    }

    /// Draw one 16-byte rejecting prebound `Ext2` challenge for a detached trial
    /// without recording a diagnostic `context` event on the calling thread.
    pub fn trial_challenge_extension_prebound(&mut self) -> Result<crate::field::Ext2, AkitaError> {
        let drawn = self.challenge_message(16, |bytes| {
            #[cfg(test)]
            let forced = super::take_test_ext2_override();
            #[cfg(test)]
            let bytes = forced.as_ref().map_or(bytes, |b| &b[..]);
            crate::field::decode_ext2(bytes).map_err(|_| AkitaError::InvalidProof)
        });
        self.guard(drawn)
    }

    fn try_zero_bit_work<T>(
        &mut self,
        #[cfg(any(test, feature = "test-hooks"))] (asked, start): (u32, usize),
        mut attempt: impl FnMut(&mut Self) -> Result<Option<T>, AkitaError>,
    ) -> Result<T, AkitaError> {
        use akita_transcript::ProverTranscript;
        let mut zero_trial = new_detached_trial();
        zero_trial.session.native.duplex_sponge_state = self.native.duplex_sponge_state.clone();
        let Some(accepted) = attempt(zero_trial.session.as_mut())? else {
            #[cfg(any(test, feature = "test-hooks"))]
            self.note_work_candidate(asked, false, start);
            return Err(AkitaError::InvalidProof);
        };
        self.native.grind(0).map_err(|_| AkitaError::InvalidProof)?;
        #[cfg(any(test, feature = "test-hooks"))]
        self.note_work_candidate(asked, true, start);
        Ok(accepted)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn note_work_candidate(&self, bits: u32, accepted: bool, start: usize) {
        self.note(|| crate::work::census::Event::Work {
            bits,
            accepted,
            nonce: Some([start, self.native.narg_string().len()]),
        });
    }
}

#[cfg(all(any(test, feature = "prover"), any(test, feature = "test-hooks")))]
mod observed_search;

#[cfg(any(test, feature = "prover"))]
fn new_detached_trial() -> ProverChannel {
    Channel {
        session: Box::new(SessionView {
            native: akita_transcript::new_prover_channel(b""),
            #[cfg(any(test, feature = "test-hooks"))]
            census: None,
            _tail: [],
        }),
    }
}

#[cfg(any(test, feature = "prover"))]
fn work_check_passes(bytes: &[u8], bits: u32) -> bool {
    <[u8; 8]>::try_from(bytes).is_ok_and(|word| u64::from_le_bytes(word).trailing_zeros() >= bits)
}

#[cfg(all(feature = "trace", any(test, feature = "prover")))]
fn bump_work_span(slot: &mut Option<(tracing::span::EnteredSpan, u64)>, bits: u32) {
    let (_, count) = slot.get_or_insert_with(|| {
        (
            tracing::info_span!(
                "dovetail.work_step.retry",
                bits,
                attempts = tracing::field::Empty
            )
            .entered(),
            0_u64,
        )
    });
    *count = count.saturating_add(1);
}

#[cfg(all(feature = "trace", any(test, feature = "prover")))]
fn close_work_span(slot: &mut Option<(tracing::span::EnteredSpan, u64)>) {
    if let Some((span, count)) = slot.take() {
        span.record("attempts", count);
    }
}

/// The hash attempts of the search that sent `nonce`, one canonical LEB128
/// integer: the search takes the nonces in increasing order from zero, so it
/// made one attempt more than the nonce it sent.
#[cfg(all(feature = "trace", any(test, feature = "prover")))]
fn attempts(nonce: &[u8]) -> u64 {
    let least = nonce
        .iter()
        .rev()
        .fold(0_u64, |value, &byte| (value << 7) | u64::from(byte & 0x7f));
    least.saturating_add(1)
}

impl VerifierSession<'_> {
    /// Check the native v8 work transition, retaining rejection poisoning.
    pub fn check_grind(&mut self, bits: u32) -> Result<(), AkitaError> {
        use akita_transcript::VerifierTranscript;
        #[cfg(any(test, feature = "test-hooks"))]
        if bits > 0
            && bits <= u32::from(akita_transcript::MAX_GRINDING_BITS)
            && self
                .census
                .as_ref()
                .is_some_and(crate::work::census::Recorder::should_skip_verifier_work)
        {
            let result = match akita_transcript::receive_nonce(&mut self.native) {
                Ok(nonce) => {
                    let bound =
                        1_u64 << (bits + u32::from(akita_transcript::GRINDING_NONCE_SLACK_BITS));
                    if u64::from(nonce) < bound {
                        ProofChannel::challenge_message(
                            &mut self.native,
                            usize::from(akita_transcript::GRINDING_CHECK_BYTES),
                            |_| Ok(()),
                        )
                    } else {
                        let _ = akita_transcript::reject(&mut self.native);
                        Err(AkitaError::InvalidProof)
                    }
                }
                Err(_) => Err(AkitaError::InvalidProof),
            };
            self.note(|| crate::work::census::Event::Work {
                bits,
                accepted: result.is_ok(),
                nonce: None,
            });
            return result;
        }
        let result = self
            .native
            .check_grind(bits)
            .map_err(|_| AkitaError::InvalidProof);
        #[cfg(any(test, feature = "test-hooks"))]
        self.note(|| crate::work::census::Event::Work {
            bits,
            accepted: result.is_ok(),
            nonce: None,
        });
        result
    }
}

/// Wire bytes of one signed word: a little-endian two's-complement `i32`.
/// Every string of four bytes is the word of one integer, and an integer has
/// one word.
const SIGNED_WORD_BYTES: usize = 4;

/// The absorbed form of a message of signed words: for each word the eight
/// little-endian bytes of its residue in `0..p`, with `p` the modulus of the
/// prime field. These are the bytes of the canonical proof atom of the field
/// element that the word names, so a message of words is absorbed as the
/// message of those atoms is. Eight bytes per word: a whole number of
/// transcript words, and nothing is padded. Two different words have
/// different residues, since `p` is above `2^32`.
fn signed_absorbed(words: &[i32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 * words.len());
    for &word in words {
        let magnitude = u64::from(word.unsigned_abs());
        let residue = if word < 0 {
            crate::field::MODULUS - magnitude
        } else {
            magnitude
        };
        bytes.extend_from_slice(&residue.to_le_bytes());
    }
    bytes
}

#[cfg(any(test, feature = "prover"))]
impl ProverSession {
    /// Send one proof message of signed words: four wire bytes per word,
    /// absorbed as [`signed_absorbed`] states. An empty message sends and
    /// absorbs nothing.
    pub fn send_signed(&mut self, words: &[i32]) {
        #[cfg(any(test, feature = "test-hooks"))]
        self.note(|| crate::work::census::Event::Message(words.len()));
        if words.is_empty() {
            return;
        }
        self.native
            .prover_message_with(words, signed_absorbed, |words, wire| {
                for word in words {
                    wire.extend_from_slice(&word.to_le_bytes());
                }
            });
    }
}

impl VerifierSession<'_> {
    /// Read one proof message of `words.len()` signed words sent by
    /// `send_signed` and absorb it as the prover did. The count comes from
    /// bound data. A proof that ends inside the message is refused and
    /// nothing is absorbed. The caller checks the range of the words.
    pub fn receive_signed(&mut self, words: &mut [i32]) -> Result<(), AkitaError> {
        #[cfg(any(test, feature = "test-hooks"))]
        self.note(|| crate::work::census::Event::Message(words.len()));
        if words.is_empty() {
            return Ok(());
        }
        let count = words.len();
        let received = self
            .native
            .prover_message_with(
                |reader| {
                    let mut read = Vec::new();
                    read.try_reserve_exact(count)
                        .map_err(|_| VerificationError)?;
                    for _ in 0..count {
                        read.push(i32::from_le_bytes(
                            reader.take_array::<SIGNED_WORD_BYTES>()?,
                        ));
                    }
                    Ok(read)
                },
                |read| signed_absorbed(read),
            )
            .map_err(|_| AkitaError::InvalidProof)?;
        words.copy_from_slice(&received);
        Ok(())
    }
}

// The session's own channel operations reach the native state directly: a
// loan through `native_mut` is recorded as one for an observing test.
macro_rules! delegate_channel {
    ($state:expr, $method:ident $(, $arg:expr)*) => {
        $state.native.$method($($arg),*)
    };
}

#[cfg(any(test, feature = "prover"))]
impl ProverSession {
    /// Absorb already-framed public bytes directly into the duplex sponge
    /// without allocating or copying an intermediate padded buffer.
    pub(super) fn absorb_raw(&mut self, bytes: &[u8]) {
        if !bytes.is_empty() {
            self.native.public_message_as(bytes, |b| b);
        }
    }

    /// Absorb `frames`, the word-padded public messages of whole events one after another,
    /// directly into the duplex sponge with no intermediate copy.
    #[cfg(feature = "prover")]
    pub(super) fn public_frames(&mut self, frames: &[u8]) {
        #[cfg(test)]
        tap::record(frames);
        self.absorb_raw(frames);
    }
}

impl VerifierSession<'_> {
    /// Absorb already-framed public bytes directly into the duplex sponge
    /// without allocating or copying an intermediate padded buffer.
    pub(super) fn absorb_raw(&mut self, bytes: &[u8]) {
        if !bytes.is_empty() {
            self.native.public_message_as(bytes, |b| b);
        }
    }

    /// Absorb `frames`, the word-padded public messages of whole events one after another,
    /// directly into the duplex sponge with no intermediate copy.
    pub(super) fn public_frames(&mut self, frames: &[u8]) {
        #[cfg(all(test, feature = "prover"))]
        tap::record(frames);
        self.absorb_raw(frames);
    }
}

impl<C: ProofChannel, Tail: ?Sized> ProofChannel for SessionView<C, Tail> {
    fn context(&mut self, record: ProtocolContextRecord) {
        delegate_channel!(self, context, record);
    }
    fn public(&mut self, bytes: &[u8]) {
        #[cfg(any(test, feature = "test-hooks"))]
        self.note(|| crate::work::census::Event::Public {
            len: bytes.len(),
            head: bytes[..bytes.len().min(crate::work::census::HEAD)].to_vec(),
        });
        delegate_channel!(self, public, bytes);
    }
    fn exchange<T: Encoding + FromNarg + Copy>(
        &mut self,
        messages: &mut [T],
    ) -> Result<(), AkitaError> {
        #[cfg(any(test, feature = "test-hooks"))]
        self.note(|| crate::work::census::Event::Message(messages.len()));
        delegate_channel!(self, exchange, messages)
    }
    fn challenges<E: ChallengeCodec>(&mut self, len: usize) -> Result<Vec<E>, AkitaError> {
        #[cfg(any(test, feature = "test-hooks"))]
        self.note(|| crate::work::census::Event::Challenges(len));
        #[cfg(any(test, feature = "test-hooks"))]
        let forced = if len == 1 && E::challenge_bytes(1) == Some(32) {
            self.census.as_ref().and_then(|rec| {
                crate::transcript::take_work_step_ext2_override(rec.work_steps_taken())
            })
        } else {
            None
        };
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(forced) = forced {
            let drawn = self.native.challenge_message(32, |_| {
                E::decode_challenges(&forced, 1).ok_or(AkitaError::InvalidProof)
            });
            return self.native.guard(drawn);
        }
        delegate_channel!(self, challenges, len)
    }
    fn challenge_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<T, AkitaError>,
    ) -> Result<T, AkitaError> {
        #[cfg(any(test, feature = "test-hooks"))]
        self.note(|| crate::work::census::Event::ChallengeBytes(len));
        delegate_channel!(self, challenge_message, len, decode)
    }
    fn guard<T>(&mut self, result: Result<T, AkitaError>) -> Result<T, AkitaError> {
        delegate_channel!(self, guard, result)
    }
}

impl<C: ProofChannel> ProofChannel for Channel<C> {
    fn context(&mut self, record: ProtocolContextRecord) {
        self.session.context(record);
    }
    fn public(&mut self, bytes: &[u8]) {
        self.session.public(bytes);
    }
    fn exchange<T: Encoding + FromNarg + Copy>(
        &mut self,
        messages: &mut [T],
    ) -> Result<(), AkitaError> {
        self.session.exchange(messages)
    }
    fn challenges<E: ChallengeCodec>(&mut self, len: usize) -> Result<Vec<E>, AkitaError> {
        self.session.challenges(len)
    }
    fn challenge_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<T, AkitaError>,
    ) -> Result<T, AkitaError> {
        self.session.challenge_message(len, decode)
    }
    fn guard<T>(&mut self, result: Result<T, AkitaError>) -> Result<T, AkitaError> {
        self.session.guard(result)
    }
}

/// The slices that the sessions of this thread pass to `public_frames`,
/// kept while a test listens: the bytes of a run as the sponge receives them.
#[cfg(all(test, feature = "prover"))]
pub(super) mod tap;

#[cfg(test)]
mod candidate_tests {
    use crate::transcript::{
        absorb_event, bind_draw_list, challenge_extension_prebound, new_prover_channel,
        new_verifier_channel, DRAW_KIND_EXTENSION,
    };
    use crate::work::census;
    use akita_error::AkitaError;
    use akita_transcript::ProtocolSiteId;

    fn seed_sites() -> (ProtocolSiteId, ProtocolSiteId) {
        (
            ProtocolSiteId {
                family: 0x4346_4E4C,
                stage: 0,
                round: 0,
                ..ProtocolSiteId::default()
            },
            ProtocolSiteId {
                family: 0x4346_4E4C,
                stage: 0,
                round: 1,
                ..ProtocolSiteId::default()
            },
        )
    }

    #[test]
    fn first_passing_candidate_matches_grind_and_verifier_accepts() {
        let (first_site, second_site) = seed_sites();
        let prebound = [
            (first_site, DRAW_KIND_EXTENSION),
            (second_site, DRAW_KIND_EXTENSION),
        ];

        #[cfg(feature = "test-hooks")]
        akita_transcript::clear_thread_events();
        let ((baseline_bytes, expected), baseline_census) = census::observe(|| {
            let mut baseline = new_prover_channel(b"projection-candidates", b"stmt").unwrap();
            absorb_event(&mut baseline, b"seed", &[]).unwrap();
            bind_draw_list(&mut baseline, prebound).unwrap();
            baseline.grind(1).unwrap();
            let first = challenge_extension_prebound(&mut baseline, first_site).unwrap();
            let second = challenge_extension_prebound(&mut baseline, second_site).unwrap();
            (baseline.narg_string().to_vec(), (first, second))
        });
        #[cfg(feature = "test-hooks")]
        let baseline_logged = akita_transcript::thread_events();

        #[cfg(feature = "test-hooks")]
        akita_transcript::clear_thread_events();
        let ((retried_bytes, previewed, committed), retried_census) = census::observe(|| {
            let mut retried = new_prover_channel(b"projection-candidates", b"stmt").unwrap();
            absorb_event(&mut retried, b"seed", &[]).unwrap();
            bind_draw_list(&mut retried, prebound).unwrap();
            let previewed = retried
                .try_work_candidates(1, 256, |trial| {
                    let first = trial.trial_challenge_extension_prebound()?;
                    let second = trial.trial_challenge_extension_prebound()?;
                    Ok(Some((first, second)))
                })
                .unwrap();
            let first = challenge_extension_prebound(&mut retried, first_site).unwrap();
            let second = challenge_extension_prebound(&mut retried, second_site).unwrap();
            (retried.narg_string().to_vec(), previewed, (first, second))
        });
        #[cfg(feature = "test-hooks")]
        let retried_logged = akita_transcript::thread_events();

        assert_eq!(retried_bytes, baseline_bytes);
        assert_eq!(previewed, expected);
        assert_eq!(committed, expected);
        assert_eq!(retried_census, baseline_census);
        #[cfg(feature = "test-hooks")]
        assert_eq!(retried_logged, baseline_logged);

        let mut verifier =
            new_verifier_channel(b"projection-candidates", b"stmt", &retried_bytes).unwrap();
        absorb_event(&mut verifier, b"seed", &[]).unwrap();
        bind_draw_list(&mut verifier, prebound).unwrap();
        verifier.check_grind(1).unwrap();
        assert_eq!(
            challenge_extension_prebound(&mut verifier, first_site).unwrap(),
            expected.0
        );
        assert_eq!(
            challenge_extension_prebound(&mut verifier, second_site).unwrap(),
            expected.1
        );
        verifier.check_eof().unwrap();
    }

    #[test]
    fn forced_retry_selects_second_passing_nonce_accepted_by_unchanged_verifier() {
        let (first_site, second_site) = seed_sites();
        let prebound = [
            (first_site, DRAW_KIND_EXTENSION),
            (second_site, DRAW_KIND_EXTENSION),
        ];

        #[cfg(feature = "test-hooks")]
        akita_transcript::clear_thread_events();
        let ((baseline_bytes, first_draws), baseline_census) = census::observe(|| {
            let mut baseline = new_prover_channel(b"projection-retry", b"stmt").unwrap();
            absorb_event(&mut baseline, b"seed", &[]).unwrap();
            bind_draw_list(&mut baseline, prebound).unwrap();
            baseline.grind(1).unwrap();
            let first = challenge_extension_prebound(&mut baseline, first_site).unwrap();
            let second = challenge_extension_prebound(&mut baseline, second_site).unwrap();
            (baseline.narg_string().to_vec(), (first, second))
        });
        #[cfg(feature = "test-hooks")]
        let baseline_logged = akita_transcript::thread_events();

        #[cfg(feature = "test-hooks")]
        akita_transcript::clear_thread_events();
        let mut rejections_left = 1_usize;
        let ((retried_bytes, previewed, committed), retried_census) = census::observe(|| {
            let mut retried = new_prover_channel(b"projection-retry", b"stmt").unwrap();
            absorb_event(&mut retried, b"seed", &[]).unwrap();
            bind_draw_list(&mut retried, prebound).unwrap();
            let previewed = retried
                .try_work_candidates(1, 256, |trial| {
                    let first = trial.trial_challenge_extension_prebound()?;
                    let second = trial.trial_challenge_extension_prebound()?;
                    if rejections_left > 0 {
                        rejections_left -= 1;
                        return Ok(None);
                    }
                    Ok(Some((first, second)))
                })
                .unwrap();
            let first = challenge_extension_prebound(&mut retried, first_site).unwrap();
            let second = challenge_extension_prebound(&mut retried, second_site).unwrap();
            (retried.narg_string().to_vec(), previewed, (first, second))
        });
        #[cfg(feature = "test-hooks")]
        let retried_logged = akita_transcript::thread_events();

        assert_eq!(rejections_left, 0);
        assert_ne!(retried_bytes, baseline_bytes);
        assert_eq!(previewed, committed);
        assert_ne!(committed, first_draws);
        let expected_census: Vec<_> = baseline_census
            .into_iter()
            .map(|event| match event {
                census::Event::Work {
                    bits,
                    accepted,
                    nonce: Some([start, _]),
                } => census::Event::Work {
                    bits,
                    accepted,
                    nonce: Some([start, retried_bytes.len()]),
                },
                other => other,
            })
            .collect();
        assert_eq!(retried_census, expected_census);
        #[cfg(feature = "test-hooks")]
        assert_eq!(retried_logged, baseline_logged);

        let mut verifier =
            new_verifier_channel(b"projection-retry", b"stmt", &retried_bytes).unwrap();
        absorb_event(&mut verifier, b"seed", &[]).unwrap();
        bind_draw_list(&mut verifier, prebound).unwrap();
        verifier.check_grind(1).unwrap();
        assert_eq!(
            challenge_extension_prebound(&mut verifier, first_site).unwrap(),
            committed.0
        );
        assert_eq!(
            challenge_extension_prebound(&mut verifier, second_site).unwrap(),
            committed.1
        );
        verifier.check_eof().unwrap();
    }

    #[test]
    fn forced_retry_selects_two_byte_nonce_and_verifier_accepts() {
        let (first_site, second_site) = seed_sites();
        let prebound = [
            (first_site, DRAW_KIND_EXTENSION),
            (second_site, DRAW_KIND_EXTENSION),
        ];
        let mut one_byte_hits = 0_usize;
        for candidate in 0_u8..=127 {
            let proof = [candidate];
            let mut probe = new_verifier_channel(b"projection-two-byte", b"stmt", &proof).unwrap();
            absorb_event(&mut probe, b"seed", &[]).unwrap();
            bind_draw_list(&mut probe, prebound).unwrap();
            if probe.check_grind(1).is_ok() {
                one_byte_hits += 1;
            }
        }
        assert!(
            one_byte_hits > 0,
            "expected at least one passing one-byte nonce"
        );

        let mut rejections_left = one_byte_hits;
        let mut retried = new_prover_channel(b"projection-two-byte", b"stmt").unwrap();
        absorb_event(&mut retried, b"seed", &[]).unwrap();
        bind_draw_list(&mut retried, prebound).unwrap();
        let previewed = retried
            .try_work_candidates(1, 256, |trial| {
                let first = trial.trial_challenge_extension_prebound()?;
                let second = trial.trial_challenge_extension_prebound()?;
                if rejections_left > 0 {
                    rejections_left -= 1;
                    return Ok(None);
                }
                Ok(Some((first, second)))
            })
            .unwrap();
        let committed_first = challenge_extension_prebound(&mut retried, first_site).unwrap();
        let committed_second = challenge_extension_prebound(&mut retried, second_site).unwrap();

        assert_eq!(rejections_left, 0);
        let proof = retried.narg_string();
        assert_eq!(proof.len(), 2, "expected a canonical two-byte winner");
        assert!(proof[0] >= 128 && proof[1] == 1);
        assert_eq!(previewed, (committed_first, committed_second));

        let mut verifier = new_verifier_channel(b"projection-two-byte", b"stmt", proof).unwrap();
        absorb_event(&mut verifier, b"seed", &[]).unwrap();
        bind_draw_list(&mut verifier, prebound).unwrap();
        verifier.check_grind(1).unwrap();
        assert_eq!(
            challenge_extension_prebound(&mut verifier, first_site).unwrap(),
            committed_first
        );
        assert_eq!(
            challenge_extension_prebound(&mut verifier, second_site).unwrap(),
            committed_second
        );
        verifier.check_eof().unwrap();
    }

    #[test]
    fn exhaustion_and_abort_leave_live_channel_unchanged() {
        let mut exhausted = new_prover_channel(b"projection-exhaust", b"stmt").unwrap();
        let err = exhausted
            .try_work_candidates::<()>(1, 256, |_| Ok(None))
            .unwrap_err();
        assert!(matches!(err, AkitaError::InvalidProof));
        assert_eq!(exhausted.narg_string().len(), 0);

        let mut aborted = new_prover_channel(b"projection-abort", b"stmt").unwrap();
        let mut calls = 0_usize;
        let err = aborted
            .try_work_candidates::<()>(1, 256, |_| {
                calls += 1;
                Err(AkitaError::InvalidProof)
            })
            .unwrap_err();
        assert!(matches!(err, AkitaError::InvalidProof));
        assert_eq!(calls, 1);
        assert_eq!(aborted.narg_string().len(), 0);
    }

    #[test]
    fn preview_bad_limb_aborts_immediately_without_retry_on_first_or_second_seed_limb() {
        use crate::field::MODULUS;
        use crate::transcript::with_test_ext2_override;

        let (first_site, second_site) = seed_sites();
        let prebound = [
            (first_site, DRAW_KIND_EXTENSION),
            (second_site, DRAW_KIND_EXTENSION),
        ];
        let pack = |low_limb: u64, high_limb: u64| {
            let mut bytes = [0_u8; 16];
            bytes[..8].copy_from_slice(&low_limb.to_le_bytes());
            bytes[8..].copy_from_slice(&high_limb.to_le_bytes());
            bytes
        };

        for elem in [0_usize, 1] {
            // Positive control: canonical (p - 1, p - 1) in preview accepts on attempt 1.
            let canonical = pack(MODULUS - 1, MODULUS - 1);
            with_test_ext2_override(elem, canonical, || {
                let mut prover = new_prover_channel(b"preview-limb", b"stmt").unwrap();
                absorb_event(&mut prover, b"seed", &[]).unwrap();
                bind_draw_list(&mut prover, prebound).unwrap();
                let mut calls = 0_usize;
                let res = prover.try_work_candidates(1, 256, |trial| {
                    calls += 1;
                    let a = trial.trial_challenge_extension_prebound()?;
                    let b = trial.trial_challenge_extension_prebound()?;
                    Ok(Some((a, b)))
                });
                assert!(res.is_ok(), "canonical preview elem={elem} must accept");
                assert_eq!(calls, 1);
                assert_ne!(prover.narg_string().len(), 0);
            });

            // Either limb >= p in preview aborts immediately on attempt 1 with zero retries
            // and leaves the live channel untouched.
            for (low, high) in [(MODULUS, 0), (0, MODULUS)] {
                let bad = pack(low, high);
                with_test_ext2_override(elem, bad, || {
                    let mut prover = new_prover_channel(b"preview-limb", b"stmt").unwrap();
                    absorb_event(&mut prover, b"seed", &[]).unwrap();
                    bind_draw_list(&mut prover, prebound).unwrap();
                    let mut calls = 0_usize;
                    let err = prover
                        .try_work_candidates::<(crate::field::Ext2, crate::field::Ext2)>(
                            1,
                            256,
                            |trial| {
                                calls += 1;
                                let a = trial.trial_challenge_extension_prebound()?;
                                let b = trial.trial_challenge_extension_prebound()?;
                                Ok(Some((a, b)))
                            },
                        )
                        .unwrap_err();
                    assert!(matches!(err, AkitaError::InvalidProof));
                    assert_eq!(calls, 1, "bad preview limb must abort without retrying");
                    assert!(
                        prover.narg_string().is_empty(),
                        "aborted preview must leave live channel unchanged"
                    );
                });
            }
        }
    }
}
