//! Bounded public events and field-specific draws on a caller-owned Akita channel.
//!
//! Event labels are absorbed bytes, not diagnostic `context()` metadata. Protocol
//! owners choose labels, order, work schedules and the top-level session. These
//! event helpers never initialize, clone, finish or reseed a session.

mod channel;
mod owned;
pub use owned::{ProverChannel, ProverSession, VerifierChannel, VerifierSession};

#[cfg(any(test, feature = "prover"))]
pub use channel::new_prover_channel;
pub use channel::{
    exchange_bytes, invalidate, new_verifier_channel, receive_bytes, receive_field, send_bytes,
    send_field, FieldChannel,
};

use crate::field::{Ext2, Fp, Gf128};
use akita_error::AkitaError;
use akita_transcript::{
    ChallengeCodec, ProofChannel, ProtocolContextRecord, ProtocolMessageKind, ProtocolSiteId,
};

/// Maximum domain/event label length, in bytes.
pub const MAX_LABEL_BYTES: usize = 256;
/// Maximum public payload length per event, in bytes.
pub const MAX_EVENT_BYTES: usize = 1 << 20;

/// Absorb five ordered v8 messages: magic, `label_len:u32LE`,
/// `payload_len:u32LE`, label, and payload. Each message is word-padded.
///
/// Both lengths are checked before touching the channel. The fixed prefix and two explicit lengths make adjacent
/// events injective, even for empty payloads. A protocol domain is an event with no payload.
pub fn absorb_event<C: ProofChannel + ?Sized>(
    channel: &mut C,
    label: &[u8],
    payload: &[u8],
) -> Result<(), AkitaError> {
    check_event(label, payload.len())?;
    channel.public(EVENT_MAGIC);
    channel.public(&(label.len() as u32).to_le_bytes());
    channel.public(&(payload.len() as u32).to_le_bytes());
    channel.public(label);
    channel.public(payload);
    Ok(())
}

/// First message of every public event.
const EVENT_MAGIC: &[u8] = b"dovetail/event/v1";
// Pad each of the four header messages independently, as in absorb_event.
const LABEL_LEN_OFFSET: usize = EVENT_MAGIC.len().next_multiple_of(WORD_BYTES);
const PAYLOAD_LEN_OFFSET: usize = LABEL_LEN_OFFSET + WORD_BYTES;
const LABEL_OFFSET: usize = PAYLOAD_LEN_OFFSET + WORD_BYTES;

fn check_event(label: &[u8], size: usize) -> Result<(), AkitaError> {
    if label.is_empty() || label.len() > MAX_LABEL_BYTES || size > MAX_EVENT_BYTES {
        return Err(AkitaError::InvalidInput(
            "public event exceeds its bounds".into(),
        ));
    }
    Ok(())
}

/// Bounds of a run of events under one label: `payloads` is a whole number of
/// payloads of `width` bytes, and each event is within the bounds of
/// [`absorb_event`].
fn check_run(label: &[u8], payloads: &[u8], width: usize) -> Result<(), AkitaError> {
    check_event(label, width)?;
    if width == 0 || !payloads.len().is_multiple_of(width) {
        return Err(AkitaError::InvalidInput(
            "event run is not whole events".into(),
        ));
    }
    Ok(())
}

/// Bytes of one transcript word, the private `WORD_BYTES` of `akita-transcript`: a public
/// message is absorbed zero-padded to a multiple of it. A test holds it to the library.
const WORD_BYTES: usize = 8;
/// Most bytes of whole events that a run hands over as one public message.
const RUN_BYTES: usize = 1 << 14;

#[cfg(any(test, feature = "test-hooks"))]
fn note_event_head<C>(
    channel: &owned::SessionView<C>,
    label: &[u8],
    payload_len: usize,
    payload_head: &[u8],
) {
    use crate::work::census::{Event, HEAD};
    let note = |message: &[u8]| {
        channel.note(|| Event::Public {
            len: message.len(),
            head: message[..message.len().min(HEAD)].to_vec(),
        });
    };
    note(EVENT_MAGIC);
    note(&(label.len() as u32).to_le_bytes()[..]);
    note(&(payload_len as u32).to_le_bytes()[..]);
    note(label);
    channel.note(|| Event::Public {
        len: payload_len,
        head: payload_head[..payload_head.len().min(HEAD)].to_vec(),
    });
}

/// The five public messages of one event, added to the record of an observing
/// test as [`absorb_event`] sends them.
#[cfg(any(test, feature = "test-hooks"))]
fn note_event<C>(channel: &owned::SessionView<C>, label: &[u8], payload: &[u8]) {
    note_event_head(channel, label, payload.len(), payload);
}

/// Append `message` to `bytes`, which end on a word boundary, and zero-pad it
/// to a word: the bytes that the channel absorbs for one public message.
fn push_padded(bytes: &mut Vec<u8>, message: &[u8]) {
    bytes.extend_from_slice(message);
    bytes.resize(bytes.len().next_multiple_of(WORD_BYTES), 0);
}

/// Absorb one event per `width` bytes of `payloads`, all under `label`, as
/// few public messages.
///
/// The sponge absorbs the same bytes in the same order as from one
/// [`absorb_event`] per payload. That function sends five public messages per
/// event, and the channel absorbs each zero-padded to a word with no length
/// of its own. Here the five padded messages of an event are written one
/// after another, the events of the run follow each other, and the bytes are
/// handed over in pieces that end on a word boundary, so no piece is padded
/// again; absorbing is associative, so the pieces leave the state that the
/// separate messages leave. No proof byte is sent or read and no challenge is
/// drawn. The prover's session and the verifier's absorb a run through this
/// one function.
fn absorb_event_run<C>(
    channel: &mut owned::SessionView<C>,
    label: &[u8],
    payloads: &[u8],
    width: usize,
    mut write_frames: impl FnMut(&mut owned::SessionView<C>, &[u8]),
) -> Result<(), AkitaError> {
    check_run(label, payloads, width)?;
    if payloads.is_empty() {
        return Ok(());
    }
    // The four messages before the payload, the same for every event.
    let head_cap = EVENT_MAGIC.len().next_multiple_of(WORD_BYTES)
        + 2 * WORD_BYTES
        + label.len().next_multiple_of(WORD_BYTES);
    let mut head = Vec::with_capacity(head_cap);
    push_padded(&mut head, EVENT_MAGIC);
    push_padded(&mut head, &(label.len() as u32).to_le_bytes());
    push_padded(&mut head, &(width as u32).to_le_bytes());
    push_padded(&mut head, label);
    let event = head.len() + width.next_multiple_of(WORD_BYTES);
    // A piece is whole events, and at least one.
    let piece = event * (RUN_BYTES / event).max(1);
    let mut frames = Vec::with_capacity(piece.min(event * (payloads.len() / width)));
    if width.is_multiple_of(WORD_BYTES) {
        for payload in payloads.chunks_exact(width) {
            #[cfg(any(test, feature = "test-hooks"))]
            note_event(channel, label, payload);
            frames.extend_from_slice(&head);
            frames.extend_from_slice(payload);
            if frames.len() == piece {
                write_frames(channel, &frames);
                frames.clear();
            }
        }
    } else {
        for payload in payloads.chunks_exact(width) {
            #[cfg(any(test, feature = "test-hooks"))]
            note_event(channel, label, payload);
            frames.extend_from_slice(&head);
            push_padded(&mut frames, payload);
            if frames.len() == piece {
                write_frames(channel, &frames);
                frames.clear();
            }
        }
    }
    if !frames.is_empty() {
        write_frames(channel, &frames);
    }
    Ok(())
}

#[cfg(any(test, feature = "test-hooks"))]
fn extend_event_head(head_buf: &mut Vec<u8>, part: &[u8]) {
    use crate::work::census::HEAD;
    if head_buf.len() < HEAD {
        let keep = (HEAD - head_buf.len()).min(part.len());
        head_buf.extend_from_slice(&part[..keep]);
    }
}

/// Absorb the exact byte stream of a length-prefixed `MAX_EVENT_BYTES`-chunked
/// sequence of [`absorb_event`] calls without materializing the full payload or
/// allocating per-chunk padded copies.
fn absorb_chunked_with<C>(
    channel: &mut owned::SessionView<C>,
    label: &[u8],
    total_len: usize,
    mut feed: impl FnMut(&mut dyn FnMut(&[u8])),
    mut write_raw: impl FnMut(&mut owned::SessionView<C>, &[u8]),
) -> Result<(), AkitaError> {
    check_event(label, WORD_BYTES)?;
    let total_u64 = u64::try_from(total_len).map_err(|_| AkitaError::InvalidProof)?;

    let head_len = LABEL_OFFSET + label.len().next_multiple_of(WORD_BYTES);
    let mut head = [0_u8; LABEL_OFFSET + MAX_LABEL_BYTES + WORD_BYTES];
    head[..EVENT_MAGIC.len()].copy_from_slice(EVENT_MAGIC);
    head[LABEL_LEN_OFFSET..LABEL_LEN_OFFSET + 4]
        .copy_from_slice(&(label.len() as u32).to_le_bytes());
    head[PAYLOAD_LEN_OFFSET..PAYLOAD_LEN_OFFSET + 4]
        .copy_from_slice(&(WORD_BYTES as u32).to_le_bytes());
    head[LABEL_OFFSET..LABEL_OFFSET + label.len()].copy_from_slice(label);
    let len_bytes = total_u64.to_le_bytes();
    head[head_len..head_len + WORD_BYTES].copy_from_slice(&len_bytes);
    write_raw(channel, &head[..head_len + WORD_BYTES]);
    #[cfg(any(test, feature = "test-hooks"))]
    note_event_head(channel, label, WORD_BYTES, &len_bytes);

    if total_len == 0 {
        let mut saw_extra = false;
        feed(&mut |slice: &[u8]| {
            if !slice.is_empty() {
                saw_extra = true;
            }
        });
        if saw_extra {
            return Err(AkitaError::InvalidInput(
                "streamed event payload exceeded declared length".into(),
            ));
        }
        return Ok(());
    }

    let mut remaining_total = total_len;
    let mut remaining_in_chunk = 0_usize;
    let mut current_chunk_len = 0_usize;
    let mut overflow = false;
    #[cfg(any(test, feature = "test-hooks"))]
    let mut head_buf = Vec::with_capacity(crate::work::census::HEAD);

    feed(&mut |mut slice: &[u8]| {
        if overflow {
            return;
        }
        while !slice.is_empty() {
            if remaining_total == 0 {
                overflow = true;
                return;
            }
            if remaining_in_chunk == 0 {
                current_chunk_len = remaining_total.min(MAX_EVENT_BYTES);
                head[PAYLOAD_LEN_OFFSET..PAYLOAD_LEN_OFFSET + 4]
                    .copy_from_slice(&(current_chunk_len as u32).to_le_bytes());
                write_raw(channel, &head[..head_len]);
                remaining_in_chunk = current_chunk_len;
                #[cfg(any(test, feature = "test-hooks"))]
                head_buf.clear();
            }
            let take = slice.len().min(remaining_in_chunk);
            let (part, rest) = slice.split_at(take);
            write_raw(channel, part);
            #[cfg(any(test, feature = "test-hooks"))]
            extend_event_head(&mut head_buf, part);
            remaining_in_chunk -= take;
            remaining_total -= take;
            slice = rest;
            if remaining_in_chunk == 0 {
                let pad = current_chunk_len.next_multiple_of(WORD_BYTES) - current_chunk_len;
                if pad > 0 {
                    write_raw(channel, &[0_u8; WORD_BYTES][..pad]);
                }
                #[cfg(any(test, feature = "test-hooks"))]
                note_event_head(channel, label, current_chunk_len, &head_buf);
            }
        }
    });

    if overflow || remaining_total != 0 {
        return Err(AkitaError::InvalidInput(
            "streamed event payload length did not match declared length".into(),
        ));
    }
    Ok(())
}

/// Session channel supporting zero-copy streaming of a length-prefixed,
/// `MAX_EVENT_BYTES`-chunked sequence of [`absorb_event`] payloads directly
/// into the underlying duplex sponge.
pub trait ChunkedTranscriptChannel: ProofChannel {
    /// Stream a length-prefixed, `MAX_EVENT_BYTES`-chunked sequence of events
    /// under `label` directly into the duplex sponge with no intermediate full
    /// buffer or per-chunk padded copy.
    fn absorb_chunked_stream(
        &mut self,
        label: &[u8],
        total_len: usize,
        feed: impl FnMut(&mut dyn FnMut(&[u8])),
    ) -> Result<(), AkitaError>;
}

#[cfg(any(test, feature = "prover"))]
impl ProverSession {
    /// Stream a length-prefixed, `MAX_EVENT_BYTES`-chunked sequence of events
    /// under `label` directly into the duplex sponge with no intermediate full
    /// buffer or per-chunk padded copy.
    ///
    /// Absorbs the exact byte stream of `absorb_event(channel, label, &(total_len as u64).to_le_bytes())`
    /// followed by one `absorb_event(channel, label, chunk)` per `MAX_EVENT_BYTES` chunk.
    pub fn absorb_chunked_stream(
        &mut self,
        label: &[u8],
        total_len: usize,
        feed: impl FnMut(&mut dyn FnMut(&[u8])),
    ) -> Result<(), AkitaError> {
        absorb_chunked_with(self, label, total_len, feed, Self::absorb_raw)
    }
}

#[cfg(any(test, feature = "prover"))]
impl ChunkedTranscriptChannel for ProverSession {
    fn absorb_chunked_stream(
        &mut self,
        label: &[u8],
        total_len: usize,
        feed: impl FnMut(&mut dyn FnMut(&[u8])),
    ) -> Result<(), AkitaError> {
        Self::absorb_chunked_stream(self, label, total_len, feed)
    }
}

impl VerifierSession<'_> {
    /// Stream a length-prefixed, `MAX_EVENT_BYTES`-chunked sequence of events
    /// under `label` directly into the duplex sponge with no intermediate full
    /// buffer or per-chunk padded copy.
    ///
    /// Absorbs the exact byte stream of `absorb_event(channel, label, &(total_len as u64).to_le_bytes())`
    /// followed by one `absorb_event(channel, label, chunk)` per `MAX_EVENT_BYTES` chunk.
    pub fn absorb_chunked_stream(
        &mut self,
        label: &[u8],
        total_len: usize,
        feed: impl FnMut(&mut dyn FnMut(&[u8])),
    ) -> Result<(), AkitaError> {
        absorb_chunked_with(self, label, total_len, feed, Self::absorb_raw)
    }
}

impl ChunkedTranscriptChannel for VerifierSession<'_> {
    fn absorb_chunked_stream(
        &mut self,
        label: &[u8],
        total_len: usize,
        feed: impl FnMut(&mut dyn FnMut(&[u8])),
    ) -> Result<(), AkitaError> {
        Self::absorb_chunked_stream(self, label, total_len, feed)
    }
}

/// Draw kind byte for a prime challenge ([`challenge_prime`]).
pub const DRAW_KIND_PRIME: u8 = 0;
/// Draw kind byte for an extension challenge ([`challenge_extension`]).
pub const DRAW_KIND_EXTENSION: u8 = 1;
/// Draw kind byte for a binary challenge ([`challenge_binary`]).
pub const DRAW_KIND_BINARY: u8 = 2;
/// Draw kind byte for a paired extension challenge ([`challenge_extension_pair`]).
pub const DRAW_KIND_EXTENSION_PAIR: u8 = 3;
/// Draw kind byte for a byte-block challenge ([`challenge_block`]).
pub const DRAW_KIND_BLOCK: u8 = 5;

fn bind_draw<C: ProofChannel + ?Sized>(
    channel: &mut C,
    site: ProtocolSiteId,
    kind: u8,
) -> Result<(), AkitaError> {
    let mut payload = [0; 33];
    payload[..32].copy_from_slice(&site.to_bytes());
    payload[32] = kind;
    absorb_event(channel, b"dovetail/challenge/v1", &payload)
}

/// Bind an ordered sequence of `(site, kind)` draw labels as framed `dovetail/challenge/v1`
/// events ahead of a work step so the guarded squeezes that follow run without
/// intervening public absorbs.
pub fn bind_draw_list<C: ProofChannel + ?Sized>(
    channel: &mut C,
    draws: impl IntoIterator<Item = (ProtocolSiteId, u8)>,
) -> Result<(), AkitaError> {
    for (site, kind) in draws {
        bind_draw(channel, site, kind)?;
    }
    Ok(())
}

/// Draw a prime challenge whose `(site, DRAW_KIND_PRIME)` label was already
/// bound via [`bind_draw_list`] ahead of the guarding work step.
pub fn challenge_prime_prebound<C: ProofChannel + ?Sized>(
    channel: &mut C,
    site: ProtocolSiteId,
) -> Result<Fp, AkitaError> {
    channel.context(ProtocolContextRecord::new(
        site.to_bytes(),
        ProtocolMessageKind::Challenge as u32,
        0,
        0,
        Fp::challenge_bytes(1).expect("registered challenge codec") as u64,
    ));
    channel.field_challenge()
}

/// Draw a prime challenge with the v8 codec's per-message bias bound of `2^-161`.
/// The caller must execute any required work site before calling this helper.
pub fn challenge_prime<C: ProofChannel + ?Sized>(
    channel: &mut C,
    site: ProtocolSiteId,
) -> Result<Fp, AkitaError> {
    bind_draw(channel, site, DRAW_KIND_PRIME)?;
    challenge_prime_prebound(channel, site)
}

#[cfg(test)]
std::thread_local! {
    static TEST_EXT2_OVERRIDE: std::cell::Cell<Option<(usize, [u8; 16])>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn take_test_ext2_override() -> Option<[u8; 16]> {
    TEST_EXT2_OVERRIDE.with(|slot| {
        let (remaining, bytes) = slot.get()?;
        if remaining == 0 {
            slot.set(None);
            Some(bytes)
        } else {
            slot.set(Some((remaining - 1, bytes)));
            None
        }
    })
}

#[cfg(test)]
pub(super) fn with_test_ext2_override<T>(
    nth: usize,
    bytes: [u8; 16],
    run: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<(usize, [u8; 16])>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_EXT2_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let _guard = Restore(TEST_EXT2_OVERRIDE.with(|slot| slot.replace(Some((nth, bytes)))));
    run()
}

/// One test draw addressed by site or by the preceding work step.
#[cfg(any(test, feature = "test-hooks"))]
#[derive(Clone, Copy)]
struct SiteExt2Override {
    site: ProtocolSiteId,
    after_work_step: Option<usize>,
    bytes: [u8; 32],
}

#[cfg(any(test, feature = "test-hooks"))]
std::thread_local! {
    /// Keep the active site override local to the calling thread.
    static SITE_EXT2_OVERRIDE: std::cell::Cell<Option<SiteExt2Override>> =
        const { std::cell::Cell::new(None) };
}

/// Consume the override only for the requested labeled draw.
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn take_site_ext2_override(site: ProtocolSiteId) -> Option<[u8; 32]> {
    SITE_EXT2_OVERRIDE.with(|slot| {
        let entry = slot.get()?;
        if entry.site == site {
            slot.set(None);
            Some(entry.bytes)
        } else {
            None
        }
    })
}

/// Match a pooled draw that carries no site argument by its preceding work step.
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn take_work_step_ext2_override(work_steps_taken: usize) -> Option<[u8; 32]> {
    SITE_EXT2_OVERRIDE.with(|slot| {
        let entry = slot.get()?;
        if entry
            .after_work_step
            .is_some_and(|step| step.checked_add(1) == Some(work_steps_taken))
        {
            slot.set(None);
            Some(entry.bytes)
        } else {
            None
        }
    })
}

/// Test-only hook: present the same 32-byte challenge buffer `bytes` to either
/// the strict 16-byte prebound decoder (`&bytes[..16]`) or the pooled 32-byte
/// `ChallengeCodec` decoder (`&bytes`) at `site` (and, when `after_work_step`
/// is `Some(step)`, to a direct `ProofChannel::challenges::<Ext2>(1)` draw
/// right after work step `step` under an active session census).
///
/// Returns `(result, consumed)` where `consumed` is `true` when the one-shot
/// override matched and was taken during `run`.
#[cfg(any(test, feature = "test-hooks"))]
#[must_use]
pub fn with_site_ext2_override<T>(
    site: ProtocolSiteId,
    after_work_step: Option<usize>,
    bytes: [u8; 32],
    run: impl FnOnce() -> T,
) -> (T, bool) {
    /// Restore an enclosing override even on unwind.
    struct Restore(Option<SiteExt2Override>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SITE_EXT2_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = SITE_EXT2_OVERRIDE.with(|slot| {
        slot.replace(Some(SiteExt2Override {
            site,
            after_work_step,
            bytes,
        }))
    });
    let _guard = Restore(prev);
    let out = run();
    let consumed = SITE_EXT2_OVERRIDE.with(|slot| slot.get().is_none());
    (out, consumed)
}

/// Draw an `Ext2` challenge from 16 squeezed bytes, rejecting when either
/// prime limb is not strictly below the prime modulus, whose
/// `(site, DRAW_KIND_EXTENSION)` label was already bound via [`bind_draw_list`]
/// ahead of the guarding work step.
pub fn challenge_extension_prebound<C: ProofChannel + ?Sized>(
    channel: &mut C,
    site: ProtocolSiteId,
) -> Result<Ext2, AkitaError> {
    channel.context(ProtocolContextRecord::new(
        site.to_bytes(),
        ProtocolMessageKind::Challenge as u32,
        0,
        0,
        16,
    ));
    let drawn = channel.challenge_message(16, |bytes| {
        #[cfg(test)]
        let forced_nth = take_test_ext2_override();
        #[cfg(any(test, feature = "test-hooks"))]
        let forced_site = take_site_ext2_override(site);
        #[cfg(test)]
        let bytes = forced_nth.as_ref().map_or(bytes, |b| &b[..]);
        #[cfg(any(test, feature = "test-hooks"))]
        let bytes = forced_site.as_ref().map_or(bytes, |b| &b[..16]);
        crate::field::decode_ext2(bytes).map_err(|_| AkitaError::InvalidProof)
    });
    channel.guard(drawn)
}

/// Draw Ext2 as one v8 challenge message with a joint `2^-161` bias bound.
pub fn challenge_extension<C: ProofChannel + ?Sized>(
    channel: &mut C,
    site: ProtocolSiteId,
) -> Result<Ext2, AkitaError> {
    bind_draw(channel, site, DRAW_KIND_EXTENSION)?;
    channel.context(ProtocolContextRecord::new(
        site.to_bytes(),
        ProtocolMessageKind::Challenge as u32,
        0,
        0,
        Ext2::challenge_bytes(1).expect("registered challenge codec") as u64,
    ));
    channel.field_challenge::<Ext2>()
}

/// Draw two `Ext2` elements as one v8 challenge message whose
/// `(site, DRAW_KIND_EXTENSION_PAIR)` label was already bound via
/// [`bind_draw_list`] ahead of the guarding work step.
pub fn challenge_extension_pair_prebound<C: ProofChannel + ?Sized>(
    channel: &mut C,
    site: ProtocolSiteId,
) -> Result<[Ext2; 2], AkitaError> {
    channel.context(ProtocolContextRecord::new(
        site.to_bytes(),
        ProtocolMessageKind::Challenge as u32,
        0,
        0,
        Ext2::challenge_bytes(2).expect("registered challenge codec") as u64,
    ));
    let pair = channel
        .challenges::<Ext2>(2)?
        .try_into()
        .map_err(|_| AkitaError::Internal("pair challenge message is not two elements".into()));
    channel.guard(pair)
}

/// Draw two Ext2 elements as one v8 challenge message under one draw event.
///
/// The event's kind byte is the pair's own, so a single draw at the same site
/// and state absorbs different bytes. A reply of any other length is rejected.
pub fn challenge_extension_pair<C: ProofChannel + ?Sized>(
    channel: &mut C,
    site: ProtocolSiteId,
) -> Result<[Ext2; 2], AkitaError> {
    bind_draw(channel, site, DRAW_KIND_EXTENSION_PAIR)?;
    challenge_extension_pair_prebound(channel, site)
}

/// Draw `N` bytes as one challenge message whose `(site, DRAW_KIND_BLOCK)`
/// label was already bound via [`bind_draw_list`] ahead of the guarding work
/// step.
pub fn challenge_block_prebound<const N: usize, C: ProofChannel + ?Sized>(
    channel: &mut C,
    site: ProtocolSiteId,
) -> Result<[u8; N], AkitaError> {
    channel.context(ProtocolContextRecord::new(
        site.to_bytes(),
        ProtocolMessageKind::Challenge as u32,
        0,
        0,
        N as u64,
    ));
    channel.challenge_bytes()
}

/// Draw `N` bytes as one challenge message under one draw event.
///
/// The event's kind byte is that of a byte block, so a draw of another kind
/// at the same site and state absorbs different bytes. The caller turns the
/// bytes into its challenge and answers for the law of the result.
pub fn challenge_block<const N: usize, C: ProofChannel + ?Sized>(
    channel: &mut C,
    site: ProtocolSiteId,
) -> Result<[u8; N], AkitaError> {
    bind_draw(channel, site, DRAW_KIND_BLOCK)?;
    challenge_block_prebound(channel, site)
}

pub(crate) mod sealed {
    pub trait Sealed {}
    impl Sealed for super::ProverChannel {}
    impl Sealed for super::VerifierChannel<'_> {}
    impl Sealed for crate::transcript::ProverSession {}
    impl Sealed for crate::transcript::VerifierSession<'_> {}
}

/// Channels that run the native v8 work transition before a challenge.
///
/// The prover searches nonces in increasing order on the calling thread and
/// sends the least one that passes; the verifier reads a nonce and checks it,
/// and a failed check rejects the transcript. Zero bits leave the channel
/// unchanged. The call comes after every message and event that its challenge
/// depends on, and nothing is absorbed between it and the operations of the
/// draw itself. A worked draw has one of three forms: a draw with a draw
/// event (the step, the draw event, the squeeze); a sum-check round drawn with
/// no event (the round's message, the step, the squeeze); a draw that follows
/// an event of its own and has no draw event (the own event, the step, the
/// squeeze).
///
/// The trait is sealed: only this crate's sessions and its test doubles
/// implement it, so no type outside the crate can accept a work call and
/// skip the transition.
pub trait WorkChannel: ProofChannel + sealed::Sealed {
    /// Send or check the nonce of one work step of `bits` bits.
    fn work(&mut self, bits: u32) -> Result<(), AkitaError>;

    /// Send (prover) or read (verifier) one proof message of `words.len()`
    /// signed integers, in place: the prover leaves its words unchanged and
    /// the verifier overwrites the slots. The count must come from bound
    /// data.
    ///
    /// A word has four bytes in the proof, a little-endian two's-complement
    /// `i32`: every string of four bytes is the word of one integer and an
    /// integer has one word. The sponge absorbs each word as the eight
    /// little-endian bytes of its residue in `0..p`, the canonical proof
    /// atom of the element of the prime field that the word names. The
    /// message is therefore absorbed exactly as the same field elements
    /// sent as atoms with `ProofChannel::exchange`, and only its proof bytes
    /// differ. The caller checks the range of the words that it admits.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidProof`] when the verifier's proof ends
    /// inside the message. The prover never fails.
    fn exchange_signed(&mut self, words: &mut [i32]) -> Result<(), AkitaError>;
}

#[cfg(any(test, feature = "prover"))]
impl WorkChannel for ProverSession {
    fn work(&mut self, bits: u32) -> Result<(), AkitaError> {
        self.grind(bits)
    }
    fn exchange_signed(&mut self, words: &mut [i32]) -> Result<(), AkitaError> {
        self.send_signed(words);
        Ok(())
    }
}
#[cfg(any(test, feature = "prover"))]
impl WorkChannel for ProverChannel {
    fn work(&mut self, bits: u32) -> Result<(), AkitaError> {
        (**self).work(bits)
    }
    fn exchange_signed(&mut self, words: &mut [i32]) -> Result<(), AkitaError> {
        (**self).exchange_signed(words)
    }
}
impl WorkChannel for VerifierSession<'_> {
    fn work(&mut self, bits: u32) -> Result<(), AkitaError> {
        self.check_grind(bits)
    }
    fn exchange_signed(&mut self, words: &mut [i32]) -> Result<(), AkitaError> {
        self.receive_signed(words)
    }
}
impl WorkChannel for VerifierChannel<'_> {
    fn work(&mut self, bits: u32) -> Result<(), AkitaError> {
        (**self).work(bits)
    }
    fn exchange_signed(&mut self, words: &mut [i32]) -> Result<(), AkitaError> {
        (**self).exchange_signed(words)
    }
}

/// Native channels capable of drawing full-width binary challenges.
///
/// This sealed extension draws full binary-field bits through the guarded
/// v8 byte-message operation. It never reduces bytes modulo a prime.
pub trait BinaryChannel: WorkChannel + sealed::Sealed {
    /// Squeeze exactly 128 uniform bits from the existing channel.
    fn binary_bits(&mut self) -> Result<[u8; 16], AkitaError> {
        self.challenge_message(16, |bytes| {
            bytes.try_into().map_err(|_| AkitaError::InvalidProof)
        })
    }

    /// Absorb one event per `width` bytes of `payloads`, all under `label`: the bytes of one
    /// [`absorb_event`] per payload, in order. An empty payload is an event, not a run: a width
    /// of zero is refused. A session of either side overrides this body and hands over fewer
    /// messages.
    fn absorb_events(
        &mut self,
        label: &[u8],
        payloads: &[u8],
        width: usize,
    ) -> Result<(), AkitaError> {
        check_run(label, payloads, width)?;
        for payload in payloads.chunks_exact(width) {
            absorb_event(self, label, payload)?;
        }
        Ok(())
    }
}

#[cfg(feature = "prover")]
impl BinaryChannel for ProverChannel {
    fn absorb_events(
        &mut self,
        label: &[u8],
        payloads: &[u8],
        width: usize,
    ) -> Result<(), AkitaError> {
        (**self).absorb_events(label, payloads, width)
    }
}
#[cfg(feature = "prover")]
impl BinaryChannel for ProverSession {
    fn absorb_events(
        &mut self,
        label: &[u8],
        payloads: &[u8],
        width: usize,
    ) -> Result<(), AkitaError> {
        absorb_event_run(self, label, payloads, width, Self::public_frames)
    }
}
impl BinaryChannel for VerifierChannel<'_> {
    fn absorb_events(
        &mut self,
        label: &[u8],
        payloads: &[u8],
        width: usize,
    ) -> Result<(), AkitaError> {
        (**self).absorb_events(label, payloads, width)
    }
}
impl BinaryChannel for VerifierSession<'_> {
    fn absorb_events(
        &mut self,
        label: &[u8],
        payloads: &[u8],
        width: usize,
    ) -> Result<(), AkitaError> {
        absorb_event_run(self, label, payloads, width, Self::public_frames)
    }
}

/// Draw full `Gf128` polynomial-basis bits whose `(site, DRAW_KIND_BINARY)`
/// label was already bound via [`bind_draw_list`] ahead of the guarding work
/// step.
pub fn challenge_binary_prebound<C: BinaryChannel + ?Sized>(
    channel: &mut C,
    site: ProtocolSiteId,
) -> Result<Gf128, AkitaError> {
    channel.context(ProtocolContextRecord::new(
        site.to_bytes(),
        ProtocolMessageKind::Challenge as u32,
        0,
        0,
        16,
    ));
    Ok(Gf128::from_le_bytes(channel.binary_bits()?))
}

/// Draw full GF128 polynomial-basis bits, as required by the Keccak transcript.
/// Every 16-byte string is canonical; no rejection or modular reduction occurs.
pub fn challenge_binary<C: BinaryChannel + ?Sized>(
    channel: &mut C,
    site: ProtocolSiteId,
) -> Result<Gf128, AkitaError> {
    bind_draw(channel, site, DRAW_KIND_BINARY)?;
    challenge_binary_prebound(channel, site)
}

#[cfg(all(test, feature = "prover"))]
mod tests;
