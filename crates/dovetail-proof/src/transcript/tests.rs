use super::*;
use crate::transcript::{new_prover_channel, new_verifier_channel};
use spongefish_v8::{Encoding, FromNarg};

struct Trace<C> {
    channel: C,
    events: Vec<Vec<u8>>,
    draws: Vec<usize>,
    works: Vec<u32>,
}
impl<C: WorkChannel> WorkChannel for Trace<C> {
    fn work(&mut self, bits: u32) -> Result<(), AkitaError> {
        self.works.push(bits);
        self.channel.work(bits)
    }
    fn exchange_signed(&mut self, words: &mut [i32]) -> Result<(), AkitaError> {
        self.channel.exchange_signed(words)
    }
}
impl<C: ProofChannel> ProofChannel for Trace<C> {
    fn context(&mut self, record: ProtocolContextRecord) {
        self.channel.context(record);
    }
    fn public(&mut self, message: &[u8]) {
        self.events.push(message.to_vec());
        self.channel.public(message);
    }
    fn exchange<T: Encoding + FromNarg + Copy>(
        &mut self,
        messages: &mut [T],
    ) -> Result<(), AkitaError> {
        self.channel.exchange(messages)
    }
    fn challenges<E: ChallengeCodec>(&mut self, len: usize) -> Result<Vec<E>, AkitaError> {
        self.draws.push(len);
        self.channel.challenges(len)
    }
    fn challenge_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<T, AkitaError>,
    ) -> Result<T, AkitaError> {
        self.channel.challenge_message(len, decode)
    }
    fn guard<T>(&mut self, result: Result<T, AkitaError>) -> Result<T, AkitaError> {
        self.channel.guard(result)
    }
}

fn trace<C>(channel: C) -> Trace<C> {
    Trace {
        channel,
        events: vec![],
        draws: vec![],
        works: vec![],
    }
}

impl<C: WorkChannel> sealed::Sealed for Trace<C> {}
impl<C: BinaryChannel> BinaryChannel for Trace<C> {
    fn binary_bits(&mut self) -> Result<[u8; 16], AkitaError> {
        self.channel.binary_bits()
    }
}

#[test]
fn fixed_byte_messages_preserve_high_bits_and_poison_truncated_replays() {
    let expected = [0, 1, 127, 128, 255, 0, 42, 255, 1];
    let mut prover = new_prover_channel(b"byte-atoms", b"").unwrap();
    let mut sent = expected;
    exchange_bytes(&mut prover, &mut sent).unwrap();
    assert_eq!(sent, expected);
    assert_eq!(prover.narg_string(), expected);
    let challenge = prover.challenge_bytes::<16>().unwrap();

    let mut direct = new_prover_channel(b"byte-atoms", b"").unwrap();
    send_bytes(&mut direct, &expected);
    assert_eq!(direct.challenge_bytes::<16>().unwrap(), challenge);

    let wire = prover.narg_string();
    let mut verifier = new_verifier_channel(b"byte-atoms", b"", wire).unwrap();
    let mut received = [0; 9];
    exchange_bytes(&mut verifier, &mut received).unwrap();
    assert_eq!(received, expected);
    assert_eq!(verifier.challenge_bytes::<16>().unwrap(), challenge);
    verifier.check_eof().unwrap();

    let mut truncated = new_verifier_channel(b"byte-atoms", b"", &wire[..8]).unwrap();
    received = [17; 9];
    assert!(exchange_bytes(&mut truncated, &mut received).is_err());
    assert_eq!(received, [17; 9]);
    assert!(truncated.challenge_bytes::<16>().is_err());
    assert!(truncated.check_eof().is_err());
}

#[test]
fn instance_boundaries_and_zero_suffixes_change_challenges() {
    let draw = |session: &[u8], statement: &[u8]| {
        let mut channel = new_prover_channel(session, statement).unwrap();
        channel.challenge_bytes::<32>().unwrap()
    };
    let expected = draw(b"a", b"bc");
    assert_ne!(expected, draw(b"ab", b"c"));
    assert_ne!(expected, draw(b"a\0", b"bc"));
    assert_ne!(expected, draw(b"a", b"bc\0"));
    assert_ne!(draw(b"", b"a"), draw(b"a", b""));

    let mut verifier = new_verifier_channel(b"a", b"bc", &[]).unwrap();
    assert_eq!(verifier.challenge_bytes::<32>().unwrap(), expected);
    verifier.check_eof().unwrap();
    let oversized = vec![0; MAX_EVENT_BYTES + 1];
    assert!(new_prover_channel(&oversized, b"").is_err());
    assert!(new_prover_channel(b"", &oversized).is_err());
    assert!(new_verifier_channel(&oversized, b"", &[]).is_err());
    assert!(new_verifier_channel(b"", &oversized, &[]).is_err());
}

#[test]
fn application_rejection_poisons_every_challenge_family() {
    let mut verifier = new_verifier_channel(b"sticky-rejection", b"", &[]).unwrap();
    invalidate(&mut verifier);
    assert!(verifier.challenge_bytes::<16>().is_err());
    assert!(verifier.field_challenge::<Fp>().is_err());
    assert!(verifier.field_challenge::<Ext2>().is_err());
    assert!(verifier.binary_bits().is_err());
    assert!(verifier.check_eof().is_err());
}

#[test]
fn native_work_preserves_application_continuation_and_rejects_every_truncation() {
    let mut prover = new_prover_channel(b"native-work", b"statement").unwrap();
    absorb_event(&mut prover, b"before-work", b"bound").unwrap();
    prover.grind(3).unwrap();
    let first_nonce_end = prover.narg_string().len();
    let first = prover.field_challenge::<Ext2>().unwrap();
    let message = [0, 127, 128, 255, 3, 5, 7, 9, 11];
    send_bytes(&mut prover, &message);
    prover.grind(4).unwrap();
    let last = prover.binary_bits().unwrap();
    let wire = prover.narg_string();
    let replay = |channel: &mut VerifierSession<'_>| -> Result<(), AkitaError> {
        absorb_event(channel, b"before-work", b"bound")?;
        channel.check_grind(3)?;
        assert_eq!(channel.field_challenge::<Ext2>()?, first);
        assert_eq!(receive_bytes(channel, message.len())?, message);
        channel.check_grind(4)?;
        assert_eq!(channel.binary_bits()?, last);
        Ok(())
    };
    let mut control = new_verifier_channel(b"native-work", b"statement", wire).unwrap();
    replay(&mut control).unwrap();
    control.check_eof().unwrap();
    for end in 0..wire.len() {
        let mut truncated =
            new_verifier_channel(b"native-work", b"statement", &wire[..end]).unwrap();
        assert!(replay(&mut truncated).is_err(), "prefix {end}");
        assert!(truncated.field_challenge::<Fp>().is_err());
        assert!(truncated.check_eof().is_err());
    }
    let malformed = [&[0x80, 0][..], &wire[first_nonce_end..]].concat();
    let mut verifier = new_verifier_channel(b"native-work", b"statement", &malformed).unwrap();
    assert!(replay(&mut verifier).is_err());
    assert!(verifier.binary_bits().is_err());
    assert!(verifier.check_eof().is_err());
}

#[test]
fn zero_work_is_a_noop_and_excessive_work_poisons_verification() {
    let mut prover = new_prover_channel(b"work-bounds", b"").unwrap();
    prover.grind(0).unwrap();
    assert_eq!(prover.narg_string().len(), 0);
    let expected = prover.challenge_bytes::<32>().unwrap();
    let mut verifier = new_verifier_channel(b"work-bounds", b"", &[]).unwrap();
    verifier.check_grind(0).unwrap();
    assert_eq!(verifier.challenge_bytes::<32>().unwrap(), expected);
    verifier.check_eof().unwrap();
    for bits in [u32::from(akita_transcript::MAX_GRINDING_BITS) + 1, u32::MAX] {
        let mut verifier = new_verifier_channel(b"work-bounds", b"", &[]).unwrap();
        assert!(verifier.check_grind(bits).is_err());
        assert!(verifier.challenge_bytes::<32>().is_err());
        assert!(verifier.check_eof().is_err());
    }
}

#[test]
fn work_precedes_the_draw_event_and_replays_on_the_verifier() {
    let site = ProtocolSiteId::default();
    let mut p = trace(new_prover_channel(b"work", b"").unwrap());
    absorb_event(&mut p, b"message", &[7]).unwrap();
    p.work(3).unwrap();
    let wire = p.channel.narg_string().to_vec();
    assert_ne!(wire.len(), 0);
    let drawn = challenge_extension(&mut p, site).unwrap();
    assert_eq!(p.channel.narg_string(), wire);

    let mut v = trace(new_verifier_channel(b"work", b"", &wire).unwrap());
    absorb_event(&mut v, b"message", &[7]).unwrap();
    v.work(3).unwrap();
    assert_eq!(challenge_extension(&mut v, site).unwrap(), drawn);
    assert_eq!(p.events, v.events);
    assert_eq!(p.works, v.works);
    assert_eq!(p.draws, v.draws);
    v.channel.check_eof().unwrap();

    let mut plain = new_prover_channel(b"work", b"").unwrap();
    absorb_event(&mut plain, b"message", &[7]).unwrap();
    plain.work(0).unwrap();
    assert_eq!(plain.narg_string().len(), 0);
    assert_ne!(challenge_extension(&mut plain, site).unwrap(), drawn);
}

#[test]
fn verifier_rejects_absent_and_lower_exponent_nonces() {
    let nonce = |statement: &[u8], bits: u32| {
        let mut prover = new_prover_channel(b"work-exponent", statement).unwrap();
        prover.work(bits).unwrap();
        prover.narg_string().to_vec()
    };
    // The least nonce for one bit is below the least nonce for eight bits
    // whenever the two differ, so it fails the eight-bit check.
    let (statement, low, high) = (0..=u8::MAX)
        .map(|seed| ([seed], nonce(&[seed], 1), nonce(&[seed], 8)))
        .find(|(_, low, high)| low != high)
        .expect("some statement separates the two exponents");
    let accepts = |wire: &[u8], bits: u32| {
        let mut verifier = new_verifier_channel(b"work-exponent", &statement, wire).unwrap();
        let accepted = verifier.work(bits).is_ok();
        assert_eq!(verifier.field_challenge::<Ext2>().is_ok(), accepted);
        assert_eq!(verifier.check_eof().is_ok(), accepted);
        accepted
    };
    assert!(accepts(&high, 8));
    assert!(accepts(&low, 1));
    assert!(!accepts(&low, 8));
    assert!(!accepts(&[], 8));
    assert!(!accepts(&[], 1));
}

#[test]
fn replay_and_native_samplers() {
    let site = ProtocolSiteId::default();
    let mut p = trace(new_prover_channel(b"substrate", b"").unwrap());
    absorb_event(&mut p, b"domain", b"").unwrap();
    absorb_event(&mut p, b"shape", &[3, 5]).unwrap();
    let prime = challenge_prime(&mut p, site).unwrap();
    let extension = challenge_extension(&mut p, site).unwrap();
    let binary = challenge_binary(&mut p, site).unwrap();
    let proof = p.channel.narg_string().to_vec();
    let mut v = trace(new_verifier_channel(b"substrate", b"", &proof).unwrap());
    absorb_event(&mut v, b"domain", b"").unwrap();
    absorb_event(&mut v, b"shape", &[3, 5]).unwrap();
    assert_eq!(prime, challenge_prime(&mut v, site).unwrap());
    assert_eq!(extension, challenge_extension(&mut v, site).unwrap());
    assert_eq!(binary, challenge_binary(&mut v, site).unwrap());
    assert_eq!(p.events, v.events);
    assert!(v.channel.check_eof().is_ok());
}

fn draw(events: &[(&[u8], &[u8])]) -> Ext2 {
    let mut c = new_prover_channel(b"substrate", b"").unwrap();
    for &(label, payload) in events {
        absorb_event(&mut c, label, payload).unwrap();
    }
    challenge_extension(&mut c, ProtocolSiteId::default()).unwrap()
}

#[test]
fn framing_content_and_order_are_bound() {
    assert_ne!(draw(&[(b"ab", b"c")]), draw(&[(b"a", b"bc")]));
    assert_ne!(draw(&[(b"a", b"x")]), draw(&[(b"a\0", b"x")]));
    assert_ne!(draw(&[(b"a", b"x")]), draw(&[(b"a", b"x\0")]));
    assert_ne!(draw(&[(b"a", b"x")]), draw(&[(b"a", b"y")]));
    assert_ne!(
        draw(&[(b"a", b""), (b"b", b"")]),
        draw(&[(b"b", b""), (b"a", b"")])
    );
    let mut c = new_prover_channel(b"substrate", b"").unwrap();
    assert!(absorb_event(&mut c, b"", b"").is_err());
    assert!(absorb_event(&mut c, &[0; MAX_LABEL_BYTES + 1], b"").is_err());
    assert!(absorb_event(&mut c, b"a", &vec![0; MAX_EVENT_BYTES + 1]).is_err());
    assert_eq!(
        challenge_extension(&mut c, ProtocolSiteId::default()).unwrap(),
        draw(&[])
    );
}

// A run of `events` events on a prover session and on a verifier session
// against the same events absorbed one by one: the challenge that follows
// and the session's record.
fn run_matches_events(label: &[u8], width: usize, events: usize) {
    use crate::work::census;
    let payloads: Vec<u8> = (0..width * events).map(|i| (i % 251) as u8).collect();
    let one_by_one = census::observe(|| {
        let mut c = new_prover_channel(b"event-run", b"").unwrap();
        for payload in payloads.chunks_exact(width) {
            absorb_event(&mut c, label, payload).unwrap();
        }
        c.challenge_bytes::<16>().unwrap()
    });
    let run = census::observe(|| {
        let mut c = new_prover_channel(b"event-run", b"").unwrap();
        c.absorb_events(label, &payloads, width).unwrap();
        c.challenge_bytes::<16>().unwrap()
    });
    assert_eq!(run, one_by_one, "width {width}, {events} events");
    // A verifier session absorbs a run through the same function: the
    // challenge and the record are those of its events one by one, and
    // the challenge is the prover's.
    let verifier_one_by_one = census::observe(|| {
        let mut c = new_verifier_channel(b"event-run", b"", &[]).unwrap();
        for payload in payloads.chunks_exact(width) {
            absorb_event(&mut c, label, payload).unwrap();
        }
        c.challenge_bytes::<16>().unwrap()
    });
    let verifier_run = census::observe(|| {
        let mut c = new_verifier_channel(b"event-run", b"", &[]).unwrap();
        c.absorb_events(label, &payloads, width).unwrap();
        c.challenge_bytes::<16>().unwrap()
    });
    assert_eq!(
        verifier_run, verifier_one_by_one,
        "verifier, width {width}, {events} events"
    );
    assert_eq!(verifier_run.0, run.0, "width {width}, {events} events");
    // A channel without a run of its own absorbs event by event.
    let mut looped = trace(new_prover_channel(b"event-run", b"").unwrap());
    looped.absorb_events(label, &payloads, width).unwrap();
    assert_eq!(looped.events.len(), 5 * events);
    assert_eq!(looped.channel.challenge_bytes::<16>().unwrap(), run.0);
}

#[test]
fn an_event_run_absorbs_and_records_what_its_events_do_one_by_one() {
    // The field events of the hash relation: pieces of 186 events, with
    // and without a last partial piece.
    run_matches_events(b"dovetail/mldsa/hash/field/v1", 16, 420);
    run_matches_events(b"dovetail/mldsa/hash/field/v1", 16, 408);
    run_matches_events(b"dovetail/mldsa/hash/field/v1", 16, 372);
    // A run of exactly one event: one piece below the piece size.
    run_matches_events(b"dovetail/mldsa/hash/field/v1", 16, 1);
    // Padded payloads, an aligned label, no event, one event per piece.
    run_matches_events(b"a", 1, 3);
    run_matches_events(b"odd", 21, 1000);
    run_matches_events(b"eight-by", 8, 5);
    run_matches_events(b"none", 16, 0);
    run_matches_events(b"wide", 20_000, 2);
    let mut c = new_prover_channel(b"event-run", b"").unwrap();
    assert!(c.absorb_events(b"a", &[0; 3], 2).is_err());
    assert!(c.absorb_events(b"a", &[0; 3], 0).is_err());
    assert!(c.absorb_events(b"", &[0; 4], 2).is_err());
    assert!(c
        .absorb_events(&[0; MAX_LABEL_BYTES + 1], &[0; 4], 2)
        .is_err());
}

#[test]
fn a_run_states_the_first_message_and_the_bounds_of_one_event() {
    let mut one = trace(new_prover_channel(b"event-twin", b"").unwrap());
    absorb_event(&mut one, b"label", &[1, 2, 3]).unwrap();
    assert_eq!(one.events.len(), 5);
    assert_eq!(one.events[0], EVENT_MAGIC);
    // A run of one event is refused and admitted as that event is, with
    // the same error.
    let mut c = new_prover_channel(b"event-twin", b"").unwrap();
    for label_bytes in [0, 1, MAX_LABEL_BYTES, MAX_LABEL_BYTES + 1] {
        for width in [1, 16, MAX_EVENT_BYTES, MAX_EVENT_BYTES + 1] {
            let label = vec![b'l'; label_bytes];
            let payload = vec![0_u8; width];
            assert_eq!(
                check_run(&label, &payload, width),
                absorb_event(&mut c, &label, &payload),
                "label of {label_bytes} bytes, width {width}"
            );
        }
    }
}

// The challenge after `messages`, each one public message of a new session.
fn after_public(messages: &[&[u8]]) -> [u8; 16] {
    let mut c = new_prover_channel(b"word", b"").unwrap();
    for message in messages {
        c.public(message);
    }
    c.challenge_bytes::<16>().unwrap()
}

// The library pads a public message with zeros to its word and absorbs
// nothing else for it. A message followed by another therefore leaves the
// state of one message: the first as `push_padded` writes it, then the
// second. Only the library's word passes for a message of one byte.
#[test]
fn the_word_of_a_run_is_the_word_the_library_pads_a_public_message_to() {
    let tail = [0x5a_u8; 3];
    for len in 1..=2 * WORD_BYTES + 1 {
        let message = vec![0xa5_u8; len];
        let mut joined = Vec::new();
        push_padded(&mut joined, &message);
        assert!(joined.len().is_multiple_of(WORD_BYTES));
        joined.extend_from_slice(&tail);
        assert_eq!(
            after_public(&[message.as_slice(), tail.as_slice()]),
            after_public(&[joined.as_slice()]),
            "message of {len} bytes"
        );
    }
    // The padding is absorbed: the two messages are not their plain join.
    assert_ne!(
        after_public(&[[0xa5_u8].as_slice(), tail.as_slice()]),
        after_public(&[[0xa5_u8, 0x5a, 0x5a, 0x5a].as_slice()])
    );
    // An empty public message absorbs nothing, as the last piece of a run
    // may be.
    let empty: &[u8] = &[];
    assert_eq!(
        after_public(&[empty, tail.as_slice(), empty]),
        after_public(&[tail.as_slice()])
    );
}

// The events of `payloads` absorbed one by one: the bytes the sponge
// receives for them, each public message zero-padded to the eight bytes
// of the library's word, and the challenge that follows.
fn one_by_one(label: &[u8], payloads: &[u8], width: usize) -> (Vec<u8>, [u8; 16]) {
    let mut c = trace(new_prover_channel(b"digest-run", b"").unwrap());
    for payload in payloads.chunks_exact(width) {
        absorb_event(&mut c, label, payload).unwrap();
    }
    let mut stream = Vec::new();
    for message in &c.events {
        stream.extend_from_slice(message);
        stream.resize(stream.len().next_multiple_of(8), 0);
    }
    (stream, c.channel.challenge_bytes::<16>().unwrap())
}

// The same events as one run on a prover session: the slices the session
// hands to the sponge, and the challenge that follows.
fn as_a_run(label: &[u8], payloads: &[u8], width: usize) -> (Vec<Vec<u8>>, [u8; 16]) {
    let (challenge, pieces) = super::owned::tap::listen(|| {
        let mut c = new_prover_channel(b"digest-run", b"").unwrap();
        c.absorb_events(label, payloads, width).unwrap();
        c.challenge_bytes::<16>().unwrap()
    });
    (pieces, challenge)
}

// The field events of `digests` message digests of 64 bytes, as the hash
// relation observes them: their count, then four elements of 16 bytes per
// digest, all under the label of a field element.
fn digest_run_is_its_events(digests: usize, byte: fn(usize) -> u8) {
    let label = b"dovetail/mldsa/hash/field/v1".as_slice();
    let mut payloads = (digests as u128).to_le_bytes().to_vec();
    payloads.extend((0..64 * digests).map(byte));
    let (stream, expected) = one_by_one(label, &payloads, 16);
    let (pieces, challenge) = as_a_run(label, &payloads, 16);
    assert_eq!(stream.len(), 88 * (1 + 4 * digests), "{digests} digests");
    for piece in &pieces {
        assert!(piece.len().is_multiple_of(WORD_BYTES) && piece.len() <= RUN_BYTES);
    }
    // Megabytes at the largest size: compared here, not printed.
    let same_bytes = pieces.concat() == stream;
    assert!(same_bytes, "{digests} digests");
    assert_eq!(challenge, expected, "{digests} digests");
    // The stream is what the library absorbs for the separate messages:
    // as one public message it leaves their state.
    let mut whole = new_prover_channel(b"digest-run", b"").unwrap();
    whole.public(&stream);
    assert_eq!(
        whole.challenge_bytes::<16>().unwrap(),
        expected,
        "{digests} digests"
    );
}

#[test]
fn a_run_of_digests_hands_the_sponge_the_bytes_of_its_events_one_by_one() {
    for digests in [0, 1, 2, 5, 32_768] {
        digest_run_is_its_events(digests, |_| 0);
        digest_run_is_its_events(digests, |_| 0xff);
        digest_run_is_its_events(digests, |at| (at % 251) as u8);
    }
}

#[test]
fn aligned_and_unaligned_runs_match_event_by_event() {
    let label = b"dovetail/test/run/v1".as_slice();
    for width in [1usize, 7, 8, 13, 16, 19, 32] {
        for count in [0usize, 1, 5, 513] {
            let payloads: Vec<u8> = (0..count * width)
                .map(|i| ((i.wrapping_mul(37) ^ width) & 0xff) as u8)
                .collect();
            let (stream, expected) = one_by_one(label, &payloads, width);
            let (pieces, challenge) = as_a_run(label, &payloads, width);
            assert_eq!(pieces.concat(), stream, "width={width} count={count}");
            assert_eq!(challenge, expected, "width={width} count={count}");
        }
    }
}

#[test]
fn pair_is_one_event_and_one_message_on_both_sides() {
    let site = ProtocolSiteId::default();
    assert_eq!(Ext2::challenge_bytes(2), Some(48));
    let mut p = trace(new_prover_channel(b"substrate", b"").unwrap());
    absorb_event(&mut p, b"shape", &[3, 5]).unwrap();
    let before = p.events.len();
    let pair = challenge_extension_pair(&mut p, site).unwrap();
    assert_ne!(pair[0], pair[1]);
    assert_eq!(p.draws, [2]);
    let event = &p.events[before..];
    assert_eq!(event.len(), 5);
    assert_eq!(event[3], b"dovetail/challenge/v1");
    assert_eq!(event[4][..32], site.to_bytes());
    assert_eq!(event[4][32..], [3]);
    let next = challenge_extension(&mut p, site).unwrap();
    assert_eq!(p.channel.narg_string().len(), 0);

    let mut v = trace(new_verifier_channel(b"substrate", b"", &[]).unwrap());
    absorb_event(&mut v, b"shape", &[3, 5]).unwrap();
    assert_eq!(challenge_extension_pair(&mut v, site).unwrap(), pair);
    assert_eq!(challenge_extension(&mut v, site).unwrap(), next);
    assert_eq!(p.events, v.events);
    assert_eq!(p.draws, v.draws);
    v.channel.check_eof().unwrap();

    let mut rejected = new_verifier_channel(b"substrate", b"", &[]).unwrap();
    invalidate(&mut rejected);
    assert!(challenge_extension_pair(&mut rejected, site).is_err());
}

#[test]
fn a_block_is_one_event_of_its_own_kind_on_both_sides() {
    let site = ProtocolSiteId::default();
    let mut p = trace(new_prover_channel(b"substrate", b"").unwrap());
    absorb_event(&mut p, b"shape", &[3, 5]).unwrap();
    let before = p.events.len();
    let block: [u8; 96] = challenge_block(&mut p, site).unwrap();
    assert_ne!(block, [0; 96]);
    let event = &p.events[before..];
    assert_eq!(event.len(), 5);
    assert_eq!(event[3], b"dovetail/challenge/v1");
    assert_eq!(event[4][..32], site.to_bytes());
    assert_eq!(event[4][32..], [5]);
    assert_eq!(p.channel.narg_string().len(), 0);

    let mut v = trace(new_verifier_channel(b"substrate", b"", &[]).unwrap());
    absorb_event(&mut v, b"shape", &[3, 5]).unwrap();
    assert_eq!(challenge_block::<96, _>(&mut v, site).unwrap(), block);
    assert_eq!(p.events, v.events);
    v.channel.check_eof().unwrap();

    let mut rejected = new_verifier_channel(b"substrate", b"", &[]).unwrap();
    invalidate(&mut rejected);
    assert!(challenge_block::<96, _>(&mut rejected, site).is_err());
}

#[test]
fn pair_differs_from_single_draws_at_the_same_site_and_state() {
    let site = ProtocolSiteId::default();
    let mut paired = new_prover_channel(b"substrate", b"").unwrap();
    let pair = challenge_extension_pair(&mut paired, site).unwrap();
    let mut single = new_prover_channel(b"substrate", b"").unwrap();
    let first = challenge_extension(&mut single, site).unwrap();
    let second = challenge_extension(&mut single, site).unwrap();
    assert_ne!(pair[0], first);
    assert_ne!(pair[1], second);
}

#[test]
fn pair_binds_earlier_events_and_its_site() {
    let pair = |label: &[u8], site: ProtocolSiteId| {
        let mut c = new_prover_channel(b"substrate", b"").unwrap();
        absorb_event(&mut c, label, b"").unwrap();
        challenge_extension_pair(&mut c, site).unwrap()
    };
    let site = ProtocolSiteId::default();
    let other = ProtocolSiteId { stage: 1, ..site };
    let expected = pair(b"a", site);
    assert_eq!(expected, pair(b"a", site));
    for changed in [pair(b"b", site), pair(b"a", other)] {
        assert_ne!(changed[0], expected[0]);
        assert_ne!(changed[1], expected[1]);
    }
}

#[test]
fn chunked_stream_matches_event_chunks_and_census_on_both_sides() {
    use crate::work::census;

    let label = b"dovetail/test/chunked-stream/v1";
    let lengths = [
        0,
        1,
        7,
        8,
        9,
        135,
        136,
        137,
        MAX_EVENT_BYTES - 1,
        MAX_EVENT_BYTES,
        MAX_EVENT_BYTES + 1,
        2 * MAX_EVENT_BYTES + 13,
    ];
    // Irregular slice widths that cross 8-byte, 136-byte, and MAX_EVENT_BYTES boundaries.
    let slice_widths = [0_usize, 1, 4, 28, 37, 1312, 65_537, 0, 500_000];
    for len in lengths {
        let data: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) % 251) as u8).collect();
        let feed_irregular = |emit: &mut dyn FnMut(&[u8])| {
            let mut pos = 0;
            let mut step = 0;
            while pos < data.len() {
                let w = slice_widths[step % slice_widths.len()];
                step += 1;
                let end = (pos + w).min(data.len());
                emit(&data[pos..end]);
                pos = end;
            }
        };

        let ref_prover = census::observe(|| {
            let mut c = new_prover_channel(b"chunk-stream", b"").unwrap();
            absorb_event(&mut c, label, &(data.len() as u64).to_le_bytes()).unwrap();
            for chunk in data.chunks(MAX_EVENT_BYTES) {
                absorb_event(&mut c, label, chunk).unwrap();
            }
            c.challenge_bytes::<32>().unwrap()
        });
        let stream_prover = census::observe(|| {
            let mut c = new_prover_channel(b"chunk-stream", b"").unwrap();
            c.absorb_chunked_stream(label, data.len(), feed_irregular)
                .unwrap();
            c.challenge_bytes::<32>().unwrap()
        });
        let stream_verifier = census::observe(|| {
            let mut c = new_verifier_channel(b"chunk-stream", b"", &[]).unwrap();
            c.absorb_chunked_stream(label, data.len(), feed_irregular)
                .unwrap();
            c.challenge_bytes::<32>().unwrap()
        });
        assert_eq!(stream_prover, ref_prover, "prover len={len}");
        assert_eq!(stream_verifier, ref_prover, "verifier len={len}");
    }

    // Bounds and declared-length mismatches must be rejected.
    let mut c = new_prover_channel(b"chunk-stream-err", b"").unwrap();
    assert!(c.absorb_chunked_stream(b"", 0, |_| {}).is_err());
    assert!(c
        .absorb_chunked_stream(&[b'x'; MAX_LABEL_BYTES + 1], 0, |_| {})
        .is_err());
    assert!(c
        .absorb_chunked_stream(label, 0, |emit| emit(&[1]))
        .is_err());
    assert!(c
        .absorb_chunked_stream(label, 5, |emit| emit(&[1, 2, 3, 4]))
        .is_err());
    assert!(c
        .absorb_chunked_stream(label, 3, |emit| emit(&[1, 2, 3, 4]))
        .is_err());
}

#[test]
fn prebound_draws_squeeze_uninterrupted_after_work_on_both_channels() {
    let make_site = |round: u32| ProtocolSiteId {
        stage: 7,
        round,
        ..ProtocolSiteId::default()
    };
    let sites = [
        make_site(0),
        make_site(1),
        make_site(2),
        make_site(3),
        make_site(4),
    ];
    let labels = [
        (sites[0], DRAW_KIND_PRIME),
        (sites[1], DRAW_KIND_EXTENSION),
        (sites[2], DRAW_KIND_EXTENSION_PAIR),
        (sites[3], DRAW_KIND_BLOCK),
        (sites[4], DRAW_KIND_BINARY),
    ];

    let mut prover = trace(new_prover_channel(b"prebound-run", b"stmt").unwrap());
    absorb_event(&mut prover, b"message", &[9]).unwrap();
    bind_draw_list(&mut prover, labels).unwrap();
    let events_before_work = prover.events.len();
    assert_eq!(events_before_work, 5 + 5 * labels.len());
    prover.work(3).unwrap();
    let wire = prover.channel.narg_string().to_vec();
    assert_ne!(wire.len(), 0);

    let prime = challenge_prime_prebound(&mut prover, sites[0]).unwrap();
    let ext = challenge_extension_prebound(&mut prover, sites[1]).unwrap();
    let pair = challenge_extension_pair_prebound(&mut prover, sites[2]).unwrap();
    let block: [u8; 32] = challenge_block_prebound(&mut prover, sites[3]).unwrap();
    let bin = challenge_binary_prebound(&mut prover, sites[4]).unwrap();
    assert_eq!(prover.events.len(), events_before_work);
    assert_eq!(prover.channel.narg_string(), wire);

    for (idx, &(bound_site, kind)) in labels.iter().enumerate() {
        let event = &prover.events[5 + 5 * idx..5 + 5 * (idx + 1)];
        assert_eq!(event[0], EVENT_MAGIC);
        assert_eq!(event[3], b"dovetail/challenge/v1");
        assert_eq!(event[4][..32], bound_site.to_bytes());
        assert_eq!(event[4][32..], [kind]);
    }

    let mut verifier = trace(new_verifier_channel(b"prebound-run", b"stmt", &wire).unwrap());
    absorb_event(&mut verifier, b"message", &[9]).unwrap();
    bind_draw_list(&mut verifier, labels).unwrap();
    assert_eq!(verifier.events.len(), events_before_work);
    verifier.work(3).unwrap();

    assert_eq!(
        challenge_prime_prebound(&mut verifier, sites[0]).unwrap(),
        prime
    );
    assert_eq!(
        challenge_extension_prebound(&mut verifier, sites[1]).unwrap(),
        ext
    );
    assert_eq!(
        challenge_extension_pair_prebound(&mut verifier, sites[2]).unwrap(),
        pair
    );
    assert_eq!(
        challenge_block_prebound::<32, _>(&mut verifier, sites[3]).unwrap(),
        block
    );
    assert_eq!(
        challenge_binary_prebound(&mut verifier, sites[4]).unwrap(),
        bin
    );
    assert_eq!(verifier.events.len(), events_before_work);
    assert_eq!(prover.events, verifier.events);
    assert_eq!(prover.works, verifier.works);
    assert_eq!(prover.draws, verifier.draws);
    verifier.channel.check_eof().unwrap();
}

#[test]
fn prebound_draws_fail_after_failed_work_on_both_channels() {
    let site = ProtocolSiteId {
        stage: 8,
        ..ProtocolSiteId::default()
    };
    let excessive = u32::from(akita_transcript::MAX_GRINDING_BITS) + 1;

    let mut prover = new_prover_channel(b"prebound-fail", b"stmt").unwrap();
    bind_draw_list(&mut prover, [(site, DRAW_KIND_EXTENSION)]).unwrap();
    assert!(prover.work(excessive).is_err());
    assert_eq!(prover.narg_string().len(), 0);

    let nonce = |seed: u8, bits: u32| {
        let mut ch = new_prover_channel(b"prebound-fail", &[seed]).unwrap();
        bind_draw_list(&mut ch, [(site, DRAW_KIND_EXTENSION)]).unwrap();
        ch.work(bits).unwrap();
        ch.narg_string().to_vec()
    };
    let (seed, low, high) = (0..=u8::MAX)
        .map(|seed| (seed, nonce(seed, 1), nonce(seed, 8)))
        .find(|(_, low, high)| low != high)
        .expect("some seed separates one-bit and eight-bit nonces");

    let mut accepted = new_verifier_channel(b"prebound-fail", &[seed], &high).unwrap();
    bind_draw_list(&mut accepted, [(site, DRAW_KIND_EXTENSION)]).unwrap();
    accepted.work(8).unwrap();
    assert!(challenge_extension_prebound(&mut accepted, site).is_ok());
    accepted.check_eof().unwrap();

    for (wire, bits) in [
        (low.as_slice(), 8_u32),
        (&[], 1_u32),
        (high.as_slice(), excessive),
    ] {
        let mut verifier = new_verifier_channel(b"prebound-fail", &[seed], wire).unwrap();
        bind_draw_list(&mut verifier, [(site, DRAW_KIND_EXTENSION)]).unwrap();
        assert!(verifier.work(bits).is_err());
        assert!(challenge_prime_prebound(&mut verifier, site).is_err());
        assert!(challenge_extension_prebound(&mut verifier, site).is_err());
        assert!(challenge_extension_pair_prebound(&mut verifier, site).is_err());
        assert!(challenge_block_prebound::<16, _>(&mut verifier, site).is_err());
        assert!(challenge_binary_prebound(&mut verifier, site).is_err());
        assert!(verifier.check_eof().is_err());
    }
}

struct FixedChallengeBytes {
    bytes: [u8; 16],
    contexts: Vec<ProtocolContextRecord>,
    guarded_err: bool,
}

impl ProofChannel for FixedChallengeBytes {
    fn context(&mut self, record: ProtocolContextRecord) {
        self.contexts.push(record);
    }
    fn public(&mut self, _bytes: &[u8]) {
        unreachable!("prebound 16-byte draw must not absorb public bytes");
    }
    fn exchange<T: Encoding + FromNarg + Copy>(
        &mut self,
        _messages: &mut [T],
    ) -> Result<(), AkitaError> {
        Err(AkitaError::InvalidProof)
    }
    fn challenges<E: ChallengeCodec>(&mut self, _len: usize) -> Result<Vec<E>, AkitaError> {
        unreachable!("16-byte app scalar must not call ChallengeCodec::challenges");
    }
    fn challenge_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<T, AkitaError>,
    ) -> Result<T, AkitaError> {
        assert_eq!(len, 16);
        decode(&self.bytes)
    }
    fn guard<T>(&mut self, result: Result<T, AkitaError>) -> Result<T, AkitaError> {
        if result.is_err() {
            self.guarded_err = true;
        }
        result
    }
}

#[test]
fn extension_16_byte_prebound_rejects_either_limb_at_or_above_modulus() {
    use crate::field::{decode_ext2, MODULUS};
    use jolt_field::Ring;

    let site = ProtocolSiteId {
        stage: 9,
        round: 2,
        ..ProtocolSiteId::default()
    };
    let expected_context = ProtocolContextRecord::new(
        site.to_bytes(),
        ProtocolMessageKind::Challenge as u32,
        0,
        0,
        16,
    );

    let pack = |low_limb: u64, high_limb: u64| {
        let mut bytes = [0_u8; 16];
        bytes[..8].copy_from_slice(&low_limb.to_le_bytes());
        bytes[8..].copy_from_slice(&high_limb.to_le_bytes());
        bytes
    };

    for (low_limb, high_limb) in [(0, 1), (MODULUS - 1, MODULUS - 1)] {
        let mut fixed = FixedChallengeBytes {
            bytes: pack(low_limb, high_limb),
            contexts: Vec::new(),
            guarded_err: false,
        };
        let got = challenge_extension_prebound(&mut fixed, site).unwrap();
        assert_eq!(
            got,
            Ext2::new(Fp::from_u64(low_limb), Fp::from_u64(high_limb))
        );
        assert!(!fixed.guarded_err);
        assert_eq!(fixed.contexts, [expected_context]);
    }

    for (low_limb, high_limb) in [
        (MODULUS, 0),
        (MODULUS + 1, 7),
        (u64::MAX, MODULUS - 1),
        (0, MODULUS),
        (7, MODULUS + 1),
        (MODULUS - 1, u64::MAX),
        (MODULUS, u64::MAX),
    ] {
        let mut fixed = FixedChallengeBytes {
            bytes: pack(low_limb, high_limb),
            contexts: Vec::new(),
            guarded_err: false,
        };
        assert!(matches!(
            challenge_extension_prebound(&mut fixed, site),
            Err(AkitaError::InvalidProof)
        ));
        assert!(fixed.guarded_err);
        assert_eq!(fixed.contexts, [expected_context]);
    }

    // On a live sponge, prebound Ext2 advances by 16 bytes and matches decode_ext2.
    let mut live = new_prover_channel(b"ext2-16b-live", b"stmt").unwrap();
    let mut raw = new_prover_channel(b"ext2-16b-live", b"stmt").unwrap();
    let drawn = challenge_extension_prebound(&mut live, site).unwrap();
    let squeezed = raw.challenge_bytes::<16>().unwrap();
    assert_eq!(drawn, decode_ext2(&squeezed).unwrap());
    assert_eq!(
        live.challenge_bytes::<16>().unwrap(),
        raw.challenge_bytes::<16>().unwrap()
    );
}

#[test]
fn prebound_run_rejects_bad_limb_mid_run_and_on_second_seed_limb() {
    use crate::field::MODULUS;

    let pack = |low_limb: u64, high_limb: u64| {
        let mut bytes = [0_u8; 16];
        bytes[..8].copy_from_slice(&low_limb.to_le_bytes());
        bytes[8..].copy_from_slice(&high_limb.to_le_bytes());
        bytes
    };
    let site = |stage: u32, round: u32| ProtocolSiteId {
        stage,
        round,
        ..ProtocolSiteId::default()
    };

    // Seven-element run (Stage 6 mixer shape) and two-element seed run (Stage 7).
    for (stage, count, positions) in [
        (102_u32, 7_usize, &[0_usize, 3, 6][..]),
        (0_u32, 2_usize, &[0_usize, 1][..]),
    ] {
        let labels: Vec<_> = (0..count)
            .map(|r| (site(stage, r as u32), DRAW_KIND_EXTENSION))
            .collect();
        let mut baseline = new_prover_channel(b"run-bad-limb", b"stmt").unwrap();
        bind_draw_list(&mut baseline, labels.iter().copied()).unwrap();
        baseline.work(1).unwrap();
        let wire = baseline.narg_string().to_vec();

        for &pos in positions {
            // Positive control: canonical (p - 1, p - 1) at `pos` succeeds on both roles.
            let canonical = pack(MODULUS - 1, MODULUS - 1);
            with_test_ext2_override(pos, canonical, || {
                let mut p = new_prover_channel(b"run-bad-limb", b"stmt").unwrap();
                bind_draw_list(&mut p, labels.iter().copied()).unwrap();
                p.work(1).unwrap();
                for r in 0..count {
                    assert!(challenge_extension_prebound(&mut p, site(stage, r as u32)).is_ok());
                }
            });
            with_test_ext2_override(pos, canonical, || {
                let mut v = new_verifier_channel(b"run-bad-limb", b"stmt", &wire).unwrap();
                bind_draw_list(&mut v, labels.iter().copied()).unwrap();
                v.work(1).unwrap();
                for r in 0..count {
                    assert!(challenge_extension_prebound(&mut v, site(stage, r as u32)).is_ok());
                }
                v.check_eof().unwrap();
            });

            // Either limb at or above p fails immediately at `pos` and poisons the channel.
            for (low, high) in [(MODULUS, 0), (0, MODULUS), (u64::MAX, MODULUS - 1)] {
                let bad = pack(low, high);
                with_test_ext2_override(pos, bad, || {
                    let mut p = new_prover_channel(b"run-bad-limb", b"stmt").unwrap();
                    bind_draw_list(&mut p, labels.iter().copied()).unwrap();
                    p.work(1).unwrap();
                    for r in 0..pos {
                        assert!(challenge_extension_prebound(&mut p, site(stage, r as u32)).is_ok());
                    }
                    assert!(matches!(
                        challenge_extension_prebound(&mut p, site(stage, pos as u32)),
                        Err(AkitaError::InvalidProof)
                    ));
                });
                with_test_ext2_override(pos, bad, || {
                    let mut v = new_verifier_channel(b"run-bad-limb", b"stmt", &wire).unwrap();
                    bind_draw_list(&mut v, labels.iter().copied()).unwrap();
                    v.work(1).unwrap();
                    for r in 0..pos {
                        assert!(challenge_extension_prebound(&mut v, site(stage, r as u32)).is_ok());
                    }
                    assert!(matches!(
                        challenge_extension_prebound(&mut v, site(stage, pos as u32)),
                        Err(AkitaError::InvalidProof)
                    ));
                    // Sticky failure: subsequent draw and EOF both fail.
                    assert!(challenge_extension_prebound(&mut v, site(stage, pos as u32)).is_err());
                    assert!(v.check_eof().is_err());
                });
            }
        }
    }
}
