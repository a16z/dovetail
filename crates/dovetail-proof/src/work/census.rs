//! An ordered record of what a session did, for tests only.
//!
//! [`observe`] arms the calling thread. A session opened on that thread while
//! it is armed records, in order and wherever it later runs, every public
//! absorb, proof message, work step and challenge message it performs, and
//! every loan of its native state to code the session does not see. [`draws`]
//! reads such a record back as the list of challenges, each with the draw
//! event, the work step and the application event that directly precede it.
//!
//! [`observe_work_candidates`] records attempts and any winner of `try_work_candidates`
//! without changing the search. Three controls target a selected work step.
//! [`observe_weakened`] subtracts from the prover's exponent, stopping at zero.
//! For positive work exponents, [`observe_failing_work`] requests a failing in-range nonce.
//! [`observe_skip_work_check`] skips only the verifier's trailing-zero check.
//! The verifier checks the nonce encoding and range and advances the transcript on success.

use std::cell::RefCell;
use std::sync::{Arc, Mutex, PoisonError};

/// Bytes a record keeps of a public message: every event label in full and
/// the whole payload of a draw event.
pub const HEAD: usize = 256;

/// The count of challenge messages that an application event states for the
/// work step after it, read from the event's label and payload; `None` for an
/// event that states no count.
pub type Announced<'a> = dyn Fn(&[u8], &[u8]) -> Option<usize> + 'a;

/// One operation of an observed session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// Public bytes absorbed: their length and their first [`HEAD`] bytes.
    Public {
        /// Length of the message.
        len: usize,
        /// Its first [`HEAD`] bytes.
        head: Vec<u8>,
    },
    /// A proof message of this many atoms, sent or read.
    Message(usize),
    /// A work step.
    Work {
        /// The exponent the call site asked for.
        bits: u32,
        /// Whether the step succeeded: on a verifier, the nonce was read and
        /// its check passed.
        accepted: bool,
        /// On a prover, the byte range of the nonce in the proof stream.
        nonce: Option<[usize; 2]>,
    },
    /// A challenge message of this many field elements.
    Challenges(usize),
    /// A challenge message of this many bytes.
    ChallengeBytes(usize),
    /// A sum-check round challenge at this site, drawn on the native state:
    /// the [`Event::Native`] that follows is its squeeze.
    Round([u8; 32]),
    /// The native state was lent to code outside the session's own channel
    /// operations: a native message group, a sum-check driver, an opening.
    Native,
}

/// One candidate-search trace from `ProverSession::try_work_candidates`:
/// every tried nonce in `(0..bound)` paired with whether its `PoW` check passed,
/// plus the committed winning nonce (or `None` on exhaustion/abort).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CandidateTrace {
    /// Every attempted candidate nonce paired with whether its `PoW` check passed.
    pub attempts: Vec<(u32, bool)>,
    /// Winning nonce committed to the live channel, or `None` on exhaustion/abort.
    pub committed: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Recorder {
    events: Arc<Mutex<Vec<Event>>>,
    weaken: Option<(usize, u32)>,
    fail_prover_step: Option<usize>,
    skip_verifier_step: Option<usize>,
    candidates: Option<Arc<Mutex<Vec<CandidateTrace>>>>,
}

impl Recorder {
    pub(crate) fn note(&self, event: Event) {
        self.events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(event);
    }

    /// Count completed work steps recorded so far, including a failed final step.
    pub(crate) fn work_steps_taken(&self) -> usize {
        self.events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|event| matches!(event, Event::Work { .. }))
            .count()
    }

    /// The exponent a prover searches at its next work step: `bits`, or
    /// fewer at the one step a test weakened.
    #[cfg_attr(not(any(test, feature = "prover")), allow(dead_code))]
    pub(crate) fn exponent(&self, bits: u32) -> u32 {
        let Some((step, less)) = self.weaken else {
            return bits;
        };
        if self.work_steps_taken() == step {
            bits.saturating_sub(less)
        } else {
            bits
        }
    }

    /// Whether the next prover work step should emit a canonical in-range nonce
    /// that intentionally fails the work check (while keeping a valid continuation).
    #[cfg_attr(not(any(test, feature = "prover")), allow(dead_code))]
    pub(crate) fn should_fail_prover_work(&self) -> bool {
        self.fail_prover_step == Some(self.work_steps_taken())
    }

    /// Whether the next verifier work step should decode/bound-check the nonce
    /// and advance the sponge while skipping only the trailing-zero predicate.
    pub(crate) fn should_skip_verifier_work(&self) -> bool {
        self.skip_verifier_step == Some(self.work_steps_taken())
    }

    /// Record one `try_work_candidates` invocation's full attempt trace.
    #[cfg_attr(not(any(test, feature = "prover")), allow(dead_code))]
    pub(crate) fn record_candidates(&self, trace: CandidateTrace) {
        if let Some(slot) = &self.candidates {
            slot.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(trace);
        }
    }

    #[cfg_attr(not(any(test, feature = "prover")), allow(dead_code))]
    pub(crate) fn tracing_candidates(&self) -> bool {
        self.candidates.is_some()
    }
}

thread_local! {
    static ARMED: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

/// The recorder a session opened now on this thread carries, if any.
pub(crate) fn recorder() -> Option<Recorder> {
    ARMED.with(|armed| armed.borrow().clone())
}

fn run<T>(
    weaken: Option<(usize, u32)>,
    fail_prover_step: Option<usize>,
    skip_verifier_step: Option<usize>,
    trace_candidates: bool,
    f: impl FnOnce() -> T,
) -> (T, Vec<Event>, Vec<CandidateTrace>) {
    struct Reset(Option<Recorder>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ARMED.with(|armed| *armed.borrow_mut() = self.0.take());
        }
    }
    let candidates = trace_candidates.then(Arc::default);
    let recorder = Recorder {
        events: Arc::default(),
        weaken,
        fail_prover_step,
        skip_verifier_step,
        candidates: candidates.clone(),
    };
    let reset = Reset(ARMED.with(|armed| armed.replace(Some(recorder.clone()))));
    let out = f();
    drop(reset);
    let events = std::mem::take(
        &mut *recorder
            .events
            .lock()
            .unwrap_or_else(PoisonError::into_inner),
    );
    let traces = candidates.map_or_else(Vec::new, |slot| {
        std::mem::take(&mut *slot.lock().unwrap_or_else(PoisonError::into_inner))
    });
    (out, events, traces)
}

/// Run `f` and return, with its result, the operations of every session
/// opened on this thread inside it, in order.
pub fn observe<T>(f: impl FnOnce() -> T) -> (T, Vec<Event>) {
    let (out, events, _) = run(None, None, None, false, f);
    (out, events)
}

/// [`observe`], with one change to a prover session opened inside `f`: its
/// work step number `step` (from zero) searches its nonce at `less` bits
/// fewer than the call site asked for, and at zero bits sends none. Every
/// other step and every message is the honest prover's.
pub fn observe_weakened<T>(step: usize, less: u32, f: impl FnOnce() -> T) -> (T, Vec<Event>) {
    let (out, events, _) = run(Some((step, less)), None, None, false, f);
    (out, events)
}

/// [`observe`], instructing a prover session opened inside `f` to emit a
/// canonical in-range nonce (`< 2^(bits + 7)`) that fails the `bits`-bit
/// proof-of-work check at work step `step` (from zero), while continuing the
/// rest of the proof honestly.
pub fn observe_failing_work<T>(step: usize, f: impl FnOnce() -> T) -> (T, Vec<Event>) {
    let (out, events, _) = run(None, Some(step), None, false, f);
    (out, events)
}

/// [`observe`], instructing a verifier session opened inside `f` to check
/// canonical LEB128 decoding and the `< 2^(bits + 7)` range bound at work step
/// `step` (from zero), while skipping only the trailing-zero predicate.
pub fn observe_skip_work_check<T>(step: usize, f: impl FnOnce() -> T) -> (T, Vec<Event>) {
    let (out, events, _) = run(None, None, Some(step), false, f);
    (out, events)
}

/// [`observe`], also tracing every attempted nonce `(candidate, work_passed)`
/// and committed winner of each `ProverSession::try_work_candidates` call.
pub fn observe_work_candidates<T>(f: impl FnOnce() -> T) -> (T, Vec<Event>, Vec<CandidateTrace>) {
    run(None, None, None, true, f)
}

/// One challenge of an observed session and what directly precedes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Draw {
    /// Index of the squeeze in the event list.
    pub at: usize,
    /// The site of the draw's `dovetail/challenge/v1` event or of its sum-check round,
    /// as the words family, invocation, level, stage, round, group, limb and
    /// detail. `None` for a squeeze with neither.
    pub site: Option<[u32; 8]>,
    /// The kind byte of the draw's `dovetail/challenge/v1` event: 0 a prime element, 1
    /// one extension element, 2 sixteen binary bytes, 3 a pair of extension
    /// elements. Byte 4 was a draw of four extension elements, which no
    /// function makes any more; it is not assigned again.
    pub kind: Option<u8>,
    /// Whether this is a sum-check round challenge on the native state.
    pub round: bool,
    /// Index in the event list of the work step that directly precedes the
    /// draw, with only the draw's own `dovetail/challenge/v1` event between them.
    pub work: Option<usize>,
    /// Label and payload head of the application event absorbed directly
    /// before the draw and its work step, if the operation before them is
    /// one.
    pub own: Option<(Vec<u8>, Vec<u8>)>,
}

enum Item {
    App(Vec<u8>, Vec<u8>),
    Work(usize),
    Squeeze(usize),
    Round(usize, [u8; 32]),
    Other,
}

fn public(event: Option<&Event>) -> Option<(usize, &[u8])> {
    match event {
        Some(Event::Public { len, head }) => Some((*len, head)),
        _ => None,
    }
}

// The five public messages of one application event, as `absorb_event`
// writes them: magic, label length, payload length, label, payload.
fn application_event(events: &[Event]) -> Option<(Vec<u8>, Vec<u8>)> {
    let length = |event| {
        let (len, head) = public(event)?;
        let bytes: [u8; 4] = head.try_into().ok()?;
        (len == 4).then(|| u32::from_le_bytes(bytes) as usize)
    };
    let (_, magic) = public(events.first())?;
    let (label_len, label) = public(events.get(3))?;
    let (payload_len, payload) = public(events.get(4))?;
    (magic == b"dovetail/event/v1"
        && length(events.get(1)) == Some(label_len)
        && length(events.get(2)) == Some(payload_len))
    .then(|| (label.to_vec(), payload.to_vec()))
}

fn items(events: &[Event]) -> Result<Vec<Item>, String> {
    let mut items = Vec::new();
    let mut at = 0;
    while at < events.len() {
        if let Some((label, payload)) = application_event(&events[at..]) {
            items.push(Item::App(label, payload));
            at += 5;
            continue;
        }
        items.push(match &events[at] {
            Event::Work { .. } => Item::Work(at),
            Event::Challenges(_) | Event::ChallengeBytes(_) => Item::Squeeze(at),
            Event::Round(site) => {
                if events.get(at + 1) != Some(&Event::Native) {
                    return Err(format!("round challenge at event {at} has no squeeze"));
                }
                at += 1;
                Item::Round(at, *site)
            }
            Event::Public { .. } | Event::Message(_) | Event::Native => Item::Other,
        });
        at += 1;
    }
    Ok(items)
}

fn words(site: &[u8]) -> [u32; 8] {
    std::array::from_fn(|word| {
        u32::from_le_bytes(
            site[4 * word..4 * word + 4]
                .try_into()
                .expect("four bytes of a site"),
        )
    })
}

// The item directly behind an event that announces a count is a work step.
// The reading of the work steps starts from the steps, so without this an
// announcing event whose step is absent would leave nothing to compare.
fn announcements_are_worked(items: &[Item], announced: &Announced<'_>) -> Result<(), String> {
    for (index, item) in items.iter().enumerate() {
        let Item::App(label, payload) = item else {
            continue;
        };
        let Some(count) = announced(label.as_slice(), payload.as_slice()) else {
            continue;
        };
        if !matches!(items.get(index + 1), Some(Item::Work(_))) {
            return Err(format!(
                "the event {:?} announces {count} challenge messages and no work step \
                 directly follows it",
                String::from_utf8_lossy(label)
            ));
        }
    }
    Ok(())
}

/// The challenges of a record, in order.
///
/// A work step belongs to the draw it directly precedes: nothing may lie
/// between the step and the squeeze but the draw's own `dovetail/challenge/v1` event. A
/// work step that precedes no draw in that way, and a round challenge with
/// no squeeze, are errors.
pub fn draws(events: &[Event]) -> Result<Vec<Draw>, String> {
    draws_announced(events, &|_, _| None)
}

/// [`draws`], for a record in which some application events announce how
/// many challenge messages the work step after them covers.
///
/// `announced` reads the label and the payload head of an application event
/// and returns that count, or `None` for an event that announces none. An
/// announcing event must be directly followed by a work step, at every
/// count, zero included: an announcing event followed by anything else, or
/// by nothing, is an error. That work step must be followed by exactly
/// that many challenge messages, with nothing between the step and the first
/// of them and nothing between two of them, and by no sum-check round
/// challenge. At a count of zero the step therefore precedes no draw, and
/// that is the one case in which a work step without a draw is not an error.
/// Every other work step is held to the rule of [`draws`]. Only the first
/// challenge message of a step carries the step and the event in its
/// [`Draw`]; the later ones depend on nothing absorbed after the step.
pub fn draws_announced(events: &[Event], announced: &Announced<'_>) -> Result<Vec<Draw>, String> {
    let items = items(events)?;
    announcements_are_worked(&items, announced)?;
    let mut draws = Vec::new();
    let mut claimed = vec![false; items.len()];
    for (index, item) in items.iter().enumerate() {
        let mut draw = match item {
            Item::Squeeze(at) => Draw {
                at: *at,
                site: None,
                kind: None,
                round: false,
                work: None,
                own: None,
            },
            Item::Round(at, site) => Draw {
                at: *at,
                site: Some(words(site)),
                kind: None,
                round: true,
                work: None,
                own: None,
            },
            _ => continue,
        };
        let mut before = index;
        if !draw.round && before > 0 {
            if let Item::App(label, payload) = &items[before - 1] {
                if label == b"dovetail/challenge/v1" && payload.len() == 33 {
                    draw.site = Some(words(&payload[..32]));
                    draw.kind = Some(payload[32]);
                    before -= 1;
                }
            }
        }
        if before > 0 {
            if let Item::Work(at) = items[before - 1] {
                draw.work = Some(at);
                claimed[before - 1] = true;
                before -= 1;
            }
        }
        if before > 0 {
            if let Item::App(label, payload) = &items[before - 1] {
                draw.own = Some((label.clone(), payload.clone()));
            }
        }
        draws.push(draw);
    }
    for (index, (item, claimed)) in items.iter().zip(claimed).enumerate() {
        let Item::Work(at) = item else {
            continue;
        };
        let count = match index.checked_sub(1).map(|before| &items[before]) {
            Some(Item::App(label, payload)) => announced(label.as_slice(), payload.as_slice()),
            _ => None,
        };
        match count {
            None if claimed => {}
            None => {
                return Err(format!(
                    "work step at event {at} does not directly precede a draw"
                ));
            }
            Some(count) => {
                let squeezes = items[index + 1..]
                    .iter()
                    .take_while(|item| matches!(item, Item::Squeeze(_)))
                    .count();
                // A step that a round challenge claimed has no squeeze of
                // its own after it, so the second test refuses it.
                if squeezes != count || claimed != (count > 0) {
                    return Err(format!(
                        "work step at event {at}: {squeezes} challenge messages follow it, \
                         its event announces {count}"
                    ));
                }
            }
        }
    }
    Ok(draws)
}

/// The work steps of a record in order: index in the event list, exponent,
/// whether the step succeeded and, on a prover, the nonce's byte range.
#[must_use]
pub fn work_steps(events: &[Event]) -> Vec<(usize, u32, bool, Option<[usize; 2]>)> {
    events
        .iter()
        .enumerate()
        .filter_map(|(at, event)| match *event {
            Event::Work {
                bits,
                accepted,
                nonce,
            } => Some((at, bits, accepted, nonce)),
            _ => None,
        })
        .collect()
}

/// Where a verifier run on a changed proof stood at work step `step` of the
/// honest run. `Ok(true)`: the same operations before the step, the step
/// refused, and no work step and no challenge after it. `Ok(false)`: the same
/// operations before it and the step accepted, so the bytes read there pass
/// the check and any refusal came later. Anything else is an error.
pub fn refused_at(honest: &[Event], changed: &[Event], step: usize) -> Result<bool, String> {
    let (at, bits, ..) = *work_steps(honest)
        .get(step)
        .ok_or_else(|| format!("the honest run has no work step {step}"))?;
    if changed.len() <= at || changed[..at] != honest[..at] {
        return Err(format!(
            "the changed run leaves the honest one before work step {step}"
        ));
    }
    match changed[at] {
        Event::Work {
            bits: asked,
            accepted,
            nonce: None,
        } if asked == bits => {
            if accepted {
                return Ok(false);
            }
        }
        ref other => return Err(format!("work step {step} is replaced by {other:?}")),
    }
    match changed[at + 1..].iter().find(|event| {
        !matches!(
            event,
            Event::Public { .. } | Event::Message(_) | Event::Native
        )
    }) {
        Some(event) => Err(format!(
            "the verifier went on after refusing work step {step}: {event:?}"
        )),
        None => Ok(true),
    }
}

/// The value of a nonce from its canonical LEB128 bytes in a proof.
pub fn nonce_value(bytes: &[u8]) -> Result<u64, String> {
    let mut value = 0_u64;
    for (index, byte) in bytes.iter().enumerate() {
        if index == 10 || (index + 1 < bytes.len()) != (byte & 0x80 != 0) {
            return Err(format!("not one LEB128 value: {bytes:?}"));
        }
        value |= u64::from(byte & 0x7f) << (7 * index);
    }
    if bytes.is_empty() {
        return Err("empty nonce".into());
    }
    Ok(value)
}

/// The canonical LEB128 bytes of a nonce.
#[must_use]
pub fn nonce_bytes(mut value: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    loop {
        let low = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            bytes.push(low);
            return bytes;
        }
        bytes.push(low | 0x80);
    }
}

/// `proof` with the bytes of `range` replaced by `with`.
#[must_use]
pub fn splice(proof: &[u8], range: [usize; 2], with: &[u8]) -> Vec<u8> {
    [&proof[..range[0]], with, &proof[range[1]..]].concat()
}

/// How one component's proof is made and checked, for [`refuses_less_work`].
pub struct Component<'a> {
    /// Run the honest prover on a fresh session and return its proof bytes.
    /// The bytes must be a function of the input alone.
    pub prove: &'a dyn Fn() -> Vec<u8>,
    /// Run the verifier on proof bytes and report whether it accepted.
    pub verify: &'a dyn Fn(&[u8]) -> bool,
}

/// Which of the two refusals that depend on the proof's bytes
/// [`refuses_less_work`] could show at an address's own work step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shown {
    /// A missing nonce was refused at its work step.
    pub missing: bool,
    /// A nonce found at this many bits fewer was refused at its work step.
    pub fewer: Option<u32>,
}

/// Check that the verifier of `component` refuses less work at the draws
/// `select` picks, all of which must carry the exponent `bits`.
///
/// Three kinds of changed proof are made, and every one must be refused:
///
/// - a wrong nonce at the first address of the class. The prover's nonce is
///   the least that passes, so one less fails; a nonce of zero is replaced
///   by the first value the step refuses. The refusal must be that
///   address's work step, with nothing drawn after it;
/// - a missing nonce: an otherwise honest prover that sends none at one
///   address. The verifier reads the bytes that follow as the nonce, and
///   they pass with probability `2^-bits`, so addresses are tried in order
///   until one is refused at its own step;
/// - fewer bits: an otherwise honest prover that searched `bits - 1` bits at
///   one address. Half of all addresses give the same nonce at both
///   exponents, so addresses are tried in order until the proof changes,
///   and then one more bit is removed. At one bit the missing nonce is this
///   case.
///
/// Returns which of the last two were shown at a work step. A class with
/// many addresses shows both; a class with one address may show neither on
/// a given input, and its caller tries another input. Panics when a proof
/// with reduced work is accepted, when no wrong nonce is refused at its step, or
/// when a changed run leaves the honest one before the changed step.
pub fn refuses_less_work(
    component: &Component<'_>,
    select: &dyn Fn(&Draw) -> bool,
    bits: u32,
) -> Shown {
    refuses_less_work_announced(component, select, bits, &|_, _| None)
}

/// [`refuses_less_work`], with the verifier's record read by
/// [`draws_announced`] under `announced`: for a component in which one work
/// step covers the number of challenge messages that its own event states,
/// zero among them.
pub fn refuses_less_work_announced(
    component: &Component<'_>,
    select: &dyn Fn(&Draw) -> bool,
    bits: u32,
    announced: &Announced<'_>,
) -> Shown {
    let (proof, proved) = observe(component.prove);
    let (accepted, honest) = observe(|| (component.verify)(&proof));
    assert!(accepted, "the honest proof is refused");
    let nonces = work_steps(&proved);
    let steps = work_steps(&honest);
    assert_eq!(
        nonces.iter().map(|step| step.1).collect::<Vec<_>>(),
        steps.iter().map(|step| step.1).collect::<Vec<_>>(),
        "prover and verifier disagree on the work steps"
    );
    let targets: Vec<usize> = draws_announced(&honest, announced)
        .expect("verifier record")
        .iter()
        .filter(|draw| select(draw))
        .map(|draw| {
            let at = draw.work.expect("a selected draw has no work step");
            let step = steps
                .iter()
                .position(|step| step.0 == at)
                .expect("recorded step");
            assert_eq!(steps[step].1, bits, "exponent of a selected draw");
            step
        })
        .collect();
    assert!(!targets.is_empty(), "no draw of the class in this proof");
    // Whether the verifier refused `changed` at `step`; it must refuse it.
    let refused = |changed: &[u8], step: usize| {
        let (accepted, record) = observe(|| (component.verify)(changed));
        assert!(
            !accepted,
            "a proof with less work at step {step} is accepted"
        );
        refused_at(&honest, &record, step).unwrap_or_else(|reason| panic!("{reason}"))
    };

    let step = targets[0];
    let range = nonces[step].3.expect("a prover records its nonce range");
    let nonce = nonce_value(&proof[range[0]..range[1]]).expect("nonce");
    let replace = |value| splice(&proof, range, &nonce_bytes(value));
    if nonce > 0 {
        assert!(refused(&replace(nonce - 1), step));
    } else {
        // A larger nonce can also satisfy the work predicate. Only count a
        // refusal at this exact step, and require the verifier to stop there.
        let found = (1..33).any(|value| {
            let changed = replace(value);
            let (accepted, record) = observe(|| (component.verify)(&changed));
            let rejected_here =
                refused_at(&honest, &record, step).unwrap_or_else(|reason| panic!("{reason}"));
            assert!(
                !rejected_here || !accepted,
                "verifier accepted after refusal"
            );
            rejected_here
        });
        assert!(found, "no wrong nonce was refused at work step {step}");
    }

    // The proof of a prover that searches `less` bits fewer at `step` and is
    // honest everywhere else, unless it is the honest proof.
    let weakened = |step: usize, less: u32| {
        let (changed, record) = observe_weakened(step, less, component.prove);
        let sent = work_steps(&record)[step].3.expect("nonce range");
        assert_eq!(sent[0], nonces[step].3.expect("nonce range")[0]);
        assert_eq!(less == bits, sent[0] == sent[1], "no nonce at zero bits");
        (changed != proof).then_some(changed)
    };
    let missing = targets.iter().any(|&step| {
        let changed = weakened(step, bits).expect("a proof without one nonce is another proof");
        refused(&changed, step)
    });
    let fewer = (1..bits).find(|&less| {
        targets.iter().any(|&step| match weakened(step, less) {
            Some(changed) => {
                assert!(
                    refused(&changed, step),
                    "a nonce below the least one passed at work step {step}"
                );
                true
            }
            None => false,
        })
    });
    Shown {
        missing,
        fewer: if bits == 1 {
            missing.then_some(1)
        } else {
            fewer
        },
    }
}

#[cfg(all(test, feature = "prover"))]
mod tests {
    use super::*;
    use crate::field::Ext2;
    use crate::transcript::{
        absorb_event, challenge_extension, new_prover_channel, new_verifier_channel, FieldChannel,
        WorkChannel,
    };
    use akita_transcript::ProtocolSiteId;

    // Three draws: one behind three bits of work, one pair-free plain draw,
    // and one squeeze behind one bit of work and its own event.
    fn replay<C: WorkChannel + ?Sized>(channel: &mut C) -> Result<(), akita_error::AkitaError> {
        let site = ProtocolSiteId {
            family: 7,
            stage: 3,
            ..ProtocolSiteId::default()
        };
        absorb_event(channel, b"statement", &[1, 2, 3])?;
        channel.work(3)?;
        challenge_extension(channel, site)?;
        challenge_extension(channel, site)?;
        absorb_event(channel, b"own", &[9])?;
        channel.work(1)?;
        channel.field_challenge::<Ext2>()?;
        Ok(())
    }

    fn prove() -> Vec<u8> {
        let mut prover = new_prover_channel(b"census", b"").unwrap();
        replay(&mut *prover).unwrap();
        prover.narg_string().to_vec()
    }

    fn verify(proof: &[u8]) -> bool {
        let mut verifier = new_verifier_channel(b"census", b"", proof).unwrap();
        replay(&mut *verifier).is_ok() && verifier.check_eof().is_ok()
    }

    #[test]
    fn a_record_lists_every_draw_with_its_work_step_and_events() {
        let (proof, proved) = observe(prove);
        let (accepted, record) = observe(|| verify(&proof));
        assert!(accepted);
        let found = draws(&record).unwrap();
        assert_eq!(found.len(), 3);
        let site = [7, 0, 0, 3, 0, 0, 0, 0];
        assert_eq!((found[0].site, found[0].kind), (Some(site), Some(1)));
        assert_eq!((found[1].site, found[1].kind), (Some(site), Some(1)));
        assert_eq!((found[2].site, found[2].kind), (None, None));
        assert!(found[0].work.is_some() && found[1].work.is_none() && found[2].work.is_some());
        assert_eq!(found[0].own, Some((b"statement".to_vec(), vec![1, 2, 3])));
        assert_eq!(found[1].own, None);
        assert_eq!(found[2].own, Some((b"own".to_vec(), vec![9])));
        let steps = work_steps(&record);
        assert_eq!(
            steps
                .iter()
                .map(|step| (step.1, step.2))
                .collect::<Vec<_>>(),
            [(3, true), (1, true)]
        );
        // The prover's nonces tile the proof: it holds nothing else.
        let ranges: Vec<_> = work_steps(&proved)
            .iter()
            .map(|step| step.3.unwrap())
            .collect();
        assert_eq!(ranges[0][0], 0);
        assert_eq!(ranges[0][1], ranges[1][0]);
        assert_eq!(ranges[1][1], proof.len());
        // Nothing is recorded outside an observed scope.
        assert!(recorder().is_none());
    }

    #[test]
    fn a_work_step_with_something_between_it_and_its_draw_is_an_error() {
        let ((), record) = observe(|| {
            let mut prover = new_prover_channel(b"census", b"").unwrap();
            prover.work(1).unwrap();
            absorb_event(&mut *prover, b"between", &[]).unwrap();
            prover.field_challenge::<Ext2>().unwrap();
        });
        assert!(draws(&record).is_err());
    }

    // An event that states a count, one work step, that many squeezes and
    // then another event: the count must be the number of squeezes, and a
    // step with no squeeze passes only under a stated count of zero.
    #[test]
    fn an_announced_count_is_the_number_of_squeezes_after_its_work_step() {
        let record = |count: u8, squeezes: usize| {
            let ((), record) = observe(|| {
                let mut prover = new_prover_channel(b"census", b"").unwrap();
                absorb_event(&mut *prover, b"count", &[count]).unwrap();
                prover.work(1).unwrap();
                for _ in 0..squeezes {
                    prover.field_challenge::<Ext2>().unwrap();
                }
                absorb_event(&mut *prover, b"next", &[]).unwrap();
            });
            record
        };
        let announced = |label: &[u8], payload: &[u8]| {
            if label != b"count".as_slice() {
                return None;
            }
            payload.first().map(|&count| usize::from(count))
        };
        assert!(draws(&record(0, 0)).is_err());
        assert_eq!(draws_announced(&record(0, 0), &announced), Ok(vec![]));
        let found = draws_announced(&record(2, 2), &announced).unwrap();
        assert_eq!(found.len(), 2);
        assert!(found[0].work.is_some() && found[1].work.is_none());
        assert_eq!(found[0].own, Some((b"count".to_vec(), vec![2])));
        assert_eq!(found[1].own, None);
        for (count, squeezes) in [(0, 1), (2, 1), (2, 3), (1, 0)] {
            assert!(
                draws_announced(&record(count, squeezes), &announced).is_err(),
                "count {count}, {squeezes} squeezes"
            );
        }
        // An event that states no count leaves the rule of `draws`.
        assert!(draws_announced(&record(0, 0), &|_, _| None).is_err());
        assert_eq!(
            draws_announced(&record(2, 2), &|_, _| None),
            draws(&record(2, 2))
        );
    }

    // An event that states a count must have its work step directly behind
    // it. Without the step the record is refused at every count, zero
    // included, whether squeezes, another event, a later work step or
    // nothing follows the event; the rule of `draws` admits each of these
    // records, since none has a work step that precedes no draw.
    #[test]
    fn an_announced_count_without_its_work_step_is_an_error() {
        let announced = |label: &[u8], payload: &[u8]| {
            if label != b"count".as_slice() {
                return None;
            }
            payload.first().map(|&count| usize::from(count))
        };
        // The event, then `squeezes` challenge messages with no work step.
        let unworked = |count: u8, squeezes: usize, last: bool| {
            let ((), record) = observe(|| {
                let mut prover = new_prover_channel(b"census", b"").unwrap();
                absorb_event(&mut *prover, b"count", &[count]).unwrap();
                for _ in 0..squeezes {
                    prover.field_challenge::<Ext2>().unwrap();
                }
                if !last {
                    absorb_event(&mut *prover, b"next", &[]).unwrap();
                }
            });
            record
        };
        for (count, squeezes) in [(0, 0), (1, 1), (2, 2), (18, 18), (2, 0)] {
            for last in [false, true] {
                let record = unworked(count, squeezes, last);
                assert!(draws(&record).is_ok(), "count {count}, {squeezes}");
                assert!(
                    draws_announced(&record, &announced).is_err(),
                    "count {count}, {squeezes} squeezes, last {last}"
                );
            }
        }
        // The step is there, but another event lies between it and the
        // event that announces the count.
        let ((), apart) = observe(|| {
            let mut prover = new_prover_channel(b"census", b"").unwrap();
            absorb_event(&mut *prover, b"count", &[1]).unwrap();
            absorb_event(&mut *prover, b"between", &[]).unwrap();
            prover.work(1).unwrap();
            prover.field_challenge::<Ext2>().unwrap();
        });
        assert_eq!(draws(&apart).map(|found| found.len()), Ok(1));
        assert!(draws_announced(&apart, &announced).is_err());
        // The same record with the step directly behind its event passes.
        let ((), worked) = observe(|| {
            let mut prover = new_prover_channel(b"census", b"").unwrap();
            absorb_event(&mut *prover, b"count", &[1]).unwrap();
            prover.work(1).unwrap();
            prover.field_challenge::<Ext2>().unwrap();
        });
        assert_eq!(
            draws_announced(&worked, &announced).map(|found| found.len()),
            Ok(1)
        );
    }

    #[test]
    fn nonce_bytes_round_trip_and_refuse_other_encodings() {
        for value in [0, 1, 127, 128, 255, 16_383, 16_384, u64::MAX] {
            assert_eq!(nonce_value(&nonce_bytes(value)), Ok(value));
        }
        assert_eq!(nonce_bytes(127), [0x7f]);
        assert_eq!(nonce_bytes(128), [0x80, 0x01]);
        for bytes in [&[][..], &[0x80], &[0x01, 0x01]] {
            assert!(nonce_value(bytes).is_err());
        }
    }

    #[test]
    fn less_work_is_refused_at_each_of_the_two_steps() {
        let component = Component {
            prove: &prove,
            verify: &verify,
        };
        // One address per class here, so the two refusals that depend on
        // the bytes are reported, not required.
        let worked = |draw: &Draw| draw.work.is_some();
        let shown = refuses_less_work(&component, &|draw| worked(draw) && draw.site.is_some(), 3);
        assert!(shown.fewer.is_none_or(|less| less == 1 || less == 2));
        let shown = refuses_less_work(&component, &|draw| worked(draw) && draw.site.is_none(), 1);
        assert_eq!(shown.fewer, shown.missing.then_some(1));
    }
}
