#[cfg(feature = "prover")]
use super::native_sumcheck;

#[cfg(feature = "prover")]
pub(super) struct OwnedWitness {
    pub(super) z: Vec<i32>,
    pub(super) low: Vec<i32>,
    pub(super) sign: Vec<i8>,
    pub(super) step: Vec<i8>,
    pub(super) wrap: Vec<i8>,
    pub(super) high: Vec<i8>,
    pub(super) challenge: Vec<i8>,
}

#[cfg(feature = "prover")]
impl OwnedWitness {
    pub(super) fn as_ref(&self) -> native_sumcheck::NativeWitness<'_> {
        native_sumcheck::NativeWitness {
            z: &self.z,
            low: &self.low,
            sign: &self.sign,
            step: &self.step,
            wrap: &self.wrap,
            high: &self.high,
            challenge: &self.challenge,
        }
    }
}

#[cfg(test)]
std::thread_local! {
    static TRANSCRIPT_EVENTS: std::cell::RefCell<Vec<&'static str>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Append a named transcript event of the calling thread's prover or verifier
/// run, at the place where the event happens on the channel.
#[cfg(test)]
pub(crate) fn note_transcript_event(name: &'static str) {
    TRANSCRIPT_EVENTS.with(|events| events.borrow_mut().push(name));
}

/// Remove and return the transcript events noted on the calling thread.
#[cfg(feature = "prover")]
pub(crate) fn take_transcript_events() -> Vec<&'static str> {
    TRANSCRIPT_EVENTS.with(|events| std::mem::take(&mut *events.borrow_mut()))
}
