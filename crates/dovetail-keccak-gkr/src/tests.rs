//! Kernel tests that need no reduction, and the test transcripts of the chain's tests.

use crate::power::PowerField;
use crate::primitives::test_rng::Rng;
use crate::transcript::test_challenger::TestChallenger;
use crate::{Challenger, Draw, F};

#[test]
fn carryless_multiply_matches_the_portable_product() {
    use crate::primitives::field::gf2_64::{mul_wide, portable};
    let mut rng = Rng::new(5);
    for (a, b) in [
        (0, 0),
        (u64::MAX, u64::MAX),
        (1 << 63, 1 << 63),
        (u64::MAX, 1),
    ]
    .into_iter()
    .chain((0..1000).map(|_| (rng.next_u64(), rng.next_u64())))
    {
        assert_eq!(mul_wide(a, b), portable(a, b), "{a:#x} * {b:#x}");
    }
}

#[test]
fn power_basis_preserves_field_arithmetic() {
    let mut rng = Rng::new(17);
    for _ in 0..5 {
        let s = rng.ext();
        let p = PowerField::new(s).unwrap();
        for _ in 0..100 {
            let a = rng.ext();
            let b = rng.ext();
            let ap = p.encode(a);
            let bp = p.encode(b);
            assert_eq!(p.to_field(&ap), a);
            assert_eq!(p.to_field(&p.mul(&ap, &bp)), a * b);
        }
    }
    assert!(PowerField::new(F::ONE).is_none());
}

// Replay fixes future challenges to isolate each algebraic check from Fiat–Shamir
// propagation. This deliberately noncryptographic challenger is only a test oracle.
pub(crate) struct Record {
    pub(crate) inner: TestChallenger,
    pub(crate) samples: Vec<F>,
}
impl Challenger for Record {
    fn observe_label(&mut self, label: &[u8]) {
        self.inner.observe_label(label);
    }
    fn observe(&mut self, x: F) {
        self.inner.observe(x);
    }
    fn sample(&mut self) -> F {
        let x = self.inner.sample();
        self.samples.push(x);
        x
    }
    fn sample_at(&mut self, draw: Draw) -> F {
        let x = self.inner.sample_at(draw);
        self.samples.push(x);
        x
    }
}
pub(crate) struct Replay(pub(crate) std::vec::IntoIter<F>);
impl Challenger for Replay {
    fn observe_label(&mut self, _: &[u8]) {}
    fn observe(&mut self, _: F) {}
    fn sample(&mut self) -> F {
        self.0.next().unwrap()
    }
    fn sample_at(&mut self, _: Draw) -> F {
        // A replayed tape models no work: a classed draw is the next value.
        self.sample()
    }
}

/// A transcript whose first draw is zero.
pub(crate) struct ZeroFirst {
    pub(crate) ch: TestChallenger,
    pub(crate) first: bool,
}
impl Challenger for ZeroFirst {
    fn observe_label(&mut self, x: &[u8]) {
        self.ch.observe_label(x);
    }
    fn observe(&mut self, x: F) {
        self.ch.observe(x);
    }
    fn sample(&mut self) -> F {
        let x = self.ch.sample();
        if std::mem::take(&mut self.first) {
            F::ZERO
        } else {
            x
        }
    }
    fn sample_at(&mut self, draw: Draw) -> F {
        let x = self.ch.sample_at(draw);
        if std::mem::take(&mut self.first) {
            F::ZERO
        } else {
            x
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TranscriptEvent {
    Label(Vec<u8>),
    Observe(F),
    Sample,
}
pub(crate) struct RecordingChallenger {
    pub(crate) inner: TestChallenger,
    pub(crate) events: Vec<TranscriptEvent>,
}
impl Challenger for RecordingChallenger {
    fn observe_label(&mut self, label: &[u8]) {
        self.events.push(TranscriptEvent::Label(label.to_vec()));
        self.inner.observe_label(label);
    }
    fn observe(&mut self, value: F) {
        self.events.push(TranscriptEvent::Observe(value));
        self.inner.observe(value);
    }
    fn sample(&mut self) -> F {
        self.events.push(TranscriptEvent::Sample);
        self.inner.sample()
    }
    fn sample_at(&mut self, draw: Draw) -> F {
        self.events.push(TranscriptEvent::Sample);
        self.inner.sample_at(draw)
    }
}
