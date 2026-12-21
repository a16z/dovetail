//! Field messages and challenges use the caller's transcript implementation.
use crate::{
    primitives::{field::F, multilinear::poly_eval},
    VerifierError,
};
/// The transcript operations required by the reduction.
/// `sample` must be uniform and unpredictable given all prior observations,
/// and must depend on all of them. Observations must use injective encodings
/// with domain separation between labels, field elements, and sampling.
/// Callers bind commitments before deriving the instance point. Any Fiat–Shamir
/// proof-of-work grinding is performed by this implementation before challenges.
pub trait Challenger {
    /// Observe a length-framed domain label.
    fn observe_label(&mut self, label: &[u8]);
    /// Observe a canonically encoded field element.
    fn observe(&mut self, x: F);
    /// Observe field elements in order. The transcript absorbs what one
    /// [`Challenger::observe`] of each element absorbs, in the same order; an
    /// implementation may change only how those bytes reach it.
    fn observe_slice(&mut self, values: &[F]) {
        for &value in values {
            self.observe(value);
        }
    }
    /// Sample a fresh field element conditioned on the complete transcript.
    fn sample(&mut self) -> F;
    /// Sample the challenge of a site of class `draw`. A transcript whose
    /// schedule assigns work to the class runs that work step first, then
    /// samples. There is no default: every implementation states what it
    /// does with the class, and a wrapper forwards it.
    fn sample_at(&mut self, draw: Draw) -> F;
}
/// The site classes of the reduction's challenges that a caller's schedule
/// may protect with a work step. Every other challenge is drawn with
/// [`Challenger::sample`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draw {
    /// A layer's product point.
    ProductPoint,
    /// An equality or local round of a layer.
    LayerRound,
    /// The challenge that batches a layer's three values.
    LayerBatch,
    /// An instance round of a closing.
    SlotRound,
    /// A round of a query reduction run on this challenger by the caller.
    ReductionRound,
    /// The first lane coordinate of the start point of the chain reduction,
    /// drawn after the piece coordinates.
    LaneStart,
}
/// Which coefficient is recovered from the current sumcheck claim.
#[derive(Clone, Copy)]
pub(crate) enum RoundForm {
    /// The unfactored polynomial; recover its linear coefficient.
    Plain,
    /// Factor out equality at this incoming coordinate; recover the constant.
    Equality(F),
}
#[cfg(feature = "prover")]
pub(crate) struct ProverState<'a> {
    pub ch: &'a mut dyn Challenger,
    pub messages: Vec<F>,
}
#[cfg(feature = "prover")]
impl<'a> ProverState<'a> {
    pub fn new(ch: &'a mut dyn Challenger) -> Self {
        Self {
            ch,
            messages: Vec::new(),
        }
    }
    pub fn sample(&mut self) -> F {
        self.ch.sample()
    }
    pub fn sample_at(&mut self, draw: Draw) -> F {
        self.ch.sample_at(draw)
    }
    pub fn sample_vec(&mut self, n: usize) -> Vec<F> {
        (0..n).map(|_| self.sample()).collect()
    }
    /// The `n` lane coordinates of the start point: the first with the
    /// class [`Draw::LaneStart`], the others plain.
    pub fn lane_point(&mut self, n: usize) -> Vec<F> {
        (0..n)
            .map(|index| match index {
                0 => self.sample_at(Draw::LaneStart),
                _ => self.sample(),
            })
            .collect()
    }
    pub fn add_scalar(&mut self, x: F) {
        self.ch.observe(x);
        self.messages.push(x);
    }
    pub fn add_scalars(&mut self, x: &[F]) {
        for &x in x {
            self.add_scalar(x);
        }
    }
    pub fn add_round_poly(&mut self, cs: &[F], form: RoundForm) {
        let skip = match form {
            RoundForm::Plain => 1,
            RoundForm::Equality(_) => 0,
        };
        for (i, &c) in cs.iter().enumerate() {
            if i != skip {
                self.add_scalar(c);
            }
        }
    }
}
pub fn require(ok: bool, e: VerifierError) -> Result<(), VerifierError> {
    if ok {
        Ok(())
    } else {
        Err(e)
    }
}
pub(crate) struct Transcript<'a> {
    pub(crate) ch: &'a mut dyn Challenger,
    messages: &'a [F],
    at: usize,
}
impl<'a> Transcript<'a> {
    pub fn new(ch: &'a mut dyn Challenger, messages: &'a [F]) -> Self {
        Self {
            ch,
            messages,
            at: 0,
        }
    }
    pub fn sample(&mut self) -> F {
        self.ch.sample()
    }
    pub fn sample_at(&mut self, draw: Draw) -> F {
        self.ch.sample_at(draw)
    }
    pub fn samples(&mut self, n: usize) -> Vec<F> {
        (0..n).map(|_| self.sample()).collect()
    }
    /// The `n` lane coordinates of the start point: the first with the
    /// class [`Draw::LaneStart`], the others plain.
    pub fn lane_point(&mut self, n: usize) -> Vec<F> {
        (0..n)
            .map(|index| match index {
                0 => self.sample_at(Draw::LaneStart),
                _ => self.sample(),
            })
            .collect()
    }
    pub fn next_scalar(&mut self) -> Result<F, VerifierError> {
        let x = *self.messages.get(self.at).ok_or(VerifierError::Truncated)?;
        self.at += 1;
        self.ch.observe(x);
        Ok(x)
    }
    pub fn next_scalars(&mut self, n: usize) -> Result<Vec<F>, VerifierError> {
        (0..n).map(|_| self.next_scalar()).collect()
    }
    pub fn finish(self) -> Result<(), VerifierError> {
        require(self.at == self.messages.len(), VerifierError::Trailing)
    }
    pub fn sumcheck_round_poly(
        &mut self,
        n: usize,
        claim: F,
        form: RoundForm,
    ) -> Result<Vec<F>, VerifierError> {
        if let RoundForm::Equality(r) = form {
            let tail = self.next_scalars(n - 1)?;
            Ok([vec![claim + r * F::sum(tail.iter().copied())], tail].concat())
        } else {
            let c = self.next_scalar()?;
            let tail = self.next_scalars(n - 2)?;
            Ok([vec![c, claim + F::sum(tail.iter().copied())], tail].concat())
        }
    }
}
#[allow(
    clippy::many_single_char_names,
    reason = "The scalar, point, and polynomial symbols follow the sumcheck recurrence."
)]
pub fn sumcheck(
    t: &mut Transcript,
    mut v: F,
    count: usize,
    forms: &[RoundForm],
    draw: Draw,
) -> Result<(Vec<F>, F), VerifierError> {
    let mut r = Vec::with_capacity(forms.len());
    for &e in forms {
        let p = t.sumcheck_round_poly(count, v, e)?;
        let x = t.sample_at(draw);
        r.push(x);
        v = poly_eval(&p, x);
    }
    Ok((r, v))
}

/// Deterministic Keccak-f1600 duplex for reduction tests only.
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) mod test_challenger {
    use super::{Challenger, F};
    use crate::keccak::keccak_f;

    /// Deterministic Keccak duplex for tests and benchmarks, not a production transcript.
    #[derive(Clone, Default)]
    pub struct TestChallenger {
        state: [u64; 25],
        position: usize,
    }

    impl TestChallenger {
        /// Start a deterministic transcript with a label.
        #[must_use]
        pub fn new(label: &[u8]) -> Self {
            let mut ch = Self::default();
            ch.observe_label(label);
            ch
        }

        fn absorb(&mut self, bytes: &[u8]) {
            for &byte in bytes {
                self.state[self.position / 8] ^= u64::from(byte) << (8 * (self.position % 8));
                self.position += 1;
                if self.position == 136 {
                    keccak_f(&mut self.state);
                    self.position = 0;
                }
            }
        }

        fn frame(&mut self, tag: u8, bytes: &[u8]) {
            self.absorb(&[tag]);
            self.absorb(&(bytes.len() as u64).to_le_bytes());
            self.absorb(bytes);
            self.state[self.position / 8] ^= 0x1f << (8 * (self.position % 8));
            self.state[16] ^= 0x80 << 56;
            keccak_f(&mut self.state);
            self.position = 0;
        }
    }

    impl Challenger for TestChallenger {
        fn observe_label(&mut self, label: &[u8]) {
            self.frame(1, label);
        }

        fn observe(&mut self, x: F) {
            self.frame(2, &x.to_le_bytes());
        }

        fn sample(&mut self) -> F {
            self.frame(3, &[]);
            F::new(self.state[0], self.state[1])
        }

        fn sample_at(&mut self, _: super::Draw) -> F {
            // This test duplex models no work: a classed draw is a plain one.
            self.sample()
        }
    }

    #[test]
    fn duplex_binds_labels_messages_and_sampling() {
        let mut a = TestChallenger::new(b"test");
        let mut b = TestChallenger::new(b"test");
        for _ in 0..4 {
            a.observe(F::ONE);
            b.observe(F::ONE);
            assert_eq!(a.sample(), b.sample());
        }
        b.observe(F::ZERO);
        assert_ne!(a.sample(), b.sample());
        assert_ne!(a.sample(), a.sample());

        let mut a = TestChallenger::new(&[0; 300]);
        let mut b = TestChallenger::new(&[0; 299]);
        b.observe_label(&[0]);
        assert_ne!(a.sample(), b.sample());
        assert_ne!(
            TestChallenger::new(b"a").sample(),
            TestChallenger::new(b"b").sample()
        );
    }
}
