//! A deterministic challenge tape for tests.
//!
//! The tape ignores observations by construction. It exists to run two code paths at
//! identical challenges and is never a production transcript.

use dovetail_keccak_gkr::{Challenger, F};

/// A challenge tape: a reproducible sequence that does not depend on anything
/// observed. Two implementations fed the same seed see the same challenges.
///
/// Never a production transcript: it binds nothing.
#[derive(Clone, Debug)]
pub struct TapeChallenger {
    seed: u64,
    position: u64,
}

impl TapeChallenger {
    /// Start a tape.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self { seed, position: 0 }
    }

    /// The `index`-th 64-bit word of the tape for `seed`: `SplitMix64` of
    /// `seed + index * golden`, which any implementation can reproduce.
    #[must_use]
    pub fn word(seed: u64, index: u64) -> u64 {
        let mut z = seed
            .wrapping_add(index.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

impl Challenger for TapeChallenger {
    fn observe_label(&mut self, _label: &[u8]) {}
    fn observe(&mut self, _x: F) {}
    fn sample(&mut self) -> F {
        let lo = Self::word(self.seed, self.position);
        let hi = Self::word(self.seed, self.position + 1);
        self.position += 2;
        F::new(lo, hi)
    }
    fn sample_at(&mut self, _: dovetail_keccak_gkr::Draw) -> F {
        // A tape binds nothing and models no work: a classed draw is the
        // next pair of tape words.
        self.sample()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tape_is_reproducible_and_ignores_observations() {
        let mut a = TapeChallenger::new(7);
        let mut b = TapeChallenger::new(7);
        b.observe_label(b"anything");
        b.observe(F::ONE);
        assert_eq!(a.sample(), b.sample());
        assert_eq!(a.sample(), b.sample());
        assert_ne!(
            TapeChallenger::new(8).sample(),
            TapeChallenger::new(7).sample()
        );
    }
}
