//! Complete SHAKE256 sponge traces for permutation proofs.
use crate::{Backend, BackendClosure};

const RATE: usize = crate::SHAKE256_RATE_BYTES;

/// Full FIPS 202 state in little-endian x + 5*y lane order.
pub type State = [u64; 25];

/// Which sponge operation requests a permutation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Permutation after absorbing a block.
    Absorb,
    /// Permutation for an additional output block.
    Squeeze,
}

/// One complete Keccak-f\[1600\] edge.
#[derive(Clone, PartialEq, Eq)]
pub struct Permutation {
    /// Sponge operation.
    pub phase: Phase,
    /// Absorb-block index for Absorb; output-block index for Squeeze.
    pub block: usize,
    /// State immediately before permutation.
    pub input: State,
    /// State immediately after permutation.
    pub output: State,
}

/// SHAKE256 output and complete permutation states.
#[derive(Clone)]
pub struct Shake256Trace {
    input_len: usize,
    permutations: Vec<Permutation>,
    output: Vec<u8>,
}

impl core::fmt::Debug for Shake256Trace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Shake256Trace")
            .field("input_len", &self.input_len)
            .field("output_len", &self.output.len())
            .field("permutations", &self.permutations.len())
            .finish_non_exhaustive()
    }
}

impl core::fmt::Debug for Permutation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Permutation")
            .field("phase", &self.phase)
            .field("block", &self.block)
            .finish_non_exhaustive()
    }
}

impl Shake256Trace {
    /// Trace a byte-oriented SHAKE256 call. Padding always absorbs one final
    /// block, including at an exact rate boundary. The first output block
    /// comes from that permutation; only subsequent output blocks permute.
    #[must_use]
    pub fn new(parts: &[&[u8]], output_len: usize) -> Self {
        let mut trace = Self {
            input_len: parts.iter().map(|p| p.len()).sum(),
            permutations: vec![],
            output: Vec::with_capacity(output_len),
        };
        let mut state = [0; 25];
        let mut position = 0;
        let mut block = 0;
        for &part in parts {
            let mut remaining = part;
            while !remaining.is_empty() {
                let take = remaining.len().min(RATE - position);
                crate::xor_rate_bytes_at(&mut state, position, &remaining[..take]);
                position += take;
                remaining = &remaining[take..];
                if position == RATE {
                    trace.permute(&mut state, Phase::Absorb, block);
                    block += 1;
                    position = 0;
                }
            }
        }
        crate::pad_absorbed(&mut state, position, crate::SHAKE_SUFFIX);
        trace.permute(&mut state, Phase::Absorb, block);
        while trace.output.len() < output_len {
            let count = (output_len - trace.output.len()).min(RATE);
            for i in 0..count {
                trace.output.push(state[i / 8].to_le_bytes()[i % 8]);
            }
            if trace.output.len() < output_len {
                let block = trace.output.len() / RATE;
                trace.permute(&mut state, Phase::Squeeze, block);
            }
        }
        trace
    }
    fn permute(&mut self, state: &mut State, phase: Phase, block: usize) {
        struct Permute<'a>(&'a mut State);
        impl BackendClosure for Permute<'_> {
            fn call_once<B: Backend>(self) {
                B::get_p1600::<24>()(self.0);
            }
        }
        let input = *state;
        crate::with_backend(Permute(state));
        self.permutations.push(Permutation {
            phase,
            block,
            input,
            output: *state,
        });
    }

    /// Total input bytes across all parts.
    #[must_use]
    pub fn input_len(&self) -> usize {
        self.input_len
    }

    /// Permutation edges in execution order.
    #[must_use]
    pub fn permutations(&self) -> &[Permutation] {
        &self.permutations
    }

    /// Requested XOF output bytes.
    #[must_use]
    pub fn output(&self) -> &[u8] {
        &self.output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha3_legacy::{
        digest::{ExtendableOutput, Update, XofReader},
        Shake256,
    };
    #[test]
    fn framing_and_squeezing_match_independent_shake() {
        for n in [0, 1, 135, 136, 137, 271, 272, 832, 1088] {
            let input = (0..n)
                .map(|i| u8::try_from((i * 37) % 256).unwrap())
                .collect::<Vec<_>>();
            for len in [0, 1, 32, 136, 137, 272, 273] {
                let trace = Shake256Trace::new(&[&input[..n / 2], &input[n / 2..]], len);
                let mut hash = Shake256::default();
                hash.update(&input);
                let mut expected = vec![0; len];
                hash.finalize_xof().read(&mut expected);
                assert_eq!(trace.output, expected, "input {n}, output {len}");
                assert_eq!(
                    trace.permutations.len(),
                    n / RATE + 1 + len.saturating_sub(1) / RATE
                );
                for pair in trace.permutations.windows(2) {
                    if pair[1].phase == Phase::Squeeze {
                        assert_eq!(pair[1].input, pair[0].output);
                    }
                }
            }
        }
    }
}
