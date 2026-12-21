//! Native transcript draws, round state and canonical clear-quotient representation.

mod wide;
pub use wide::{eval_wide_round, lagrange_grid, wide_record_weights};

use akita_error::AkitaError;
use akita_transcript::{ProofChannel, ProtocolSiteId};
use dovetail_mldsa_arith::{
    extension::{equality_table, Ext6, DEGREE},
    quotient_bridge::{quotient_bound, MAX_RECORD_VARIABLES},
    quotient_native::{draw_blocks, sample_elements},
    quotient_weights::SQUEEZE_BYTES,
};
use dovetail_proof::transcript::{absorb_event, challenge_block};
use dovetail_types::{
    labels::{native_draw_label, native_pair_label},
    ParamSet,
};

/// Compile-time width `M` of the wide univariate outer record fold.
pub const WIDE_FOLD: usize = 4;
/// Number of multilinear record variables replaced by the wide round (`k = log2(M)`).
pub const WIDE_FOLD_LOG: usize = WIDE_FOLD.ilog2() as usize;
/// Number of off-grid evaluations sent in the wide round (`M - 1`).
pub const WIDE_EVALS: usize = WIDE_FOLD - 1;

pub const SINGLE_ELEMENT_BYTES: usize = 96;
pub const CLEAR_WORDS: usize = 2 * DEGREE;
const LOW_BITS: u32 = 31;
const LOW_MASK: i64 = (1_i64 << LOW_BITS) - 1;

/// Native draws `(rho_tail, lambda)` over `E = F_{q^6}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeDraws {
    /// Tail record batching point `rho_tail` (length `log2(N) - WIDE_FOLD_LOG`, MSB-first).
    pub rho_tail: Vec<Ext6>,
    /// Functional `lambda[a * 256 + s]` with 256 slots per live row.
    pub lambda: Vec<Ext6>,
}

#[must_use]
pub fn native_site(stage: u32, round: u32) -> ProtocolSiteId {
    ProtocolSiteId {
        family: 0x434E_4154, // "CNAT"
        stage,
        round,
        ..ProtocolSiteId::default()
    }
}

/// Draw the tail coordinates followed by one element per live row and slot from
/// `draw_blocks` blocks of 768 bytes each, with no work step. Refuses
/// `records < WIDE_FOLD`, non-power-of-two `records`, or `log2(N) > MAX_RECORD_VARIABLES`.
pub fn draw_native_for<P: ParamSet, C: ProofChannel + ?Sized>(
    records: usize,
    channel: &mut C,
    mut on_block: impl FnMut(&mut [u8; SQUEEZE_BYTES]),
) -> Result<NativeDraws, AkitaError> {
    if records < WIDE_FOLD || !records.is_power_of_two() {
        return Err(AkitaError::InvalidProof);
    }
    let log_records = records.ilog2();
    if log_records > MAX_RECORD_VARIABLES {
        return Err(AkitaError::InvalidProof);
    }
    let tail_vars = log_records as usize - WIDE_FOLD_LOG;
    let count = tail_vars + P::LIVE_ROW_CELLS;
    let blocks = draw_blocks(count);
    let mut payload = Vec::with_capacity(20);
    payload.extend_from_slice(&(records as u64).to_le_bytes());
    payload.extend_from_slice(&(WIDE_FOLD as u32).to_le_bytes());
    payload.extend_from_slice(&(blocks as u32).to_le_bytes());
    payload.extend_from_slice(&(SQUEEZE_BYTES as u32).to_le_bytes());
    absorb_event(channel, native_draw_label(P::SET), &payload)?;

    let mut idx = 0_u32;
    let mut elements = sample_elements(count, |buf: &mut [u8; SQUEEZE_BYTES]| {
        *buf = challenge_block(channel, native_site(0, idx))?;
        on_block(buf);
        idx += 1;
        Ok::<(), AkitaError>(())
    })
    .map_err(|_| AkitaError::InvalidProof)?;

    let lambda = elements.split_off(tail_vars);
    Ok(NativeDraws {
        rho_tail: elements,
        lambda,
    })
}

/// Draw the pair `(alpha, alpha')` in `E^2` with no work step.
pub fn draw_pair_for<P: ParamSet, C: ProofChannel + ?Sized>(
    channel: &mut C,
    mut on_block: impl FnMut(u32, &mut [u8; SINGLE_ELEMENT_BYTES]),
) -> Result<[Ext6; 2], AkitaError> {
    absorb_event(channel, native_pair_label(P::SET), &[])?;
    let mut draw = |round| {
        let stage = 2;
        let mut block = challenge_block(channel, native_site(stage, round))?;
        on_block(stage, &mut block);
        Ext6::sample(&block).ok_or(AkitaError::InvalidProof)
    };
    Ok([draw(0)?, draw(1)?])
}

/// Output of the native sum-check rounds and pair draw, before the deferred
/// per-key verifier dot pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeRoundOutput<D = ()> {
    /// Drawn `(rho_tail, lambda)` over `E`.
    pub draws: NativeDraws,
    /// Wide-round challenge `r_top` in `E`.
    pub r_top: Ext6,
    /// Tail record challenges `r_tail` (length `log2(N) - WIDE_FOLD_LOG`, MSB-first).
    pub r_tail: Vec<Ext6>,
    /// Block and slot challenges in MSB-first order, one per padded cell variable.
    pub r_low: Vec<Ext6>,
    /// Per-record evaluation weights `w_rec[r] = L_{r mod M}(r_top) * eq(r_tail, floor(r / M))`.
    pub record_weights: Vec<Ext6>,
    /// Claimed terminal values `[Z, Y, C]` in `E`.
    pub terminal: [Ext6; 3],
    /// Pair `(alpha, alpha')` in `E^2`.
    pub pair: [Ext6; 2],
    /// Batched target `T = Z + alpha * Y + alpha' * C` in `E`.
    pub target: Ext6,
    /// Running claim after the wide, tail, block and slot rounds.
    pub last_claim: Ext6,
    /// The engine attaches intermediate tables only in its own unit tests.
    pub diagnostics: D,
}

/// Six clear quotients `V_{2, t}` of the second reduction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClearQuotients(pub [i64; DEGREE]);

impl<D> NativeRoundOutput<D> {
    /// Public first-reduction weights for the padded block cube.
    #[must_use]
    pub fn column_weights_for<P: ParamSet>(
        &self,
    ) -> dovetail_mldsa_arith::quotient_bridge::ColumnWeights {
        dovetail_mldsa_arith::quotient_bridge::ColumnWeights::for_params(
            P::SET.params(),
            &equality_table(&self.r_low),
            self.pair,
        )
    }
}

/// `T = Z + alpha * Y + alpha' * C`.
#[inline]
#[must_use]
pub fn batched_target(terminal: [Ext6; 3], pair: [Ext6; 2]) -> Ext6 {
    terminal[0] + pair[0] * terminal[1] + pair[1] * terminal[2]
}

impl ClearQuotients {
    /// Encode as 12 little-endian `i32` words (`low`, then `high`, per coordinate).
    pub fn to_words(self) -> Result<[i32; CLEAR_WORDS], AkitaError> {
        let mut words = [0_i32; CLEAR_WORDS];
        for (pair, &q_val) in words.as_chunks_mut::<2>().0.iter_mut().zip(&self.0) {
            pair[0] = (q_val & LOW_MASK) as i32;
            pair[1] = i32::try_from(q_val >> LOW_BITS).map_err(|_| AkitaError::InvalidProof)?;
        }
        Ok(words)
    }

    /// Decode from 12 `i32` words, refusing any negative `low` word.
    pub fn from_words(words: &[i32; CLEAR_WORDS]) -> Result<Self, AkitaError> {
        let mut out = [0_i64; DEGREE];
        for (slot, pair) in out.iter_mut().zip(words.as_chunks::<2>().0) {
            if pair[0] < 0 {
                return Err(AkitaError::InvalidProof);
            }
            *slot = (i64::from(pair[1]) << LOW_BITS) | (i64::from(pair[0]) & LOW_MASK);
        }
        Ok(Self(out))
    }

    /// Enforce `log_records <= MAX_RECORD_VARIABLES` and `|V_{2,t}| <= B_2(log_records)`.
    pub fn admit(&self, log_records: u32) -> Result<(), AkitaError> {
        if log_records > MAX_RECORD_VARIABLES {
            return Err(AkitaError::InvalidProof);
        }
        let bound = quotient_bound(log_records);
        if self.0.iter().any(|&v| v.unsigned_abs() > bound) {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
}
