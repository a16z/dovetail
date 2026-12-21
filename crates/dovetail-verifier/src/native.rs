//! Clear quotient admission and native sum-check terminal verification.

const TRACE_TARGET: &str = "dovetail::protocol::native_sumcheck";

macro_rules! pass_span {
    ($guard:ident, $suffix:literal) => {
        #[cfg(all(
            feature = "trace",
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        let $guard = dovetail_keccak::Sha3Token::detect().map(|_| {
            tracing::info_span!(target: crate::native::TRACE_TARGET, concat!("dovetail.verify.quotient_weights.", $suffix)).entered()
        });
    };
}

mod key_pass;
mod rounds;
mod schedule;
pub use key_pass::KeyWeights;
pub use rounds::{
    decode_ext6, receive_ext6_bytes, sample_round, verify_native_rounds_for, BoundWide,
    NativeRounds, NativeTerminal,
};
pub use schedule::{verify_native_terminal_with_keys_for, KeyPass, KeyReduction};

use akita_error::AkitaError;
use dovetail_mldsa::params::RING_DEGREE;
use dovetail_mldsa_arith::{
    extension::Ext6, perkey::SharedVectors, quotient_bridge::MAX_RECORD_VARIABLES,
};
use dovetail_proof::transcript::{absorb_event, exchange_bytes, invalidate, VerifierSession};
use dovetail_protocol::native::{ClearQuotients, NativeRoundOutput, CLEAR_WORDS};
use dovetail_types::{labels::clear_quotients_label, ParamSet};

/// Verifier: receive the 6 clear quotients (48 bytes) and check `low >= 0`
/// and `|V_{2,t}| <= B_2(log_records)`.
pub fn receive_clear_for<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    log_records: u32,
) -> Result<ClearQuotients, AkitaError> {
    let words = receive_clear_words::<P>(channel, log_records)?;
    admit_clear(channel, log_records, &words)
}

/// Check the record count before consuming the six low/high pairs.
/// The returned words still require canonical decoding and admission by [`admit_clear`].
pub fn receive_clear_words<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    log_records: u32,
) -> Result<[i32; CLEAR_WORDS], AkitaError> {
    if log_records > MAX_RECORD_VARIABLES {
        invalidate(channel);
        return Err(AkitaError::InvalidProof);
    }
    absorb_event(
        channel,
        clear_quotients_label(P::SET),
        &(CLEAR_WORDS as u32).to_le_bytes(),
    )?;
    let mut bytes = [0_u8; CLEAR_WORDS * 4];
    exchange_bytes(channel, &mut bytes)?;
    let mut words = [0_i32; CLEAR_WORDS];
    for (slot, chunk) in words.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *slot = i32::from_le_bytes(*chunk);
    }
    Ok(words)
}

/// Reject negative low words and quotients outside the record-dependent bound.
pub fn admit_clear(
    channel: &mut VerifierSession<'_>,
    log_records: u32,
    words: &[i32; CLEAR_WORDS],
) -> Result<ClearQuotients, AkitaError> {
    let parsed = ClearQuotients::from_words(words).inspect_err(|_| invalidate(channel))?;
    parsed
        .admit(log_records)
        .inspect_err(|_| invalidate(channel))?;
    Ok(parsed)
}

pub const VERIFIER_KEY_TILE: usize = 16;
/// Two tiles bound the work a worker takes on while waiting for another job.
pub const VERIFIER_TASK_KEYS: usize = 2 * VERIFIER_KEY_TILE;

/// Prepare the live columns of the padded low equality table.
pub fn prepared_key_vectors<P: ParamSet>(
    lambda: &[Ext6],
    low: &[Ext6],
) -> Result<SharedVectors, bool> {
    pass_span!(_span, "tables.shared_vectors");
    if lambda.len() != P::LIVE_ROW_CELLS {
        return Err(false);
    }
    let columns = low.get(..P::L * RING_DEGREE).ok_or(false)?;
    Ok(SharedVectors::new(P::SET, lambda, columns))
}

/// The pass retains every distinct key, including keys with zero total weight.
pub struct PublicKeyPass<'a> {
    distinct: &'a [&'a [u8]],
    scales: Vec<Ext6>,
    total_scale: Ext6,
}

impl<'a> PublicKeyPass<'a> {
    /// Accumulate (key index, scale) pairs in record order.
    pub fn new(
        distinct: &'a [&'a [u8]],
        records: impl Iterator<Item = (usize, Ext6)>,
    ) -> Result<Self, bool> {
        pass_span!(_span, "tables.scales");
        let mut scales = vec![Ext6::ZERO; distinct.len()];
        let mut total_scale = Ext6::ZERO;
        for (owner, sc) in records {
            total_scale = total_scale + sc;
            let slot = scales.get_mut(owner).ok_or(false)?;
            *slot = *slot + sc;
        }
        Ok(Self {
            distinct,
            scales,
            total_scale,
        })
    }

    #[must_use]
    fn tasks(&self) -> usize {
        self.distinct.len().div_ceil(VERIFIER_TASK_KEYS)
    }

    /// Yield absolute tile indices and batches in key order. An invalid task
    /// is a non-key refusal.
    fn tiles(
        &self,
        task: usize,
    ) -> Result<impl Iterator<Item = (usize, KeyTile<'_>)> + use<'_, 'a>, bool> {
        if task >= self.tasks() {
            return Err(false);
        }
        let start = task * VERIFIER_TASK_KEYS;
        let end = (start + VERIFIER_TASK_KEYS).min(self.distinct.len());
        let tiles = self.distinct[start..end]
            .chunks(VERIFIER_KEY_TILE)
            .zip(self.scales[start..end].chunks(VERIFIER_KEY_TILE))
            .map(|(keys, scales)| KeyTile { keys, scales });
        Ok((start / VERIFIER_KEY_TILE..).zip(tiles))
    }

    /// Check the replayed claim after all key tasks have succeeded.
    pub fn verify_terminal<D>(
        &self,
        native: &NativeRoundOutput<D>,
        low: &[Ext6],
        sums: [Ext6; 2],
    ) -> Result<(), bool> {
        pass_span!(_span, "terminal");
        if self.expected(native, low, sums) != native.last_claim {
            return Err(false);
        }
        Ok(())
    }

    /// Evaluate the right-hand side after all tasks have supplied their sums.
    #[must_use]
    fn expected<D>(
        &self,
        native: &NativeRoundOutput<D>,
        low: &[Ext6],
        [w_z, w_c]: [Ext6; 2],
    ) -> Ext6 {
        let mut lam_dot_low = Ext6::ZERO;
        for (&l, &lw) in native.draws.lambda.iter().zip(low) {
            lam_dot_low = lam_dot_low + l * lw;
        }
        let w_y = self.total_scale * lam_dot_low;
        let [z_val, y_val, c_val] = native.terminal;
        w_z * z_val - w_y * y_val - w_c * c_val
    }
}

/// A batch of public keys paired with their accumulated record scales.
pub struct KeyTile<'a> {
    keys: &'a [&'a [u8]],
    scales: &'a [Ext6],
}

impl KeyTile<'_> {
    #[must_use]
    pub fn keys(&self) -> &[&[u8]] {
        self.keys
    }

    /// Bounded expansion must succeed for every key before the scale fold.
    pub fn evaluate(
        &self,
        shared: &SharedVectors,
        dots: &mut [[Ext6; 2]; VERIFIER_KEY_TILE],
    ) -> Result<(), bool> {
        shared
            .eval_keys_batch(self.keys, &mut dots[..self.keys.len()])
            .map_err(|_| true)
    }

    /// Fold the live prefix of the tile buffer, including a short final tile.
    #[must_use]
    pub fn fold(&self, dots: &[[Ext6; 2]; VERIFIER_KEY_TILE]) -> [Ext6; 2] {
        pass_span!(_span, "scale_fold");
        let mut wz = Ext6::ZERO;
        let mut wc = Ext6::ZERO;
        for (&sc, &[dz, dc]) in self.scales.iter().zip(dots) {
            wz = wz + sc * dz;
            wc = wc + sc * dc;
        }
        [wz, wc]
    }
}
