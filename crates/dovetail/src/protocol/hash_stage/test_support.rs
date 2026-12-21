use super::{AkitaError, Challenger, ChannelChallenger, Gf128};
use dovetail_keccak_gkr::Draw;
use dovetail_proof::transcript::BinaryChannel;
use dovetail_proof::{
    binary_to_prime_lift::{self, MESSAGE_BYTES},
    transcript::{invalidate, VerifierSession},
};
use dovetail_protocol::hash::channel::hash_work_class;

pub(in crate::protocol) struct CountedChallenger<'a, C: BinaryChannel + ?Sized> {
    inner: ChannelChallenger<'a, C>,
    worked_draws: usize,
}

impl<C: BinaryChannel + ?Sized> Challenger for CountedChallenger<'_, C> {
    fn observe_label(&mut self, label: &[u8]) {
        self.inner.observe_label(label);
    }

    fn observe(&mut self, value: Gf128) {
        self.inner.observe(value);
    }

    fn observe_slice(&mut self, values: &[Gf128]) {
        self.inner.observe_slice(values);
    }

    fn sample(&mut self) -> Gf128 {
        self.inner.sample()
    }

    fn sample_at(&mut self, draw: Draw) -> Gf128 {
        // Count accepted ordinals even if the subsequent work step fails.
        self.inner.draw(|| {
            self.worked_draws += 1;
            Some(hash_work_class(draw))
        })
    }
}

impl<'a, C: BinaryChannel + ?Sized> CountedChallenger<'a, C> {
    pub(super) fn new(inner: ChannelChallenger<'a, C>) -> Self {
        Self {
            inner,
            worked_draws: 0,
        }
    }

    pub(super) fn finish(self, completed: bool) -> Result<(), AkitaError> {
        self.inner.finish(completed)
    }

    pub(super) fn refusal_substage<T>(&self, result: &crate::hash::Result<T>) -> &'static str {
        match result {
            // Only LaneStart has worked before the first product check.
            Err(crate::hash::Error::Permutation) if self.worked_draws == 1 => "hash_first_product",
            Err(crate::hash::Error::SourceValueMismatch) => "hash_dense_terminal",
            _ => "hash_gkr_verify",
        }
    }
}

/// Test-only fault injection for hash/batching/bridge refusal tests.
#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(
    not(feature = "test-hooks"),
    expect(
        dead_code,
        reason = "only the cross-crate refusal suite constructs some variants"
    )
)]
pub(crate) enum HashFault {
    #[default]
    None,
    #[cfg(all(test, feature = "prover"))]
    /// Skip prover-side bridge parity self-check so a forged hash-source table reaches the verifier.
    SkipBridgeParityCheck,
    #[cfg(all(test, feature = "prover"))]
    /// Add 2 to limb 0 of the transmitted bridge polynomial (preserving parity image, changing polynomial).
    TamperBridgeLimb0,
    #[cfg(all(test, feature = "prover"))]
    /// Set limb 0 to a noncanonical value `>= p` with the same parity as the honest limb.
    NonCanonicalBridgeLimbSameParity,
    #[cfg(all(test, feature = "prover"))]
    /// Flip one bit of the binary batching round-0 message.
    CorruptBinBatchRound0,
    #[cfg(all(test, feature = "prover"))]
    /// Absorb a first bridge width that is one more than the shape's.
    OtherBridgeWidths,
}

pub(super) fn alter_batch_message(fault: HashFault, round: usize, msg: &mut [u8; 32]) {
    if round == 0 && matches!(fault, HashFault::CorruptBinBatchRound0) {
        msg[0] ^= 1;
    }
}

pub(super) fn encode_bridge(fault: HashFault, coeffs: &[u64]) -> Vec<u8> {
    let mut c = coeffs.to_vec();
    let p = dovetail_proof::field::MODULUS;
    if matches!(fault, HashFault::TamperBridgeLimb0) {
        c[0] = if c[0] + 2 < p { c[0] + 2 } else { c[0] - 2 };
    }
    let mut bytes = binary_to_prime_lift::encode(&c);
    if matches!(fault, HashFault::NonCanonicalBridgeLimbSameParity) {
        // The encoder requires canonical input. Change the wire before absorption.
        let mut bad = if c[0] & 1 == 1 { p } else { p + 1 };
        if bad - (p - 1) == c[0] {
            bad += 2;
        }
        bytes[..8].copy_from_slice(&bad.to_le_bytes());
    }
    bytes
}

pub(super) fn skip_bridge_parity(fault: HashFault) -> bool {
    matches!(
        fault,
        HashFault::SkipBridgeParityCheck | HashFault::NonCanonicalBridgeLimbSameParity
    )
}

/// Native-stream byte offsets of work nonces and bridge message inside `prove_hash_and_bridge_for`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HashWorkOffsets {
    pub first_gkr_work: usize,
    pub batch_round0_work: usize,
    pub bridge_msg: usize,
    pub xi_work: usize,
}

#[cfg(all(test, feature = "prover"))]
std::thread_local! {
    static SKIP_BRIDGE_PARITY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SKIP_BRIDGE_CANONICAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAST_HASH_SUBSTAGE: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
    static LAST_HASH_WORKED_DRAWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn record_worked_draws(worked_draws: usize) {
    LAST_HASH_WORKED_DRAWS.with(|slot| slot.set(worked_draws));
}

pub(super) fn set_hash_substage(substage: &'static str) {
    LAST_HASH_SUBSTAGE.with(|s| s.set(substage));
}

pub(crate) fn last_hash_substage() -> &'static str {
    LAST_HASH_SUBSTAGE.with(std::cell::Cell::get)
}

/// Walk the hash-stage span `(start, end)` inside `native_stream` and return the
/// exact byte offsets of the first GKR work nonce, binary batching round-0 work
/// nonce, bridge message, and `xi` work nonce, asserting exact alignment with `end`.
pub(crate) fn hash_work_offsets(
    native_stream: &[u8],
    log_bits: usize,
    start: usize,
    end: usize,
) -> HashWorkOffsets {
    let next_leb = |mut at: usize| {
        while native_stream[at] >= 128 {
            at += 1;
        }
        at + 1
    };
    let worked_hash_draws = LAST_HASH_WORKED_DRAWS.with(std::cell::Cell::get);
    assert!(worked_hash_draws > 0, "expected worked draws in hash stage");

    let first_gkr_work = start;
    let mut at = start;
    for _ in 0..worked_hash_draws {
        at = next_leb(at);
    }
    let batch_rounds = log_bits - super::SHARED_BIT_VARS;
    let batch_round0_work = at + 32;
    for _ in 0..batch_rounds {
        at = next_leb(at + 32);
    }
    // 16-byte claimed source evaluation `v_h`, then `MESSAGE_BYTES` bridge limbs, then `xi` nonce.
    let bridge_msg = at + 16;
    let xi_work = bridge_msg + MESSAGE_BYTES;
    assert_eq!(
        next_leb(xi_work),
        end,
        "hash_work_offsets must land exactly on end of hash stage"
    );
    HashWorkOffsets {
        first_gkr_work,
        batch_round0_work,
        bridge_msg,
        xi_work,
    }
}

pub(super) fn check_bridge_message(
    channel: &mut VerifierSession<'_>,
    bridge_bytes: &[u8; MESSAGE_BYTES],
    v_h: Gf128,
) -> Result<Option<binary_to_prime_lift::Coefficients>, AkitaError> {
    if SKIP_BRIDGE_PARITY.with(std::cell::Cell::get) {
        return Ok(None);
    }
    let mut mapped;
    let bytes = if SKIP_BRIDGE_CANONICAL.with(std::cell::Cell::get) {
        let p = dovetail_proof::field::MODULUS;
        mapped = *bridge_bytes;
        for chunk in mapped.as_chunks_mut::<8>().0 {
            let limb = u64::from_le_bytes(*chunk);
            if limb >= p {
                // Subtracting even `p - 1` maps `[p, u64::MAX]` below `p` with identical parity.
                chunk.copy_from_slice(&(limb - (p - 1)).to_le_bytes());
            }
        }
        &mapped
    } else {
        bridge_bytes
    };
    binary_to_prime_lift::check_message(bytes, v_h)
        .map(Some)
        .map_err(|err| {
            set_hash_substage(match err {
                binary_to_prime_lift::BridgeError::NonCanonical => "hash_bridge_noncanonical",
                binary_to_prime_lift::BridgeError::Parity => "hash_bridge_parity",
                _ => "hash_bridge_error",
            });
            invalidate(channel);
            AkitaError::InvalidProof
        })
}

/// Test-only verifier mutation: skip ONLY the canonical `< p` bound on binary-to-prime-lift
/// limbs while preserving the parity check against `v_h`.
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) fn with_skip_bridge_canonical<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            SKIP_BRIDGE_CANONICAL.with(|c| c.set(self.0));
        }
    }
    let prev = SKIP_BRIDGE_CANONICAL.with(|c| c.replace(true));
    let _guard = Reset(prev);
    f()
}

#[cfg(all(test, feature = "prover"))]
std::thread_local! {
    static LAST_HASH_STAGE_OFFSETS: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
}

/// Record the native-stream lengths immediately before and after
/// `prove_hash_and_bridge_for`: the work nonces of the hash relation, the
/// batching round messages, the claimed value of the hash source, the bridge
/// message and their work nonces lie between them.
#[cfg(all(test, feature = "prover"))]
pub(crate) fn record_hash_stage_offsets(base: usize, after: usize) {
    LAST_HASH_STAGE_OFFSETS.with(|slot| slot.set((base, after)));
}

/// Native-stream byte span of the most recent `prove_hash_and_bridge_for` on the
/// calling thread.
#[cfg(all(test, feature = "prover"))]
pub(crate) fn last_hash_stage_offsets() -> (usize, usize) {
    LAST_HASH_STAGE_OFFSETS.with(std::cell::Cell::get)
}

/// Test-only verifier mutation: skip only the binary-to-prime-lift image comparison
/// (`binary_to_prime_lift::check_message(&bridge_bytes, v_h)`) so committed hash-source
/// false-witness rows can prove downstream consumers (UseHint, sampler, bit test,
/// opening) observe the committed forged bits.
#[cfg(all(test, feature = "prover"))]
#[cfg_attr(
    not(feature = "prover"),
    allow(dead_code, reason = "used by the tests that run the prover")
)]
pub(crate) fn with_skip_bridge_parity<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            SKIP_BRIDGE_PARITY.with(|c| c.set(self.0));
        }
    }
    let prev = SKIP_BRIDGE_PARITY.with(|c| c.replace(true));
    let _guard = Reset(prev);
    f()
}

impl<C: BinaryChannel + ?Sized> CountedChallenger<'_, C> {
    pub(super) fn finish_prover(self, completed: bool) -> Result<(), AkitaError> {
        let worked_draws = self.worked_draws;
        self.finish(completed)?;
        record_worked_draws(worked_draws);
        Ok(())
    }
}
impl super::HashHooks for HashFault {
    fn batch_message(self, round: usize, msg: &mut [u8; 32]) {
        alter_batch_message(self, round, msg);
    }
    fn encode_bridge(self, coeffs: &[u64]) -> Vec<u8> {
        encode_bridge(self, coeffs)
    }
    fn widths(self, mut widths: [u8; 12]) -> [u8; 12] {
        if matches!(self, Self::OtherBridgeWidths) {
            widths[0] += 1;
        }
        widths
    }
    fn check_bridge(
        self,
        bytes: &[u8; MESSAGE_BYTES],
        value: super::Gf128,
    ) -> Result<(), AkitaError> {
        if skip_bridge_parity(self) {
            return Ok(());
        }
        crate::protocol::prover::NoHooks.check_bridge(bytes, value)
    }
}
