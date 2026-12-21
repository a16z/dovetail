use super::{equality_table, Ext6, DEGREE, Q};
#[cfg(feature = "prover")]
use super::{AkitaError, CLEAR_WORDS};
use dovetail_mldsa_arith::extension::ELEMENT_BYTES;
#[cfg(feature = "prover")]
use dovetail_proof::transcript::{exchange_bytes, ProverSession};

/// Test-only fault injections for native sum-check and clear-quotient refusal tests.
#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    not(feature = "prover"),
    allow(dead_code, reason = "used by the tests that run the prover")
)]
pub(crate) enum NativeFault {
    #[default]
    None,
    #[cfg(all(test, feature = "prover"))]
    /// Perturb wide-round sent evaluation `idx` (`0..WIDE_EVALS`) by `+1`.
    PerturbWideEval(usize),
    #[cfg(all(test, feature = "prover"))]
    /// Send coordinate `coordinate` of wide-round sent evaluation `idx` as its word plus `q`.
    NonCanonicalWideEvalWord { idx: usize, coordinate: usize },
    #[cfg(all(test, feature = "prover"))]
    /// Cheat in the wide round by sending evaluations of `g_top(X) + L_m(X)`,
    /// which takes value `1 != 0` at grid point `m` (non-vanishing on `D_M`).
    CheatNonVanishingGrid(usize),
    #[cfg(all(test, feature = "prover"))]
    /// Perturb the post-wide-round fold weight `L_m(r_top)` for residue class `m` by `+1`.
    WrongResidueClassWeight(usize),
    #[cfg(all(test, feature = "prover"))]
    /// Perturb `c0` of multilinear native sum-check round `round` (`1..`) by `+1`.
    PerturbRoundC0(usize),
    #[cfg(all(test, feature = "prover"))]
    /// Perturb terminal element `idx` (`0=Z, 1=Y, 2=C`) by `+1`.
    PerturbTerminal(usize),
    #[cfg(all(test, feature = "prover"))]
    /// Send coordinate `coordinate` of `c0` (`second == false`) or of `c2`
    /// (`second == true`) of multilinear round `round` (`1..`) as its word plus `q`.
    NonCanonicalRoundWord {
        round: usize,
        second: bool,
        coordinate: usize,
    },
    #[cfg(all(test, feature = "prover"))]
    /// Send coordinate `coordinate` of terminal element `idx` (`0=Z, 1=Y, 2=C`)
    /// as its word plus `q`.
    NonCanonicalTerminalWord { idx: usize, coordinate: usize },
    #[cfg(all(test, feature = "prover"))]
    /// Shift clear quotient `coordinate` by `delta` (`+1` or `-1`).
    PerturbClearQuotient { coordinate: usize, delta: i64 },
    #[cfg(all(test, feature = "prover"))]
    /// Shift `(Z, Y)` by a nonzero vector in the kernel of the terminal
    /// equation, so that the equation still holds and the target moves.
    ShiftTerminalInKernel,
    #[cfg(all(test, feature = "prover"))]
    /// Set clear quotient `0` to `quotient_bound(log_records) + 1`.
    ClearQuotientOverBound,
    #[cfg(all(test, feature = "prover"))]
    /// Send a negative `low` word in clear quotient `0`.
    NegativeClearLowWord,
    /// Allow a witness off the module congruence to complete proving.
    AllowUnsatisfied,
}

/// Target squeeze site for `NativeVerifyMutations::override_native_draw_block`.
#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(feature = "test-hooks"),
    expect(
        dead_code,
        reason = "only the cross-crate refusal suite constructs some variants"
    )
)]
pub(crate) enum NativeDrawTarget {
    /// Initial `draw_native_for` (`sample_elements`) block squeeze.
    Initial,
    /// Round-zero sampling of `r_top` after the wide work step.
    RoundZero,
    /// Terminal `(alpha, alpha')` `draw_pair_for` squeeze.
    Pair,
}

/// Test-only verifier check mutations for the mutation table.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each flag switches one independent check"
)]
pub(crate) struct NativeVerifyMutations {
    pub skip_native_terminal: bool,
    pub skip_clear_bound: bool,
    pub skip_clear_low_nonneg: bool,
    pub skip_canonical_check: bool,
    pub force_key_err: bool,
    /// Flip the low bit of byte `.1` of distinct key `.0` as the dot pass reads it.
    pub corrupt_verifier_key: Option<(usize, usize)>,
    /// Evaluate every key by the one-key path in place of the batched path.
    pub single_key_path: bool,
    /// Bypass the paired SHA3 expansion path and force the portable fallback.
    pub force_portable_expand: bool,
    /// Perturb the verifier's final-evaluation Lagrange weight `L_m(r_top)` for
    /// residue class `m` by `+1` inside `verify_native_terminal_with_keys_for`.
    pub perturb_residue_class_weight: Option<usize>,
    #[cfg(feature = "prover")]
    /// Fill the selected candidate block before sampling. For the verifier’s
    /// wide draw, probe rejection separately and keep the bound challenge intact.
    pub override_native_draw_block: Option<(NativeDrawTarget, u8)>,
}

#[cfg(test)]
std::thread_local! {
    static NATIVE_MUTATIONS: std::cell::Cell<NativeVerifyMutations> =
        const { std::cell::Cell::new(NativeVerifyMutations {
            skip_native_terminal: false,
            skip_clear_bound: false,
            skip_clear_low_nonneg: false,
            skip_canonical_check: false,
            force_key_err: false,
            corrupt_verifier_key: None,
            single_key_path: false,
            force_portable_expand: false,
            perturb_residue_class_weight: None,
            #[cfg(feature = "prover")]
            override_native_draw_block: None,
        }) };
}

#[cfg(test)]
pub(crate) fn snapshot_native_mutations() -> NativeVerifyMutations {
    NATIVE_MUTATIONS.with(std::cell::Cell::get)
}

#[cfg(feature = "prover")]
pub(super) fn alter_initial_block(block: &mut [u8]) {
    if let Some((NativeDrawTarget::Initial, fill)) =
        NATIVE_MUTATIONS.with(|c| c.get().override_native_draw_block)
    {
        block.fill(fill);
    }
}

#[cfg(feature = "prover")]
pub(super) fn alter_pair_block(stage: u32, block: &mut [u8]) {
    if stage == 2 {
        if let Some((NativeDrawTarget::Pair, fill)) =
            NATIVE_MUTATIONS.with(|c| c.get().override_native_draw_block)
        {
            block.fill(fill);
        }
    }
}

#[cfg(feature = "prover")]
pub(super) fn alter_prebound_block(stage: u32, round: u32, block: &mut [u8]) {
    if stage == 1 && round == 0 {
        if let Some((NativeDrawTarget::RoundZero, fill)) =
            NATIVE_MUTATIONS.with(|c| c.get().override_native_draw_block)
        {
            block.fill(fill);
        }
    }
}

/// Exercise the same sampler after the real squeeze without allowing a
/// synthetic challenge to enter the verifier's replay state.
#[cfg(feature = "prover")]
pub(super) fn check_round_zero_refusal() -> Result<(), AkitaError> {
    if let Some((NativeDrawTarget::RoundZero, fill)) =
        snapshot_native_mutations().override_native_draw_block
    {
        dovetail_verifier::native::sample_round(&[fill; super::SINGLE_ELEMENT_BYTES])?;
    }
    Ok(())
}

pub(super) fn decode_without_canonical_check(bytes: &[u8; ELEMENT_BYTES]) -> Option<Ext6> {
    if NATIVE_MUTATIONS.with(|c| c.get().skip_canonical_check) {
        let mut words = [0_u64; DEGREE];
        for (dst, chunk) in words.iter_mut().zip(bytes.as_chunks::<3>().0) {
            let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], 0]);
            *dst = u64::from(w % Q);
        }
        return Some(Ext6::reduced(words));
    }
    None
}

pub(super) fn skip_clear_low_nonneg() -> bool {
    NATIVE_MUTATIONS.with(|c| c.get().skip_clear_low_nonneg)
}

pub(super) fn skip_clear_bound() -> bool {
    NATIVE_MUTATIONS.with(|c| c.get().skip_clear_bound)
}

#[cfg(feature = "prover")]
pub(in crate::protocol) fn send_canonical(
    clear: super::ClearQuotients,
    channel: &mut ProverSession,
) -> Result<(), AkitaError> {
    super::send_clear_for::<crate::params::Selected>(clear, channel)
}

#[cfg(feature = "prover")]
pub(in crate::protocol) fn send_for<P: crate::params::ParamSet>(
    clear: super::ClearQuotients,
    channel: &mut ProverSession,
    negative_low_fault: bool,
) -> Result<(), AkitaError> {
    super::prover::send_words::<P>(channel, clear_words(clear.to_words()?, negative_low_fault))
}

#[cfg(feature = "prover")]
fn clear_words(mut words: [i32; CLEAR_WORDS], negative_low_fault: bool) -> [i32; CLEAR_WORDS] {
    if negative_low_fault {
        words[0] = (words[0] as u32 | (1_u32 << 31)) as i32;
    }
    words
}

impl NativeVerifyMutations {
    pub(super) fn weight_table(&self, r_tail: &[Ext6]) -> Option<Vec<Ext6>> {
        self.perturb_residue_class_weight
            .map(|_| equality_table(r_tail))
    }

    pub(super) fn perturb_scale(
        &self,
        sc: &mut Ext6,
        m: usize,
        q: usize,
        eq_rq: Ext6,
        eq_r_tail_mut: Option<&[Ext6]>,
    ) {
        if self.perturb_residue_class_weight == Some(m) {
            if let Some(eq_rt) = eq_r_tail_mut {
                *sc = *sc + eq_rq * eq_rt[q];
            }
        }
    }

    pub(super) fn corrupted_key(&self, distinct: &[&[u8]]) -> Option<(usize, Vec<u8>)> {
        self.corrupt_verifier_key.and_then(|(index, byte)| {
            let mut copy = distinct.get(index)?.to_vec();
            copy[byte] ^= 0x01;
            Some((index, copy))
        })
    }
}

#[cfg(test)]
pub(crate) fn with_native_mutations<R>(m: NativeVerifyMutations, f: impl FnOnce() -> R) -> R {
    struct Reset(NativeVerifyMutations);
    impl Drop for Reset {
        fn drop(&mut self) {
            NATIVE_MUTATIONS.with(|c| c.set(self.0));
        }
    }
    let prev = NATIVE_MUTATIONS.with(|c| c.replace(m));
    let _guard = Reset(prev);
    f()
}

#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(in super::super) fn observed_pair_rounds() -> Vec<u32> {
    use super::{native_site, ProtocolSiteId};
    let mut rounds = Vec::new();
    for event in akita_transcript::thread_events() {
        let akita_transcript::TranscriptEvent::Context(context) = event;
        let site = ProtocolSiteId::from_bytes(context.site_id);
        if site == native_site(2, site.round) {
            rounds.push(site.round);
        }
    }
    rounds
}

/// Walk the Stage 4 native span `(start, v_start)` inside `native_stream` and
/// return `(wide_work_off, round1_work_off, triple_off)`, asserting exact
/// alignment with `v_start`.
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) fn native_work_offsets<P: crate::params::ParamSet>(
    native_stream: &[u8],
    records: usize,
    start: usize,
    v_start: usize,
) -> (usize, usize, usize) {
    let next_leb = |mut at: usize| {
        while native_stream[at] >= 128 {
            at += 1;
        }
        at + 1
    };
    use super::{WIDE_EVALS, WIDE_FOLD_LOG};
    let tail_vars = records.ilog2() as usize - WIDE_FOLD_LOG;
    let multilinear_rounds = tail_vars + P::CELL_VARIABLES;
    let wide_work = start + WIDE_EVALS * ELEMENT_BYTES;
    let mut at = next_leb(wide_work);
    let round1_work = at + 2 * ELEMENT_BYTES;
    for _ in 0..multilinear_rounds {
        at = next_leb(at + 2 * ELEMENT_BYTES);
    }
    let triple_off = at;
    assert_eq!(
        triple_off + 3 * ELEMENT_BYTES,
        v_start,
        "native_work_offsets must land exactly on V start"
    );
    (wide_work, round1_work, triple_off)
}

#[cfg(all(test, feature = "prover"))]
fn send_raw_ext6_bytes(
    channel: &mut ProverSession,
    mut bytes: [u8; ELEMENT_BYTES],
) -> Result<(), AkitaError> {
    exchange_bytes(channel, &mut bytes)
}

/// Send `value` with coordinate `coordinate` as its word plus `q`: a second
/// encoding of the same element, which a verifier refuses where it reads it.
#[cfg(all(test, feature = "prover"))]
pub(super) fn send_noncanonical_ext6(
    channel: &mut ProverSession,
    value: Ext6,
    coordinate: usize,
) -> Result<(), AkitaError> {
    let mut bytes = value.to_bytes();
    let word = value.words()[coordinate] + Q;
    bytes[3 * coordinate..3 * coordinate + 3].copy_from_slice(&word.to_le_bytes()[..3]);
    send_raw_ext6_bytes(channel, bytes)
}
