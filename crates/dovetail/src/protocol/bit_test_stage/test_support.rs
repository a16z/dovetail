use super::AkitaError;
#[cfg(feature = "prover")]
use super::{
    hooks::PROJECTION_SEED_MAX_CANDIDATES,
    verifier::{eval_residue_tie_weight, filler_weight},
    Ext2, Fp, ParamSet, Parameters, Zero, OUTPUTS,
};
#[cfg(feature = "prover")]
use crate::bit_table::{
    claims::{eq_at_index_lsb, eval_linear_weight_at_point_h_masked, split_binding_point},
    layout::{TableLayout, RECORD_WORDS},
};
#[cfg(feature = "prover")]
use dovetail_bit_test::{
    engine, field::from_i64, packed_bits::PackedBits, packed_projection::PackedProjection,
    projection::Forward,
};
#[cfg(feature = "prover")]
use dovetail_proof::transcript::ProverSession;
use dovetail_proof::{
    transcript::{VerifierSession, WorkChannel},
    work::WorkClass,
};
use dovetail_protocol::bit_test::bind_projection_seed;
#[cfg(feature = "prover")]
use dovetail_prover::bit_test::{ProjectionTrial, RoundInputs};
use dovetail_verifier::bit_test::{BitTest, Projection};
#[cfg(feature = "prover")]
use jolt_field::One;

#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(feature = "test-hooks"),
    expect(
        dead_code,
        reason = "only the cross-crate refusal suite constructs some variants"
    )
)]
pub(crate) enum BitTestVerifyMutation {
    None,
    /// Skip ONLY the terminal Booleanity sum-check comparison (`expected != running_claim`)
    /// so tests can confirm Akita PCS opening and every other check pass on a forged non-bit table.
    SkipTerminalEq,
    /// Skip ONLY the per-word and per-group projection norm caps so tests can confirm the
    /// norm caps are what refuse cap-overflowing outputs.
    DisableNormCaps,
    /// Skip ONLY the per-word cap `word_in_range`, leaving `engine::check_outputs` active.
    DisableWordCap,
}

#[cfg(test)]
std::thread_local! {
    #[cfg(all(test, feature = "prover"))]
    static LAST_SEED_OFFSET: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    #[cfg(all(test, feature = "prover"))]
    static LAST_BIT_TEST_OFFSETS: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) };
    static LAST_BIT_TEST_SUBSTAGE: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
    #[cfg(all(test, feature = "prover"))]
    static VERIFY_MUTATION: std::cell::Cell<BitTestVerifyMutation> =
        const { std::cell::Cell::new(BitTestVerifyMutation::None) };
}

#[cfg(test)]
pub(crate) fn last_bit_test_substage() -> &'static str {
    LAST_BIT_TEST_SUBSTAGE.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn clear_bit_test_substage() {
    LAST_BIT_TEST_SUBSTAGE.with(|s| s.set(""));
}

pub(super) fn set_bit_test_substage(substage: &'static str) {
    LAST_BIT_TEST_SUBSTAGE.with(|s| s.set(substage));
}

pub(super) fn draw_verify_seed<'a, P: super::ParamSet>(
    stage: BitTest<'a, P>,
    channel: &mut VerifierSession<'_>,
) -> Result<Projection<'a, P>, AkitaError> {
    let failed = |_: &AkitaError| set_bit_test_substage("verify_bit_test_seed_work");
    #[cfg(feature = "prover")]
    if let Some(bits) = PROJECTION_SEED_WORK_BITS.with(std::cell::Cell::get) {
        bind_projection_seed(channel)?;
        channel.work(bits)?;
        return stage.draw_after_work(channel).inspect_err(failed);
    }
    bind_projection_seed(channel).inspect_err(failed)?;
    channel
        .work(WorkClass::ProjectionSeed.bits())
        .inspect_err(failed)?;
    stage.draw_after_work(channel).inspect_err(failed)
}

#[cfg(feature = "prover")]
pub(super) fn skip_norm_caps() -> (bool, bool) {
    match VERIFY_MUTATION.with(std::cell::Cell::get) {
        BitTestVerifyMutation::DisableNormCaps => (true, true),
        BitTestVerifyMutation::DisableWordCap => (false, true),
        BitTestVerifyMutation::None | BitTestVerifyMutation::SkipTerminalEq => (false, false),
    }
}

#[cfg(feature = "prover")]
pub(super) fn skip_terminal_eq() -> bool {
    VERIFY_MUTATION.with(|m| m.get() == BitTestVerifyMutation::SkipTerminalEq)
}

#[cfg(all(test, feature = "prover"))]
#[cfg_attr(
    not(feature = "prover"),
    allow(dead_code, reason = "used by the tests that run the prover")
)]
pub(crate) fn with_bit_test_verify_mutation<R>(
    mutation: BitTestVerifyMutation,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset(BitTestVerifyMutation);
    impl Drop for Reset {
        fn drop(&mut self) {
            VERIFY_MUTATION.with(|m| m.set(self.0));
        }
    }
    let prev = VERIFY_MUTATION.with(|m| m.replace(mutation));
    let _guard = Reset(prev);
    f()
}

/// Walk the seed, two weights and round nonces in the emitted native stream.
/// All three work classes here use one or two canonical LEB128 bytes.
#[cfg(all(test, feature = "prover"))]
pub(crate) fn record_bit_test_offsets(base: usize, stream: &[u8], log_n: usize) {
    let after_nonce = |at: usize| at + 1 + usize::from(stream[at] >= 128);
    let proj_off = after_nonce(base);
    let round0_off = after_nonce(after_nonce(proj_off + OUTPUTS * 4));
    let mut term_off = round0_off;
    for _ in 0..log_n {
        term_off = after_nonce(term_off + 32);
    }
    assert_eq!(term_off + 32, stream.len());
    LAST_SEED_OFFSET.with(|slot| slot.set(base));
    LAST_BIT_TEST_OFFSETS.with(|slot| slot.set([proj_off, round0_off, term_off]));
}

/// Byte offsets of the bit test's three proof messages (projection output, first
/// sum-check round coefficient, terminal `(g_G, g_V)`) inside the native stream.
#[cfg(all(test, feature = "prover"))]
pub(crate) fn last_bit_test_offsets() -> [usize; 3] {
    LAST_BIT_TEST_OFFSETS.with(std::cell::Cell::get)
}

#[cfg(all(test, feature = "prover"))]
pub(crate) fn last_seed_offset() -> usize {
    LAST_SEED_OFFSET.with(std::cell::Cell::get)
}

#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(feature = "test-hooks"),
    expect(
        dead_code,
        reason = "only the cross-crate refusal suite constructs some variants"
    )
)]
pub(crate) enum ForcedRetryKind {
    GroupCap,
    WordCap,
    CenteredOverflow,
}

#[cfg(all(test, feature = "prover"))]
thread_local! {
    static TEST_FORCED_CAP_FAILURES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_FORCED_RETRY_KIND: std::cell::Cell<ForcedRetryKind> =
        const { std::cell::Cell::new(ForcedRetryKind::GroupCap) };
    static LAST_PROJECTION_RETRY_REASON: std::cell::Cell<&'static str> =
        const { std::cell::Cell::new("") };
    static LAST_PROJECTION_SEEDS: std::cell::Cell<Option<([u8; 32], [u8; 32])>> =
        const { std::cell::Cell::new(None) };
    static PROJECTION_SEED_WORK_BITS: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(all(test, feature = "prover"))]
pub(in super::super) fn with_forced_projection_failures<T>(
    count: usize,
    kind: ForcedRetryKind,
    run: impl FnOnce() -> T,
) -> T {
    struct Restore(usize, ForcedRetryKind);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_FORCED_CAP_FAILURES.with(|slot| slot.set(self.0));
            TEST_FORCED_RETRY_KIND.with(|slot| slot.set(self.1));
        }
    }
    let prev_count = TEST_FORCED_CAP_FAILURES.with(|slot| slot.replace(count));
    let prev_kind = TEST_FORCED_RETRY_KIND.with(|slot| slot.replace(kind));
    let _guard = Restore(prev_count, prev_kind);
    run()
}

#[cfg(all(test, feature = "prover"))]
pub(in super::super) fn with_forced_cap_failures<T>(count: usize, run: impl FnOnce() -> T) -> T {
    with_forced_projection_failures(count, ForcedRetryKind::GroupCap, run)
}

#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) fn last_projection_retry_reason() -> &'static str {
    LAST_PROJECTION_RETRY_REASON.with(std::cell::Cell::get)
}

#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) fn last_projection_seeds() -> Option<([u8; 32], [u8; 32])> {
    LAST_PROJECTION_SEEDS.with(std::cell::Cell::get)
}

#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) fn with_projection_seed_work_bits<R>(bits: Option<u32>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u32>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PROJECTION_SEED_WORK_BITS.with(|slot| slot.set(self.0));
        }
    }
    let prev = PROJECTION_SEED_WORK_BITS.with(|slot| slot.replace(bits));
    let _guard = Restore(prev);
    f()
}

/// Test-only fault injection for non-bit committed cell (H2) reaching the bit test.
#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NonBitCellShift {
    /// Cell index in `G` whose committed cell was overridden.
    pub cell_idx: usize,
    /// Logical bit delta `b' - b` (`+2` for committed `-2`, `-1` for committed `+1`, `0` for honest control).
    pub delta_b: i64,
}

/// Test-only cap overflow injection for projection norm-cap refusal tests.
#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug)]
pub(crate) enum CapOverflowMode {
    /// Set `output_words[0]` above `sqrt(C)` (fails `word_in_range`).
    PerWord,
    /// Set `output_words[0..40]` to `10_000_000` (each passes `word_in_range`, group sum exceeds `C`).
    PerGroup,
}

/// Test-only fault injection for non-bit committed cell (H2), cap overflow, or target perturbation.
#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BitTestFault {
    pub nonbit: Option<NonBitCellShift>,
    pub perturb_target_idx: Option<usize>,
    #[cfg(all(test, feature = "prover"))]
    pub cap_overflow: Option<CapOverflowMode>,
    pub allow_extra_live_slice: bool,
    pub other_header_row: bool,
    /// Pick a seed nonce in `256..512` that passes 2-bit (hence also 1-bit) work.
    pub seed_out_of_bound_work_passing: bool,
}

#[cfg(feature = "prover")]
pub(super) fn begin_projection_retries() -> (usize, ForcedRetryKind) {
    let forced_failures = TEST_FORCED_CAP_FAILURES.with(std::cell::Cell::get);
    let forced_kind = TEST_FORCED_RETRY_KIND.with(std::cell::Cell::get);
    LAST_PROJECTION_RETRY_REASON.with(|s| s.set(""));
    LAST_PROJECTION_SEEDS.with(|s| s.set(None));
    (forced_failures, forced_kind)
}

#[cfg(feature = "prover")]
pub(super) fn set_retry_reason(reason: &'static str) {
    LAST_PROJECTION_RETRY_REASON.with(|s| s.set(reason));
}

#[cfg(feature = "prover")]
pub(super) fn record_projection_seeds(trial_seed: [u8; 32], live_seed: [u8; 32]) {
    LAST_PROJECTION_SEEDS.with(|s| s.set(Some((trial_seed, live_seed))));
}

#[cfg(feature = "prover")]
impl ForcedRetryKind {
    pub(super) fn force_retry(
        self,
        forced_failures: &mut usize,
        params: &Parameters,
        outputs_for_wire: &mut [Fp],
    ) {
        if *forced_failures > 0 {
            *forced_failures -= 1;
            match self {
                Self::GroupCap => {
                    // Each word passes. Exercise the production group retry.
                    let w = i64::try_from((params.cap / 40).isqrt() + 1).unwrap();
                    outputs_for_wire[..40].fill(from_i64(w));
                }
                Self::WordCap => {
                    // Word fits in i32, fails word_in_range.
                    let w = i64::try_from(params.cap.isqrt() + 1).unwrap();
                    outputs_for_wire[0] = from_i64(w);
                }
                Self::CenteredOverflow => {
                    // Centered value exceeds i32::MAX, so output_word returns None.
                    outputs_for_wire[0] = from_i64(i64::from(i32::MAX) + 1);
                }
            }
        }
    }
}

#[cfg(feature = "prover")]
fn round_weight<P: ParamSet>(
    inputs: &RoundInputs<'_, P>,
    windows: &[(usize, usize)],
    point: &[Ext2],
    slice: &[Ext2],
    coeff: &[Ext2],
) -> Result<Ext2, AkitaError> {
    let layout = &P::LAYOUT;
    let weights = inputs.weights;
    let projection = engine::projection_weight(inputs.projection, point, &weights.lambda)
        .map_err(|_| AkitaError::InvalidProof)?;
    let linear = eval_linear_weight_at_point_h_masked(
        layout,
        inputs.log_records,
        inputs.points,
        &weights.beta,
        point,
    )
    .map_err(|_| AkitaError::InvalidProof)?;
    Ok(projection
        + linear
        + eval_residue_tie_weight(
            layout,
            inputs.log_records,
            inputs.eq_r_rec,
            &weights.beta_res,
            point,
        )
        + filler_weight(windows, slice, coeff))
}

#[cfg(feature = "prover")]
impl<P: ParamSet> super::BitHooks<P> for BitTestFault {
    type Retries = (usize, ForcedRetryKind, usize);
    type Wire = Vec<Fp>;
    fn begin_trials(self, channel: &mut ProverSession) -> (u32, u32, Self::Retries) {
        let (failures, kind) = begin_projection_retries();
        let (bits, max, skip) = self.seed_candidates(channel);
        (bits, max, (failures, kind, skip))
    }
    fn skip_trial(self, retries: &mut Self::Retries) -> bool {
        if retries.2 == 0 {
            return false;
        }
        retries.2 -= 1;
        true
    }
    fn prepare_outputs(
        self,
        retries: &mut Self::Retries,
        trial: &ProjectionTrial<'_>,
    ) -> Result<Vec<Fp>, AkitaError> {
        let mut outputs = self.wire_outputs(
            trial.projection,
            trial.forward,
            trial.expected_words,
            trial.params.log_n,
            trial.live_words,
        )?;
        retries
            .1
            .force_retry(&mut retries.0, trial.params, &mut outputs);
        Ok(outputs)
    }
    fn outputs<'a>(self, _: &'a Forward, wire: &'a Vec<Fp>) -> &'a [Fp] {
        wire
    }
    fn check_caps(self) -> bool {
        self.cap_overflow.is_none()
    }
    fn centered_overflow(self) -> Result<(), AkitaError> {
        if !<Self as super::BitHooks<P>>::check_caps(self) {
            return Err(AkitaError::InvalidProof);
        }
        set_retry_reason("centered_overflow");
        Ok(())
    }
    fn retry_reason(self, reason: &'static str) {
        set_retry_reason(reason);
    }
    fn record_seeds(self, trial: [u8; 32], live: [u8; 32]) {
        record_projection_seeds(trial, live);
    }

    fn live_words(self, layout: &TableLayout<P>, records: usize) -> usize {
        if self.allow_extra_live_slice {
            (layout.live_slices + 1) * records * RECORD_WORDS
        } else {
            layout.live_words(records)
        }
    }

    fn alter_header(self, header: &mut [u8]) {
        if self.other_header_row {
            let last = header.len() - 1;
            header[last] ^= 1;
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "an approximate value is enough here"
    )]
    fn overflow_caps(self, params: &Parameters, output_words: &mut [i32; OUTPUTS]) {
        if let Some(mode) = self.cap_overflow {
            let isqrt = |n: u128| -> u128 {
                let mut x = (n as f64).sqrt() as u128;
                while (x + 1).saturating_mul(x + 1) <= n {
                    x += 1;
                }
                while x.saturating_mul(x) > n {
                    x -= 1;
                }
                x
            };
            match mode {
                CapOverflowMode::PerWord => {
                    // Strictly exceeds sqrt(C) for every supported d_U (25..=32).
                    let w = (isqrt(params.cap) + 1) as i32;
                    output_words[0] = w;
                }
                CapOverflowMode::PerGroup => {
                    // Each word passes word_in_range (w^2 <= C), while 40 * w^2 > C for every d_U.
                    let w = (isqrt(params.cap / 40) + 1) as i32;
                    for slot in &mut output_words[..40] {
                        *slot = w;
                    }
                }
            }
        }
    }

    fn adjust_round(
        self,
        round: usize,
        binding_point: &[Ext2],
        inputs: &RoundInputs<'_, P>,
        windows: &[(usize, usize)],
        c0: &mut Ext2,
        c2: &mut Ext2,
    ) -> Result<(), AkitaError> {
        let log_n = inputs.log_n;
        let log_records = inputs.log_records;
        let layout = &P::LAYOUT;
        let linear_beta = &inputs.weights.beta;
        if round == 0 {
            if let Some(idx) = self.perturb_target_idx {
                *c0 += linear_beta.as_ref()[idx];
            }
        }
        if let Some(nb) = self.nonbit {
            if nb.delta_b != 0 {
                // Exact closed-form single-cell correction so every sum-check round
                // message (c0, c2) is genuinely consistent with b'(x) = b(x) + delta_b * 1_{x=idx}.
                let bit_pos = log_n - 1 - round;
                let idx = nb.cell_idx;
                let mut eq_prefix = Ext2::one();
                for (k, &r_k) in binding_point.iter().enumerate() {
                    let b_k = (idx >> (log_n - 1 - k)) & 1;
                    eq_prefix *= if b_k == 1 { r_k } else { Ext2::one() - r_k };
                }
                let alpha =
                    <Ext2 as jolt_field::ExtField<Fp>>::lift_base(from_i64(nb.delta_b)) * eq_prefix;
                let idx_bit = (idx >> bit_pos) & 1;

                let suffix_mask = (1_usize << bit_pos) - 1;
                let suffix = idx & suffix_mask;
                let mut rev_prefix = binding_point.to_vec();
                rev_prefix.reverse();
                let eq_u = crate::bit_table::claims::eq_table_lsb(&rev_prefix);
                let orig = inputs.bits.words();
                let mut b0 = Ext2::zero();
                let mut b1 = Ext2::zero();
                for (u, &wt) in eq_u.iter().enumerate() {
                    let c0_i = (u << (bit_pos + 1)) | suffix;
                    let c1_i = c0_i | (1_usize << bit_pos);
                    if ((orig[c0_i >> 6] >> (c0_i & 63)) & 1) != 0 {
                        b0 += wt;
                    }
                    if ((orig[c1_i >> 6] >> (c1_i & 63)) & 1) != 0 {
                        b1 += wt;
                    }
                }

                let mut pt0 = vec![Ext2::zero(); log_n];
                pt0[..round].copy_from_slice(binding_point);
                for (k, slot) in pt0.iter_mut().enumerate().skip(round + 1) {
                    let bp = log_n - 1 - k;
                    if ((idx >> bp) & 1) != 0 {
                        *slot = Ext2::one();
                    }
                }
                let mut pt1 = pt0.clone();
                pt1[round] = Ext2::one();

                let (slice, _, coeff) = split_binding_point(layout, log_records, &pt0);
                let w0 = round_weight(inputs, windows, &pt0, &slice, &coeff)?;
                let (slice, _, coeff) = split_binding_point(layout, log_records, &pt1);
                let w1 = round_weight(inputs, windows, &pt1, &slice, &coeff)?;

                let one = Ext2::one();
                let two = one + one;
                let inv2 =
                    <Fp as jolt_field::Field>::inverse(&<Fp as jolt_field::Ring>::from_u64(2))
                        .expect("2 invertible");
                let mut ds = [Ext2::zero(); 3];
                for (slot, x_i) in ds.iter_mut().zip(0_u64..3) {
                    let x = <Ext2 as jolt_field::ExtField<Fp>>::lift_base(
                        <Fp as jolt_field::Ring>::from_u64(x_i),
                    );
                    let bx = b0 + x * (b1 - b0);
                    let wx = w0 + x * (w1 - w0);
                    let dbx = if idx_bit == 0 {
                        alpha * (one - x)
                    } else {
                        alpha * x
                    };
                    *slot = dbx * dbx + dbx * (bx + bx - one + wx);
                }
                let dc0 = ds[0];
                let dc2 =
                    <Ext2 as jolt_field::ExtField<Fp>>::mul_base(ds[2] - ds[1] * two + ds[0], inv2);
                *c0 += dc0;
                *c2 += dc2;
            }
        }
        Ok(())
    }

    fn terminal_g(
        self,
        base_g: Ext2,
        log_n: usize,
        r_i: &[Ext2],
        r_t: &[Ext2],
        r_slice: &[Ext2],
    ) -> Ext2 {
        if let Some(nb) = self.nonbit {
            let mut full_pt = Vec::with_capacity(log_n);
            full_pt.extend_from_slice(r_i);
            full_pt.extend_from_slice(r_t);
            full_pt.extend_from_slice(r_slice);
            let eq_cell = eq_at_index_lsb(&full_pt, nb.cell_idx);
            base_g + <Ext2 as jolt_field::ExtField<Fp>>::lift_base(from_i64(nb.delta_b)) * eq_cell
        } else {
            base_g
        }
    }
}

#[cfg(feature = "prover")]
impl BitTestFault {
    pub(super) fn seed_candidates(self, channel: &mut ProverSession) -> (u32, u32, usize) {
        if self.seed_out_of_bound_work_passing {
            let mut below_256 = 0_usize;
            let _ = channel.try_work_candidates::<()>(2, PROJECTION_SEED_MAX_CANDIDATES, |_| {
                below_256 += 1;
                Ok(None)
            });
            (2_u32, 512_u32, below_256)
        } else {
            (
                WorkClass::ProjectionSeed.bits(),
                PROJECTION_SEED_MAX_CANDIDATES,
                0_usize,
            )
        }
    }

    pub(super) fn wire_outputs(
        self,
        projection: &PackedProjection,
        forward: &Forward,
        expected_words: usize,
        log_n: usize,
        live_words: usize,
    ) -> Result<Vec<Fp>, AkitaError> {
        let outputs_for_wire = if let Some(nb) = self.nonbit {
            let mut unit_words = vec![0_u64; expected_words];
            unit_words[nb.cell_idx / 64] = 1_u64 << (nb.cell_idx % 64);
            let unit_bits =
                PackedBits::from_words_zero_above(unit_words, 1_usize << log_n, live_words)
                    .map_err(|_| AkitaError::InvalidProof)?;
            let unit_fwd =
                engine::forward(projection, &unit_bits).map_err(|_| AkitaError::InvalidProof)?;
            if unit_fwd.outputs.len() != OUTPUTS {
                return Err(AkitaError::InvalidProof);
            }
            let scale = from_i64(nb.delta_b);
            forward
                .outputs
                .iter()
                .zip(&unit_fwd.outputs)
                .map(|(&y, &u)| y + scale * u)
                .collect()
        } else {
            forward.outputs.clone()
        };
        Ok(outputs_for_wire)
    }
}
