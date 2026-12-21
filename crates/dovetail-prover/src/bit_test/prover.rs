use super::{
    eval_v_two_slices_logical, BitHooks, FillerProver, ProjectionTrial, ResidueTieProver,
    RoundInputs,
};
use crate::linear::{
    product_coefficients, product_coefficients_sparse, LinearProver, SliceSummaries,
};
use akita_error::AkitaError;
use dovetail_bit_test::{
    engine::{self, Parameters, OUTPUTS},
    field::centered,
    packed_bits::PackedBits,
    packed_projection::PackedProjection,
    projection::Forward,
};
use dovetail_mldsa_arith::extension::{Ext6, DEGREE};
use dovetail_proof::{
    field::{encode_ext2, Ext2, Fp},
    transcript::{
        absorb_event, bind_draw_list, challenge_extension_prebound, exchange_bytes, ProverSession,
        WorkChannel, DRAW_KIND_EXTENSION,
    },
    work::WorkClass,
};
use dovetail_protocol::bit_test::{
    bind_projection_seed, bit_test_header, bit_test_site, draw_batching_weights,
    draw_seed_after_work, filler_windows, projection_seed, word_in_range, BatchingWeights,
    BitTestOpenings,
};
use dovetail_protocol::claims::{eq_at_index_lsb, split_binding_point, LinearPoints};
use dovetail_types::bit_table::layout::RECORD_WORDS;
use dovetail_types::labels::{
    bit_test_header_label, bit_test_terminal_label, projection_output_label, projection_seed_label,
};
use dovetail_types::ParamSet;

fn draw_seed_trial(channel: &mut ProverSession) -> Result<[u8; 32], AkitaError> {
    let a = channel.trial_challenge_extension_prebound()?;
    let b = channel.trial_challenge_extension_prebound()?;
    Ok(projection_seed(a, b))
}

fn send_ext2(channel: &mut ProverSession, value: Ext2) -> Result<(), AkitaError> {
    let mut buf = encode_ext2(value);
    exchange_bytes(channel, &mut buf)
}

fn output_word(value: Fp) -> Option<i32> {
    i32::try_from(centered(value)).ok()
}

// The storage trace and retired witness cube belong only to the prover.
pub struct BitTestProverOutput {
    pub openings: BitTestOpenings,
    pub retired_cube: PackedBits,
    pub prefix_storage_kinds: Vec<&'static str>,
}

/// Prove the bit test and run the batched sum-check
/// on `words` (512 slices of 4N words, G followed by two V slices and zero padding).
///
/// Zero target bytes are emitted on the wire because all linear targets
/// come directly from upstream messages and the public bound `OMEGA`.
#[allow(
    clippy::too_many_arguments,
    reason = "keep the stage entry shared by the pipeline and facade replay tests source-compatible"
)]
pub fn prove_bit_test_for<P: ParamSet, const N: usize>(
    channel: &mut ProverSession,
    records: usize,
    words: Vec<u64>,
    points: &LinearPoints,
    targets: &P::Linear<Ext2>,
    eq_r_rec: &[Ext6],
    res_targets: &[Ext2; DEGREE],
    hooks: impl BitHooks<P>,
) -> Result<BitTestProverOutput, AkitaError> {
    let _span =
        tracing::info_span!(target: super::TRACE_TARGET, "dovetail.stage7_bit_test").entered();
    let layout = &P::LAYOUT;
    let (log_records, params) = table_parameters::<P>(records, eq_r_rec.len(), words.len())?;
    let log_n = params.log_n;
    let live_words = hooks.live_words(layout, records);

    let mut header = bit_test_header::<P>(records, &params);
    hooks.alter_header(&mut header);
    absorb_event(channel, bit_test_header_label(P::SET), &header)?;

    // 1. Contract all live slices against the 4 record groups (F8 weight masked to H slices).
    let summaries = {
        let _c = tracing::info_span!(target: super::TRACE_TARGET, "dovetail.stage7_bit_test.linear_claim_weights").entered();
        SliceSummaries::compute_h_masked(layout, records, &words, points)
            .map_err(|_| AkitaError::InvalidProof)?
    };

    // 2. Draw BitTest projection seed AFTER G, V, and all upstream claims are bound.
    //    Bind both seed site/kind labels once BEFORE snapshotting the pre-nonce prefix.
    absorb_event(channel, projection_seed_label(P::SET), &[])?;
    bind_projection_seed(channel)?;

    // 3. Forward projection and per-group centered squared norm check, retrying
    //    failed word or group caps on subsequent passing nonces up to 256 candidates.
    let bits = PackedBits::from_words_zero_above(words, 1_usize << log_n, live_words)
        .map_err(|_| AkitaError::InvalidProof)?;
    let check_caps = hooks.check_caps();
    let (seed_bits, seed_max_candidates, mut retries) = hooks.begin_trials(channel);
    let winner = channel.try_work_candidates(seed_bits, seed_max_candidates, |trial| {
        try_projection::<P, _>(trial, &params, &bits, check_caps, &mut retries, hooks)
    })?;
    let WinningProjection {
        seed,
        projection,
        forward,
        mut output_words,
        wire,
    } = winner;
    replay_seed::<P>(channel, seed, hooks)?;
    let outputs_for_wire = hooks.outputs(&forward, &wire);
    let prefix_storage_kinds: Vec<&'static str> = forward
        .prefixes
        .iter()
        .map(dovetail_bit_test::prefix::Prefix::storage_kind)
        .collect();
    hooks.overflow_caps(&params, &mut output_words);

    let weights = send_outputs_and_draw::<P>(channel, &output_words)?;
    let theta = combined_claim(outputs_for_wire, &weights, targets, res_targets)?;

    let inputs = RoundInputs {
        log_n,
        log_records,
        bits: &bits,
        projection: &projection,
        points,
        eq_r_rec,
        weights: &weights,
    };
    let mut provers = RoundProvers::<N>::new(records, &params, &inputs, &forward, summaries)?;
    let binding_point = provers.run_rounds(channel, theta, &inputs, hooks)?;
    let u_star = provers.engine.terminal().ok_or(AkitaError::InvalidProof)?;
    drop(provers.engine);
    drop(provers.linear);
    drop(provers.residue);

    let openings = terminal_openings(channel, records, &inputs, &binding_point, u_star, hooks)?;
    // The PCS reads its own committed sources. Its caller can free this
    // separate cube while proving the opening.
    Ok(BitTestProverOutput {
        openings,
        retired_cube: bits,
        prefix_storage_kinds,
    })
}

fn table_parameters<P: ParamSet>(
    records: usize,
    record_weights: usize,
    word_count: usize,
) -> Result<(usize, Parameters), AkitaError> {
    let layout = &P::LAYOUT;
    if !records.is_power_of_two() || record_weights != records {
        return Err(AkitaError::InvalidInput("bit test record shape".into()));
    }
    let log_records = records.ilog2() as usize;
    let log_n = layout.log_n(log_records);
    let params =
        Parameters::new(log_n).map_err(|_| AkitaError::InvalidSetup("bit_test size".into()))?;
    let expected_words = layout.total_words(records);
    if word_count != expected_words {
        return Err(AkitaError::InvalidInput(
            "table word length mismatch".into(),
        ));
    }
    Ok((log_records, params))
}

struct WinningProjection<W> {
    seed: [u8; 32],
    projection: PackedProjection,
    forward: Forward,
    output_words: [i32; OUTPUTS],
    wire: W,
}

fn replay_seed<P: ParamSet>(
    channel: &mut ProverSession,
    trial_seed: [u8; 32],
    hooks: impl BitHooks<P>,
) -> Result<(), AkitaError> {
    let live_seed = draw_seed_after_work(channel)?;
    hooks.record_seeds(trial_seed, live_seed);
    if live_seed != trial_seed {
        return Err(AkitaError::Internal(
            "live projection seed diverged from winning candidate".into(),
        ));
    }
    Ok(())
}

fn try_projection<P: ParamSet, H: BitHooks<P>>(
    trial: &mut ProverSession,
    params: &Parameters,
    bits: &PackedBits,
    check_caps: bool,
    retries: &mut H::Retries,
    hooks: H,
) -> Result<Option<WinningProjection<H::Wire>>, AkitaError> {
    if hooks.skip_trial(retries) {
        return Ok(None);
    }
    let seed = draw_seed_trial(trial)?;
    let projection_span =
        tracing::info_span!(target: super::TRACE_TARGET, "dovetail.stage7_bit_test.projection")
            .entered();
    let projection = engine::sample(params, seed).map_err(|_| AkitaError::InvalidProof)?;
    let forward = engine::forward(&projection, bits).map_err(|_| AkitaError::InvalidProof)?;
    drop(projection_span);
    if forward.outputs.len() != OUTPUTS {
        return Err(AkitaError::InvalidProof);
    }
    let wire = hooks.prepare_outputs(
        retries,
        &ProjectionTrial {
            params,
            projection: &projection,
            forward: &forward,
            expected_words: bits.words().len(),
            live_words: bits.live_words(),
        },
    )?;
    let outputs_for_wire = hooks.outputs(&forward, &wire);
    let mut output_words = [0_i32; OUTPUTS];
    for (slot, &val) in output_words.iter_mut().zip(outputs_for_wire.iter()) {
        let Some(w) = output_word(val) else {
            hooks.centered_overflow()?;
            return Ok(None);
        };
        if check_caps && !word_in_range(w, params.cap) {
            hooks.retry_reason("word_cap");
            return Ok(None);
        }
        *slot = w;
    }
    if check_caps && engine::check_outputs(params, outputs_for_wire).is_err() {
        hooks.retry_reason("group_cap");
        return Ok(None);
    }
    Ok(Some(WinningProjection {
        seed,
        projection,
        forward,
        output_words,
        wire,
    }))
}

fn send_outputs_and_draw<P: ParamSet>(
    channel: &mut ProverSession,
    output_words: &[i32; OUTPUTS],
) -> Result<BatchingWeights<P>, AkitaError> {
    // 4. Send the 160 projection outputs (640 B).
    let _send_span = tracing::info_span!(target: super::TRACE_TARGET, "dovetail.stage7_bit_test.send_outputs_and_draw").entered();
    let mut y_bytes = [0_u8; OUTPUTS * 4];
    for (slot, &val) in y_bytes.as_chunks_mut::<4>().0.iter_mut().zip(output_words) {
        slot.copy_from_slice(&val.to_le_bytes());
    }
    absorb_event(channel, projection_output_label(P::SET), &[])?;
    exchange_bytes(channel, &mut y_bytes)?;

    // 5. Draw beta for F1..F8, beta_res for the six ties, then 160 lambdas.
    draw_batching_weights::<P>(channel, || {})
}

fn combined_claim<P: ParamSet>(
    outputs_for_wire: &[Fp],
    weights: &BatchingWeights<P>,
    targets: &P::Linear<Ext2>,
    res_targets: &[Ext2; DEGREE],
) -> Result<Ext2, AkitaError> {
    let BatchingWeights {
        beta,
        beta_res,
        lambda,
    } = weights;
    // Combined input claim Theta = sum beta_k * target_k + sum beta_res_t * res_target_t + <lambda, y>.
    let mut theta =
        engine::output_claim(outputs_for_wire, lambda).map_err(|_| AkitaError::InvalidProof)?;
    for (&b, &t) in beta.as_ref().iter().zip(targets.as_ref()) {
        theta += b * t;
    }
    for (&b, &t) in beta_res.iter().zip(res_targets) {
        theta += b * t;
    }

    Ok(theta)
}

struct RoundProvers<'a, const N: usize> {
    linear: LinearProver,
    engine: engine::Prover<'a>,
    residue: ResidueTieProver,
    filler: FillerProver<N>,
}

impl<'a, const N: usize> RoundProvers<'a, N> {
    fn new<P: ParamSet>(
        records: usize,
        params: &Parameters,
        inputs: &RoundInputs<'a, P>,
        forward: &'a Forward,
        summaries: SliceSummaries<P>,
    ) -> Result<Self, AkitaError> {
        let layout = &P::LAYOUT;
        let windows = &const { filler_windows::<P, N>() };
        let bits = inputs.bits;
        let weights = inputs.weights;
        // 6. Initialize BitTest engine prover, LinearProver, and ResidueTieProver.
        let startup = layout
            .slice_bits
            .min(9)
            .min(params.above_first_core())
            .min(inputs.log_n - 6);
        let setup_span = tracing::info_span!(
            target: super::TRACE_TARGET,
            "dovetail.stage7_bit_test.sumcheck_setup"
        )
        .entered();
        let filler = FillerProver::new(
            records,
            bits.words(),
            bits.live_words(),
            windows,
            P::CUBE_SLICES,
        );
        let residue = ResidueTieProver::new(
            layout,
            records,
            bits.words(),
            inputs.eq_r_rec,
            &weights.beta_res,
        );
        let engine =
            engine::Prover::new(bits, inputs.projection, forward, &weights.lambda, startup)
                .map_err(|_| AkitaError::InvalidProof)?;
        let linear = LinearProver::from_summaries(
            layout,
            inputs.log_records,
            summaries,
            inputs.points,
            &weights.beta,
        );
        drop(setup_span);

        Ok(Self {
            linear,
            engine,
            residue,
            filler,
        })
    }

    fn run_rounds<P: ParamSet>(
        &mut self,
        channel: &mut ProverSession,
        theta: Ext2,
        inputs: &RoundInputs<'_, P>,
        hooks: impl BitHooks<P>,
    ) -> Result<Vec<Ext2>, AkitaError> {
        let Self {
            engine,
            linear,
            residue,
            filler,
        } = self;
        let log_n = inputs.log_n;
        // 7. Run d_U degree-2 sum-check rounds (MSB-first: slice_8..0, t_{l-1}..0, i_7..0).
        let mut running_claim = theta;
        let mut binding_point = Vec::with_capacity(log_n);
        {
            let _r = tracing::info_span!(target: super::TRACE_TARGET, "dovetail.stage7_bit_test.sumcheck_rounds").entered();
            for round in 0..log_n {
                let (e_c0, e_c2) = engine
                    .coefficients()
                    .map_err(|_| AkitaError::InvalidProof)?;
                let (l_c0, l_c2) = linear
                    .coefficients(engine.dense())
                    .map_err(|_| AkitaError::InvalidProof)?;
                let (r_c0, r_c2) = residue.coefficients(
                    engine.dense(),
                    product_coefficients,
                    product_coefficients_sparse,
                )?;
                let (p_c0, p_c2) = filler.coefficients(
                    engine.dense(),
                    product_coefficients,
                    product_coefficients_sparse,
                )?;
                let mut c0 = e_c0 + l_c0 + r_c0 + p_c0;
                let mut c2 = e_c2 + l_c2 + r_c2 + p_c2;
                hooks.adjust_round(
                    round,
                    &binding_point,
                    inputs,
                    filler.windows,
                    &mut c0,
                    &mut c2,
                )?;
                let c1 = running_claim - c0 - c0 - c2;

                send_ext2(channel, c0)?;
                send_ext2(channel, c2)?;
                let site = bit_test_site(3, round as u32);
                bind_draw_list(channel, [(site, DRAW_KIND_EXTENSION)])?;
                channel.work(WorkClass::ArithmeticAndBitTestRound.bits())?;
                let r = challenge_extension_prebound(channel, site)?;
                running_claim = c0 + r * (c1 + r * c2);
                binding_point.push(r);

                engine.bind(r).map_err(|_| AkitaError::InvalidProof)?;
                linear
                    .bind(r, engine.dense())
                    .map_err(|_| AkitaError::InvalidProof)?;
                residue.bind(r, engine.dense())?;
                filler.bind(r, 1_usize << (log_n - round - 1));
            }
        }

        Ok(binding_point)
    }
}

fn terminal_openings<P: ParamSet>(
    channel: &mut ProverSession,
    records: usize,
    inputs: &RoundInputs<'_, P>,
    binding_point: &[Ext2],
    u_star: Ext2,
    hooks: impl BitHooks<P>,
) -> Result<BitTestOpenings, AkitaError> {
    let layout = &P::LAYOUT;
    let &RoundInputs {
        bits,
        log_n,
        log_records,
        ..
    } = inputs;
    // 8. Split u* = g_G + eq(r*_slice[1..], v_pair_index) * g_V for 2-slice V.
    let (r_slice, r_t, r_i) = split_binding_point(layout, log_records, binding_point);
    let slice_words = records * RECORD_WORDS;
    let v0_words = &bits.words()[layout.v_slice * slice_words..(layout.v_slice + 1) * slice_words];
    let v1_words =
        &bits.words()[layout.v_res_slice() * slice_words..(layout.v_res_slice() + 1) * slice_words];
    let g_v = eval_v_two_slices_logical(v0_words, v1_words, &r_i, &r_t, r_slice[0]);
    let eq_sv = eq_at_index_lsb(&r_slice[1..], layout.v_pair_index());
    let g_g = hooks.terminal_g(u_star - eq_sv * g_v, log_n, &r_i, &r_t, &r_slice);

    absorb_event(channel, bit_test_terminal_label(P::SET), &[])?;
    send_ext2(channel, g_g)?;
    send_ext2(channel, g_v)?;

    let mut g_point = Vec::with_capacity(log_n);
    g_point.extend_from_slice(&r_i);
    g_point.extend_from_slice(&r_t);
    g_point.extend_from_slice(&r_slice);
    let mut v_point = Vec::with_capacity(r_i.len() + r_t.len() + 1);
    v_point.extend_from_slice(&r_i);
    v_point.extend_from_slice(&r_t);
    v_point.push(r_slice[0]);

    Ok(BitTestOpenings {
        g_point,
        g_value: g_g,
        v_point,
        v_value: g_v,
    })
}
