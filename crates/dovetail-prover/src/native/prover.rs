use super::{
    bind_coefficients, hooks::Observer, transform_y, AkitaError, Columns, Ext6, NativeHooks,
    ParamSet, WideRound, ROUNDS_TARGET,
};
use dovetail_proof::{
    transcript::{
        absorb_event, bind_draw_list, challenge_block_prebound, exchange_bytes, ProverSession,
        WorkChannel, DRAW_KIND_BLOCK,
    },
    work::WorkClass,
};
use dovetail_protocol::native::{
    batched_target, draw_native_for, draw_pair_for, eval_wide_round, lagrange_grid, native_site,
    ClearQuotients, NativeDraws, NativeRoundOutput, CLEAR_WORDS, SINGLE_ELEMENT_BYTES,
    WIDE_FOLD_LOG,
};
use dovetail_types::labels::{clear_quotients_label, native_terminal_label};

pub fn send_ext6(channel: &mut ProverSession, value: Ext6) -> Result<(), AkitaError> {
    let mut bytes = value.to_bytes();
    exchange_bytes(channel, &mut bytes)
}

/// Send the six clear quotients (48 bytes) under `clear_quotients_label`.
pub fn send_clear_for<P: ParamSet>(
    clear: ClearQuotients,
    channel: &mut ProverSession,
) -> Result<(), AkitaError> {
    send_words::<P>(channel, clear.to_words()?)
}

pub fn send_words<P: ParamSet>(
    channel: &mut ProverSession,
    words: [i32; CLEAR_WORDS],
) -> Result<(), AkitaError> {
    absorb_event(
        channel,
        clear_quotients_label(P::SET),
        &(CLEAR_WORDS as u32).to_le_bytes(),
    )?;
    let mut bytes = [0_u8; CLEAR_WORDS * 4];
    for (dst, &w) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&words) {
        dst.copy_from_slice(&w.to_le_bytes());
    }
    exchange_bytes(channel, &mut bytes)
}

/// The array lengths must match `P::K` and `P::CELLS_PER_RECORD` respectively.
pub fn prove_native_sumcheck_for<P: ParamSet, const K: usize, const CELLS: usize>(
    channel: &mut ProverSession,
    packed_keys: Vec<u8>,
    record_keys: &[usize],
    witness: &Columns<'_>,
    hooks: impl NativeHooks,
) -> Result<NativeRoundOutput, AkitaError> {
    prove_observed::<P, K, CELLS, true, _>(channel, packed_keys, record_keys, witness, hooks, ())
}

pub fn prove_observed<
    P: ParamSet,
    const K: usize,
    const CELLS: usize,
    const DISPATCH: bool,
    O: Observer,
>(
    channel: &mut ProverSession,
    packed_keys: Vec<u8>,
    record_keys: &[usize],
    witness: &Columns<'_>,
    hooks: impl NativeHooks,
    observer: O,
) -> Result<NativeRoundOutput<O::Diagnostics>, AkitaError> {
    hooks.validate();
    let _span =
        tracing::info_span!(target: ROUNDS_TARGET, "dovetail.stage4_module_congruence.sumcheck")
            .entered();
    // The record writer produced both the packed keys and their indices.
    // Native verification already checked the responses and challenges.
    let draws =
        draw_native_for::<P, _>(record_keys.len(), channel, |block| O::initial_block(block))?;
    run_native_rounds::<P, K, CELLS, DISPATCH, O>(
        channel,
        record_keys,
        witness,
        draws,
        packed_keys,
        hooks,
        observer,
    )
}

fn round_challenge<O: Observer>(
    channel: &mut ProverSession,
    round: u32,
) -> Result<Ext6, AkitaError> {
    let site = native_site(1, round);
    bind_draw_list(channel, [(site, DRAW_KIND_BLOCK)])?;
    channel.work(WorkClass::NativeRound.bits())?;
    let mut block: [u8; SINGLE_ELEMENT_BYTES] = challenge_block_prebound(channel, site)?;
    O::prebound_block(1, round, &mut block);
    Ext6::sample(&block).ok_or(AkitaError::InvalidProof)
}

pub fn run_native_rounds<
    P: ParamSet,
    const K: usize,
    const CELLS: usize,
    const DISPATCH: bool,
    O: Observer,
>(
    channel: &mut ProverSession,
    record_keys: &[usize],
    witness: &Columns<'_>,
    draws: NativeDraws,
    packed_keys: Vec<u8>,
    hooks: impl NativeHooks,
    mut capture: O,
) -> Result<NativeRoundOutput<O::Diagnostics>, AkitaError> {
    let records = record_keys.len();
    let log_records = records.ilog2() as usize;
    let tail_vars = log_records - WIDE_FOLD_LOG;

    let wide =
        WideRound::<P, K, CELLS, DISPATCH>::prepare(record_keys, packed_keys, witness, &draws);
    let (z_hat, c_hat, l_rec) = wide.transforms();
    capture.transforms(P::K != P::L, z_hat, c_hat, l_rec);

    // Round 0 (wide univariate round over D_M): evaluate g_top(M..2M-2) in the
    // base field, send the M - 1 values, draw r_top, and fold directly M -> 1
    // into Q-record tables with fused first tail-round pair sums.
    let mut running_claim;
    let r_top;
    let w_top_used;
    let mut tail = {
        let _r =
            tracing::info_span!(target: ROUNDS_TARGET, "dovetail.stage4_module_congruence.rounds")
                .entered();
        let wide_evals = wide.evaluate();
        let wide_evals_wire = hooks.send_wide(channel, &wide_evals)?;
        let top = round_challenge::<O>(channel, 0)?;
        r_top = capture.top(top);
        running_claim = eval_wide_round(&wide_evals_wire, r_top);
        capture.off_grid(&wide_evals);
        w_top_used = hooks.top_weights(lagrange_grid(r_top));
        wide.fold(w_top_used)
    };
    let multilinear_rounds = tail_vars + P::CELL_VARIABLES;
    let mut challenges = Vec::with_capacity(multilinear_rounds);

    let mut send_round =
        |fixed: &O, c0: Ext6, c2: Ext6, challenges: &mut Vec<Ext6>| -> Result<Ext6, AkitaError> {
            let round = 1 + challenges.len();
            let c0_wire = hooks.send_round(channel, round, c0, c2)?;
            let r = round_challenge::<O>(channel, round as u32)?;
            let r = fixed.challenge(r, round);
            let c1 = running_claim - c0_wire - c0_wire - c2;
            running_claim = c0_wire + r * (c1 + r * c2);
            challenges.push(r);
            Ok(r)
        };

    tail.run(tail_vars, |c0, c2| {
        send_round(&capture, c0, c2, &mut challenges)
    })?;
    let r_tail = challenges.clone();
    let record_weights = hooks.record_weights(records, r_top, &r_tail, &w_top_used);

    let y_tbl = {
        let _y =
            tracing::info_span!(target: ROUNDS_TARGET, "dovetail.stage4_module_congruence.bind_y")
                .entered();
        let coeff_bound = bind_coefficients::<P, CELLS>(witness, &record_weights);
        capture.coefficients(&coeff_bound);
        transform_y::<P, CELLS>(&coeff_bound)
    };
    let mut cells = tail.into_cells::<P>(&draws.lambda, y_tbl);
    capture.tables(cells.tables());
    let (mut terminal, honest_eval) =
        cells.run::<P>(|c0, c2| send_round(&capture, c0, c2, &mut challenges))?;
    let [uz, wy_tbl, uc, ..] = cells.tables();
    let r_low = challenges[tail_vars..].to_vec();

    // Check satisfaction before sending the leaves.
    hooks.check_terminal(honest_eval, running_claim, &mut terminal, wy_tbl, uz)?;
    absorb_event(channel, native_terminal_label(P::SET), &[])?;
    hooks.send_terminal(channel, terminal)?;

    let pair = draw_pair_for::<P, _>(channel, |stage, block| O::pair_block(stage, block))?;
    O::pair_drawn();
    let pair = capture.pair(pair);
    let target = batched_target(terminal, pair);

    Ok(NativeRoundOutput {
        draws,
        r_top,
        r_tail,
        r_low,
        record_weights,
        terminal,
        pair,
        target,
        last_claim: running_claim,
        diagnostics: capture.finish([uz, wy_tbl, uc]),
    })
}
