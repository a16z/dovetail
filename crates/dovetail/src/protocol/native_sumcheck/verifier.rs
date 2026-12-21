//! Unit-test replay and reference key operations. Production calls the fixed
//! verifier entries directly. Only the test driver snapshots mutations.

use super::{
    draw_native_for, draw_pair_for, AkitaError, ClearQuotients, Ext6, NativeRoundOutput, ParamSet,
    WIDE_EVALS,
};
use super::{snapshot_native_mutations, test_support, NativeVerifyMutations, WIDE_FOLD};
use core::ops::ControlFlow;
use dovetail_mldsa_arith::perkey::SharedVectors;
use dovetail_proof::transcript::{invalidate, VerifierSession};
use dovetail_tables::public::RecordKeys;
#[cfg(all(feature = "prover", feature = "parallel-verifier"))]
pub(super) use dovetail_verifier::native::VERIFIER_TASK_KEYS;
use dovetail_verifier::native::{
    admit_clear, decode_ext6, receive_clear_words, receive_ext6_bytes, BoundWide, KeyReduction,
    KeyTile, KeyWeights, NativeRounds, PublicKeyPass, VERIFIER_KEY_TILE,
};

fn receive_ext6(channel: &mut VerifierSession<'_>) -> Result<Ext6, AkitaError> {
    let bytes = receive_ext6_bytes(channel)?;
    if let Some(value) = test_support::decode_without_canonical_check(&bytes) {
        return Ok(value);
    }
    decode_ext6(channel, &bytes)
}

/// Verifier: receive the 6 clear quotients (48 bytes) and check `low >= 0`
/// and `|V_{2,t}| <= B_2(log_records)`.
pub(crate) fn receive_clear_for<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    log_records: u32,
) -> Result<ClearQuotients, AkitaError> {
    let mut words = receive_clear_words::<P>(channel, log_records)?;

    // The negative control ignores just the sign bit rejected by canonical decoding.
    if test_support::skip_clear_low_nonneg() {
        for pair in words.as_chunks_mut::<2>().0 {
            pair[0] &= i32::MAX;
        }
    }
    if test_support::skip_clear_bound() {
        return ClearQuotients::from_words(&words).inspect_err(|_| invalidate(channel));
    }
    admit_clear(channel, log_records, &words)
}

/// Exercise the same round states with controllable decoding and draws.
pub(crate) fn verify_native_rounds_for<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    records: usize,
) -> Result<NativeRoundOutput, AkitaError> {
    let _span = tracing::info_span!(target: super::TRACE_TARGET, "dovetail.stage4_module_congruence.sumcheck").entered();
    let draws = draw_native_for::<P, _>(records, channel)?;
    // Round 0: wide univariate round of degree 2M - 2, imposing zeros on D_M.
    let mut wide_evals = [Ext6::ZERO; WIDE_EVALS];
    for slot in &mut wide_evals {
        *slot = receive_ext6(channel)?;
    }
    let bound = BoundWide::bind(channel, draws, wide_evals)?;
    test_support::check_round_zero_refusal()?;
    let mut rounds = NativeRounds::<P>::wide(bound)?;
    let replay = loop {
        let c0 = receive_ext6(channel)?;
        let c2 = receive_ext6(channel)?;
        rounds = match rounds.quadratic(channel, c0, c2)? {
            ControlFlow::Break(replay) => break replay,
            ControlFlow::Continue(next) => next,
        };
    };

    let terminal = [
        receive_ext6(channel)?,
        receive_ext6(channel)?,
        receive_ext6(channel)?,
    ];
    let pair = draw_pair_for::<P, _>(channel)?;
    crate::protocol::note_transcript_event("verifier:native-pair");
    let diagnostics = super::RoundDiagnostics {
        transformed: Default::default(),
        coefficients: Vec::new(),
        tables: Default::default(),
        factors: [Ext6::ZERO; 3],
        off_grid: wide_evals,
    };
    Ok(replay.finish(terminal, pair, diagnostics))
}

pub(crate) fn verify_native_terminal_with_keys_for<P: ParamSet>(
    native: &NativeRoundOutput,
    keys: &RecordKeys<'_>,
) -> Result<(), bool> {
    verify_native_terminal_with_slices::<P>(native, keys.bytes(), keys.records())
}

pub(super) fn verify_native_terminal_with_slices<P: ParamSet>(
    native: &NativeRoundOutput,
    distinct: &[&[u8]],
    owners: &[usize],
) -> Result<(), bool> {
    let pass = KeyPass::<P>::new();
    let _span = pass.reduction.run(
        || pass.prepare(native, distinct, owners),
        TestVectors::evaluate,
    );
    pass.finish()
}

pub(super) use dovetail_verifier::native::prepared_key_vectors;

// Snapshot the caller's controls before the table job crosses threads.
pub(crate) struct KeyPass<'a, P: ParamSet> {
    marker: core::marker::PhantomData<fn() -> P>,
    mutations: NativeVerifyMutations,
    reduction: KeyReduction<'a, TestVectors<'a>>,
}

struct TestVectors<'a> {
    native: &'a NativeRoundOutput,
    low: Vec<Ext6>,
    shared: SharedVectors,
    mutations: NativeVerifyMutations,
    corrupted: Option<(usize, Vec<u8>)>,
}

impl<'a, P: ParamSet> KeyPass<'a, P> {
    pub(crate) fn new() -> Self {
        Self {
            marker: core::marker::PhantomData,
            mutations: snapshot_native_mutations(),
            reduction: KeyReduction::default(),
        }
    }

    pub(crate) fn cancel(&self) {
        self.reduction.cancel();
    }

    #[cfg(feature = "parallel-verifier")]
    pub(crate) fn spawn<'scope>(
        &'scope self,
        scope: &rayon::Scope<'scope>,
        parent: &tracing::Span,
        native: &'a NativeRoundOutput,
        keys: &'a RecordKeys<'_>,
    ) where
        'a: 'scope,
    {
        self.reduction.spawn(
            scope,
            parent,
            move || self.prepare(native, keys.bytes(), keys.records()),
            TestVectors::evaluate,
        );
    }

    pub(super) fn run_in_order(
        &self,
        native: &'a NativeRoundOutput,
        distinct: &'a [&'a [u8]],
        owners: &[usize],
    ) {
        self.reduction.run_in_order(
            || self.prepare(native, distinct, owners),
            TestVectors::evaluate,
        );
    }

    fn prepare(
        &self,
        native: &'a NativeRoundOutput,
        distinct: &'a [&'a [u8]],
        owners: &[usize],
    ) -> Result<(PublicKeyPass<'a>, TestVectors<'a>), bool> {
        let mutations = self.mutations;

        let weights = KeyWeights::new::<P, _>(native, owners)?;
        let eq_r_tail_mut = mutations.weight_table(&native.r_tail);
        let records = weights
            .records()
            .enumerate()
            .map(|(rec, (owner, mut scale))| {
                let q = rec / WIDE_FOLD;
                mutations.perturb_scale(
                    &mut scale,
                    rec % WIDE_FOLD,
                    q,
                    weights.eq_rho_tail()[q],
                    eq_r_tail_mut.as_deref(),
                );
                (owner, scale)
            });
        let keys = PublicKeyPass::new(distinct, records)?;
        let low = weights.into_low();
        let shared = prepared_key_vectors::<P>(&native.draws.lambda, &low)?;
        let corrupted = mutations.corrupted_key(distinct);
        Ok((
            keys,
            TestVectors {
                native,
                low,
                shared,
                mutations,
                corrupted,
            },
        ))
    }

    pub(crate) fn finish(&self) -> Result<(), bool> {
        let (keys, vectors, sums) = self.reduction.joined()?;
        let result = keys.verify_terminal(vectors.native, &vectors.low, sums);
        if self.mutations.skip_native_terminal {
            return Ok(());
        }
        result
    }
}

impl TestVectors<'_> {
    fn evaluate(&self, index: usize, tile: &KeyTile<'_>) -> Result<[Ext6; 2], bool> {
        let mut dots = [[Ext6::ZERO; 2]; VERIFIER_KEY_TILE];
        self.eval_test_tile(index, tile, &mut dots)?;
        Ok(tile.fold(&dots))
    }

    fn eval_test_tile(
        &self,
        tile_idx: usize,
        tile: &KeyTile<'_>,
        dots: &mut [[Ext6; 2]; VERIFIER_KEY_TILE],
    ) -> Result<(), bool> {
        if self.mutations.force_key_err {
            return Err(true);
        }
        if self.corrupted.is_none()
            && !self.mutations.force_portable_expand
            && !self.mutations.single_key_path
        {
            return tile.evaluate(&self.shared, dots);
        }
        let keys = tile.keys();
        let dots = &mut dots[..keys.len()];
        let mut patched = [&[][..]; VERIFIER_KEY_TILE];
        let mut pks = keys;
        if let Some((index, copy)) = &self.corrupted {
            if let Some(local) = index.checked_sub(tile_idx * VERIFIER_KEY_TILE) {
                if local < keys.len() {
                    patched[..keys.len()].copy_from_slice(keys);
                    patched[local] = copy.as_slice();
                    pks = &patched[..keys.len()];
                }
            }
        }
        let portable = self.mutations.force_portable_expand;
        if self.mutations.single_key_path {
            for (&bytes, dot) in pks.iter().zip(dots) {
                if portable {
                    self.shared
                        .eval_keys_batch_portable(&[bytes], std::slice::from_mut(dot))
                        .map_err(|_| true)?;
                } else {
                    *dot = self.shared.eval_key(bytes).map_err(|_| true)?;
                }
            }
            Ok(())
        } else if portable {
            self.shared
                .eval_keys_batch_portable(pks, dots)
                .map_err(|_| true)
        } else {
            self.shared.eval_keys_batch(pks, dots).map_err(|_| true)
        }
    }
}
