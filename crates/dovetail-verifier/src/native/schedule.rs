//! Fixed key expansion and terminal equation for the verifier.

use super::{
    prepared_key_vectors, KeyTile, KeyWeights, PublicKeyPass, TRACE_TARGET, VERIFIER_KEY_TILE,
};
use dovetail_mldsa_arith::{extension::Ext6, perkey::SharedVectors};
use dovetail_protocol::native::NativeRoundOutput;
use dovetail_tables::public::RecordKeys;
use dovetail_types::ParamSet;
#[cfg(feature = "parallel-verifier")]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// Verifier: evaluate `W_z~(r)`, `W_y~(r)`, `W_c~(r)` in ONE fused dot pass
/// over the distinct public keys (enforcing canonical length and the bounded
/// `ExpandA` matrix budget on every distinct key, even when its record scale is
/// zero), then check `last_claim == W_z Z - W_y Y - W_c C`.
///
/// Returns `Err(true)` if any distinct key failed bounded expansion (mapped to
/// `Refusal::Key`), `Err(false)` if the native terminal equation failed.
pub fn verify_native_terminal_with_keys_for<P: ParamSet>(
    native: &NativeRoundOutput,
    keys: &RecordKeys<'_>,
) -> Result<(), bool> {
    let pass = KeyPass::<P>::new();
    let _span = pass.reduction.run(
        || prepare::<P>(native, keys.bytes(), keys.records()),
        evaluate,
    );
    pass.finish()
}

/// The verifier's per-key pass as a set of tasks of at most
/// [`super::VERIFIER_TASK_KEYS`] distinct keys each, and its terminal equation.
///
/// The pass reads the admitted keys and the output of the native sum-check
/// replay, and no channel: it absorbs nothing and draws nothing. On a pool of
/// several workers one job of the caller's scope builds the tables and every
/// task is a job of its own, so a thread that waits for other work of that
/// scope and takes a task is held for one task, and the thread that takes the
/// table job is held for the whole of it. On one worker, and in a build
/// without a pool, the tasks run in key order on the calling thread and
/// leave one sum.
///
/// The value of the pass is read by [`Self::finish`] once every job has
/// ended, from the partial sums that the tasks leave. A pass that was not
/// started, or that was cancelled at any time, does not accept.
pub struct KeyPass<'a, P: ParamSet> {
    marker: core::marker::PhantomData<fn() -> P>,
    reduction: KeyReduction<'a, Vectors<'a>>,
}

struct Vectors<'a> {
    native: &'a NativeRoundOutput,
    low: Vec<Ext6>,
    shared: SharedVectors,
}

impl<P: ParamSet> Default for KeyPass<'_, P> {
    fn default() -> Self {
        Self {
            marker: core::marker::PhantomData,
            reduction: KeyReduction::default(),
        }
    }
}

impl<P: ParamSet> KeyPass<'_, P> {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stop the pass: a task that has not begun returns without work, and
    /// the pass does not accept afterwards, whatever its tasks have left.
    /// The caller cancels a pass whose result it will not read.
    pub fn cancel(&self) {
        self.reduction.cancel();
    }

    /// Read task results in key order before checking the equation.
    pub fn finish(&self) -> Result<(), bool> {
        let (keys, vectors, sums) = self.reduction.joined()?;
        keys.verify_terminal(vectors.native, &vectors.low, sums)
    }
}

#[cfg(feature = "parallel-verifier")]
impl<'a, P: ParamSet> KeyPass<'a, P> {
    /// Start the pass on `scope` for the admitted `keys`, its spans children
    /// of `parent`. The call returns at once; the scope's end waits for the
    /// job that builds the tables and for every task.
    pub fn spawn<'scope>(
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
            move || prepare::<P>(native, keys.bytes(), keys.records()),
            evaluate,
        );
    }
}

fn prepare<'a, P: ParamSet>(
    native: &'a NativeRoundOutput,
    distinct: &'a [&'a [u8]],
    owners: &[usize],
) -> Result<(PublicKeyPass<'a>, Vectors<'a>), bool> {
    let weights = KeyWeights::new::<P, _>(native, owners)?;
    let keys = PublicKeyPass::new(distinct, weights.records())?;
    let low = weights.into_low();
    let shared = prepared_key_vectors::<P>(&native.draws.lambda, &low)?;
    Ok((
        keys,
        Vectors {
            native,
            low,
            shared,
        },
    ))
}

fn evaluate(vectors: &Vectors<'_>, _: usize, tile: &KeyTile<'_>) -> Result<[Ext6; 2], bool> {
    let mut dots = [[Ext6::ZERO; 2]; VERIFIER_KEY_TILE];
    tile.evaluate(&vectors.shared, &mut dots)?;
    Ok(tile.fold(&dots))
}

type PartialSum = OnceLock<Result<[Ext6; 2], bool>>;

/// Ordered reduction over distinct keys. The table job supplies the scales
/// and immutable data for the dot products. Only the reduction can publish
/// task results. The verifier fixes both operations in its own [`KeyPass`].
pub struct KeyReduction<'a, T> {
    tables: OnceLock<Result<KeyPassTables<'a, T>, bool>>,
    cancelled: AtomicBool,
}

struct KeyPassTables<'a, T> {
    keys: PublicKeyPass<'a>,
    data: T,
    sums: Vec<PartialSum>,
    #[cfg(feature = "parallel-verifier")]
    first_refused: AtomicUsize,
}

impl<T> KeyPassTables<'_, T> {
    /// Keep the absolute tile index across task boundaries. A failed tile
    /// stops this task before the next batch of keys is expanded.
    fn eval_task(
        &self,
        task: usize,
        evaluate: impl Fn(&T, usize, &KeyTile<'_>) -> Result<[Ext6; 2], bool>,
    ) -> Result<[Ext6; 2], bool> {
        self.keys
            .tiles(task)?
            .try_fold([Ext6::ZERO; 2], |acc, (index, tile)| {
                let s = evaluate(&self.data, index, &tile)?;
                Ok([acc[0] + s[0], acc[1] + s[1]])
            })
    }
}

impl<T> Default for KeyReduction<'_, T> {
    fn default() -> Self {
        Self {
            tables: OnceLock::new(),
            cancelled: AtomicBool::new(false),
        }
    }
}

impl<'a, T: Send + Sync> KeyReduction<'a, T> {
    fn prepare(
        &self,
        per_task: bool,
        build: impl FnOnce() -> Result<(PublicKeyPass<'a>, T), bool>,
    ) -> Option<&KeyPassTables<'a, T>> {
        self.tables
            .get_or_init(|| {
                let (keys, data) = build()?;
                let places = if per_task { keys.tasks() } else { 1 };
                Ok(KeyPassTables {
                    keys,
                    data,
                    sums: (0..places).map(|_| OnceLock::new()).collect(),
                    #[cfg(feature = "parallel-verifier")]
                    first_refused: AtomicUsize::new(usize::MAX),
                })
            })
            .as_ref()
            .ok()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    #[must_use]
    fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// The table job hands off one job per task without waiting. Only the
    /// outer scope joins them, so a worker helping the caller can take a
    /// single task. Each span retains the caller's parent across workers.
    #[cfg(feature = "parallel-verifier")]
    pub fn spawn<'scope>(
        &'scope self,
        scope: &rayon::Scope<'scope>,
        parent: &tracing::Span,
        prepare: impl FnOnce() -> Result<(PublicKeyPass<'a>, T), bool> + Send + 'scope,
        evaluate: impl Fn(&T, usize, &KeyTile<'_>) -> Result<[Ext6; 2], bool> + Copy + Send + 'scope,
    ) {
        let parent = parent.clone();
        scope.spawn(move |scope| {
            if self.cancelled() {
                return;
            }
            let tables = {
                let _span =
                    tracing::info_span!(target: TRACE_TARGET, parent: &parent, "dovetail.verify.quotient_weights")
                        .entered();
                self.prepare(true, prepare)
            };
            let Some(tables) = tables else {
                return;
            };
            for task in 0..tables.keys.tasks() {
                let parent = parent.clone();
                scope.spawn(move |_| {
                    let _span = tracing::info_span!(target: TRACE_TARGET,
                        parent: &parent,
                        "dovetail.verify.quotient_weights.task"
                    )
                    .entered();
                    self.run_task(tables, task, evaluate);
                });
            }
        });
    }

    /// Run to completion in the current pool, or in key order on one worker.
    /// Keep the returned guard through the terminal equation on one worker.
    #[must_use]
    pub fn run(
        &self,
        prepare: impl FnOnce() -> Result<(PublicKeyPass<'a>, T), bool> + Send,
        evaluate: impl Fn(&T, usize, &KeyTile<'_>) -> Result<[Ext6; 2], bool> + Copy + Send,
    ) -> Option<tracing::span::EnteredSpan> {
        #[cfg(feature = "parallel-verifier")]
        if dovetail_proof::parallel::has_parallel_verifier_workers() {
            let parent = tracing::Span::current();
            rayon::in_place_scope(|scope| self.spawn(scope, &parent, prepare, evaluate));
            return None;
        }
        let span =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.verify.quotient_weights").entered();
        self.run_in_order(prepare, evaluate);
        Some(span)
    }

    /// A single worker stores one sum and stops at the first refusal.
    pub fn run_in_order(
        &self,
        prepare: impl FnOnce() -> Result<(PublicKeyPass<'a>, T), bool>,
        evaluate: impl Fn(&T, usize, &KeyTile<'_>) -> Result<[Ext6; 2], bool>,
    ) {
        let Some(tables) = self.prepare(false, prepare) else {
            return;
        };
        let mut sums = [Ext6::ZERO; 2];
        let mut refusal = None;
        for task in 0..tables.keys.tasks() {
            if self.cancelled() {
                return;
            }
            match tables.eval_task(task, &evaluate) {
                Ok(s) => sums = [sums[0] + s[0], sums[1] + s[1]],
                Err(is_key) => {
                    refusal = Some(is_key);
                    break;
                }
            }
        }
        let fresh = tables.sums[0].set(refusal.map_or(Ok(sums), Err)).is_ok();
        debug_assert!(fresh, "a pass runs once");
    }

    /// Earlier tasks must still run after a refusal so that key order
    /// determines which error the caller observes.
    #[cfg(feature = "parallel-verifier")]
    fn run_task(
        &self,
        tables: &KeyPassTables<'a, T>,
        task: usize,
        evaluate: impl Fn(&T, usize, &KeyTile<'_>) -> Result<[Ext6; 2], bool>,
    ) -> bool {
        let first_refused = &tables.first_refused;
        let slot = &tables.sums[task];
        if self.cancelled() || task > first_refused.load(Ordering::Relaxed) {
            return false;
        }
        let sums = tables.eval_task(task, evaluate);
        if sums.is_err() {
            first_refused.fetch_min(task, Ordering::Relaxed);
        }
        let accepted = sums.is_ok();
        let fresh = slot.set(sums).is_ok();
        debug_assert!(fresh, "each task of the pass runs once");
        accepted
    }

    /// A pass can be cancelled even after all its jobs have finished. Check
    /// cancellation before consulting the published tables or their refusal.
    pub fn joined(&self) -> Result<(&PublicKeyPass<'a>, &T, [Ext6; 2]), bool> {
        if self.cancelled() {
            return Err(false);
        }
        let tables = self
            .tables
            .get()
            .ok_or(false)?
            .as_ref()
            .map_err(|&error| error)?;
        let mut w_z = Ext6::ZERO;
        let mut w_c = Ext6::ZERO;
        for slot in &tables.sums {
            match slot.get() {
                Some(Ok([z, c])) => {
                    w_z = w_z + *z;
                    w_c = w_c + *c;
                }
                Some(Err(is_key)) => return Err(*is_key),
                None => return Err(false),
            }
        }
        Ok((&tables.keys, &tables.data, [w_z, w_c]))
    }
}

#[cfg(all(test, feature = "parallel-verifier"))]
mod tests;
