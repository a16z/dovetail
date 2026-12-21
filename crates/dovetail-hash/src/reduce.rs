//! The dense map reduction.
//!
//! Each query is a weighted linear functional of the source bits. The queries
//! are reduced together: one coefficient per query is drawn after every target
//! is bound, and one degree-two sumcheck over the within-record coordinates
//! runs on the combination of the functionals under those coefficients. It ends
//! in one within-record point, shared by all queries, and one evaluation of the
//! packed source per query at that point and the query's own record point. The
//! opening layer must discharge every one of them. The reduction never
//! discharges one, and never reports success for a value it did not open: it
//! returns the point and the declared value of every query as an obligation,
//! including a query whose coefficient or final weight vanishes.
//!
//! The final check reads the declared values only through their combination,
//! so it does not separate them: declared values that differ from the source
//! and combine to the same sum pass it. Each returned obligation is therefore
//! consumed by the batching reduction that follows, under a scalar of its own.
//!
//! Round `k` binds the most significant remaining coordinate, so the challenges
//! in transcript order are the bit point read from the top down. In
//! characteristic two a degree-two round sends `c0` and `c2` only, and `c1` is
//! reconstructed from the running claim.
//!
//! The sumcheck starts from the combination of the targets, which both sides
//! already hold: no initial value is a message. The coefficients are plain
//! draws with no work step; every round draw carries the work step of its
//! class.
//!
//! The driver is local to this crate: the shared sumcheck driver requires Jolt
//! field traits that the permutation reduction's binary `F` does not implement.

use super::{
    error::{Error, Result},
    layout::SELECTED,
    query::{eq_table, Query},
};
use crate::arithmetic::{combine, dot_sparse, next_claim};
#[cfg(feature = "prover")]
use crate::arithmetic::{combined_round, fold};
use dovetail_keccak_gkr::{Challenger, Draw, F};
#[cfg(any(feature = "prover", feature = "parallel-verifier"))]
use rayon::prelude::*;

/// Separates the dense map sumcheck from the chain reduction.
pub(crate) const LABEL: &[u8] = hash_label!("dense-source-reductions");

const LOG_BITS: usize = SELECTED.log_bits();
pub(crate) const PADDING_DRAWS: usize = if super::WIDE { LOG_BITS + 1 } else { 0 };

// At the wide sets the top query checks that the unused tail evaluates to
// zero on the same source polynomial the bridge later opens. The record
// point is the random instance sampled after commitment. Draw the independent
// tail point and scale after the query coefficients, before the first round.
// The top target stays unchanged.
fn padding_weights(ch: &mut dyn Challenger) -> Vec<F> {
    let point: Vec<F> = (0..LOG_BITS).map(|_| ch.sample()).collect();
    let scale = ch.sample();
    let mut weights = eq_table(&point);
    weights[..SELECTED.useful_bits()].fill(F::ZERO);
    for weight in &mut weights[SELECTED.useful_bits()..] {
        *weight *= scale;
    }
    weights
}

/// Scalars of a reduction of `queries` queries: two per round of the one
/// sumcheck and the declared source value per query.
pub(crate) const fn message_len(queries: usize) -> usize {
    2 * LOG_BITS + queries
}

/// What one query reduces to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Reduction {
    /// The functional's declared value before the sumcheck.
    pub initial: F,
    /// LSB-first within-record bit point, the same for every
    /// query of one reduction.
    pub bit_point: Vec<F>,
    /// The weights evaluated at the bit point.
    pub final_weight: F,
    /// The declared evaluation of the packed source at the full point.
    pub source_value: F,
}

/// Bind the reduction's statement before any challenge: the label, the number
/// of queries, and every declared initial value.
fn bind(ch: &mut dyn Challenger, initials: &[F]) {
    ch.observe_label(LABEL);
    ch.observe(F::new(initials.len() as u64, 0));
    for &value in initials {
        ch.observe(value);
    }
}

/// Open the reduction on either side: bind the statement, then draw one
/// coefficient per query, each a draw of its own with no work step. Nothing is
/// observed between the binding and the last coefficient, and no round message
/// exists before it. Returns the coefficients and the combination of the
/// initial values, the claim the sumcheck starts from.
fn open(ch: &mut dyn Challenger, initials: &[F]) -> (Vec<F>, F) {
    bind(ch, initials);
    let coefficients: Vec<F> = initials.iter().map(|_| ch.sample()).collect();
    let claim = coefficients
        .iter()
        .zip(initials)
        .fold(F::ZERO, |acc, (&coefficient, &initial)| {
            acc + coefficient * initial
        });
    (coefficients, claim)
}

/// One round on either side: observe the two coefficients of the round, draw
/// the round's challenge behind its work step and advance the claim.
fn exchange_round(ch: &mut dyn Challenger, message: [F; 2], claim: &mut F) -> F {
    ch.observe(message[0]);
    ch.observe(message[1]);
    let r = ch.sample_at(Draw::ReductionRound);
    *claim = next_claim(*claim, message, r);
    r
}

/// Close the reduction on either side: observe every declared source value.
fn close(ch: &mut dyn Challenger, values: &[F]) {
    for &value in values {
        ch.observe(value);
    }
}

/// One obligation per query, in the queries' order, all at the shared point.
fn obligations(initials: &[F], point: &[F], weights: &[F], values: &[F]) -> Vec<Reduction> {
    initials
        .iter()
        .zip(weights)
        .zip(values)
        .map(|((&initial, &final_weight), &source_value)| Reduction {
            initial,
            bit_point: point.to_vec(),
            final_weight,
            source_value,
        })
        .collect()
}

/// Reduce every query against the folded source views.
///
/// `folded[j][bit]` is `sum_r eq(queries[j].outer, r) * z(r, bit)`.
///
/// # Errors
/// [`Error::TargetMismatch`] when an honest functional disagrees with the
/// target a claim declared.
#[cfg(feature = "prover")]
pub(crate) fn prove(
    queries: &[Query],
    folded: &[Vec<F>],
    ch: &mut dyn Challenger,
) -> Result<(Vec<F>, Vec<Reduction>)> {
    reduce_all(queries, folded, ch, true)
}

/// The same reduction with the producer's own guards off: every message is the honest one
/// for the source as it is, and a query whose target the source misses still enters the
/// starting claim with that target, as the verifier's replay does.
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) fn prove_unguarded(
    queries: &[Query],
    folded: &[Vec<F>],
    ch: &mut dyn Challenger,
) -> Result<(Vec<F>, Vec<Reduction>)> {
    reduce_all(queries, folded, ch, false)
}

#[cfg(feature = "prover")]
fn reduce_all(
    queries: &[Query],
    folded: &[Vec<F>],
    ch: &mut dyn Challenger,
    guarded: bool,
) -> Result<(Vec<F>, Vec<Reduction>)> {
    let sums: Vec<F> = queries
        .iter()
        .zip(folded)
        .map(|(q, a)| {
            a.iter()
                .zip(&q.weights)
                .fold(F::ZERO, |acc, (&a, &b)| acc + a * b)
        })
        .collect();
    // A query enters with its target; the guard checks the source meets it.
    let initials: Vec<F> = queries.iter().map(|q| q.target).collect();
    if guarded && initials != sums {
        return Err(Error::TargetMismatch);
    }
    let (coefficients, mut claim) = open(ch, &initials);
    // Every table is folded by the round's one challenge; the round message
    // combines the queries' own messages, so no table is scaled or copied
    // beyond the working copies.
    let (mut sources, mut weights): (Vec<Vec<F>>, Vec<Vec<F>>) = queries
        .iter()
        .zip(folded)
        .map(|(q, a)| (a.clone(), q.weights.clone()))
        .unzip();
    if super::WIDE {
        for (weight, padding) in weights[0].iter_mut().zip(padding_weights(ch)) {
            *weight += padding;
        }
    }
    let mut messages = Vec::with_capacity(message_len(queries.len()));
    let mut challenges = Vec::with_capacity(LOG_BITS);
    for _ in 0..LOG_BITS {
        let message = combined_round(&coefficients, &sources, &weights);
        messages.extend(message);
        let r = exchange_round(ch, message, &mut claim);
        challenges.push(r);
        for table in sources.iter_mut().chain(weights.iter_mut()) {
            fold(table, r);
        }
    }
    let values: Vec<F> = sources.iter().map(|a| a[0]).collect();
    let finals: Vec<F> = weights.iter().map(|b| b[0]).collect();
    if guarded && claim != combine(&coefficients, &finals, &values) {
        return Err(Error::SourceValueMismatch);
    }
    challenges.reverse();
    close(ch, &values);
    messages.extend(&values);
    let reductions = obligations(&initials, &challenges, &finals, &values);
    Ok((messages, reductions))
}

/// Replay the reduction against the same public queries.
///
/// A successful return means the round messages and the combination of the
/// declared source values are consistent with the targets. It does not mean
/// that any single declared value is the source's: every returned obligation
/// must be discharged.
///
/// # Errors
/// [`Error::ProofLength`] for a wrong message count and
/// [`Error::SourceValueMismatch`] when the final claim disagrees with the
/// combination of the declared source values.
pub(crate) fn verify(
    queries: &[Query],
    messages: &[F],
    ch: &mut dyn Challenger,
) -> Result<Vec<Reduction>> {
    let n = queries.len();
    if messages.len() != message_len(n) {
        return Err(Error::ProofLength);
    }
    // Every query enters with the target the verifier holds; no initial value is read.
    let initials: Vec<F> = queries.iter().map(|q| q.target).collect();
    let (coefficients, mut claim) = open(ch, &initials);
    let padding = super::WIDE.then(|| padding_weights(ch));
    let (rounds, values) = messages.split_at(2 * LOG_BITS);
    let mut challenges = Vec::with_capacity(LOG_BITS);
    for message in rounds.as_chunks::<2>().0 {
        challenges.push(exchange_round(ch, [message[0], message[1]], &mut claim));
    }
    challenges.reverse();
    let table = eq_table(&challenges);
    #[cfg(any(feature = "prover", feature = "parallel-verifier"))]
    let finals: Vec<F> = if rayon::current_num_threads() > 1 {
        queries
            .par_iter()
            .map(|q| dot_sparse(&q.weights, &table))
            .collect()
    } else {
        queries
            .iter()
            .map(|q| dot_sparse(&q.weights, &table))
            .collect()
    };
    #[cfg(not(any(feature = "prover", feature = "parallel-verifier")))]
    let finals: Vec<F> = queries
        .iter()
        .map(|q| dot_sparse(&q.weights, &table))
        .collect();
    let finals = if let Some(padding) = padding {
        let mut weights = finals;
        weights[0] += dot_sparse(&padding, &table);
        weights
    } else {
        finals
    };
    if claim != combine(&coefficients, &finals, values) {
        return Err(Error::SourceValueMismatch);
    }
    close(ch, values);
    Ok(obligations(&initials, &challenges, &finals, values))
}

// These ML-DSA-44 replay tests need the prover to construct honest proofs.
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
super::super::tests_44! { mod tests; }
