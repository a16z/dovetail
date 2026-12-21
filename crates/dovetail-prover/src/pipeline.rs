//! Aggregate proving pipeline and its static stage hooks.

mod driver;
mod stages;
pub use driver::{Prove, ProverOutput};
pub use stages::{StageHooks, StageObserver};

use crate::{
    arithmetic::{ArithmeticProverOutput, ChallengeProduct},
    opening::{Group, OpeningSet},
    preparation::{assemble_bit_table_words, map_akita},
    sampler::{prove_sampler_after_arithmetic, SamplerHooks},
    sampler_memory::PackedWitness,
};
use dovetail_mldsa_arith::{
    extension::{Ext6, DEGREE},
    quotient_bridge::{combined, factor_lifts},
};
use dovetail_proof::transcript::ProverChannel;
use dovetail_protocol::{arithmetic::ArithmeticStageOutput, sampler::SamplerStageOutput};
use dovetail_tables::prover::batch::Batch;
use dovetail_types::{Error, ParamSet};
use std::sync::Arc;

const TRACE_TARGET: &str = "dovetail::protocol::prover::pipeline";

/// A serial caller can defer speculative table allocation to its point of use.
fn has_spare_worker() -> bool {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads() > 1
    }
    #[cfg(not(feature = "parallel"))]
    {
        false
    }
}

/// Both the clear quotients and the residue targets in the batched sum-check use the same
/// centred lifts at the native record weights. Accumulate both integer sums
/// in one pass beside V commitment.
fn residue_sums(record_weights: &[Ext6], residues: &[i32]) -> ([i128; DEGREE], [i128; DEGREE]) {
    let mut sums = [0_i128; DEGREE];
    let mut omega_sums = [0_i128; DEGREE];
    assert_eq!(residues.len(), record_weights.len() * DEGREE);
    for (&e_i, row) in record_weights.iter().zip(residues.as_chunks::<DEGREE>().0) {
        let lifts = factor_lifts(e_i);
        let combined = combined(&lifts, row);
        for t in 0..DEGREE {
            sums[t] += i128::from(combined[t]);
            omega_sums[t] += i128::from(lifts[t].iter().copied().map(i64::from).sum::<i64>());
        }
    }
    (sums, omega_sums)
}

/// Commit the late pair while computing the clear and residue sums.
/// The caller sends the commitment before the clear quotients.
fn commit_v_and_sum<P: OpeningSet>(
    pcs: &P::Backend,
    profile: &P::Catalog,
    g: &Group,
    v_arc: &Arc<Vec<u64>>,
    v_overrides: Vec<(usize, i8)>,
    record_weights: &[Ext6],
    residues: &[i32],
) -> Result<(Group, [i128; DEGREE], [i128; DEGREE]), Error> {
    let parent = tracing::Span::current();
    let ((sums, omega_sums), v_commit) = dovetail_proof::parallel::prepare_while(
        || {
            let _span =
                tracing::info_span!(target: TRACE_TARGET, parent: &parent, "dovetail.stage4_commit_v.residue_sums")
                    .entered();
            residue_sums(record_weights, residues)
        },
        || {
            let _commit_v =
                tracing::info_span!(target: TRACE_TARGET, "dovetail.stage4_commit_v").entered();
            P::commit_v(pcs, profile, g, Arc::clone(v_arc), v_overrides)
        },
    );
    let v = v_commit.map_err(map_akita)?;
    Ok((v, sums, omega_sums))
}

/// Arithmetic has validated the challenge on padded sets. Move the same
/// vector into the sampler while releasing the other batch columns.
fn prove_sampler_and_assemble<P: ParamSet, const H: usize>(
    channel: &mut ProverChannel,
    records: usize,
    batch: Batch,
    sampler_witness: PackedWitness<P>,
    arithmetic_prover_out: ArithmeticProverOutput<ChallengeProduct, H>,
    (g_words, v_words): (&[u64], &[u64]),
    sampler_hooks: impl SamplerHooks,
) -> Result<(ArithmeticStageOutput<H>, SamplerStageOutput, Vec<u64>), Error> {
    // The arithmetic stage was the last reader of the batch except for its challenge.
    let (challenge, release_batch) = batch.into_quotient_challenge();
    let run_sampler = || {
        prove_sampler_after_arithmetic::<P>(
            channel,
            sampler_witness,
            &arithmetic_prover_out.shared.rho,
            arithmetic_prover_out.w_c,
            &challenge,
            arithmetic_prover_out.shared.s_c,
            sampler_hooks,
        )
    };
    let assemble = || assemble_bit_table_words::<P>(records, g_words, v_words);
    let parent = tracing::Span::current();
    let (prepared, sam_out) = dovetail_proof::parallel::prepare_while(
        || {
            {
                let _release =
                    tracing::info_span!(target: TRACE_TARGET, parent: &parent, "dovetail.release.linear_batch").entered();
                release_batch();
            }
            has_spare_worker().then(assemble)
        },
        run_sampler,
    );
    let sam_out = sam_out.map_err(map_akita)?;
    let words = prepared.unwrap_or_else(&assemble);
    Ok((arithmetic_prover_out.shared, sam_out, words))
}
