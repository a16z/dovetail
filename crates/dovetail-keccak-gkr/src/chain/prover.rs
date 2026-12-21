//! The chain prover: the start, 12 layers of the shared layer prover, the boundary messages
//! after the last of them, then the closings.

use super::{
    bind, bottom_parts, boundary_parts, free_top_lanes, ChainClaims, ChainWitness, Pending,
    StateClaim, TopClaim, INSTANCE_VARS, LAYERS,
};
use crate::keccak::{LANES, LANE_VARS};
use crate::open::prove_rounds;
use crate::primitives::field::F;
use crate::primitives::multilinear::{dot, eq_table};
use crate::protocol::{word_weights, Claim};
use crate::prover::{prove_layer, Layer, Scratch};
use crate::rmfe::PACK;
use crate::transcript::ProverState;
use crate::{Challenger, ProveError};

/// Reduce the selected chain to claims on its blocks, cuts, seed and sampler stream. Returns
/// the proof messages and the claims the verifier will return.
///
/// Bind the commitment and the public statement first, then sample `instance` from `ch` (or
/// bind an externally sampled uniform point). This function binds the shape.
///
/// # Errors
/// Returns [`ProveError`] for a wrong instance dimension or a proper-subfield product
/// challenge (a completeness failure of probability at most 2^-64 per layer).
pub fn prove_chain(
    ch: &mut dyn Challenger,
    witness: &ChainWitness,
    instance: &[F],
) -> Result<(Vec<F>, ChainClaims), ProveError> {
    let shape = witness.shape;
    let params = shape.params();
    if instance.len() != shape.n_log() {
        return Err(ProveError::InstanceLength);
    }
    bind(ch, shape);
    let pack_vars = shape.pack_vars();
    let mut state = ProverState::new(ch);
    let ps = &mut state;

    // The top lanes at the instance point. The uncommitted ones go first, before any draw.
    let records = eq_table(instance);
    let tops: Vec<[F; LANES]> = tracing::info_span!("Tops").in_scope(|| {
        (0..params.pieces())
            .map(|piece| witness.top_lanes(piece, &records))
            .collect()
    });
    for (piece, lane) in free_top_lanes(params) {
        ps.add_scalar(tops[piece][lane]);
    }
    let piece = ps.sample_vec(params.piece_vars());
    let lane = ps.lane_point(LANE_VARS);
    let (pieces, lanes) = (eq_table(&piece), eq_table(&lane));
    let top = (0..params.pieces()).fold(F::ZERO, |acc, m| {
        let committed = params.committed_top_lanes(m);
        acc + pieces[m] * dot(&lanes[..committed], &tops[m][..committed])
    });
    ps.add_scalar(top);

    let mu: [F; PACK] = eq_table(&instance[..INSTANCE_VARS])
        .try_into()
        .expect("four low variables");
    let mut claim = Claim {
        value: (0..params.pieces()).fold(F::ZERO, |acc, m| {
            acc + pieces[m] * dot(&lanes[..LANES], &tops[m])
        }),
        mu,
        point: [&instance[INSTANCE_VARS..], &piece[..]].concat(),
        weights: word_weights(&lane),
    };

    // A pending claim with its sum per instance of a pack, which its closing folds.
    let mut pending: Vec<(Pending, Vec<F>)> = Vec::with_capacity(params.boundaries() + 1);
    let side = |claim: &Claim, parts: Vec<(super::Table, F)>| {
        let pack = &claim.point[..pack_vars];
        let per_instance = witness.per_instance(pack, &claim.weights, &parts);
        let value = dot(&per_instance, &claim.mu);
        (
            Pending {
                value,
                mu: claim.mu.to_vec(),
                pack: pack.to_vec(),
                weights: claim.weights.clone(),
                parts,
            },
            per_instance,
        )
    };
    let mut scratch = Scratch::new(shape.y_vars());
    for step in 0..LAYERS {
        let layer = Layer::new(witness.layer_blocks(step));
        claim = tracing::info_span!("Layer", step)
            .in_scope(|| prove_layer(ps, &layer, &mut scratch, &claim))?;
        for (crossing, permutation) in params.boundaries_after(step) {
            let _span = tracing::info_span!("Boundary").entered();
            let pieces = eq_table(&claim.point[pack_vars..]);
            let (parts, factor) = boundary_parts(params, crossing, permutation, &pieces);
            let entry = side(&claim, parts);
            ps.add_scalar(entry.0.value);
            claim.value += factor * entry.0.value;
            pending.push(entry);
        }
    }
    let _span = tracing::info_span!("Closings").entered();
    let pieces = eq_table(&claim.point[pack_vars..]);
    let mut bottoms = side(&claim, bottom_parts(params, &pieces));
    // The closing starts from the value the layers left, as the verifier's does.
    bottoms.0.value = claim.value;
    pending.push(bottoms);

    let mut closed = close(ps, pending);
    let bottoms = closed.pop().expect("the bottoms claim is closed last");
    Ok((
        state.messages,
        ChainClaims {
            tops: TopClaim {
                instance: instance.to_vec(),
                piece,
                lane,
                value: top,
            },
            boundaries: closed,
            bottoms,
        },
    ))
}

/// Close the pending claims in order: fold each one's sixteen instance sums to a point, then
/// send its target.
fn close(ps: &mut ProverState, pending: Vec<(Pending, Vec<F>)>) -> Vec<StateClaim> {
    pending
        .into_iter()
        .map(|(claim, per_instance)| {
            let mut value = claim.value;
            let (folded, _, low) = prove_rounds(ps, per_instance, claim.mu, 1, F::ONE, &mut value);
            let target = folded[0];
            ps.add_scalar(target);
            StateClaim {
                record: [&low[..], &claim.pack[..]].concat(),
                weights: claim.weights,
                parts: claim.parts,
                value: target,
            }
        })
        .collect()
}
