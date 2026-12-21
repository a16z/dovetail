//! Dense source queries: the transposition of each claim of the chain reduction onto the
//! source coordinates.
//!
//! A query is a linear functional `sum_r eq(outer, r) * sum_bit w[bit] * z(r, bit)`
//! with a declared target. The absorbed blocks and the sampler's input are never committed:
//! the selected layout maps them onto committed wires. Public `mu` bits and padding
//! constants move to the target side.
//! Both prover and verifier build exactly these weights from public data.

use super::{
    error::{Error, Result},
    layout::{MU_BITS, MU_BYTES, SELECTED, STATE_BITS},
};
use dovetail_keccak_gkr::chain::{ChainClaims, StateClaim, Table, TopClaim};
use dovetail_keccak_gkr::F;
#[cfg(any(feature = "prover", feature = "parallel-verifier"))]
use rayon::prelude::*;

pub(crate) use crate::equality::eq_table;
use crate::public_mu;

/// Lane coordinates of a top claim.
const LANE_VARS: usize = 5;
const PIECE_VARS: usize = SELECTED.chain().piece_vars();
const BITS: usize = SELECTED.bits();

/// One linear functional on the dense source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Query {
    /// LSB-first record coordinates.
    pub outer: Vec<F>,
    /// Weight of every source coordinate within a record.
    pub weights: Vec<F>,
    /// The value the functional must take: the query answers a claim of the chain
    /// reduction.
    pub target: F,
}

/// Weight each committed top lane as a word at its own piece and lane.
///
/// # Errors
/// [`Error::OpeningShape`] when the claim's piece or lane coordinate count is wrong.
pub fn top_query(claim: &TopClaim) -> Result<Query> {
    if claim.piece.len() != PIECE_VARS || claim.lane.len() != LANE_VARS {
        return Err(Error::OpeningShape);
    }
    let (pieces, lanes) = (eq_table(&claim.piece), eq_table(&claim.lane));
    let mut weights = vec![F::ZERO; BITS];
    for (piece, &piece_w) in pieces.iter().enumerate() {
        let Some((base, held)) = SELECTED.top_piece_binding(piece) else {
            continue;
        };
        for (lane, &lane_w) in lanes[..held].iter().enumerate() {
            let pl = piece_w * lane_w;
            let dst = &mut weights[base + 64 * lane..base + 64 * (lane + 1)];
            for (z, slot) in dst.iter_mut().enumerate() {
                *slot = pl * F::new(1 << z, 0);
            }
        }
    }
    Ok(Query {
        outer: claim.instance.clone(),
        weights,
        target: claim.value,
    })
}

/// The query of a boundary or bottoms claim. The cut states of the challenge hash and of the
/// sampler are committed whole; an absorbed block reads `w1` coordinates, public `mu` bits
/// and padding constants; the sampler's input reads the seed and padding constants.
///
/// # Errors
/// [`Error::OpeningShape`] for a wrong weight count or an unknown table,
/// [`Error::PublicShape`] when `mus` does not match the claim's record point.
pub fn state_query(claim: &StateClaim, mus: &[[u8; MU_BYTES]]) -> Result<Query> {
    if claim.weights.len() != STATE_BITS {
        return Err(Error::OpeningShape);
    }
    if claim.record.len() >= usize::BITS as usize || mus.len() != 1 << claim.record.len() {
        return Err(Error::PublicShape);
    }
    let mut weights = vec![F::ZERO; BITS];
    let mut mu_weights = vec![F::ZERO; MU_BITS];
    let mut public = F::ZERO;
    for &(table, scale) in &claim.parts {
        let cut = match table {
            Table::Cut(cut) if cut < SELECTED.cuts() => {
                Some(SELECTED.cut_offset() + cut * STATE_BITS)
            }
            Table::SamplerCut => Some(SELECTED.sampler_cut_start(0)),
            Table::SamplerContinuation if SELECTED.sampler_cuts() > 1 => {
                Some(SELECTED.sampler_cut_start(1))
            }
            Table::SamplerSecondCut if SELECTED.sampler_cuts() > 2 => {
                Some(SELECTED.sampler_cut_start(2))
            }
            _ => None,
        };
        if let Some(base) = cut {
            let dst = &mut weights[base..base + STATE_BITS];
            for (slot, &weight) in dst.iter_mut().zip(&claim.weights) {
                *slot += scale * weight;
            }
            continue;
        }
        for (bit, &weight) in claim.weights.iter().enumerate() {
            let w = scale * weight;
            let terms = match table {
                Table::Block(k) if k < SELECTED.chain().hash_blocks() => SELECTED.block_map(k, bit),
                Table::SamplerInput => SELECTED.sampler_input_map(bit),
                _ => return Err(Error::OpeningShape),
            };
            if let Some(wire) = terms.wire {
                weights[wire] += w;
            }
            if let Some(mu) = terms.mu {
                mu_weights[mu] += w;
            }
            if terms.constant {
                // A constant weighs every record; the record weights sum to one.
                public += w;
            }
        }
    }
    // With no weight on a bit of the message representatives the sum over
    // the records adds zero for every record, so it is not made: only the
    // first absorbed block holds such bits, and a claim that does not read
    // that block has none of these weights.
    if mu_weights.iter().any(|&weight| weight != F::ZERO) {
        public += public_mu::contribution(mus, &eq_table(&claim.record), &mu_weights);
    }
    Ok(Query {
        outer: claim.record.clone(),
        weights,
        target: claim.value + public,
    })
}

// Match the table order used in GKR's boundary_parts and bottom_parts before
// assigning positional claim identities. In particular a continuation is never
// an absorb, and the last challenge boundary also reads the sampler input.
fn check_tables(claims: &ChainClaims) -> Result<()> {
    let count = SELECTED.chain().boundaries();
    if claims.boundaries.len() != count {
        return Err(Error::OpeningShape);
    }
    for (index, claim) in claims.boundaries.iter().enumerate() {
        let block = index + 1;
        let expected = core::iter::once(Table::Block(block))
            .chain((block == count).then_some(Table::SamplerInput));
        if !claim.parts.iter().map(|part| part.0).eq(expected) {
            return Err(Error::OpeningShape);
        }
    }
    let sampler = [
        Table::SamplerCut,
        Table::SamplerContinuation,
        Table::SamplerSecondCut,
    ];
    let expected = core::iter::once(Table::Block(0))
        .chain((0..SELECTED.cuts()).map(Table::Cut))
        .chain(sampler.into_iter().take(SELECTED.sampler_cuts()));
    if !claims.bottoms.parts.iter().map(|part| part.0).eq(expected) {
        return Err(Error::OpeningShape);
    }
    Ok(())
}

/// The chain queries in claim order, tops through boundaries to bottoms.
///
/// # Errors
/// As [`top_query`] and [`state_query`].
pub fn chain_queries(claims: &ChainClaims, mus: &[[u8; MU_BYTES]]) -> Result<Vec<Query>> {
    check_tables(claims)?;
    #[cfg(any(feature = "prover", feature = "parallel-verifier"))]
    if rayon::current_num_threads() > 1 {
        let state_claims: Vec<&StateClaim> = claims
            .boundaries
            .iter()
            .chain(core::iter::once(&claims.bottoms))
            .collect();
        let (top, rest) = rayon::join(
            || top_query(&claims.tops),
            || {
                state_claims
                    .par_iter()
                    .map(|claim| state_query(claim, mus))
                    .collect::<Vec<_>>()
            },
        );
        let mut queries = Vec::with_capacity(1 + state_claims.len());
        queries.push(top?);
        // Rayon preserves positions for this indexed collection. Surface the
        // first failing state claim in the same order as the serial path.
        for query in rest {
            queries.push(query?);
        }
        return Ok(queries);
    }
    let mut queries = vec![top_query(&claims.tops)?];
    for claim in claims.boundaries.iter().chain([&claims.bottoms]) {
        queries.push(state_query(claim, mus)?);
    }
    Ok(queries)
}

// The tests check the queries against an honest reduction, so they need the prover.
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
super::super::tests_44! { mod tests; }
