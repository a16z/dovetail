//! A source that departs from the chain in one committed role: the honest messages for
//! that source fail the dense reduction, in which the first query that reads the role
//! misses its target. The verifier holds the chain's targets, so the final check of the
//! reduction is what rejects; without it the false reading would pass on to the opening
//! unnoticed here.
use super::super::super::layout::{self, CUT, SAMPLER_CUT, SEED, STATE_BITS, STREAM, W1_BITS};
use super::*;

const TOPS: usize = 0;
const BOTTOMS: usize = MAX_CLAIMS - 1;

/// Prove with the altered source and the producer's guards off, then verify.
fn rejected(alter: impl FnOnce(&mut PreparedSource), first_bad: usize) {
    let mut source = source(64, 36);
    let profile = *source.profile();
    let owner = owner(profile);
    let mus = source.mus().to_vec();
    alter(&mut source);
    let mut prover = challenger();
    bind(&mut prover, profile, &owner, &mus, Inputs::Unbound);
    let instance = instance_point(&mut prover, profile);
    let (permutation, claims) =
        chain::prove_chain(&mut prover, source.witness(), &instance).unwrap();
    let queries = build_queries(&claims, &mus).unwrap();
    let points: Vec<_> = queries.iter().map(|q| q.outer.as_slice()).collect();
    let folded = source.fold(&points).unwrap();
    let mismatch = queries.iter().zip(&folded).position(|(query, table)| {
        let value = table
            .iter()
            .zip(&query.weights)
            .fold(F::ZERO, |sum, (&cell, &weight)| sum + cell * weight);
        query.target != value
    });
    assert_eq!(mismatch, Some(first_bad));
    assert_eq!(
        reduce::prove(&queries, &folded, &mut prover.clone()).err(),
        Some(Error::TargetMismatch)
    );
    let (reduction, _) = reduce::prove_unguarded(&queries, &folded, &mut prover).unwrap();
    let proof = HashProof {
        permutation,
        reduction,
    };
    assert_eq!(
        verify(&profile, &owner, &mus, &proof, &mut challenger()).err(),
        Some(Error::SourceValueMismatch)
    );
}

#[test]
fn an_altered_cut_seed_or_stream_fails_the_tops_query() {
    for cut in 0..layout::CUTS {
        rejected(
            |source| source.flip_bit(CUT + cut * STATE_BITS + 97 * (cut + 1)),
            TOPS,
        );
    }
    rejected(|source| source.flip_bit(SAMPLER_CUT + 900), TOPS);
    rejected(|source| source.flip_bit(SEED + 77), TOPS);
    rejected(|source| source.flip_bit(STREAM + 1000), TOPS);
}

/// Cuts 1 and 3 of record zero exchanged: both are tops and both are bottoms.
#[test]
fn a_cut_exchanged_between_pieces_of_one_record_fails_the_tops_query() {
    rejected(
        |source| {
            for bit in 0..STATE_BITS {
                let (a, b) = (CUT + STATE_BITS + bit, CUT + 3 * STATE_BITS + bit);
                if source.bit(0, a) != source.bit(0, b) {
                    source.flip_bit(a);
                    source.flip_bit(b);
                }
            }
        },
        TOPS,
    );
}

/// A `w1` bit is read by the query of the block that absorbs it: block 0 is a bottom,
/// block `k` is boundary `k - 1`, the claim after the tops in the bound order.
#[test]
fn an_altered_w1_bit_fails_the_query_of_its_block() {
    rejected(|source| source.flip_bit(300), BOTTOMS);
    for k in 1..layout::PERMUTATIONS - 1 {
        rejected(|source| source.flip_bit(576 + 1088 * (k - 1) + 100), k);
    }
    rejected(|source| source.flip_bit(W1_BITS - 1), 6);
}
