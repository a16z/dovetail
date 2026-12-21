use super::super::layout::{self, CUT, CUTS, PERMUTATIONS, SAMPLER_CUT, SEED, STREAM};
use super::super::testing::Run;
use super::*;
use dovetail_keccak_gkr::chain::{STATE_LANES as LANES, STREAM_LANES};

const TOPS: usize = 0;
const BOTTOMS: usize = 7;

fn point(len: usize, seed: u64) -> Vec<F> {
    (0..len)
        .map(|i| F::new(seed * 31 + i as u64 + 1, seed + 7))
        .collect()
}

fn flip(rows: &mut [Vec<u64>], record: usize, bit: usize) {
    rows[record][bit / 64] ^= 1 << (bit % 64);
}

/// Which queries the rows satisfy.
fn holding(queries: &[Query], rows: &[Vec<u64>]) -> Vec<bool> {
    queries
        .iter()
        .map(|query| {
            let eq = eq_table(&query.outer);
            assert_eq!(eq.len(), rows.len());
            assert_eq!(query.weights.len(), BITS);
            let value = rows.iter().zip(&eq).fold(F::ZERO, |acc, (row, &weight)| {
                let inner = (0..BITS)
                    .filter(|&bit| row[bit / 64] >> (bit % 64) & 1 == 1)
                    .fold(F::ZERO, |inner, bit| inner + query.weights[bit]);
                acc + weight * inner
            });
            query.target == value
        })
        .collect()
}

/// Which queries hold once `alter` has changed a copy of the rows.
fn altered(rows: &[Vec<u64>], queries: &[Query], alter: &dyn Fn(&mut [Vec<u64>])) -> Vec<bool> {
    let mut rows = rows.to_vec();
    alter(&mut rows);
    holding(queries, &rows)
}

fn failing(indices: &[usize]) -> Vec<bool> {
    let mut holding = vec![true; 8];
    for &index in indices {
        holding[index] = false;
    }
    holding
}

#[test]
fn eq_table_is_lsb_first_and_sums_to_one() {
    let r = point(5, 3);
    let table = eq_table(&r);
    assert_eq!(table.len(), 32);
    for (i, &entry) in table.iter().enumerate() {
        let mut expected = F::ONE;
        for (j, &x) in r.iter().enumerate() {
            expected *= if (i >> j) & 1 == 1 { x } else { F::ONE + x };
        }
        assert_eq!(entry, expected);
    }
    assert_eq!(table.iter().fold(F::ZERO, |a, &b| a + b), F::ONE);
}

#[test]
fn every_claim_holds_on_the_layout() {
    for (n, seed) in [(64, 1), (512, 2)] {
        let run = Run::new(n, seed);
        let queries = chain_queries(&run.claims, &run.mus).unwrap();
        assert_eq!(holding(&queries, &run.rows), failing(&[]), "{n} records");
        for (index, query) in queries.iter().enumerate() {
            // The zero tail carries no weight in any query.
            assert!(query.weights[layout::USEFUL..]
                .iter()
                .all(|&w| w == F::ZERO));
            let live =
                |range: std::ops::Range<usize>| query.weights[range].iter().any(|&w| w != F::ZERO);
            let (w1, stream, seed, cuts, sampler) = (
                live(0..layout::W1_BITS),
                live(STREAM..SEED),
                live(SEED..CUT),
                live(CUT..SAMPLER_CUT),
                live(SAMPLER_CUT..layout::USEFUL),
            );
            // Tops read no `w1`; boundaries read no cut state; only the last boundary
            // reads the seed, and no boundary or bottom reads the stream. The sampler's
            // cut state is a top and a bottom.
            match index {
                TOPS => assert!(!w1 && stream && seed && cuts && sampler),
                BOTTOMS => assert!(w1 && !stream && !seed && cuts && sampler),
                boundary => {
                    assert!(w1 && !stream && !cuts && !sampler);
                    assert_eq!(seed, boundary == 6, "boundary {boundary}");
                }
            }
        }
    }
}

/// Each committed role is pinned by named queries: altering it falsifies exactly those.
#[test]
fn altered_committed_bits_falsify_the_queries_that_read_them() {
    let run = Run::new(64, 3);
    let queries = chain_queries(&run.claims, &run.mus).unwrap();
    let after = |alter: &dyn Fn(&mut [Vec<u64>])| altered(&run.rows, &queries, alter);
    // A cut state altered: the top of its piece and the bottom of the next.
    for c in 0..CUTS {
        let bit = CUT + c * STATE_BITS + 77 * (c + 1);
        assert_eq!(
            after(&|rows: &mut [Vec<u64>]| flip(rows, 11, bit)),
            failing(&[TOPS, BOTTOMS]),
            "cut {c}"
        );
    }
    // Two cuts of one record exchanged.
    let exchanged = after(&|rows: &mut [Vec<u64>]| {
        for lane in 0..LANES {
            rows[20].swap(
                (CUT + STATE_BITS) / 64 + lane,
                (CUT + 3 * STATE_BITS) / 64 + lane,
            );
        }
    });
    assert_eq!(exchanged, failing(&[TOPS, BOTTOMS]));
    // The sampler's cut state altered: the top of the sampler's first piece and the
    // bottom of its second.
    assert_eq!(
        after(&|rows: &mut [Vec<u64>]| flip(rows, 9, SAMPLER_CUT + 1234)),
        failing(&[TOPS, BOTTOMS])
    );
    // A cut of the challenge hash exchanged with the sampler's cut state.
    let crossed = after(&|rows: &mut [Vec<u64>]| {
        for lane in 0..LANES {
            rows[21].swap((CUT + 12 * STATE_BITS) / 64 + lane, SAMPLER_CUT / 64 + lane);
        }
    });
    assert_eq!(crossed, failing(&[TOPS, BOTTOMS]));
    // The squeeze block exchanged with the first seventeen lanes of the sampler's cut
    // state: the query of the tops reads each at the weight of its own piece.
    let misplaced = after(&|rows: &mut [Vec<u64>]| {
        for lane in 0..STREAM_LANES {
            rows[22].swap(STREAM / 64 + lane, SAMPLER_CUT / 64 + lane);
        }
    });
    assert_eq!(misplaced, failing(&[TOPS, BOTTOMS]));
    // The seed altered with the stream left: the top of piece 13, and the sampler's input.
    assert_eq!(
        after(&|rows: &mut [Vec<u64>]| flip(rows, 5, SEED + 200)),
        failing(&[TOPS, 6])
    );
    // The stream altered: the top of the sampler's second piece.
    assert_eq!(
        after(&|rows: &mut [Vec<u64>]| flip(rows, 5, STREAM + 1000)),
        failing(&[TOPS])
    );
    // A `w1` bit in each absorbed block's range: block 0 holds 576 bits and is a bottom;
    // blocks 1 to 5 hold 1,088 each and block 6 the last 128, each a boundary's.
    for k in 0..PERMUTATIONS - 1 {
        let bit = if k == 0 {
            300
        } else {
            576 + 1088 * (k - 1) + 100
        };
        let expected = if k == 0 { BOTTOMS } else { k };
        assert_eq!(
            after(&|rows: &mut [Vec<u64>]| flip(rows, 40, bit)),
            failing(&[expected]),
            "block {k}"
        );
    }
    assert_eq!(
        after(&|rows: &mut [Vec<u64>]| flip(rows, 40, 575)),
        failing(&[BOTTOMS])
    );
    assert_eq!(
        after(&|rows: &mut [Vec<u64>]| flip(rows, 40, 576)),
        failing(&[1])
    );
    assert_eq!(
        after(&|rows: &mut [Vec<u64>]| flip(rows, 40, layout::W1_BITS - 1)),
        failing(&[6])
    );
    // The zero tail is no query's: the exact-bits pass owns it.
    assert_eq!(
        after(&|rows: &mut [Vec<u64>]| flip(rows, 40, layout::USEFUL + 3)),
        failing(&[])
    );
}

/// The query of the tops weighs each committed top by the weight of its own piece. At
/// the point of one piece and one lane it has the weights `x^z` on the 64 coordinates of
/// that lane of the committed top of the piece, and no other weight: cut `c` for piece
/// `c` below 13, the seed for piece 13, the sampler's cut state for piece 14 and the
/// squeeze block for piece 15. A lane that the top of the piece does not hold has no
/// weight.
#[test]
fn the_top_query_reads_each_committed_top_at_its_own_piece() {
    let boolean = |value: usize, len: usize| -> Vec<F> {
        (0..len)
            .map(|j| F::new((value >> j & 1) as u64, 0))
            .collect()
    };
    // Piece, first coordinate of its committed top, committed lanes.
    let mut tops: Vec<(usize, usize, usize)> =
        (0..13).map(|cut| (cut, 7488 + 1600 * cut, 25)).collect();
    tops.extend([(13, 7232, 4), (14, 28288, 25), (15, 6144, 17)]);
    assert_eq!(tops.len(), 1 << PIECE_VARS);
    for (piece, base, held) in tops {
        for lane in 0..LANES {
            let claim = TopClaim {
                instance: Vec::new(),
                piece: boolean(piece, PIECE_VARS),
                lane: boolean(lane, LANE_VARS),
                value: F::ZERO,
            };
            let query = top_query(&claim).unwrap();
            for (bit, &weight) in query.weights.iter().enumerate() {
                let expected = if lane < held && bit / 64 == base / 64 + lane {
                    F::new(1 << (bit % 64), 0)
                } else {
                    F::ZERO
                };
                assert_eq!(weight, expected, "piece {piece}, lane {lane}, bit {bit}");
            }
        }
    }
}

/// The public `mu` enters the bottoms target only, through block 0.
#[test]
fn an_altered_mu_falsifies_the_bottoms_query() {
    let run = Run::new(64, 4);
    let mut mus = run.mus.clone();
    mus[33][17] ^= 0x10;
    let queries = chain_queries(&run.claims, &mus).unwrap();
    assert_eq!(holding(&queries, &run.rows), failing(&[BOTTOMS]));
}

#[test]
fn simultaneous_bad_claim_shapes_refuse_in_both_pools() {
    let run = Run::new(64, 5);
    let mut claims = run.claims;
    claims.boundaries[0].weights.clear();
    claims.bottoms.record.clear();
    for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let error = pool.install(|| chain_queries(&claims, &run.mus).unwrap_err());
        if threads == 1 {
            assert_eq!(error, Error::OpeningShape);
        } else {
            assert!(matches!(error, Error::OpeningShape | Error::PublicShape));
        }

        // Top errors take precedence, including over a bad record point.
        let mut bad_top = claims.clone();
        bad_top.tops.lane.clear();
        let error = pool.install(|| chain_queries(&bad_top, &run.mus).unwrap_err());
        assert_eq!(error, Error::OpeningShape);
    }
}

#[test]
fn malformed_claims_are_rejected() {
    let run = Run::new(64, 5);
    let mut top = run.claims.tops.clone();
    top.lane.pop();
    assert_eq!(top_query(&top).err(), Some(Error::OpeningShape));
    let mut state = run.claims.bottoms.clone();
    assert_eq!(
        state_query(&state, &run.mus[..63]).err(),
        Some(Error::PublicShape)
    );
    state.parts.push((Table::Cut(CUTS), F::ONE));
    assert_eq!(
        state_query(&state, &run.mus).err(),
        Some(Error::OpeningShape)
    );
    state.parts.pop();
    state.weights.pop();
    assert_eq!(
        state_query(&state, &run.mus).err(),
        Some(Error::OpeningShape)
    );
}
