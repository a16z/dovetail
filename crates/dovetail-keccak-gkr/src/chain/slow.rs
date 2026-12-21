//! A slow prover of the chain shape, written from the definitions on the reference chain: no
//! sliced witness, no kernels, no power basis. Its messages must equal the fast prover's
//! field element for field element. It can also depart from the specified transcript order,
//! for the tests of the two order conditions.

use super::reference::{before_chi, round, Chain, State};
use super::{
    bind, scheduled_round, ChainClaims, ChainShape, StateClaim, Table, TopClaim, CUTS, LAYERS,
    PERMUTATIONS,
};
use crate::verify::RMFE_EMBED;
use crate::{Challenger, F};

const BITS: usize = 1600;
const LANES: usize = 25;
const ROUNDS: usize = 24;
const PACK: usize = 16;
const PRODUCT_BITS: usize = 47;
const LOCAL_VARS: usize = 11;

/// Where the prover absorbs a message, relative to the draws around it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Order {
    /// The specified order.
    Specified,
    /// The 29 lane values are absorbed after the piece and lane coordinates are drawn.
    LanesAfterDraw,
    /// The first boundary value is absorbed after the first round of the first closing is
    /// drawn.
    BoundaryAfterDraw,
}

fn bit(state: &State, j: usize) -> bool {
    state[j / 64] >> (j % 64) & 1 == 1
}

/// The position `k` columns along from `j`, in the same row and slice.
fn shift(j: usize, k: usize) -> usize {
    let (lane, z) = (j / 64, j % 64);
    64 * ((lane % 5 + k) % 5 + 5 * (lane / 5)) + z
}

/// `eq(point, index)` for every index, LSB first, from the product formula.
pub(crate) fn eq_all(point: &[F]) -> Vec<F> {
    (0..1usize << point.len())
        .map(|index| {
            point.iter().enumerate().fold(F::ONE, |acc, (k, &r)| {
                acc * if index >> k & 1 == 1 { r } else { F::ONE + r }
            })
        })
        .collect()
}

/// Carry-less product of two binary polynomials of degree below 32.
fn clmul(a: u64, b: u64) -> u64 {
    (0..32)
        .filter(|i| b >> i & 1 == 1)
        .fold(0, |acc, i| acc ^ a << i)
}

/// The tables of a batch, per record, from the reference chain.
#[derive(Clone)]
pub(crate) struct Tables {
    pub(crate) blocks: Vec<[State; PERMUTATIONS - 1]>,
    pub(crate) cuts: Vec<[State; CUTS]>,
    pub(crate) sampler_input: Vec<State>,
    /// The challenge hash's output state: the top of piece 13.
    pub(crate) digest: Vec<State>,
    /// The sampler's cut state: the top of piece 14 and the bottom of piece 15.
    pub(crate) sampler_cut: Vec<State>,
    /// The sampler permutation's output state: the top of piece 15.
    pub(crate) squeeze: Vec<State>,
}

impl Tables {
    pub(crate) fn of(chains: &[Chain]) -> Self {
        Self {
            blocks: chains
                .iter()
                .map(|chain| {
                    std::array::from_fn(|k| {
                        let mut block = chain.inputs[k];
                        if k > 0 {
                            for (lane, previous) in block.iter_mut().zip(&chain.outputs[k - 1]) {
                                *lane ^= previous;
                            }
                        }
                        block
                    })
                })
                .collect(),
            cuts: chains.iter().map(|chain| chain.cuts).collect(),
            sampler_input: chains
                .iter()
                .map(|chain| chain.inputs[PERMUTATIONS - 1])
                .collect(),
            digest: chains
                .iter()
                .map(|chain| chain.outputs[PERMUTATIONS - 2])
                .collect(),
            sampler_cut: chains.iter().map(|chain| chain.sampler_cut).collect(),
            squeeze: chains
                .iter()
                .map(|chain| chain.outputs[PERMUTATIONS - 1])
                .collect(),
        }
    }

    pub(crate) fn state(&self, table: Table, record: usize) -> &State {
        match table {
            Table::Block(k) => &self.blocks[record][k],
            Table::Cut(c) => &self.cuts[record][c],
            Table::SamplerInput => &self.sampler_input[record],
            Table::SamplerCut => &self.sampler_cut[record],
            Table::SamplerContinuation | Table::SamplerSecondCut => {
                panic!("wide sampler table in 44 reference chain")
            }
        }
    }

    pub(crate) fn top(&self, piece: usize, record: usize) -> &State {
        match piece {
            13 => &self.digest[record],
            14 => &self.sampler_cut[record],
            15 => &self.squeeze[record],
            cut => &self.cuts[record][cut],
        }
    }

    /// The weighted sum of one record's states over the parts and positions of a claim.
    fn record_value(&self, weights: &[F], parts: &[(Table, F)], record: usize) -> F {
        parts.iter().fold(F::ZERO, |acc, &(table, scale)| {
            let state = self.state(table, record);
            let inner = (0..BITS)
                .filter(|&j| bit(state, j))
                .fold(F::ZERO, |inner, j| inner + weights[j]);
            acc + scale * inner
        })
    }

    /// The top claim's functional on these tables.
    pub(crate) fn top_value(&self, claim: &TopClaim) -> F {
        let (records, pieces, lanes) = (
            eq_all(&claim.instance),
            eq_all(&claim.piece),
            eq_all(&claim.lane),
        );
        let mut value = F::ZERO;
        for (record, &weight) in records.iter().enumerate() {
            for (piece, &piece_weight) in pieces.iter().enumerate().take(16) {
                let committed = match piece {
                    13 => 4,
                    15 => 17,
                    _ => LANES,
                };
                let top = self.top(piece, record);
                for (&lane_weight, &word) in lanes.iter().zip(top.iter()).take(committed) {
                    value += weight * piece_weight * lane_weight * F::new(word, 0);
                }
            }
        }
        value
    }

    /// A state claim's functional on these tables.
    pub(crate) fn state_value(&self, claim: &StateClaim) -> F {
        eq_all(&claim.record)
            .iter()
            .enumerate()
            .fold(F::ZERO, |acc, (record, &weight)| {
                acc + weight * self.record_value(&claim.weights, &claim.parts, record)
            })
    }

    /// Which of the eight claims these tables satisfy: tops, six boundaries, bottoms.
    pub(crate) fn holding(&self, claims: &ChainClaims) -> Vec<bool> {
        let mut holding = vec![self.top_value(&claims.tops) == claims.tops.value];
        for claim in claims.boundaries.iter().chain([&claims.bottoms]) {
            holding.push(self.state_value(claim) == claim.value);
        }
        holding
    }
}

struct Out<'a> {
    ch: &'a mut dyn Challenger,
    messages: Vec<F>,
}

impl Out<'_> {
    fn send(&mut self, x: F) {
        self.ch.observe(x);
        self.messages.push(x);
    }
}

struct Running {
    value: F,
    mu: Vec<F>,
    point: Vec<F>,
    weights: Vec<F>,
}

/// `sum_j w[j] * (kappa * t[j] + (kappa + t[j + 1]) * t[j + 2])`, columns counted cyclically.
fn relation(t: &[F], kappa: F, w: &[F]) -> F {
    (0..BITS).fold(F::ZERO, |acc, j| {
        acc + w[j] * (kappa * t[j] + (kappa + t[shift(j, 1)]) * t[shift(j, 2)])
    })
}

fn poly_mul(a: &[F], b: &[F]) -> Vec<F> {
    let mut out = vec![F::ZERO; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (k, &y) in b.iter().enumerate() {
            out[i + k] += x * y;
        }
    }
    out
}

/// For every position of a round's input, the positions of `pi(rho(theta(.)))` it reaches.
fn linear_columns() -> Vec<Vec<usize>> {
    (0..BITS)
        .map(|j| {
            let mut unit = [0u64; LANES];
            unit[j / 64] = 1 << (j % 64);
            let image = before_chi(&unit);
            (0..BITS).filter(|&i| bit(&image, i)).collect()
        })
        .collect()
}

/// One layer on the states `pre[piece * n + record]` its rounds apply `chi` to.
#[allow(clippy::too_many_lines)] // One layer in protocol order, as the definitions state it.
fn layer(
    out: &mut Out,
    n: usize,
    pre: &[State],
    claim: &Running,
    columns: &[Vec<usize>],
) -> Running {
    let packs = n / PACK;
    let rows = 16 * packs;
    let row_eq = eq_all(&claim.point);
    assert_eq!(row_eq.len(), rows);
    let state = |row: usize, i: usize| &pre[(row / packs) * n + PACK * (row % packs) + i];

    // The product polynomial: the weighted sum of the rows' unprojected chi on embeddings.
    let ones = RMFE_EMBED.iter().fold(0u64, |acc, &e| acc ^ u64::from(e));
    let mut product = [F::ZERO; PRODUCT_BITS];
    for (row, &weight) in row_eq.iter().enumerate() {
        let embedded: Vec<u64> = (0..BITS)
            .map(|j| {
                (0..PACK)
                    .filter(|&i| bit(state(row, i), j))
                    .fold(0u64, |acc, i| acc ^ u64::from(RMFE_EMBED[i]))
            })
            .collect();
        let mut sums = [F::ZERO; PRODUCT_BITS];
        for j in 0..BITS {
            let polynomial = clmul(ones, embedded[j])
                ^ clmul(ones ^ embedded[shift(j, 1)], embedded[shift(j, 2)]);
            for (c, sum) in sums.iter_mut().enumerate() {
                if polynomial >> c & 1 == 1 {
                    *sum += claim.weights[j];
                }
            }
        }
        for (total, sum) in product.iter_mut().zip(sums) {
            *total += weight * sum;
        }
    }
    for &coefficient in &product {
        out.send(coefficient);
    }
    let s = out.ch.sample();

    // At `s` an embedding is a field element: each instance weighs its unit embedding there.
    let mut powers = vec![F::ONE; 24];
    for b in 1..24 {
        powers[b] = powers[b - 1] * s;
    }
    let mu: Vec<F> = RMFE_EMBED
        .iter()
        .map(|&e| {
            (0..24)
                .filter(|b| e >> b & 1 == 1)
                .fold(F::ZERO, |acc, b| acc + powers[b])
        })
        .collect();
    let kappa = mu.iter().fold(F::ZERO, |acc, &x| acc + x);
    let mut table: Vec<Vec<F>> = (0..rows)
        .map(|row| {
            (0..BITS)
                .map(|j| {
                    (0..PACK)
                        .filter(|&i| bit(state(row, i), j))
                        .fold(F::ZERO, |acc, i| acc + mu[i])
                })
                .collect()
        })
        .collect();

    // The rows: one variable at a time, the equality factor of bound variables in `scale`.
    let mut scale = F::ONE;
    let mut point = Vec::new();
    for (i, &r) in claim.point.iter().enumerate() {
        let rest = eq_all(&claim.point[i + 1..]);
        let (mut zero, mut one, mut infinity) = (F::ZERO, F::ZERO, F::ZERO);
        for (b, &weight) in rest.iter().enumerate() {
            let (low, high) = (&table[2 * b], &table[2 * b + 1]);
            let slope: Vec<F> = low.iter().zip(high).map(|(&x, &y)| x + y).collect();
            zero += weight * relation(low, kappa, &claim.weights);
            one += weight * relation(high, kappa, &claim.weights);
            infinity += weight
                * (0..BITS).fold(F::ZERO, |acc, j| {
                    acc + claim.weights[j] * slope[shift(j, 1)] * slope[shift(j, 2)]
                });
        }
        // The constant coefficient is recovered by the verifier.
        out.send(scale * (zero + one + infinity));
        out.send(scale * infinity);
        let rho = out.ch.sample();
        scale *= F::ONE + r + rho;
        table = (0..rest.len())
            .map(|b| {
                table[2 * b]
                    .iter()
                    .zip(&table[2 * b + 1])
                    .map(|(&x, &y)| x + rho * (x + y))
                    .collect()
            })
            .collect();
        point.push(rho);
    }

    // The positions, on the padded cube: the weights and the row at three column shifts.
    let cube = 1usize << LOCAL_VARS;
    let row = &table[0];
    let padded = |f: &dyn Fn(usize) -> F| -> Vec<F> {
        (0..cube)
            .map(|j| if j < BITS { f(j) } else { F::ZERO })
            .collect()
    };
    let mut w = padded(&|j: usize| claim.weights[j]);
    let mut t = [
        padded(&|j: usize| row[j]),
        padded(&|j: usize| row[shift(j, 1)]),
        padded(&|j: usize| row[shift(j, 2)]),
    ];
    let mut local = Vec::new();
    for _ in 0..LOCAL_VARS {
        let mut coefficients = [F::ZERO; 4];
        for b in 0..w.len() / 2 {
            let line = |v: &[F]| vec![v[2 * b], v[2 * b] + v[2 * b + 1]];
            let (t0, t1, t2) = (line(&t[0]), line(&t[1]), line(&t[2]));
            let scaled: Vec<F> = t0.iter().map(|&x| kappa * x).collect();
            let shifted = vec![kappa + t1[0], t1[1]];
            let mut inner = poly_mul(&shifted, &t2);
            inner[0] += scaled[0];
            inner[1] += scaled[1];
            for (c, x) in poly_mul(&line(&w), &inner).into_iter().enumerate() {
                coefficients[c] += x;
            }
        }
        // The linear coefficient is recovered by the verifier.
        for c in [0, 2, 3] {
            out.send(scale * coefficients[c]);
        }
        let rho = out.ch.sample();
        let fold = |v: &[F]| -> Vec<F> {
            (0..v.len() / 2)
                .map(|b| v[2 * b] + rho * (v[2 * b] + v[2 * b + 1]))
                .collect()
        };
        w = fold(&w);
        t = [fold(&t[0]), fold(&t[1]), fold(&t[2])];
        local.push(rho);
    }
    let ends = [t[0][0], t[1][0], t[2][0]];
    for &end in &ends {
        out.send(end);
    }
    let beta = out.ch.sample();

    // `ends[k] = sum_j eq[j] * row[j + k]`, so the batch weighs position `j + k` by `beta^k eq[j]`;
    // then the linear map moves the weights to the round's input.
    let eq = eq_all(&local);
    let mut before_chi_weights = vec![F::ZERO; BITS];
    for j in 0..BITS {
        before_chi_weights[j] += eq[j];
        before_chi_weights[shift(j, 1)] += beta * eq[j];
        before_chi_weights[shift(j, 2)] += beta * beta * eq[j];
    }
    Running {
        value: ends[0] + beta * ends[1] + beta * beta * ends[2],
        mu,
        point,
        weights: columns
            .iter()
            .map(|image| {
                image
                    .iter()
                    .fold(F::ZERO, |acc, &i| acc + before_chi_weights[i])
            })
            .collect(),
    }
}

/// A side or bottom claim awaiting its closing.
struct Open {
    mu: Vec<F>,
    pack: Vec<F>,
    weights: Vec<F>,
    parts: Vec<(Table, F)>,
}

/// Prove the chain reduction for `chains` at `instance`, from the definitions.
#[allow(clippy::too_many_lines)] // The whole reduction in protocol order.
pub(crate) fn prove(
    ch: &mut dyn Challenger,
    chains: &[Chain],
    instance: &[F],
    order: Order,
) -> (Vec<F>, ChainClaims) {
    let n = chains.len();
    assert_eq!(n, 1 << instance.len());
    bind(ch, ChainShape::new(instance.len()).unwrap());
    let tables = Tables::of(chains);
    let columns = linear_columns();
    let mut out = Out {
        ch,
        messages: Vec::new(),
    };

    // Start: every top lane as a word at the instance point.
    let records = eq_all(instance);
    let lane_value = |piece: usize, lane: usize| {
        records.iter().enumerate().fold(F::ZERO, |acc, (t, &w)| {
            acc + w * F::new(tables.top(piece, t)[lane], 0)
        })
    };
    let free: Vec<F> = (4..LANES)
        .map(|lane| lane_value(13, lane))
        .chain((17..LANES).map(|lane| lane_value(15, lane)))
        .collect();
    let draw_piece_and_lane = |out: &mut Out| -> (Vec<F>, Vec<F>) {
        let piece = (0..4).map(|_| out.ch.sample()).collect();
        let lane = (0..5).map(|_| out.ch.sample()).collect();
        (piece, lane)
    };
    let (piece, lane) = if order == Order::LanesAfterDraw {
        let drawn = draw_piece_and_lane(&mut out);
        for &value in &free {
            out.send(value);
        }
        drawn
    } else {
        for &value in &free {
            out.send(value);
        }
        draw_piece_and_lane(&mut out)
    };
    let (pieces, lanes) = (eq_all(&piece), eq_all(&lane));
    let top_part = |committed: bool| {
        let mut value = F::ZERO;
        for (m, &piece_weight) in pieces.iter().enumerate().take(16) {
            let held = match m {
                13 => 4,
                15 => 17,
                _ => LANES,
            };
            for (l, &lane_weight) in lanes.iter().enumerate().take(LANES) {
                if (l < held) == committed {
                    value += piece_weight * lane_weight * lane_value(m, l);
                }
            }
        }
        value
    };
    let top = top_part(true);
    out.send(top);
    let mut claim = Running {
        value: top + top_part(false),
        mu: eq_all(&instance[..4]),
        point: [&instance[4..], &piece[..]].concat(),
        weights: (0..BITS)
            .map(|j| lanes[j / 64] * F::new(1 << (j % 64), 0))
            .collect(),
    };

    // The state entering every round of every permutation of every record.
    let entering: Vec<Vec<State>> = chains
        .iter()
        .map(|chain| {
            let mut states = Vec::with_capacity(PERMUTATIONS * ROUNDS);
            for k in 0..PERMUTATIONS {
                let mut state = chain.inputs[k];
                for r in 0..ROUNDS {
                    states.push(state);
                    state = round(&state, r);
                }
            }
            states
        })
        .collect();

    // Piece `m` holds global rounds `12 m` to `12 m + 11`; layer `step` undoes round
    // `12 m + 11 - step`.
    for step in 0..LAYERS {
        let pre: Vec<State> = (0..16)
            .flat_map(|m| {
                let entering = &entering;
                (0..n).map(move |t| match scheduled_round(m, step) {
                    Some((k, r)) => before_chi(&entering[t][ROUNDS * k + r]),
                    None => [0; LANES],
                })
            })
            .collect();
        claim = layer(&mut out, n, &pre, &claim, &columns);
    }

    // The boundaries, after the last layer: piece `2 k` has reached the input of permutation
    // `k`, which is the output of permutation `k - 1` with block `k` absorbed. The absorbed
    // block leaves the claim; with the last block the sampler's input, the bottom of piece
    // 14, does too.
    let pack_vars = instance.len() - 4;
    let pieces = eq_all(&claim.point[pack_vars..]);
    let mut pending: Vec<Open> = Vec::new();
    let mut deferred = None;
    for k in 1..=6 {
        let (parts, factor) = if k == 6 {
            (
                vec![
                    (Table::Block(6), pieces[12]),
                    (Table::SamplerInput, pieces[14]),
                ],
                F::ONE,
            )
        } else {
            (vec![(Table::Block(k), F::ONE)], pieces[2 * k])
        };
        let packs = eq_all(&claim.point[..pack_vars]);
        let mut side = F::ZERO;
        for (p, &weight) in packs.iter().enumerate() {
            for i in 0..PACK {
                side += weight
                    * claim.mu[i]
                    * tables.record_value(&claim.weights, &parts, PACK * p + i);
            }
        }
        if order == Order::BoundaryAfterDraw && k == 1 {
            out.messages.push(side);
            deferred = Some(side);
        } else {
            out.send(side);
        }
        claim.value += factor * side;
        pending.push(Open {
            mu: claim.mu.clone(),
            pack: claim.point[..pack_vars].to_vec(),
            weights: claim.weights.clone(),
            parts,
        });
    }
    // What is left: block 0, cut `m - 1` under piece `m` of the challenge hash, and the
    // sampler's cut under piece 15.
    pending.push(Open {
        mu: claim.mu.clone(),
        pack: claim.point[..pack_vars].to_vec(),
        weights: claim.weights.clone(),
        parts: (0..14)
            .map(|m| {
                let table = if m == 0 {
                    Table::Block(0)
                } else {
                    Table::Cut(m - 1)
                };
                (table, pieces[m])
            })
            .chain([(Table::SamplerCut, pieces[15])])
            .collect(),
    });

    // Closings: the instances of a pack, one variable at a time.
    let mut closed = Vec::new();
    for open in pending {
        let packs = eq_all(&open.pack);
        let mut sums: Vec<F> = (0..PACK)
            .map(|i| {
                packs.iter().enumerate().fold(F::ZERO, |acc, (p, &weight)| {
                    acc + weight * tables.record_value(&open.weights, &open.parts, PACK * p + i)
                })
            })
            .collect();
        let mut mu = open.mu;
        let mut low = Vec::new();
        while sums.len() > 1 {
            let (mut zero, mut infinity) = (F::ZERO, F::ZERO);
            for b in 0..sums.len() / 2 {
                zero += mu[2 * b] * sums[2 * b];
                infinity += (mu[2 * b] + mu[2 * b + 1]) * (sums[2 * b] + sums[2 * b + 1]);
            }
            // The linear coefficient is recovered by the verifier.
            out.send(zero);
            out.send(infinity);
            let rho = out.ch.sample();
            if let Some(message) = deferred.take() {
                out.ch.observe(message);
            }
            let fold = |v: &[F]| -> Vec<F> {
                (0..v.len() / 2)
                    .map(|b| v[2 * b] + rho * (v[2 * b] + v[2 * b + 1]))
                    .collect()
            };
            sums = fold(&sums);
            mu = fold(&mu);
            low.push(rho);
        }
        out.send(sums[0]);
        closed.push(StateClaim {
            record: [&low[..], &open.pack[..]].concat(),
            weights: open.weights,
            parts: open.parts,
            value: sums[0],
        });
    }
    let bottoms = closed.pop().unwrap();
    (
        out.messages,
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
    )
}

#[test]
fn the_slow_helpers_agree_with_the_verifier_side_tables() {
    use crate::primitives::test_rng::Rng;
    let mut rng = Rng::new(77);
    let point = rng.ext_vec(5);
    assert_eq!(
        eq_all(&point),
        crate::primitives::multilinear::eq_table(&point)
    );
    for j in [0, 63, 64, 319, 320, 1599] {
        for k in 0..5 {
            assert_eq!(shift(j, k), crate::keccak::along(j, k));
        }
    }
    // The transposed linear map by columns equals the verifier's transpose.
    let weights = rng.ext_vec(BITS);
    let columns = linear_columns();
    let expected = crate::keccak::linear_transpose(&weights);
    for (j, image) in columns.iter().enumerate() {
        let sum = image.iter().fold(F::ZERO, |acc, &i| acc + weights[i]);
        assert_eq!(sum, expected[j], "position {j}");
    }
}
