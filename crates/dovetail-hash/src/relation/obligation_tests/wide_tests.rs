//! The refusals that exist only where the piece cube has idle slots and the sampler squeezes
//! twice.
use super::*;
use dovetail_keccak_gkr::{test_instance_weights, Draw};

/// Coordinates of a record within its pack of sixteen.
const INSTANCE_VARS: usize = 4;
/// Field elements of one closing of the chain: two per instance round, then the target.
const CLOSING_LEN: usize = 2 * INSTANCE_VARS + 1;

/// A transcript that keeps what a prover needs to write another last closing: the state
/// before the closing's first message and the product point of every layer.
struct Tap {
    inner: TestChallenger,
    /// The states before the last two observed field elements, the older first.
    before: [TestChallenger; 2],
    slot_draws: usize,
    seam: Option<TestChallenger>,
    product_points: Vec<F>,
}

impl Tap {
    fn new(inner: TestChallenger) -> Self {
        Self {
            before: [inner.clone(), inner.clone()],
            inner,
            slot_draws: 0,
            seam: None,
            product_points: Vec::new(),
        }
    }
}

impl Challenger for Tap {
    fn observe_label(&mut self, label: &[u8]) {
        self.inner.observe_label(label);
    }

    fn observe(&mut self, value: F) {
        self.before = [self.before[1].clone(), self.inner.clone()];
        self.inner.observe(value);
    }

    fn sample(&mut self) -> F {
        self.inner.sample()
    }

    fn sample_at(&mut self, draw: Draw) -> F {
        if draw == Draw::SlotRound {
            self.slot_draws += 1;
            // The first round of the closing of the bottoms, the last closing: its two
            // coefficients are the last two elements observed.
            if self.slot_draws == INSTANCE_VARS * PARAMS.boundaries() + 1 {
                self.seam = Some(self.before[0].clone());
            }
        }
        let value = self.inner.sample_at(draw);
        if draw == Draw::ProductPoint {
            self.product_points.push(value);
        }
        value
    }
}

/// The state the chain witness stores for `table` in `record`.
fn witness_state(source: &PreparedSource, table: Table, record: usize) -> State {
    let n = source.profile().records();
    let lanes = source.witness().table(table);
    std::array::from_fn(|lane| lanes[lane * n + record])
}

/// Per place of a pack, the claim's weighted sum over packs, parts and positions, with
/// the state of each table in each record given by `state_of`.
fn per_instance(
    claim: &StateClaim,
    records: usize,
    state_of: &dyn Fn(Table, usize) -> State,
) -> Vec<F> {
    let packs = query::eq_table(&claim.record[INSTANCE_VARS..]);
    assert_eq!(16 * packs.len(), records);
    let mut sums = vec![F::ZERO; 16];
    for (pack, &pack_weight) in packs.iter().enumerate() {
        for (place, sum) in sums.iter_mut().enumerate() {
            for &(table, scale) in &claim.parts {
                let state = state_of(table, 16 * pack + place);
                let inner = claim
                    .weights
                    .iter()
                    .enumerate()
                    .filter(|&(bit, _)| state[bit / 64] >> (bit % 64) & 1 != 0)
                    .fold(F::ZERO, |inner, (_, &weight)| inner + weight);
                *sum += pack_weight * scale * inner;
            }
        }
    }
    sums
}

fn halve(table: &[F], rho: F) -> Vec<F> {
    table
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| pair[0] + rho * (pair[0] + pair[1]))
        .collect()
}

/// The messages of a closing run honestly on the per-place sums `sums` under the instance
/// weights `mu`, from the transcript state `seam`: per round the coefficients of degree
/// zero and two, then the target.
fn closing(seam: &TestChallenger, mut sums: Vec<F>, mut mu: Vec<F>) -> Vec<F> {
    let mut ch = seam.clone();
    let mut value = dot(&sums, &mu);
    let mut messages = Vec::with_capacity(CLOSING_LEN);
    while sums.len() > 1 {
        let (mut zero, mut infinity) = (F::ZERO, F::ZERO);
        for (a, b) in sums.as_chunks::<2>().0.iter().zip(mu.as_chunks::<2>().0) {
            zero += a[0] * b[0];
            infinity += (a[0] + a[1]) * (b[0] + b[1]);
        }
        ch.observe(zero);
        ch.observe(infinity);
        messages.extend([zero, infinity]);
        let rho = ch.sample_at(Draw::SlotRound);
        value = zero + rho * (value + infinity + rho * infinity);
        sums = halve(&sums, rho);
        mu = halve(&mu, rho);
    }
    assert_eq!(value, sums[0] * mu[0]);
    messages.push(sums[0]);
    assert_eq!(messages.len(), CLOSING_LEN);
    messages
}

/// A source in which record [`ALTERED`] starts its second sampler permutation from the
/// first one's output with the capacity lanes cleared, with every record's actual input
/// of that permutation.
fn cleared_capacity_source() -> (PreparedSource, Vec<State>) {
    let records = signed_records(SET, 64, 77);
    let mut inputs = inputs_of(&records);
    accepted(&source_of(&inputs));
    let second = HASH_BLOCKS + 1;
    let mut edges = edges_of(&records[ALTERED]);
    let output = edges[second - 1].1;
    assert_eq!(edges[second].0, output);
    edges[second].0[17..].fill(0);
    assert_ne!(edges[second].0, output);
    edges[second].1 = permute(&edges[second].0);
    inputs[ALTERED] = record_with(&records[ALTERED], &edges);
    let source = source_of(&inputs);
    // The source commits the first squeeze output whole, capacity lanes included.
    for (lane, &word) in output.iter().enumerate() {
        let held = lane_word(&source, ALTERED, sampler_cut_start(1) + 64 * lane);
        assert_eq!(held, word, "lane {lane}");
    }
    let actual = inputs
        .iter()
        .map(|record| record.inputs()[second])
        .collect();
    (source, actual)
}

/// Obligation 2 at the sampler's continuation. The second squeeze of one record starts
/// from a state with cleared capacity. With the honest prover's messages the chain refuses
/// at the closing of the bottoms, because that prover sums the committed output. A prover
/// that closes the bottoms on the states its layers really start from is accepted by the
/// chain: nothing in the chain ties that bottom to the top before it. The bottoms claim is
/// then false of the one committed cut, the tops claim is true of it, and the final check
/// of the dense reduction (`reduce::verify`) refuses.
#[test]
fn a_second_squeeze_from_a_cleared_capacity_is_refused_by_the_one_committed_cut() {
    let (source, actual) = cleared_capacity_source();
    let profile = *source.profile();
    let owner = fixed_owner(profile);
    let mut tap = Tap::new(challenger());
    bind(&mut tap, profile, &owner, source.mus(), Inputs::Unbound);
    let instance = instance_point(&mut tap, profile);
    let (mut permutation, own) = chain::prove_chain(&mut tap, source.witness(), &instance).unwrap();
    let shape = profile.shape();
    let (_, replayed) = chain_replay(profile, &owner, source.mus(), shape, &permutation);
    assert_eq!(replayed.err(), Some(VerifierError::KeccakChainClosing));

    // The control of the sums: on the witness's own tables they fold to the target the
    // honest prover sent.
    let n = profile.records();
    let stored = |table: Table, record: usize| witness_state(&source, table, record);
    let low = query::eq_table(&own.bottoms.record[..INSTANCE_VARS]);
    assert_eq!(
        dot(&per_instance(&own.bottoms, n, &stored), &low),
        own.bottoms.value
    );

    let started = |table: Table, record: usize| {
        if table == Table::SamplerContinuation {
            actual[record]
        } else {
            witness_state(&source, table, record)
        }
    };
    let sums = per_instance(&own.bottoms, n, &started);
    let mu = test_instance_weights(*tap.product_points.last().unwrap());
    let forged = closing(tap.seam.as_ref().unwrap(), sums, mu);
    let kept = permutation.len() - CLOSING_LEN;
    permutation.truncate(kept);
    permutation.extend(forged);

    // The chain accepts, and only the closed bottoms claim differs from the honest one.
    let (mut ch, replayed) = chain_replay(profile, &owner, source.mus(), shape, &permutation);
    let claims = replayed.unwrap();
    assert_eq!(
        (&claims.tops, &claims.boundaries),
        (&own.tops, &own.boundaries)
    );
    assert_eq!(claims.bottoms.parts, own.bottoms.parts);
    assert_ne!(claims.bottoms.value, own.bottoms.value);
    let queries = build_queries(&claims, source.mus()).unwrap();
    let folded = folds(&source, &queries);
    assert_eq!(missed(&queries, &folded), [BOTTOMS]);
    let proof = dense_side(&mut ch, permutation, &queries, &folded);
    assert_eq!(
        verify(&profile, &owner, source.mus(), &proof, &mut challenger()).err(),
        Some(Error::SourceValueMismatch)
    );
}

/// Obligation 1, refusal. The honest top value is the sum over the committed tops of the
/// active pieces alone, and the verifier's weights at the drawn point are those of
/// [`expected_top_weights`]. A top value shifted by what a nonzero word in an idle slot
/// would add at that point is refused by the first layer's product check of the chain
/// (`VerifierError::KeccakProduct`), the first check after the top value is read: the
/// verifier fixes idle tops to zero and takes the top value as sent.
#[test]
fn a_top_value_shifted_onto_an_idle_slot_is_refused_at_the_first_layer() {
    let source = signed_source(64, 61);
    let profile = *source.profile();
    let owner = fixed_owner(profile);
    let proof = accepted(&source);
    let (_, permutation, claims) = chain_side(&source, &owner);
    assert_eq!(permutation, proof.permutation);
    let tops = active_tops();
    let top = &claims.tops;
    let (pieces, lanes) = (query::eq_table(&top.piece), query::eq_table(&top.lane));
    let mut value = F::ZERO;
    for (row, &row_weight) in query::eq_table(&top.instance).iter().enumerate() {
        for (&(base, held), &piece_weight) in tops.iter().zip(&pieces) {
            for (lane, &lane_weight) in lanes.iter().enumerate().take(held) {
                let word = F::new(lane_word(&source, row, base + 64 * lane), 0);
                value += row_weight * piece_weight * lane_weight * word;
            }
        }
    }
    assert_eq!(value, top.value);
    let query = query::top_query(top).unwrap();
    assert_eq!(query.weights, expected_top_weights(&top.piece, &top.lane));
    assert_eq!(query.target, top.value);

    let shape = profile.shape();
    for (slot, &idle) in pieces.iter().enumerate().skip(tops.len()) {
        let shift = idle * lanes[0];
        assert_ne!(shift, F::ZERO, "slot {slot}");
        let mut bad = proof.clone();
        bad.permutation[PARAMS.free_lanes()] += shift;
        let (_, replayed) = chain_replay(profile, &owner, source.mus(), shape, &bad.permutation);
        assert_eq!(
            replayed.err(),
            Some(VerifierError::KeccakProduct),
            "slot {slot}"
        );
        assert_eq!(
            verify(&profile, &owner, source.mus(), &bad, &mut challenger()).err(),
            Some(Error::Permutation),
            "slot {slot}"
        );
    }
}
