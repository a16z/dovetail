#![allow(clippy::wildcard_imports)]
use super::*;
use crate::arithmetic::round;
use crate::layout::BITS;
use dovetail_keccak_gkr::TestChallenger;

fn source(seed: u64) -> (Vec<F>, Vec<F>) {
    // One record: the folded view is the record's bits themselves.
    let mut state = seed | 1;
    let mut bits = Vec::with_capacity(BITS);
    let mut weights = Vec::with_capacity(BITS);
    for i in 0..BITS {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        bits.push(if state >> 33 & 1 == 1 {
            F::ONE
        } else {
            F::ZERO
        });
        weights.push(F::new(state ^ i as u64, state.rotate_left(17)));
    }
    (bits, weights)
}

fn query(weights: Vec<F>, target: F) -> Query {
    Query {
        outer: Vec::new(),
        weights,
        target,
    }
}

fn dot(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).fold(F::ZERO, |acc, (&a, &b)| acc + a * b)
}

/// `count` true queries on `count` different tables.
fn instance(count: usize, seed: u64) -> (Vec<Query>, Vec<Vec<F>>) {
    (0..count as u64)
        .map(|j| {
            let (bits, weights) = source(seed + 2 * j);
            let target = dot(&bits, &weights);
            (query(weights, target), bits)
        })
        .unzip()
}

/// What a transcript saw, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Seen {
    Label(Vec<u8>),
    Element(F),
    Plain(F),
    Round(F),
}

/// A challenger that records every operation and hands it on.
#[derive(Default)]
struct Recorder {
    inner: TestChallenger,
    seen: Vec<Seen>,
}

impl Challenger for Recorder {
    fn observe_label(&mut self, label: &[u8]) {
        self.seen.push(Seen::Label(label.to_vec()));
        self.inner.observe_label(label);
    }

    fn observe(&mut self, x: F) {
        self.seen.push(Seen::Element(x));
        self.inner.observe(x);
    }

    fn sample(&mut self) -> F {
        let value = self.inner.sample();
        self.seen.push(Seen::Plain(value));
        value
    }

    fn sample_at(&mut self, draw: Draw) -> F {
        assert_eq!(draw, Draw::ReductionRound);
        let value = self.inner.sample_at(draw);
        self.seen.push(Seen::Round(value));
        value
    }
}

#[test]
fn parallel_rounds_match_scalar_messages_and_folds() {
    let check = || {
        let (mut a, mut b) = source(23);
        while a.len() > 1 {
            let half = a.len() / 2;
            let expected = (0..half).fold([F::ZERO; 2], |mut sum, i| {
                sum[0] += a[i] * b[i];
                sum[1] += (a[i] + a[half + i]) * (b[i] + b[half + i]);
                sum
            });
            assert_eq!(round(&a, &b), expected);
            let r = F::new(7, 11);
            for table in [&mut a, &mut b] {
                let expected: Vec<_> = (0..half)
                    .map(|i| table[i] + r * (table[i] + table[half + i]))
                    .collect();
                fold(table, r);
                assert_eq!(*table, expected);
            }
        }
    };
    for workers in [1, 2, 16] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(check);
    }
}

#[test]
fn prover_and_verifier_agree_on_point_weight_and_value() {
    for count in [1, 3, 8] {
        let (queries, tables) = instance(count, 7);
        let mut ch = TestChallenger::default();
        let (messages, proved) = prove(&queries, &tables, &mut ch).unwrap();
        assert_eq!(messages.len(), message_len(count));
        assert_eq!(messages.len(), 2 * LOG_BITS + count);
        let mut ch = TestChallenger::default();
        let checked = verify(&queries, &messages, &mut ch).unwrap();
        assert_eq!(proved, checked);
        assert_eq!(proved.len(), count);
        // One within-record point, held by every obligation.
        assert_eq!(proved[0].bit_point.len(), LOG_BITS);
        for reduction in &proved {
            assert_eq!(reduction.bit_point, proved[0].bit_point);
        }
    }
}

// The declared values against their plain definition: the source table of each
// query evaluated at the shared point, by the equality table and no fold. The
// round messages against the per-query sumchecks at the same challenges: each
// is the combination, under the drawn coefficients, of the messages that a
// separate sumcheck of each query sends.
#[test]
fn merged_messages_and_end_values_match_the_separate_reductions() {
    let count = 3;
    let (queries, tables) = instance(count, 29);
    let mut ch = TestChallenger::default();
    let (messages, proved) = prove(&queries, &tables, &mut ch).unwrap();
    let point = &proved[0].bit_point;
    let equality = eq_table(point);
    for ((reduction, table), q) in proved.iter().zip(&tables).zip(&queries) {
        assert_eq!(reduction.source_value, dot(table, &equality));
        assert_eq!(reduction.final_weight, dot(&q.weights, &equality));
        assert_eq!(reduction.initial, q.target);
    }
    // The coefficients, drawn again on a transcript with the same prefix.
    let initials: Vec<F> = queries.iter().map(|q| q.target).collect();
    let mut ch = TestChallenger::default();
    let (coefficients, start) = open(&mut ch, &initials);
    assert_eq!(start, dot(&coefficients, &initials));
    // Each query alone, at the merged reduction's challenges in round order.
    let mut separate = vec![[F::ZERO; 2]; LOG_BITS];
    for ((q, table), &coefficient) in queries.iter().zip(&tables).zip(&coefficients) {
        let mut a = table.clone();
        let mut b = q.weights.clone();
        let mut claim = q.target;
        for (index, &r) in point.iter().rev().enumerate() {
            let message = round(&a, &b);
            separate[index][0] += coefficient * message[0];
            separate[index][1] += coefficient * message[1];
            claim = next_claim(claim, message, r);
            fold(&mut a, r);
            fold(&mut b, r);
        }
        assert_eq!(claim, a[0] * b[0]);
    }
    for (index, expected) in separate.iter().enumerate() {
        assert_eq!(
            &messages[2 * index..2 * index + 2],
            expected,
            "round {index}"
        );
    }
}

#[test]
fn a_wrong_target_is_rejected_on_both_sides() {
    let count = 8;
    let (honest, tables) = instance(count, 9);
    let mut ch = TestChallenger::default();
    let (messages, _) = prove(&honest, &tables, &mut ch).unwrap();
    for position in 0..count {
        let mut queries = honest.clone();
        queries[position].target += F::ONE;
        let mut ch = TestChallenger::default();
        assert_eq!(
            prove(&queries, &tables, &mut ch).err(),
            Some(Error::TargetMismatch),
            "query {position}"
        );
        // The verifier starts from the targets it holds, so honest messages for another
        // value fail the final check.
        let mut ch = TestChallenger::default();
        assert_eq!(
            verify(&queries, &messages, &mut ch).err(),
            Some(Error::SourceValueMismatch),
            "query {position}"
        );
    }
}

// The source of exactly one query misses its target and every message is the
// honest one for the source as it is: the replay refuses, for each position.
#[test]
fn an_unguarded_proof_of_one_false_query_is_rejected() {
    let count = 8;
    let (queries, honest) = instance(count, 31);
    for position in 0..count {
        let mut tables = honest.clone();
        tables[position][5] += F::ONE;
        assert_ne!(queries[position].weights[5], F::ZERO);
        let mut ch = TestChallenger::default();
        let (messages, _) = prove_unguarded(&queries, &tables, &mut ch).unwrap();
        let mut ch = TestChallenger::default();
        assert_eq!(
            verify(&queries, &messages, &mut ch).err(),
            Some(Error::SourceValueMismatch),
            "query {position}"
        );
    }
}

#[test]
fn every_mutated_message_is_rejected() {
    let count = 8;
    let (queries, tables) = instance(count, 11);
    let mut ch = TestChallenger::default();
    let (messages, _) = prove(&queries, &tables, &mut ch).unwrap();
    // No initial value is sent: the first 30 elements are round messages and the
    // last eight the declared source values. One changed element, round message or
    // declared value, fails the final check.
    for index in 0..messages.len() {
        let mut bad = messages.clone();
        bad[index] += F::ONE;
        let mut ch = TestChallenger::default();
        assert_eq!(
            verify(&queries, &bad, &mut ch).err(),
            Some(Error::SourceValueMismatch),
            "message {index}"
        );
    }
}

// The final check reads the declared values through their combination alone.
// Two of them, each moved by the other's coefficient times its final weight,
// combine as before: the replay accepts, by the form of the check, and
// returns both false values as obligations. Their refusal is the batching
// reduction's, which gives each obligation a scalar of its own.
#[test]
fn two_compensating_end_values_pass_and_stay_obligations() {
    let count = 8;
    let (queries, tables) = instance(count, 37);
    let mut ch = TestChallenger::default();
    let (messages, proved) = prove(&queries, &tables, &mut ch).unwrap();
    let initials: Vec<F> = queries.iter().map(|q| q.target).collect();
    let mut ch = TestChallenger::default();
    let (coefficients, _) = open(&mut ch, &initials);
    let values = 2 * LOG_BITS;
    for (left, right) in [(0, 1), (2, 7), (6, 3)] {
        let scale = |j: usize| coefficients[j] * proved[j].final_weight;
        assert_ne!(scale(left), F::ZERO);
        assert_ne!(scale(right), F::ZERO);
        let mut changed = messages.clone();
        changed[values + left] += scale(right);
        changed[values + right] += scale(left);
        let mut ch = TestChallenger::default();
        let checked = verify(&queries, &changed, &mut ch).unwrap();
        assert_eq!(checked.len(), count);
        for (j, (found, honest)) in checked.iter().zip(&proved).enumerate() {
            assert_eq!(found.bit_point, honest.bit_point);
            assert_eq!(
                found.source_value != honest.source_value,
                j == left || j == right,
                "query {j}"
            );
        }
    }
}

#[test]
fn a_truncated_or_extended_proof_is_rejected() {
    let count = 8;
    let (queries, tables) = instance(count, 13);
    let mut ch = TestChallenger::default();
    let (messages, _) = prove(&queries, &tables, &mut ch).unwrap();
    assert_eq!(messages.len(), 38);
    let mut short = messages.clone();
    short.pop();
    let mut long = messages;
    long.push(F::ONE);
    for bad in [short, long] {
        // The length is refused before any transcript operation.
        let mut ch = Recorder::default();
        assert_eq!(
            verify(&queries, &bad, &mut ch).err(),
            Some(Error::ProofLength)
        );
        assert_eq!(ch.seen.len(), 0);
    }
}

#[test]
fn a_zero_weight_query_still_yields_an_obligation() {
    let (mut queries, tables) = instance(3, 17);
    queries[1] = query(vec![F::ZERO; BITS], F::ZERO);
    let mut ch = TestChallenger::default();
    let (messages, proved) = prove(&queries, &tables, &mut ch).unwrap();
    assert_eq!(proved[1].final_weight, F::ZERO);
    let mut ch = TestChallenger::default();
    let checked = verify(&queries, &messages, &mut ch).unwrap();
    // The obligation survives: the point and value are still returned, and
    // the opening layer must discharge them.
    assert_eq!(checked.len(), 3);
    assert_eq!(checked[1].bit_point.len(), LOG_BITS);
    assert_eq!(checked[1].source_value, proved[1].source_value);
    // The declared value of that query is outside the final check: a changed
    // one is accepted here and returned as it was sent.
    let mut changed = messages.clone();
    changed[2 * LOG_BITS + 1] += F::ONE;
    let mut ch = TestChallenger::default();
    let checked = verify(&queries, &changed, &mut ch).unwrap();
    assert_eq!(checked[1].source_value, proved[1].source_value + F::ONE);
}

// Two of the eight queries are one and the same: equal tables, equal weights
// and an equal target, so they end at one point with one final weight. Eight
// obligations come out, the two equal queries each with its own. A declared
// value of one of them alone is under the final check; the two moved together
// by one amount are under it as well, since their coefficients differ. Moved
// by each other's coefficient they pass, and the replay returns two different
// values at one point as two obligations, which is the batching reduction's
// to refuse.
#[test]
fn coinciding_queries_yield_an_obligation_each() {
    let count = 8;
    let (first, second) = (2, 5);
    let (mut queries, mut tables) = instance(count, 53);
    queries[second] = queries[first].clone();
    tables[second] = tables[first].clone();
    let mut ch = TestChallenger::default();
    let (messages, proved) = prove(&queries, &tables, &mut ch).unwrap();
    assert_eq!(messages.len(), message_len(count));
    assert_eq!(proved.len(), count);
    assert_eq!(proved[first], proved[second]);
    let mut ch = TestChallenger::default();
    let checked = verify(&queries, &messages, &mut ch).unwrap();
    assert_eq!(checked, proved);
    let equality = eq_table(&checked[0].bit_point);
    for (j, (reduction, table)) in checked.iter().zip(&tables).enumerate() {
        assert_eq!(reduction.bit_point, checked[0].bit_point, "query {j}");
        assert_eq!(reduction.source_value, dot(table, &equality), "query {j}");
    }
    let initials: Vec<F> = queries.iter().map(|q| q.target).collect();
    let mut ch = TestChallenger::default();
    let (coefficients, _) = open(&mut ch, &initials);
    assert_ne!(coefficients[first], coefficients[second]);
    let weight = proved[first].final_weight;
    assert_ne!(weight, F::ZERO);
    assert_ne!(coefficients[first], F::ZERO);
    assert_ne!(coefficients[second], F::ZERO);
    let values = 2 * LOG_BITS;
    // One of the two alone, and both by one amount.
    for moved in [vec![first], vec![second], vec![first, second]] {
        let mut changed = messages.clone();
        for &j in &moved {
            changed[values + j] += F::ONE;
        }
        let mut ch = TestChallenger::default();
        assert_eq!(
            verify(&queries, &changed, &mut ch).err(),
            Some(Error::SourceValueMismatch),
            "moved {moved:?}"
        );
    }
    // Each by the other's coefficient: the combination is as before.
    let mut changed = messages.clone();
    changed[values + first] += coefficients[second];
    changed[values + second] += coefficients[first];
    let mut ch = TestChallenger::default();
    let checked = verify(&queries, &changed, &mut ch).unwrap();
    assert_eq!(checked.len(), count);
    assert_ne!(checked[first].source_value, checked[second].source_value);
    for (j, (found, honest)) in checked.iter().zip(&proved).enumerate() {
        assert_eq!(found.bit_point, honest.bit_point, "query {j}");
        assert_eq!(found.final_weight, honest.final_weight, "query {j}");
        assert_eq!(
            found.source_value != honest.source_value,
            j == first || j == second,
            "query {j}"
        );
        assert_eq!(
            found.source_value,
            changed[values + j],
            "the obligation of query {j} is the value as sent"
        );
    }
}

/// A challenger whose plain draw number `zero` is the zero element. The inner
/// transcript still makes the draw, so every other challenge is its own.
struct ZeroDraw {
    inner: TestChallenger,
    zero: usize,
    plain: usize,
}

impl ZeroDraw {
    fn new(zero: usize) -> Self {
        Self {
            inner: TestChallenger::default(),
            zero,
            plain: 0,
        }
    }
}

impl Challenger for ZeroDraw {
    fn observe_label(&mut self, label: &[u8]) {
        self.inner.observe_label(label);
    }

    fn observe(&mut self, x: F) {
        self.inner.observe(x);
    }

    fn sample(&mut self) -> F {
        let value = self.inner.sample();
        let index = self.plain;
        self.plain += 1;
        if index == self.zero {
            F::ZERO
        } else {
            value
        }
    }

    fn sample_at(&mut self, draw: Draw) -> F {
        self.inner.sample_at(draw)
    }
}

// A coefficient that is drawn as zero drops no obligation. The query of that
// coefficient is outside the final check, whatever its declared value; the
// replay still returns eight obligations, and that query's carries the point,
// the final weight and the declared value as sent, true or changed.
#[test]
fn a_zero_coefficient_drops_no_obligation() {
    let count = 8;
    let (queries, tables) = instance(count, 59);
    let initials: Vec<F> = queries.iter().map(|q| q.target).collect();
    let values = 2 * LOG_BITS;
    for zero in 0..count {
        let mut ch = ZeroDraw::new(zero);
        let (coefficients, _) = open(&mut ch, &initials);
        assert_eq!(coefficients[zero], F::ZERO);
        assert_eq!(
            coefficients.iter().filter(|&&c| c == F::ZERO).count(),
            1,
            "coefficient {zero}"
        );
        let mut ch = ZeroDraw::new(zero);
        let (messages, proved) = prove(&queries, &tables, &mut ch).unwrap();
        assert_eq!(proved.len(), count);
        let mut ch = ZeroDraw::new(zero);
        let checked = verify(&queries, &messages, &mut ch).unwrap();
        assert_eq!(checked, proved);
        let equality = eq_table(&checked[0].bit_point);
        for (j, (reduction, table)) in checked.iter().zip(&tables).enumerate() {
            assert_eq!(reduction.bit_point.len(), LOG_BITS, "query {j}");
            assert_eq!(reduction.source_value, dot(table, &equality), "query {j}");
            assert_eq!(
                reduction.final_weight,
                dot(&queries[j].weights, &equality),
                "query {j}"
            );
        }
        // The declared value behind the zero coefficient, changed: accepted by
        // the form of the final check and returned as sent.
        let mut changed = messages.clone();
        changed[values + zero] += F::ONE;
        let mut ch = ZeroDraw::new(zero);
        let checked = verify(&queries, &changed, &mut ch).unwrap();
        assert_eq!(checked.len(), count);
        for (j, (found, honest)) in checked.iter().zip(&proved).enumerate() {
            assert_eq!(found.bit_point, honest.bit_point, "query {j}");
            assert_eq!(found.final_weight, honest.final_weight, "query {j}");
            assert_eq!(
                found.source_value != honest.source_value,
                j == zero,
                "coefficient {zero}, query {j}"
            );
        }
        assert_eq!(checked[zero].source_value, changed[values + zero]);
        // A declared value behind another coefficient is still under the check.
        let other = (zero + 1) % count;
        assert_ne!(coefficients[other] * proved[other].final_weight, F::ZERO);
        let mut changed = messages.clone();
        changed[values + other] += F::ONE;
        let mut ch = ZeroDraw::new(zero);
        assert_eq!(
            verify(&queries, &changed, &mut ch).err(),
            Some(Error::SourceValueMismatch),
            "coefficient {zero}, query {other}"
        );
    }
}

// The order of the transcript on both sides: the label, the count and the
// targets, then one plain draw per query with nothing between them, then per
// round two elements and one classed draw, then the declared values.
#[test]
fn the_coefficients_follow_the_targets_and_precede_every_round_message() {
    let count = 8;
    let (queries, tables) = instance(count, 19);
    let mut proving = Recorder::default();
    let (messages, _) = prove(&queries, &tables, &mut proving).unwrap();
    let mut verifying = Recorder::default();
    verify(&queries, &messages, &mut verifying).unwrap();
    assert_eq!(proving.seen, verifying.seen);
    let seen = &verifying.seen;
    assert_eq!(seen.len(), 2 + count + count + 3 * LOG_BITS + count);
    assert_eq!(seen[0], Seen::Label(LABEL.to_vec()));
    assert_eq!(seen[1], Seen::Element(F::new(count as u64, 0)));
    for (j, q) in queries.iter().enumerate() {
        assert_eq!(seen[2 + j], Seen::Element(q.target));
        assert!(matches!(seen[2 + count + j], Seen::Plain(_)), "draw {j}");
    }
    let rounds = 2 + 2 * count;
    for index in 0..LOG_BITS {
        let at = rounds + 3 * index;
        assert_eq!(seen[at], Seen::Element(messages[2 * index]));
        assert_eq!(seen[at + 1], Seen::Element(messages[2 * index + 1]));
        assert!(matches!(seen[at + 2], Seen::Round(_)), "round {index}");
    }
    for j in 0..count {
        assert_eq!(
            seen[rounds + 3 * LOG_BITS + j],
            Seen::Element(messages[2 * LOG_BITS + j])
        );
    }
}

// The coefficients are different draws, and every one of them depends on every
// target: a changed target of any query changes all of them.
#[test]
fn every_coefficient_depends_on_every_target() {
    let count = 8;
    let (queries, _) = instance(count, 41);
    let initials: Vec<F> = queries.iter().map(|q| q.target).collect();
    let mut ch = TestChallenger::default();
    let (coefficients, _) = open(&mut ch, &initials);
    assert_eq!(coefficients.len(), count);
    for (j, left) in coefficients.iter().enumerate() {
        for right in &coefficients[..j] {
            assert_ne!(left, right);
        }
    }
    for position in 0..count {
        let mut changed = initials.clone();
        changed[position] += F::ONE;
        let mut ch = TestChallenger::default();
        let (other, _) = open(&mut ch, &changed);
        for (j, (left, right)) in coefficients.iter().zip(&other).enumerate() {
            assert_ne!(left, right, "target {position}, coefficient {j}");
        }
    }
}

// Keep every observation except the parameter-set label fixed.
#[test]
fn messages_under_another_parameter_set_label_are_rejected() {
    let count = 8;
    let (queries, tables) = instance(count, 43);
    let initials: Vec<F> = queries.iter().map(|q| q.target).collect();
    let mut ch = TestChallenger::default();
    ch.observe_label(b"dovetail/mldsa65/dense-source-reductions/v1");
    ch.observe(F::new(count as u64, 0));
    for &value in &initials {
        ch.observe(value);
    }
    let coefficients: Vec<F> = initials.iter().map(|_| ch.sample()).collect();
    let mut claim = dot(&coefficients, &initials);
    let mut sources = tables.clone();
    let mut weights: Vec<Vec<F>> = queries.iter().map(|q| q.weights.clone()).collect();
    let mut messages = Vec::new();
    for _ in 0..LOG_BITS {
        let message = combined_round(&coefficients, &sources, &weights);
        messages.extend(message);
        let r = exchange_round(&mut ch, message, &mut claim);
        for table in sources.iter_mut().chain(weights.iter_mut()) {
            fold(table, r);
        }
    }
    messages.extend(sources.iter().map(|a| a[0]));
    assert_eq!(messages.len(), message_len(count));
    let mut ch = TestChallenger::default();
    assert_eq!(
        verify(&queries, &messages, &mut ch).err(),
        Some(Error::SourceValueMismatch)
    );
}

// The replay returns every obligation even with one false value
// behind a shifted last round, and two false values behind honest rounds.
#[test]
fn forged_originals_pass_the_replay_with_the_selected_values_false() {
    let count = 8;
    let (queries, tables) = instance(count, 47);
    let initials: Vec<_> = queries.iter().map(|q| q.target).collect();
    let (coefficients, _) = open(&mut TestChallenger::default(), &initials);
    let (honest, _) = prove(&queries, &tables, &mut TestChallenger::default()).unwrap();
    let values = 2 * LOG_BITS;
    for pair in [false, true] {
        let mut messages = honest.clone();
        if !pair {
            messages[values - 2] += F::ONE;
        }
        // Changing the final constant also changes the last challenge.
        let mut ch = TestChallenger::default();
        let (_, mut claim) = open(&mut ch, &initials);
        let mut point: Vec<_> = messages[..values]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|m| exchange_round(&mut ch, [m[0], m[1]], &mut claim))
            .collect();
        point.reverse();
        let equality = eq_table(&point);
        let finals: Vec<_> = queries.iter().map(|q| dot(&q.weights, &equality)).collect();
        let actual: Vec<_> = tables.iter().map(|t| dot(t, &equality)).collect();
        assert_eq!(
            claim + combine(&coefficients, &finals, &actual),
            if pair { F::ZERO } else { F::ONE }
        );
        let scale = |j: usize| coefficients[j] * finals[j];
        for selected in 0..count {
            messages[values..].copy_from_slice(&actual);
            assert_ne!(scale(selected), F::ZERO);
            if pair {
                let partner = (selected + 1) % count;
                messages[values + selected] += scale(partner);
                messages[values + partner] += scale(selected);
            } else {
                messages[values + selected] += scale(selected).inv();
            }
            let checked = verify(&queries, &messages, &mut TestChallenger::default()).unwrap();
            assert_eq!(
                checked,
                obligations(&initials, &point, &finals, &messages[values..])
            );
            for (j, (reduction, table)) in checked.iter().zip(&tables).enumerate() {
                let false_value = j == selected || (pair && j == (selected + 1) % count);
                assert_eq!(
                    reduction.source_value != dot(table, &equality),
                    false_value,
                    "selected {selected}, pair {pair}, query {j}"
                );
            }
        }
    }
}
