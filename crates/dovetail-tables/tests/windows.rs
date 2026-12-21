//! Use alpha=0 and vary coefficient 1 to isolate range checks from the
//! collapsed identity. These are constraint tests, not signature fixtures.
#![forbid(unsafe_code)]
// Match related row and column names to the witness equations.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]

use dovetail_mldsa::params::{D_DROPPED_BITS, RING_DEGREE};
use dovetail_mldsa::{params::Q, ParameterSet};
use dovetail_tables::relation::{
    Error as StatementError, Part as StatementPart, PROVEN_QUOTIENT_WINDOW,
};
use dovetail_tables::witness::*;

fn zero_row(set: ParameterSet) -> (RowPublic, RowWitness) {
    let p = set.params();
    let mut c = [0; RING_DEGREE];
    c[..p.tau() as usize].fill(1);
    let public = RowPublic {
        key: std::sync::Arc::new(
            KeyPublic::new(
                set,
                vec![vec![[0; RING_DEGREE]; p.l()]; p.k()],
                vec![[0; RING_DEGREE]; p.k()],
            )
            .unwrap(),
        ),
        c,
        w1_prime: vec![[0; RING_DEGREE]; p.k()],
    };
    let w = RowWitness {
        z: vec![[0; RING_DEGREE]; p.l()],
        w_approx: vec![[0; RING_DEGREE]; p.k()],
        hints: vec![[0; RING_DEGREE]; p.k()],
        v: vec![[0; RING_DEGREE]; p.k()],
        r0: vec![[0; RING_DEGREE]; p.k()],
        r1: vec![[0; RING_DEGREE]; p.k()],
        e: vec![[0; RING_DEGREE]; p.k()],
        s: vec![[0; RING_DEGREE]; p.k()],
        u: vec![[0; RING_DEGREE]; p.k()],
    };
    (public, w)
}

fn accept(p: &RowPublic, w: &RowWitness) {
    check_row(&ProverKey::new(std::sync::Arc::clone(&p.key)), p, w, 0).unwrap();
}

fn reject(p: &RowPublic, w: &RowWitness, name: Part) {
    assert_eq!(
        check_row(&ProverKey::new(std::sync::Arc::clone(&p.key)), p, w, 0),
        Err(Error::Window(name))
    );
}

fn reject_public(p: &RowPublic, w: &RowWitness, part: StatementPart) {
    let expected = StatementError::Window(part);
    assert_eq!(p.validate(), Err(expected));
    assert_eq!(
        check_row(&ProverKey::new(std::sync::Arc::clone(&p.key)), p, w, 0),
        Err(Error::Statement(expected))
    );
}

#[test]
fn response_boundaries() {
    for set in ParameterSet::ALL {
        let (p, mut w) = zero_row(set);
        let bound = (set.params().gamma1() - set.params().beta()).cast_signed();
        for sign in [-1, 1] {
            w.z[0][1] = sign * (bound - 1);
            accept(&p, &w);
            w.z[0][1] = sign * bound;
            reject(&p, &w, Part::Z);
        }
    }
}

#[test]
fn quotient_boundaries() {
    for set in ParameterSet::ALL {
        let (p, mut w) = zero_row(set);
        let bound = PROVEN_QUOTIENT_WINDOW as i64;
        for sign in [-1, 1] {
            w.v[0][1] = sign * (bound - 1);
            accept(&p, &w);
            w.v[0][1] = sign * bound;
            reject(&p, &w, Part::V);
        }
    }
}

fn decomposition(set: ParameterSet, low: i32, high: i32, edge: i32) -> (RowPublic, RowWitness) {
    let (mut p, mut w) = zero_row(set);
    w.r0[0][1] = low;
    w.r1[0][1] = high;
    w.e[0][1] = edge;
    w.s[0][1] = i32::from(low > 0);
    w.w_approx[0][1] =
        high * 2 * set.params().gamma2().cast_signed() + low + edge * Q.cast_signed();
    p.w1_prime[0][1] = high;
    (p, w)
}

#[test]
fn ordinary_low_boundaries() {
    for set in ParameterSet::ALL {
        let g = set.params().gamma2().cast_signed();
        for (bound, beyond) in [(1 - g, -g), (g, g + 1)] {
            let (p, w) = decomposition(set, bound, 1, 0);
            accept(&p, &w);
            let (p, w) = decomposition(set, beyond, 1, 0);
            reject(&p, &w, Part::R0);
        }
    }
}

#[test]
fn edge_low_boundaries() {
    for set in ParameterSet::ALL {
        let g = set.params().gamma2().cast_signed();
        for bound in [-g, -1] {
            let (p, w) = decomposition(set, bound, 0, 1);
            accept(&p, &w);
        }
        let (p, w) = decomposition(set, -g - 1, 0, 1);
        reject(&p, &w, Part::R0);
        let (p, mut w) = decomposition(set, -1, 0, 1);
        w.r0[0][1] = 0;
        reject(&p, &w, Part::R0);
    }
}

#[test]
fn high_boundaries() {
    for set in ParameterSet::ALL {
        let m = ((Q - 1) / (2 * set.params().gamma2())).cast_signed();
        for bound in [0, m - 1] {
            let (p, w) = decomposition(set, 0, bound, 0);
            accept(&p, &w);
        }
        for beyond in [-1, m] {
            let (p, mut w) = decomposition(set, 0, 0, 0);
            w.r1[0][1] = beyond;
            reject(&p, &w, Part::R1);
        }
    }
}

#[test]
fn approximate_commitment_boundaries() {
    for set in ParameterSet::ALL {
        let (p, w) = zero_row(set);
        accept(&p, &w);
        let (p, w) = decomposition(set, -1, 0, 1);
        accept(&p, &w);
        for beyond in [-1, Q.cast_signed()] {
            let (p, mut w) = zero_row(set);
            w.w_approx[0][1] = beyond;
            reject(&p, &w, Part::WApprox);
        }
    }
}

#[test]
fn boolean_boundaries() {
    for set in ParameterSet::ALL {
        let (p, w) = zero_row(set);
        accept(&p, &w);
        let (p, w) = decomposition(set, -1, 0, 1);
        accept(&p, &w);
        let (p, w) = decomposition(set, 1, 0, 0);
        accept(&p, &w);
        for beyond in [-1, 2] {
            let (p, mut w) = zero_row(set);
            w.e[0][1] = beyond;
            reject(&p, &w, Part::E);
            let (p, mut w) = zero_row(set);
            w.s[0][1] = beyond;
            reject(&p, &w, Part::S);
            let (p, mut w) = zero_row(set);
            w.hints[0][1] = beyond;
            reject(&p, &w, Part::Hints);
        }
    }
}

#[test]
fn wrap_boundaries() {
    for set in ParameterSet::ALL {
        let m = ((Q - 1) / (2 * set.params().gamma2())).cast_signed();
        for (low, high, u, w1) in [(0, 0, m, m - 1), (1, m - 1, -m, 0)] {
            let (mut p, mut w) = decomposition(set, low, high, 0);
            w.hints[0][1] = 1;
            w.u[0][1] = u;
            p.w1_prime[0][1] = w1;
            accept(&p, &w);
            w.u[0][1] += u.signum();
            reject(&p, &w, Part::U);
        }
    }
}

#[test]
fn hint_weight_boundaries() {
    for set in ParameterSet::ALL {
        let (mut p, mut w) = zero_row(set);
        let m = ((Q - 1) / (2 * set.params().gamma2())).cast_signed();
        let omega = set.params().omega() as usize;
        for j in 1..=omega {
            w.hints[0][j] = 1;
            w.u[0][j] = m;
            p.w1_prime[0][j] = m - 1;
        }
        accept(&p, &w);
        w.hints[0][omega + 1] = 1;
        w.u[0][omega + 1] = m;
        p.w1_prime[0][omega + 1] = m - 1;
        reject(&p, &w, Part::HintWeight);
    }
}

#[test]
fn public_matrix_and_key_boundaries() {
    for set in ParameterSet::ALL {
        let (public, w) = zero_row(set);
        for sign in [-1, 1] {
            let mut a = public.key.a().to_vec();
            a[0][0][1] = sign * (Q / 2).cast_signed();
            let mut row = public.clone();
            row.key = std::sync::Arc::new(
                KeyPublic::new(set, a.clone(), public.key.t1_shifted().clone()).unwrap(),
            );
            accept(&row, &w);
            a[0][0][1] += sign;
            assert_eq!(
                KeyPublic::new(set, a, public.key.t1_shifted().clone()),
                Err(StatementError::Window(StatementPart::A))
            );
        }
        for value in [
            (Q - 1).cast_signed(),
            Q.cast_signed(),
            1,
            (1 << D_DROPPED_BITS) - 1,
            -1,
        ] {
            let mut t1 = public.key.t1_shifted().clone();
            t1[0][1] = value;
            let result = KeyPublic::new(set, public.key.a().to_vec(), t1);
            if value == (Q - 1).cast_signed() {
                let mut row = public.clone();
                row.key = std::sync::Arc::new(result.unwrap());
                accept(&row, &w);
            } else {
                assert_eq!(
                    result,
                    Err(StatementError::Window(StatementPart::T1Shifted))
                );
            }
        }
    }
}

#[test]
fn public_high_and_challenge_boundaries() {
    for set in ParameterSet::ALL {
        let m = ((Q - 1) / (2 * set.params().gamma2())).cast_signed();
        for bound in [0, m - 1] {
            let (p, w) = decomposition(set, 0, bound, 0);
            accept(&p, &w);
        }
        for beyond in [-1, m] {
            let (mut p, w) = zero_row(set);
            p.w1_prime[0][1] = beyond;
            reject_public(&p, &w, StatementPart::W1Prime);
        }
        for bound in [-1, 1] {
            let (mut p, w) = zero_row(set);
            p.c[1] = bound;
            accept(&p, &w);
            p.c[1] = bound * 2;
            reject_public(&p, &w, StatementPart::C);
        }
        let (mut p, w) = zero_row(set);
        p.c[200] = 1;
        reject_public(&p, &w, StatementPart::C);
        p.c[200] = 0;
        p.c[0] = 0;
        reject_public(&p, &w, StatementPart::C);
    }
}
