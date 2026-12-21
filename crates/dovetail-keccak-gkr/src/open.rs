// Adapted from leanEthereum/leanVM, commit 5bd58de304ed6b4525a59ebdcee6a79f19d83dff.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The sumcheck rounds of a closing, and the byte tables that meet a state with position weights.

use crate::primitives::field::F;
use crate::primitives::multilinear::poly_eval;
use crate::transcript::{Draw, ProverState, RoundForm};

/// Per byte of a run of positions, the sum of the weights of the bits set in each value.
pub(crate) fn subset_sums(weights: &[F]) -> Vec<[F; 256]> {
    weights
        .chunks(8)
        .map(|chunk| {
            let mut t = [F::ZERO; 256];
            for (bit, &w) in chunk.iter().enumerate() {
                for byte in 1usize << bit..2 << bit {
                    t[byte] = t[byte - (1 << bit)] + w;
                }
            }
            t
        })
        .collect()
}

/// The sum over rows of the two tables' dot product: its round values at `0` and infinity.
fn round_values(a: &[F], b: &[F], width: usize) -> (F, F) {
    let mut zero = F::ZERO;
    let mut infinity = F::ZERO;
    for (a, b) in a.chunks_exact(2 * width).zip(b.chunks_exact(2 * width)) {
        for j in 0..width {
            zero += a[j] * b[j];
            infinity += (a[j] + a[width + j]) * (b[j] + b[width + j]);
        }
    }
    (zero, infinity)
}

fn fold(table: &[F], width: usize, rho: F) -> Vec<F> {
    table
        .chunks_exact(2 * width)
        .flat_map(|pair| (0..width).map(move |j| pair[j] + rho * (pair[j] + pair[width + j])))
        .collect()
}

/// Bind the leading variable of `scale * sum of a * b` in every round, down to one row of `a`.
pub(crate) fn prove_rounds(
    ps: &mut ProverState,
    mut a: Vec<F>,
    mut b: Vec<F>,
    width: usize,
    scale: F,
    value: &mut F,
) -> (Vec<F>, Vec<F>, Vec<F>) {
    let mut point = Vec::new();
    while a.len() > width {
        let (zero, infinity) = round_values(&a, &b, width);
        let (zero, infinity) = (scale * zero, scale * infinity);
        let coeffs = [zero, *value + infinity, infinity];
        ps.add_round_poly(&coeffs, RoundForm::Plain);
        let rho = ps.sample_at(Draw::SlotRound);
        *value = poly_eval(&coeffs, rho);
        point.push(rho);
        a = fold(&a, width, rho);
        b = fold(&b, width, rho);
    }
    (a, b, point)
}
