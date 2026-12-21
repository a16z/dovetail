// Adapted from leanEthereum/leanVM, commit 5bd58de304ed6b4525a59ebdcee6a79f19d83dff.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The claims the layers pass along, and what forming the next one takes.
//!
//! A [`Claim`] is a weighted sum of the bits of one state per piece. With `bit(y, j, i)` the
//! bit at position `j` of instance `i` of pack `y`, the claimed value is
//!
//! ```text
//!     sum over pieces, packs y, positions j, instances i of
//!         eq(point, (y, piece)) * weights[j] * mu[i] * bit(y, j, i)
//! ```
//!
//! One layer turns a claim on the states after a round into a claim on the states before it.

use crate::primitives::field::F;
use crate::primitives::multilinear::eq_table;

use crate::keccak::{along, BITS};
use crate::rmfe::{EMBED_BITS, PACK, RMFE};

#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub value: F,
    /// The weight of each instance of a pack.
    pub mu: [F; PACK],
    /// A pack index, then a piece index.
    pub point: Vec<F>,
    /// The weight of each bit position.
    pub weights: Vec<F>,
}

/// The instance weights of a claim made at the polynomial point `s`: the value at `s` of each
/// unit vector's embedding.
pub fn mu_at(s: F) -> [F; PACK] {
    let mut powers = [F::ONE; EMBED_BITS];
    for b in 1..EMBED_BITS {
        powers[b] = powers[b - 1] * s;
    }
    std::array::from_fn(|i| {
        (0..EMBED_BITS)
            .filter(|b| RMFE.emb[i] >> b & 1 == 1)
            .fold(F::ZERO, |acc, b| acc + powers[b])
    })
}

/// The weights of the claim a layer leaves on the state before `chi`.
///
/// The layer ends with `t[k] = sum_j eq[j] * T[j + k]` for `k` in `0..3`, which `beta` batches
/// into one weighted sum of `T`.
pub fn chi_weights(eq: &[F], beta: F) -> Vec<F> {
    let mut out = vec![F::ZERO; BITS];
    for j in 0..BITS {
        out[j] += eq[j];
        out[along(j, 1)] += beta * eq[j];
        out[along(j, 2)] += beta.square() * eq[j];
    }
    out
}

/// The position weights that read every lane as a word at the lane point `r_lane`: bit `z` of
/// lane `l` weighs `eq(r_lane, l) * x^z`.
pub fn word_weights(r_lane: &[F]) -> Vec<F> {
    let lanes = eq_table(r_lane);
    (0..BITS)
        .map(|j| lanes[j / 64] * F::new(1 << (j % 64), 0))
        .collect()
}
