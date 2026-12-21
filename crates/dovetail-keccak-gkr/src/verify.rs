// Adapted from leanEthereum/leanVM at 5bd58de3; includes ec75957a, 4dc0f82a, 1d49da05.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! One layer of the verifier: a claim on the states after a round becomes a claim on the states before it.
//!
//! A claim is a weighted sum of the bits of one state per piece: the weight of bit `j` of instance `i` of pack `y`
//! in piece `m` is `eq(point, (y, m)) * weights[j] * mu[i]`. A pack is sixteen consecutive instances.

use crate::{
    keccak::{along, linear_transpose, BITS, LOCAL_VARS},
    primitives::{
        field::F,
        multilinear::{dot, eq_table, poly_eval},
    },
    transcript::{require, sumcheck, Draw, RoundForm, Transcript},
    VerifierError,
};

const ONE: F = F::ONE;
const ZERO: F = F::ZERO;
const PACK: usize = 16;
const EMBED_BITS: usize = 24;
const PRODUCT_BITS: usize = 2 * EMBED_BITS - 1;

/// Sixteen bits embed in a binary polynomial of degree at most 23, and a product of two embeddings projects to the
/// AND of what they embed: each unit vector's embedding, and per bit of the projection the product coefficients it is
/// the parity of. These constants provide an independent oracle for the generated prover tables.
pub(crate) const RMFE_EMBED: [u32; PACK] = [
    0x40_c50b, 0x7f_79f2, 0x4b_4e0a, 0x72_740c, 0x53_57da, 0x1d_1c9e, 0x04_be6e, 0x78_5246,
    0x09_7cdc, 0x10_9e7e, 0x1f_1454, 0x21_3cfc, 0x4c_fcc8, 0x77_5770, 0x18_7386, 0x81_8a16,
];
const RMFE_PROJECT: [u64; PACK] = [
    0x1,
    0x7fff_ffff_ffff,
    0x274e_9d3a_74e9,
    0x1d3a_74e9_d3a7,
    0x65cb_972e_5cb9,
    0x5cb9_72e5_cb97,
    0x6690_aec7_cd21,
    0x5d8f_9a42_bb1f,
    0x7348_5763_e690,
    0x3750_967c_6ea1,
    0x12cf_8dd4_259f,
    0x1ba8_4b3e_3750,
    0x0ad0_c9f7_15a1,
    0x064f_b8ad_0c9f,
    0x4568_64fb_8ad0,
    0x4000_0000_0000,
];

pub(crate) struct Claim {
    pub(crate) value: F,
    pub(crate) mu: Vec<F>,      // the weight of each instance of a pack
    pub(crate) point: Vec<F>,   // a pack index, then a piece index
    pub(crate) weights: Vec<F>, // the weight of each bit position
}

/// The instance weights of a claim made at the polynomial point `s`: each unit vector's embedding at `s`.
fn instance_weights(s: F) -> Vec<F> {
    let mut powers = [ONE; EMBED_BITS];
    for b in 1..EMBED_BITS {
        powers[b] = powers[b - 1] * s;
    }
    RMFE_EMBED
        .iter()
        .map(|&e| {
            F::sum(
                (0..EMBED_BITS)
                    .filter(|b| e >> b & 1 == 1)
                    .map(|b| powers[b]),
            )
        })
        .collect()
}

/// Return the verifier's sixteen instance weights at product point `s` for closing tests.
#[cfg(feature = "test-hooks")]
#[must_use]
pub fn test_instance_weights(s: F) -> Vec<F> {
    instance_weights(s)
}

/// A claim on the states after a round becomes one on the states before it. The point is `pack_vars` pack
/// coordinates, then the piece; `constants[piece]` is the constant of the round that piece's claim is
/// after, and a piece past them, or with constant zero, has no `iota`.
pub(crate) fn verify_layer(
    transcript: &mut Transcript,
    pack_vars: usize,
    constants: &[u64],
    claim: &Claim,
) -> Result<Claim, VerifierError> {
    // 1] The product polynomial: the claim's weighted sum of the packs' unprojected chi.
    let product = transcript.next_scalars(PRODUCT_BITS)?;
    let projected = F::sum((0..PRODUCT_BITS).map(|c| {
        let functional = F::sum(
            (0..PACK)
                .filter(|&i| RMFE_PROJECT[i] >> c & 1 == 1)
                .map(|i| claim.mu[i]),
        );
        functional * product[c]
    }));
    // iota flips known positions of lane 0 in every instance.
    let pieces = eq_table(&claim.point[pack_vars..]);
    let mut iota = ZERO;
    for (&weight, &constant) in pieces.iter().zip(constants) {
        iota += weight
            * F::sum(
                (0..64)
                    .filter(|z| constant >> z & 1 == 1)
                    .map(|z| claim.weights[z]),
            );
    }
    require(
        projected + iota * F::sum(claim.mu.iter().copied()) == claim.value,
        VerifierError::KeccakProduct,
    )?;

    // 2] At a random point a pack is one field element, and the polynomial's value a sumcheck claim.
    let s = transcript.sample_at(Draw::ProductPoint);
    let mu = instance_weights(s);
    let kappa = F::sum(mu.iter().copied());
    let mut value = poly_eval(&product, s);

    // 3] The pack and the piece.
    let mut scale = ONE;
    let mut point = Vec::with_capacity(claim.point.len());
    for &r in &claim.point {
        let message = transcript.sumcheck_round_poly(3, value, RoundForm::Equality(r))?;
        let rho = transcript.sample_at(Draw::LayerRound);
        value = (ONE + r + rho) * poly_eval(&message, rho);
        scale *= ONE + r + rho;
        point.push(rho);
    }

    // 4] The bit position: `sum_j w[j] (kappa T[j] + (kappa + T[j + 1]) T[j + 2])`, the weights one more multilinear factor.
    let (local, value) = sumcheck(
        transcript,
        value,
        4,
        &[RoundForm::Plain; LOCAL_VARS],
        Draw::LayerRound,
    )?;
    let t = transcript.next_scalars(3)?;
    let eq = eq_table(&local);
    require(
        scale * dot(&eq[..BITS], &claim.weights) * (kappa * t[0] + (kappa + t[1]) * t[2]) == value,
        VerifierError::KeccakLayer,
    )?;

    // 5] `t[k] = sum_j eq[j] T[j + k]`: one claim on the state before chi, then on the round's input through the linear map.
    let beta = transcript.sample_at(Draw::LayerBatch);
    // Position j is k columns along from along(j, 5 - k). Horner form saves
    // field products without changing the weights or their transcript challenges.
    let weights: Vec<F> = (0..BITS)
        .map(|j| eq[j] + beta * (eq[along(j, 4)] + beta * eq[along(j, 3)]))
        .collect();
    Ok(Claim {
        value: t[0] + beta * (t[1] + beta * t[2]),
        mu,
        point,
        weights: linear_transpose(&weights),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "prover")]
    #[test]
    fn derived_rmfe_tables_match_the_verifier_constants() {
        assert_eq!(crate::rmfe::RMFE.emb, RMFE_EMBED);
        assert_eq!(crate::rmfe::RMFE.proj, RMFE_PROJECT);
    }

    fn carryless(a: u64, b: u64) -> u64 {
        (0..64)
            .filter(|i| b >> i & 1 == 1)
            .fold(0, |acc, i| acc ^ a << i)
    }

    /// A product of two embeddings projects to the AND of the bits they embed.
    #[test]
    fn the_embedding_projects_products_to_and() {
        let embed = |a: u16| {
            (0..PACK)
                .filter(|i| a >> i & 1 == 1)
                .fold(0, |acc, i| acc ^ u64::from(RMFE_EMBED[i]))
        };
        let project = |p: u64| {
            (0..PACK).fold(0u16, |acc, i| {
                acc | (((p & RMFE_PROJECT[i]).count_ones() & 1) as u16) << i
            })
        };
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..1000 {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let (a, b) = ((x >> 16) as u16, (x >> 40) as u16);
            assert_eq!(
                project(carryless(embed(a), embed(b))),
                a & b,
                "{a:#x} {b:#x}"
            );
        }
    }
}
