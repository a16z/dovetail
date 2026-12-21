// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, 4dc0f82a.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The two bit-level passes for fixed kernels and the portable fallback.

use super::{
    add_mul, row_positions, ternary, words, Groups, Layer, ProductChunk, CHUNKS, CHUNK_WORDS,
    DIGIT_BITS, HALF_PAYLOAD_BITS, HALF_PAYLOAD_WORDS, PAYLOADS, PAYLOAD_BITS,
    PRODUCT_STORAGE_BITS, SKIP_SUM_WORDS,
};
use crate::basis::{carry, PolyEval};
use crate::kernels::{
    embed, embed_extend, mixed_points, mixed_slot, products, skip_row, SkipAcc, GROUP, MIXED,
    MIXED_PADDED, PACKS, SKIP, TERNARY,
};
use crate::power::{Element, PowerField};
use crate::primitives::field::{Unreduced, F, FIELD_BITS, FIELD_WORDS, WORD_BITS};
use crate::primitives::multilinear::eq_table;
use crate::protocol::Claim;
use crate::rmfe::PROD_BITS;
use crate::witness::transpose64;

impl Layer<'_> {
    /// Per pack `q` of a block, the coefficients of
    /// `sum over blocks and positions of eq(point[5..], block) * weights[j] * product(q, j)`,
    /// where the product is `ones * u[j] + (ones + u[j + 1]) * u[j + 2]` on embeddings, the
    /// unprojected `chi`.
    ///
    /// Nothing here knows where the polynomials will be evaluated, so each product meets its
    /// weight bit by bit. The position weights are the same in every block, so a block's sum
    /// over positions is grouped by their digits ([`Groups`]); only that sum meets the block's
    /// weight, as field elements.
    #[allow(
        clippy::large_stack_arrays,
        reason = "The fixed product scratch is bounded to one worker and reused across positions."
    )]
    pub(super) fn pack_products(&self, claim: &Claim) -> Vec<[F; PROD_BITS]> {
        let groups_eq = eq_table(&claim.point[SKIP..]);
        let groups = Groups::new(&claim.weights);
        let sums = crate::parallel::map_reduce_with_state(
            self.n_tasks(),
            || {
                (
                    vec![[ProductChunk::ZERO; PAYLOADS]; CHUNKS],
                    vec![[ProductChunk::ZERO; FIELD_BITS]; CHUNKS],
                    Box::new([ProductChunk::ZERO; 1 << DIGIT_BITS]),
                )
            },
            || vec![Unreduced::ZERO; HALF_PAYLOAD_BITS],
            |(payloads, rows, digit_sums), sums, task| {
                let (row, block) = self.block(task);
                for r in 0..5 {
                    for z in 0..64 {
                        let js = row_positions(r, z);
                        let e: [[u32; PACKS]; 5] =
                            std::array::from_fn(|x| embed(words(block, js[x])));
                        for x in 0..5 {
                            let p = products(&e[x], &e[(x + 1) % 5], &e[(x + 2) % 5]);
                            let chunks = ProductChunk::pack_all(&p);
                            for (dst, chunk) in payloads.iter_mut().zip(chunks) {
                                dst[js[x]] = chunk;
                            }
                        }
                    }
                }
                for (payloads, rows) in payloads.iter().zip(rows.iter_mut()) {
                    groups.add_rows(payloads, rows, digit_sums);
                }
                // Row `r` holds bit `r` of each payload bit's weighted sum: transposed, they are
                // field elements. Fold the high pack coordinate (`half = m / 12`) directly into
                // the 16 group accumulators using `groups_eq[2 * row + half]`.
                let mut columns = [[0u64; WORD_BITS]; FIELD_WORDS];
                for m in 0..PAYLOAD_BITS / WORD_BITS {
                    let (c, w) = (m / CHUNK_WORDS, m % CHUNK_WORDS);
                    let (half, dst_m) = (m / HALF_PAYLOAD_WORDS, m % HALF_PAYLOAD_WORDS);
                    let weight = groups_eq[2 * row + half];
                    for (k, column) in columns.iter_mut().enumerate() {
                        for (b, word) in column.iter_mut().enumerate() {
                            *word = rows[c][64 * k + b].0[w];
                        }
                        transpose64(column);
                    }
                    for (t, sum) in sums[64 * dst_m..][..64].iter_mut().enumerate() {
                        *sum ^= weight.mul_unreduced(F::new(columns[0][t], columns[1][t]));
                    }
                }
            },
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x ^= y;
                }
                a
            },
        );
        (0..GROUP)
            .map(|q| std::array::from_fn(|c| sums[PRODUCT_STORAGE_BITS * q + c].reduce()))
            .collect()
    }

    /// The layer's summand at `s`, extended over the packs of a group and summed over the groups:
    /// for every point `p` of `{0, 1, infinity}^SKIP`,
    /// `sum over groups of eq(point[SKIP..], group) * Q(p, group)`.
    ///
    /// A point at infinity in some variable keeps only the product `u[j + 1] * u[j + 2]`, summed
    /// here. A binary one is a pack, whose sum `binary` already holds.
    pub(super) fn skip_sums(
        &self,
        claim: &Claim,
        field: &PowerField,
        s: F,
        binary: &[F; GROUP],
    ) -> Vec<F> {
        let weights: Vec<Element> = claim.weights.iter().map(|&w| field.encode(w)).collect();
        let groups: Vec<Element> = eq_table(&claim.point[SKIP..])
            .iter()
            .map(|&e| field.encode(e))
            .collect();
        let mixed = crate::parallel::map_reduce_with_state(
            self.n_tasks(),
            SkipAcc::new,
            || vec![[0u64; SKIP_SUM_WORDS]; MIXED],
            |acc, total, task| {
                let (row, block) = self.block(task);
                acc.clear();
                let mut extended = [[0u32; MIXED_PADDED]; 5];
                for r in 0..5 {
                    for z in 0..64 {
                        let js = row_positions(r, z);
                        for x in 0..5 {
                            embed_extend(words(block, js[x]), &mut extended[x]);
                        }
                        skip_row(acc, &extended, std::array::from_fn(|x| &weights[js[x]]));
                    }
                }
                for half in 0..2 {
                    for (i, total) in total.iter_mut().enumerate() {
                        add_mul(
                            total,
                            &carry(&acc.get(mixed_slot(half, i))),
                            &groups[2 * row + half],
                        );
                    }
                }
            },
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    for (x, y) in x.iter_mut().zip(y) {
                        *x ^= y;
                    }
                }
                a
            },
        );
        let eval = PolyEval::new(s, SKIP_SUM_WORDS * size_of::<u64>());
        let mut sums = vec![F::ZERO; TERNARY];
        for (mixed_slot, p) in mixed_points().into_iter().enumerate() {
            sums[p] = eval.eval(&mixed[mixed_slot]);
        }
        for (q, &value) in binary.iter().enumerate() {
            sums[ternary(q)] = value;
        }
        sums
    }
}
