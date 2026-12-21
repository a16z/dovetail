// SPDX-License-Identifier: MIT OR Apache-2.0
//! The layer prover's two bit-level passes with their kernels chosen when the program runs.
//!
//! [`Isa`] stands where [`Layer`] stands in a build whose kernels are fixed at compile time. At
//! the portable level it calls the passes of [`Layer`]. At another level it runs the same pass
//! with one kernel entered per block, compiled for that level's CPU features; the sums, their
//! order of combination and every value handed back are those of [`Layer`]'s passes.

use super::{
    add_mul, row_positions, ternary, words, Groups, Layer, ProductChunk, CHUNKS, CHUNK_WORDS,
    DIGIT_BITS, GROUP_PAYLOAD_BITS, GROUP_PAYLOAD_WORDS, PAYLOADS, PRODUCT_STORAGE_BITS,
    SKIP_SUM_WORDS,
};
use crate::basis::{carry, PolyEval};
use crate::kernels::x86_rt::{self as rt, Level};
use crate::kernels::{
    extend, mixed_points, mixed_slot, SkipAcc, GROUP, GROUPS_PER_BLOCK, MIXED, MIXED_PADDED, PACKS,
    SKIP, TERNARY,
};
use crate::power::{Element, PowerField};
use crate::primitives::field::{Unreduced, F, FIELD_BITS, FIELD_WORDS, WORD_BITS};
use crate::primitives::multilinear::eq_table;
use crate::protocol::Claim;
use crate::rmfe::PROD_BITS;
use crate::witness::transpose64;

/// The passes of [`Layer`] at the level of this process. It has no value: its functions take the
/// layer.
pub(super) enum Isa {}

impl Isa {
    /// [`Layer::pack_products`].
    pub(super) fn pack_products(layer: &Layer<'_>, claim: &Claim) -> Vec<[F; PROD_BITS]> {
        pack_products_at(layer, claim, rt::level())
    }

    /// [`Layer::skip_sums`].
    pub(super) fn skip_sums(
        layer: &Layer<'_>,
        claim: &Claim,
        field: &PowerField,
        s: F,
        binary: &[F; GROUP],
    ) -> Vec<F> {
        skip_sums_at(layer, claim, field, s, binary, rt::level())
    }
}

/// A block's product payloads: every position's 32 products, packed.
macro_rules! product_payloads {
    ($name:ident, $features:literal, $kernels:ident) => {
        #[target_feature(enable = $features)]
        unsafe fn $name(block: &[u64], payloads: &mut [[ProductChunk; PAYLOADS]]) {
            for r in 0..5 {
                for z in 0..64 {
                    let js = row_positions(r, z);
                    let mut e = [[0u32; PACKS]; 5];
                    for (packs, &j) in e.iter_mut().zip(&js) {
                        // SAFETY: this function is compiled for the kernel's features.
                        *packs = unsafe { rt::$kernels::embed(words(block, j)) };
                    }
                    for x in 0..5 {
                        // SAFETY: this function is compiled for the kernel's features.
                        let p = unsafe {
                            rt::$kernels::products(&e[x], &e[(x + 1) % 5], &e[(x + 2) % 5])
                        };
                        let chunks = ProductChunk::pack_all(&p);
                        for (dst, chunk) in payloads.iter_mut().zip(chunks) {
                            dst[js[x]] = chunk;
                        }
                    }
                }
            }
        }
    };
}

product_payloads!(product_payloads_pclmul, "pclmulqdq", pclmul);
product_payloads!(product_payloads_avx2, "avx2,pclmulqdq", avx2);
product_payloads!(
    product_payloads_avx512,
    "avx512f,avx512bw,vpclmulqdq,gfni,pclmulqdq",
    avx512
);

#[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq")]
unsafe fn product_payloads_avx2_vpclmul(block: &[u64], payloads: &mut [[ProductChunk; PAYLOADS]]) {
    for r in 0..5 {
        for z in 0..64 {
            let js = row_positions(r, z);
            let mut e = [[0u32; PACKS]; 5];
            for (packs, &j) in e.iter_mut().zip(&js) {
                // SAFETY: AVX2 + PCLMULQDQ enabled on this function.
                *packs = unsafe { rt::avx2::embed(words(block, j)) };
            }
            for x in 0..5 {
                // SAFETY: AVX2 + VPCLMULQDQ enabled on this function.
                let p = unsafe {
                    rt::avx2::products_vpclmul(&e[x], &e[(x + 1) % 5], &e[(x + 2) % 5])
                };
                let chunks = ProductChunk::pack_all(&p);
                for (dst, chunk) in payloads.iter_mut().zip(chunks) {
                    dst[js[x]] = chunk;
                }
            }
        }
    }
}

/// A block's weighted sums of products at the mixed points, into a cleared accumulator.
macro_rules! skip_block {
    ($name:ident, $features:literal, $kernels:ident) => {
        #[target_feature(enable = $features)]
        unsafe fn $name(acc: &mut SkipAcc, block: &[u64], weights: &[Element]) {
            let mut extended = [[0u32; MIXED_PADDED]; 5];
            for r in 0..5 {
                for z in 0..64 {
                    let js = row_positions(r, z);
                    for (out, &j) in extended.iter_mut().zip(&js) {
                        // SAFETY: this function is compiled for the kernel's features.
                        let packs = unsafe { rt::$kernels::embed(words(block, j)) };
                        extend(&packs, out);
                    }
                    let row_weights = [
                        &weights[js[0]],
                        &weights[js[1]],
                        &weights[js[2]],
                        &weights[js[3]],
                        &weights[js[4]],
                    ];
                    // SAFETY: this function is compiled for the kernel's features.
                    unsafe { rt::$kernels::skip_row(acc, &extended, row_weights) };
                }
            }
        }
    };
}

skip_block!(skip_block_pclmul, "pclmulqdq", pclmul);
skip_block!(skip_block_avx2, "avx2,pclmulqdq", avx2);
skip_block!(
    skip_block_avx512,
    "avx512f,avx512bw,vpclmulqdq,gfni,pclmulqdq",
    avx512
);

#[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq")]
unsafe fn skip_block_avx2_vpclmul(acc: &mut SkipAcc, block: &[u64], weights: &[Element]) {
    let mut extended = [[0u32; MIXED_PADDED]; 5];
    for r in 0..5 {
        for z in 0..64 {
            let js = row_positions(r, z);
            for (out, &j) in extended.iter_mut().zip(&js) {
                // SAFETY: AVX2 + PCLMULQDQ enabled on this function.
                let packs = unsafe { rt::avx2::embed(words(block, j)) };
                extend(&packs, out);
            }
            let row_weights = [
                &weights[js[0]],
                &weights[js[1]],
                &weights[js[2]],
                &weights[js[3]],
                &weights[js[4]],
            ];
            // SAFETY: AVX2 + VPCLMULQDQ enabled on this function.
            unsafe { rt::avx2::skip_row_vpclmul(acc, &extended, row_weights) };
        }
    }
}

/// [`Layer::pack_products`] with the kernels of `level`.
///
/// # Panics
/// Panics when this CPU does not support `level`.
#[allow(
    clippy::large_stack_arrays,
    reason = "The fixed product scratch is bounded to one worker and reused across positions."
)]
fn pack_products_at(layer: &Layer<'_>, claim: &Claim, level: Level) -> Vec<[F; PROD_BITS]> {
    assert!(level.supported(), "level {} on this CPU", level.name());
    if level == Level::Portable {
        return layer.pack_products(claim);
    }
    let add_rows = rows::kernel(level);
    let avx2_vpclmul =
        level == Level::Avx2 && std::arch::is_x86_feature_detected!("vpclmulqdq");
    let groups_eq = eq_table(&claim.point[SKIP..]);
    let groups = Groups::new(&claim.weights);
    let sums = crate::parallel::map_reduce_with_state(
        layer.n_tasks(),
        || {
            (
                vec![[ProductChunk::ZERO; PAYLOADS]; CHUNKS],
                Box::new([ProductChunk::ZERO; FIELD_BITS]),
                Box::new([ProductChunk::ZERO; 1 << DIGIT_BITS]),
            )
        },
        || vec![Unreduced::ZERO; GROUP_PAYLOAD_BITS],
        |(payloads, rows, digit_sums), sums, task| {
            let (row, block) = layer.block(task);
            // SAFETY: the CPU supports `level`, asserted above (and `vpclmulqdq` when `avx2_vpclmul`).
            unsafe {
                match level {
                    Level::Portable => unreachable!("the portable level returned above"),
                    Level::Pclmul => product_payloads_pclmul(block, payloads),
                    Level::Avx2 if avx2_vpclmul => product_payloads_avx2_vpclmul(block, payloads),
                    Level::Avx2 => product_payloads_avx2(block, payloads),
                    Level::Avx512 => product_payloads_avx512(block, payloads),
                }
            }
            let mut columns = [[0u64; WORD_BITS]; FIELD_WORDS];
            for (c, chunk_payloads) in payloads.iter().enumerate() {
                // SAFETY: rows::kernel checked every feature of this level before the pass.
                unsafe { add_rows(&groups, chunk_payloads, rows, digit_sums) };
                for w in 0..CHUNK_WORDS {
                    let m = c * CHUNK_WORDS + w;
                    let (grp, dst_m) = (m / GROUP_PAYLOAD_WORDS, m % GROUP_PAYLOAD_WORDS);
                    let weight = groups_eq[GROUPS_PER_BLOCK * row + grp];
                    for (k, column) in columns.iter_mut().enumerate() {
                        for (b, word) in column.iter_mut().enumerate() {
                            *word = rows[64 * k + b].0[w];
                        }
                        transpose64(column);
                    }
                    for (t, sum) in sums[64 * dst_m..][..64].iter_mut().enumerate() {
                        *sum ^= weight.mul_unreduced(F::new(columns[0][t], columns[1][t]));
                    }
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

/// [`Layer::skip_sums`] with the kernels of `level`.
///
/// # Panics
/// Panics when this CPU does not support `level`.
fn skip_sums_at(
    layer: &Layer<'_>,
    claim: &Claim,
    field: &PowerField,
    s: F,
    binary: &[F; GROUP],
    level: Level,
) -> Vec<F> {
    assert!(level.supported(), "level {} on this CPU", level.name());
    if level == Level::Portable {
        return layer.skip_sums(claim, field, s, binary);
    }
    let weights: Vec<Element> = claim.weights.iter().map(|&w| field.encode(w)).collect();
    let groups: Vec<Element> = eq_table(&claim.point[SKIP..])
        .iter()
        .map(|&e| field.encode(e))
        .collect();
    let avx2_vpclmul =
        level == Level::Avx2 && std::arch::is_x86_feature_detected!("vpclmulqdq");
    let mixed = crate::parallel::map_reduce_with_state(
        layer.n_tasks(),
        SkipAcc::new,
        || vec![[0u64; SKIP_SUM_WORDS]; MIXED],
        |acc, total, task| {
            let (row, block) = layer.block(task);
            acc.clear();
            // SAFETY: the CPU supports `level`, asserted above (and `vpclmulqdq` when `avx2_vpclmul`).
            unsafe {
                match level {
                    Level::Portable => unreachable!("the portable level returned above"),
                    Level::Pclmul => skip_block_pclmul(acc, block, &weights),
                    Level::Avx2 if avx2_vpclmul => skip_block_avx2_vpclmul(acc, block, &weights),
                    Level::Avx2 => skip_block_avx2(acc, block, &weights),
                    Level::Avx512 => skip_block_avx512(acc, block, &weights),
                }
            }
            for grp in 0..GROUPS_PER_BLOCK {
                for (i, total) in total.iter_mut().enumerate() {
                    add_mul(
                        total,
                        &carry(&acc.get(mixed_slot(grp, i))),
                        &groups[GROUPS_PER_BLOCK * row + grp],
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

mod rows;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::BITS;
    use crate::primitives::test_rng::Rng;
    use crate::witness::BLOCK_LEN;

    /// Blocks of one layer: random ones, then a zero block, an all-ones block, and blocks with
    /// one bit set in their first word and in their last word.
    fn blocks(rng: &mut Rng, random: usize) -> Vec<Vec<u64>> {
        let mut blocks: Vec<Vec<u64>> = (0..random)
            .map(|_| (0..BLOCK_LEN).map(|_| rng.next_u64()).collect())
            .collect();
        blocks.push(vec![0; BLOCK_LEN]);
        blocks.push(vec![u64::MAX; BLOCK_LEN]);
        let mut first = vec![0; BLOCK_LEN];
        first[0] = 1;
        blocks.push(first);
        let mut last = vec![0; BLOCK_LEN];
        last[BLOCK_LEN - 1] = 1 << 63;
        blocks.push(last);
        blocks
    }

    /// Both passes at every accelerated level this CPU supports return what the passes of [`Layer`]
    /// return, for one block, for block counts that are not powers of two and for the edge
    /// blocks.
    #[test]
    fn passes_at_every_supported_level_match_the_passes_of_the_layer() {
        let mut rng = Rng::new(7751);
        let all = blocks(&mut rng, 3);
        let mut checked = 0;
        for count in [1, 2, 3, 5, all.len()] {
            let layer = Layer::new(all[all.len() - count..].iter().map(Vec::as_slice).collect());
            let vars = (GROUPS_PER_BLOCK * count)
                .next_power_of_two()
                .trailing_zeros() as usize;
            let claim = Claim {
                value: F::ZERO,
                mu: [F::ZERO; crate::rmfe::PACK],
                point: rng.ext_vec(SKIP + vars),
                weights: rng.ext_vec(BITS),
            };
            let s = rng.ext();
            let field = PowerField::new(s).unwrap();
            let binary: [F; GROUP] = std::array::from_fn(|_| rng.ext());
            let products = layer.pack_products(&claim);
            let sums = layer.skip_sums(&claim, &field, s, &binary);
            assert!(products.iter().flatten().any(|&x| x != F::ZERO));
            assert!(sums.iter().any(|&x| x != F::ZERO));
            for level in Level::ALL.into_iter().skip(1) {
                if !level.supported() {
                    eprintln!("x86_rt: level {} not supported by this CPU", level.name());
                    continue;
                }
                assert!(
                    pack_products_at(&layer, &claim, level) == products,
                    "products of {count} blocks at {}",
                    level.name()
                );
                assert!(
                    skip_sums_at(&layer, &claim, &field, s, &binary, level) == sums,
                    "skip sums of {count} blocks at {}",
                    level.name()
                );
                checked += 1;
            }
        }
        eprintln!("x86_rt: {checked} (block count, level) pairs checked against the layer");
        rt::check_level_count(checked, 15);
    }

    /// With no blocks we check the reduction identity and tail only. With one to three
    /// zero blocks the kernels also run. Only the supplied binary sums can be nonzero.
    #[test]
    fn passes_at_every_supported_level_match_on_no_blocks_and_on_zero_blocks() {
        let mut rng = Rng::new(7755);
        let zero = vec![0u64; BLOCK_LEN];
        let mut empty = 0;
        let mut checked = 0;
        for count in [0, 1, 2, 3] {
            let layer = Layer::new(vec![zero.as_slice(); count]);
            let vars = (GROUPS_PER_BLOCK * count)
                .next_power_of_two()
                .trailing_zeros() as usize;
            let claim = Claim {
                value: F::ZERO,
                mu: [F::ZERO; crate::rmfe::PACK],
                point: rng.ext_vec(SKIP + vars),
                weights: rng.ext_vec(BITS),
            };
            let s = rng.ext();
            let field = PowerField::new(s).unwrap();
            let binary: [F; GROUP] = std::array::from_fn(|_| rng.ext());
            let products = layer.pack_products(&claim);
            let sums = layer.skip_sums(&claim, &field, s, &binary);
            assert_eq!(products, vec![[F::ZERO; PROD_BITS]; GROUP]);
            let mut expected = vec![F::ZERO; TERNARY];
            for (q, &value) in binary.iter().enumerate() {
                expected[ternary(q)] = value;
            }
            assert_eq!(sums, expected);
            for level in Level::ALL.into_iter().skip(1) {
                if !level.supported() {
                    eprintln!("x86_rt: level {} not supported by this CPU", level.name());
                    continue;
                }
                assert!(
                    pack_products_at(&layer, &claim, level) == products,
                    "products of {count} zero blocks at {}",
                    level.name()
                );
                assert!(
                    skip_sums_at(&layer, &claim, &field, s, &binary, level) == sums,
                    "skip sums of {count} zero blocks at {}",
                    level.name()
                );
                if count == 0 {
                    empty += 1;
                } else {
                    checked += 1;
                }
            }
        }
        eprintln!("x86_rt: {empty} empty layer checks, {checked} zero block pairs");
        rt::check_level_count(empty, 3);
        rt::check_level_count(checked, 9);
    }

    /// The level of the process is one this CPU supports, and the passes of [`Isa`] are those
    /// of the layer.
    #[test]
    fn the_passes_of_the_process_level_match_the_passes_of_the_layer() {
        let mut rng = Rng::new(7753);
        assert!(rt::level().supported());
        if rt::level() == Level::Portable {
            return;
        }
        let all = blocks(&mut rng, 2);
        let layer = Layer::new(all.iter().map(Vec::as_slice).collect());
        let claim = Claim {
            value: F::ZERO,
            mu: [F::ZERO; crate::rmfe::PACK],
            point: rng.ext_vec(SKIP + 5),
            weights: rng.ext_vec(BITS),
        };
        let s = rng.ext();
        let field = PowerField::new(s).unwrap();
        let binary: [F; GROUP] = std::array::from_fn(|_| rng.ext());
        assert_eq!(
            Isa::pack_products(&layer, &claim),
            layer.pack_products(&claim)
        );
        assert_eq!(
            Isa::skip_sums(&layer, &claim, &field, s, &binary),
            layer.skip_sums(&claim, &field, s, &binary)
        );
    }
}
