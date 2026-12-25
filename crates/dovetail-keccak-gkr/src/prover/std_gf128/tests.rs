// SPDX-License-Identifier: MIT OR Apache-2.0
//! Every form of the row kernels that this CPU can run, against a field multiplied one
//! coefficient at a time.

use super::*;
use crate::kernels::SKIP;
use crate::primitives::test_rng::Rng;

type Planes<'a> = (&'a [u64], &'a [u64]);
type PlanesMut<'a> = (&'a mut [u64], &'a mut [u64]);
type FoldRowGroups = unsafe fn(&[u64], usize, &FoldTables, [PlanesMut<'_>; GROUPS_PER_BLOCK]);
type FoldRowPlanes = unsafe fn(PlanesMut<'_>, Planes<'_>, Planes<'_>, F, usize);
type Fold4RowPlanes = unsafe fn(PlanesMut<'_>, [Planes<'_>; 4], [F; 3], usize);
type ChiRowQuadDickson =
    unsafe fn(&mut [Unreduced; 8], &mut [Unreduced; 4], &DicksonRowTile, [Planes<'_>; 4]);
type ChiLaneDots = unsafe fn(
    &mut Unreduced,
    &mut Unreduced,
    &mut Unreduced,
    Planes<'_>,
    Planes<'_>,
    Planes<'_>,
    Planes<'_>,
    Planes<'_>,
    Planes<'_>,
    F,
    usize,
    bool,
);

/// One form of each kernel, for any length.
struct Kernels {
    name: &'static str,
    fold_row_groups: FoldRowGroups,
    fold_row_planes: FoldRowPlanes,
    fold4_row_planes: Fold4RowPlanes,
    chi_lane_dots: ChiLaneDots,
    chi_row_quad_dickson: ChiRowQuadDickson,
}

/// The kernels of every x86-64 level this CPU supports. The `pclmul` ones are also those of the
/// `avx2` level on a CPU without VPCLMULQDQ.
#[cfg(target_arch = "x86_64")]
fn arch_kernels() -> Vec<Kernels> {
    use crate::x86_level::{check_level_count, Level};
    macro_rules! at {
        ($level:expr) => {
            (
                $level,
                Kernels {
                    name: $level.name(),
                    // SAFETY: only supported levels are returned, and the tests pass whole rows.
                    fold_row_groups: |block, start, tables, dst| unsafe {
                        x86::fold_keccak_row_groups($level, block, start, tables, dst);
                    },
                    // SAFETY: only supported levels are returned, and the tests pass `len` words
                    // in every plane.
                    fold_row_planes: |dst, lo, hi, rho, len| unsafe {
                        x86::fold_row_planes($level, dst, lo, hi, rho, len);
                    },
                    // SAFETY: only supported levels are returned, and the tests pass `len` words
                    // in every plane.
                    fold4_row_planes: |dst, rows, w, len| unsafe {
                        x86::fold4_row_planes($level, dst, rows, w, len);
                    },
                    // SAFETY: only supported levels are returned, and the tests pass `width`
                    // words in every plane.
                    chi_lane_dots: |z, i, e, w, c, a0, a1, b0, b1, kappa, width, direct| unsafe {
                        x86::chi_lane_dots(
                            $level, z, i, e, w, c, a0, a1, b0, b1, kappa, width, direct,
                        );
                    },
                    // SAFETY: only supported levels are returned, and the tests pass whole rows.
                    chi_row_quad_dickson: |acc, sq_acc, tile, rows| unsafe {
                        x86::chi_row_quad_dickson($level, acc, sq_acc, tile, rows);
                    },
                },
            )
        };
    }
    let kernels: Vec<Kernels> = [
        at!(Level::Portable),
        at!(Level::Pclmul),
        at!(Level::Avx2),
        at!(Level::Avx512),
    ]
    .into_iter()
    .filter(|(level, _)| level.supported())
    .map(|(_, kernels)| kernels)
    .collect();
    check_level_count(kernels.len(), Level::ALL.len());
    kernels
}

/// The kernels of an `AArch64` CPU with neither SHA3 nor PMULL. The dispatchers choose
/// the others.
#[cfg(aarch64_neon_le)]
fn arch_kernels() -> Vec<Kernels> {
    vec![Kernels {
        name: "neon",
        // SAFETY: this cfg enables NEON, and the tests pass whole rows.
        fold_row_groups: |block, start, tables, dst| unsafe {
            neon::fold_keccak_row_groups_neon(block, start, &tables.bytes, dst);
        },
        fold_row_planes: fold_row_planes_portable,
        fold4_row_planes: fold4_row_planes_portable,
        chi_lane_dots: chi_lane_dots_portable,
        chi_row_quad_dickson: chi_row_quad_dickson_portable,
    }]
}

#[cfg(not(any(target_arch = "x86_64", aarch64_neon_le)))]
fn arch_kernels() -> Vec<Kernels> {
    vec![]
}

fn kernels() -> Vec<Kernels> {
    let mut kernels = vec![
        Kernels {
            name: "portable",
            fold_row_groups: fold_keccak_row_groups_portable,
            fold_row_planes: fold_row_planes_portable,
            fold4_row_planes: fold4_row_planes_portable,
            chi_lane_dots: chi_lane_dots_portable,
            chi_row_quad_dickson: chi_row_quad_dickson_portable,
        },
        Kernels {
            name: "dispatched",
            fold_row_groups: fold_keccak_row_groups,
            fold_row_planes,
            fold4_row_planes,
            chi_lane_dots,
            chi_row_quad_dickson,
        },
    ];
    kernels.extend(arch_kernels());
    kernels
}

/// The product in `GF(2)[x] / (x^128 + x^7 + x^2 + x + 1)`, one coefficient of `b` at a time.
/// Bit `i` of an element is its coefficient on `x^i`.
fn mul(mut a: u128, b: u128) -> u128 {
    let mut product = 0;
    for bit in 0..128 {
        if b >> bit & 1 == 1 {
            product ^= a;
        }
        let overflow = a >> 127 == 1;
        a <<= 1;
        if overflow {
            a ^= 1 << 7 | 1 << 2 | 1 << 1 | 1;
        }
    }
    product
}

fn element(words: [u64; 2]) -> u128 {
    u128::from(words[0]) | u128::from(words[1]) << 64
}

fn entry(planes: Planes<'_>, j: usize) -> u128 {
    element([planes.0[j], planes.1[j]])
}

#[test]
fn every_form_folds_rows_and_sums_chi_like_the_bitwise_field() {
    let mut rng = Rng::new(7781);
    let kernels = kernels();
    for n in (0..=17).chain([63, 64, 65, 320]) {
        let input: [Vec<u64>; 12] =
            std::array::from_fn(|_| (0..n).map(|_| rng.next_u64()).collect());
        let [w, c, a0, a1, b0, b1]: [Planes<'_>; 6] =
            std::array::from_fn(|j| (input[2 * j].as_slice(), input[2 * j + 1].as_slice()));
        let (rho, kappa) = (rng.ext(), rng.ext());
        let (rho_bits, kappa_bits) = (element(rho.limbs()), element(kappa.limbs()));

        let folded: Vec<u128> = (0..n)
            .map(|j| entry(a0, j) ^ mul(rho_bits, entry(a0, j) ^ entry(a1, j)))
            .collect();
        let mut sums = [0u128; 3];
        for j in 0..n {
            let [w, c, a0, a1, b0, b1] = [w, c, a0, a1, b0, b1].map(|planes| entry(planes, j));
            sums[0] ^= mul(mul(w, a0 ^ kappa_bits) ^ c, b0);
            sums[1] ^= mul(mul(w, a0 ^ a1), b0 ^ b1);
            sums[2] ^= mul(mul(w, a1 ^ kappa_bits) ^ c, b1);
        }

        for kernel in &kernels {
            let (mut lo, mut hi) = (vec![0u64; n], vec![0u64; n]);
            // SAFETY: `kernels` returns forms this CPU runs, and every plane holds `n` words.
            unsafe { (kernel.fold_row_planes)((&mut lo, &mut hi), a0, a1, rho, n) };
            let got: Vec<u128> = (0..n).map(|j| entry((&lo, &hi), j)).collect();
            assert_eq!(got, folded, "{}: fold of {n}", kernel.name);

            for direct in [false, true] {
                // Sums add to what the accumulators hold.
                let start = [rng.ext(), rng.ext(), rng.ext()];
                let mut acc = start.map(|value| {
                    let mut acc = Unreduced::ZERO;
                    acc.add_product(value, F::ONE);
                    acc
                });
                let [zero, infinity, endpoint] = &mut acc;
                // SAFETY: `kernels` returns forms this CPU runs, and every plane holds `n` words.
                unsafe {
                    (kernel.chi_lane_dots)(
                        zero, infinity, endpoint, w, c, a0, a1, b0, b1, kappa, n, direct,
                    );
                }
                for (which, (acc, start)) in acc.into_iter().zip(start).enumerate() {
                    let added = if which == 2 && !direct {
                        0
                    } else {
                        sums[which]
                    };
                    assert_eq!(
                        element(acc.reduce().limbs()),
                        element(start.limbs()) ^ added,
                        "{}: sum {which} of {n}, direct {direct}",
                        kernel.name
                    );
                }
            }
        }
    }
}

/// The four destinations of a row fold over the two halves of its output.
fn row_planes<'a>(
    lo: &'a mut [[u64; ROW_BITS]; GROUPS_PER_BLOCK],
    hi: &'a mut [[u64; ROW_BITS]; GROUPS_PER_BLOCK],
) -> [PlanesMut<'a>; GROUPS_PER_BLOCK] {
    let mut hi = hi.iter_mut();
    lo.each_mut()
        .map(|lo| (lo.as_mut_slice(), hi.next().unwrap().as_mut_slice()))
}

/// Bit `16 * q + b` of a group is bit `b` of its pack `q`. It contributes the embedding of that
/// bit, evaluated at `s`, times the weight of the pack.
fn bit_contributions(s: F, rhos: &[F; SKIP]) -> Vec<u128> {
    let s = element(s.limbs());
    let mut powers = vec![1u128];
    for i in 0..31 {
        powers.push(mul(powers[i], s));
    }
    let mut contributions = Vec::new();
    for q in 0..GROUP {
        let weight = rhos.iter().enumerate().fold(1, |acc, (k, rho)| {
            let rho = element(rho.limbs());
            mul(acc, if q >> k & 1 == 1 { rho } else { rho ^ 1 })
        });
        for embedding in RMFE.emb {
            let at_s = (0..32)
                .filter(|i| embedding >> i & 1 == 1)
                .fold(0, |acc, i| acc ^ powers[i]);
            contributions.push(mul(weight, at_s));
        }
    }
    contributions
}

#[test]
fn every_form_folds_a_block_like_the_bitwise_field() {
    const BLOCK_ROWS: usize = 5;
    let mut rng = Rng::new(7789);
    let s = rng.ext();
    let rhos: [F; SKIP] = std::array::from_fn(|_| rng.ext());
    let contributions = bit_contributions(s, &rhos);
    let tables = FoldTables::new(s, &rhos);
    let block: Vec<u64> = (0..BLOCK_ROWS * ROW_BITS * BLOCK_WORDS)
        .map(|_| rng.next_u64())
        .collect();
    let folded: Vec<[u128; GROUPS_PER_BLOCK]> = block
        .as_chunks::<BLOCK_WORDS>()
        .0
        .iter()
        .map(|position| {
            std::array::from_fn(|group| {
                let bits = element([position[2 * group], position[2 * group + 1]]);
                (0..128)
                    .filter(|bit| bits >> bit & 1 == 1)
                    .fold(0, |acc, bit| acc ^ contributions[bit])
            })
        })
        .collect();
    for kernel in kernels() {
        // The last start is not a multiple of a row.
        for start in (0..BLOCK_ROWS).map(|row| row * ROW_BITS).chain([7]) {
            let (mut lo, mut hi) = ([[0; ROW_BITS]; 4], [[0; ROW_BITS]; 4]);
            // SAFETY: `kernels` returns forms this CPU runs, the block holds the row and every
            // destination is one row long.
            unsafe {
                (kernel.fold_row_groups)(&block, start, &tables, row_planes(&mut lo, &mut hi));
            }
            for (group, planes) in lo.iter().zip(&hi).enumerate() {
                let got: Vec<u128> = (0..ROW_BITS)
                    .map(|j| entry((planes.0, planes.1), j))
                    .collect();
                let want: Vec<u128> = folded[start..][..ROW_BITS]
                    .iter()
                    .map(|position| position[group])
                    .collect();
                assert_eq!(got, want, "{}: group {group} from {start}", kernel.name);
            }
        }
    }
}

/// Fold one row with `block_words` words of block and a last plane of `plane_words` words.
fn fold_with_lengths(block_words: usize, start: usize, plane_words: usize) {
    let tables = FoldTables::new(F::ONE, &[F::ONE; SKIP]);
    let block = vec![0u64; block_words];
    // The buffers hold whole rows, so a missing check would not corrupt memory here.
    let (mut lo, mut hi) = ([[0u64; ROW_BITS]; 4], [[0u64; ROW_BITS]; 4]);
    let mut dst = row_planes(&mut lo, &mut hi);
    let last = std::mem::take(&mut dst[3].1);
    dst[3].1 = &mut last[..plane_words];
    fold_keccak_row_groups(&block, start, &tables, dst);
}

#[test]
fn a_row_that_ends_with_its_block_is_folded() {
    fold_with_lengths(2 * ROW_BITS * BLOCK_WORDS, ROW_BITS, ROW_BITS);
}

#[test]
#[should_panic(expected = "a destination plane is not one row long")]
fn a_short_destination_plane_is_refused() {
    fold_with_lengths(ROW_BITS * BLOCK_WORDS, 0, ROW_BITS - 1);
}

#[test]
#[should_panic(expected = "the block ends before the row")]
fn a_short_block_is_refused() {
    fold_with_lengths(2 * ROW_BITS * BLOCK_WORDS - 1, ROW_BITS, ROW_BITS);
}

#[test]
#[should_panic(expected = "the block ends before the row")]
fn a_start_whose_word_index_overflows_is_refused() {
    fold_with_lengths(
        ROW_BITS * BLOCK_WORDS,
        usize::MAX / BLOCK_WORDS + 1,
        ROW_BITS,
    );
}

#[test]
fn every_form_fold4_matches_the_bitwise_field() {
    let mut rng = Rng::new(7793);
    let kernels = kernels();
    for n in (0..=17).chain([63, 64, 65, 320]) {
        let lo: [Vec<u64>; 4] = std::array::from_fn(|_| (0..n).map(|_| rng.next_u64()).collect());
        let hi: [Vec<u64>; 4] = std::array::from_fn(|_| (0..n).map(|_| rng.next_u64()).collect());
        let rows: [Planes<'_>; 4] = std::array::from_fn(|i| (lo[i].as_slice(), hi[i].as_slice()));
        let w: [F; 3] = std::array::from_fn(|_| rng.ext());
        let wb = w.map(|x| element(x.limbs()));
        let expected: Vec<u128> = (0..n)
            .map(|j| {
                let r = rows.map(|p| entry(p, j));
                r[0] ^ mul(r[0] ^ r[1], wb[0])
                    ^ mul(r[0] ^ r[2], wb[1])
                    ^ mul(r[0] ^ r[3], wb[2])
            })
            .collect();
        for kernel in &kernels {
            let (mut d_lo, mut d_hi) = (vec![0u64; n], vec![0u64; n]);
            // SAFETY: `kernels` returns forms this CPU runs, and every plane holds `n` words.
            unsafe { (kernel.fold4_row_planes)((&mut d_lo, &mut d_hi), rows, w, n) };
            let got: Vec<u128> = (0..n).map(|j| entry((&d_lo, &d_hi), j)).collect();
            assert_eq!(got, expected, "{}: fold4 of {n}", kernel.name);
        }
    }
}

#[test]
fn every_form_dickson_quad_matches_scalar_relation_and_zero_weight_falls_back() {
    use crate::keccak::{along, BITS};

    let mut rng = Rng::new(7817);
    let kappa = rng.ext();
    let weights: Vec<F> = (0..BITS).map(|_| rng.ext()).collect();
    let plan = DicksonPlan::try_new(&weights, kappa).expect("random weights are nonzero");

    // Verify zero-weight fallback returns `None` when any w0, w1, or w4 is zero.
    for lane in [0usize, 1, 4] {
        let mut zeroed = weights.clone();
        zeroed[lane * LANE_BITS + 17] = F::ZERO;
        assert!(DicksonPlan::try_new(&zeroed, kappa).is_none());
    }

    let rows_f: [Vec<F>; 4] = std::array::from_fn(|_| (0..BITS).map(|_| rng.ext()).collect());
    let rows_lo: [Vec<u64>; 4] =
        std::array::from_fn(|i| rows_f[i].iter().map(|v| v.c0).collect());
    let rows_hi: [Vec<u64>; 4] =
        std::array::from_fn(|i| rows_f[i].iter().map(|v| v.c1).collect());

    let rel_f = |t: &[F]| -> F {
        (0..BITS)
            .map(|j| {
                (weights[j] * (kappa + t[along(j, 1)]) + kappa * weights[along(j, 2)])
                    * t[along(j, 2)]
            })
            .sum()
    };
    let rel_q = |t: &[F]| -> F {
        (0..BITS)
            .map(|j| weights[j] * t[along(j, 1)] * t[along(j, 2)])
            .sum()
    };
    let xor_rows = |a: &[F], b: &[F]| -> Vec<F> { a.iter().zip(b).map(|(&x, &y)| x + y).collect() };
    let r01 = xor_rows(&rows_f[0], &rows_f[1]);
    let r23 = xor_rows(&rows_f[2], &rows_f[3]);
    let r02 = xor_rows(&rows_f[0], &rows_f[2]);
    let r13 = xor_rows(&rows_f[1], &rows_f[3]);
    let r0123 = xor_rows(&r01, &r23);
    let expected = [
        rel_f(&rows_f[0]),
        rel_q(&r01),
        rel_f(&rows_f[2]),
        rel_q(&r23),
        rel_f(&rows_f[1]),
        rel_q(&r02),
        rel_q(&r13),
        rel_q(&r0123),
    ];

    for kernel in kernels() {
        let mut acc = [Unreduced::ZERO; 8];
        let mut sq_acc = [Unreduced::ZERO; 4];
        for r in 0..KECCAK_ROWS {
            let start = r * ROW_BITS;
            let row_slices: [Planes<'_>; 4] = std::array::from_fn(|i| {
                (
                    &rows_lo[i][start..start + ROW_BITS],
                    &rows_hi[i][start..start + ROW_BITS],
                )
            });
            // SAFETY: `kernels` returns forms this CPU runs, and every slice has `ROW_BITS` words.
            unsafe {
                (kernel.chi_row_quad_dickson)(&mut acc, &mut sq_acc, &plan.rows[r], row_slices);
            }
        }
        let mut got = acc.map(Unreduced::reduce);
        let sq = sq_acc.map(|s| s.reduce().square());
        got[0] += sq[0] + plan.delta;
        got[1] += sq[0] + sq[1];
        got[2] += sq[2] + plan.delta;
        got[3] += sq[2] + sq[3];
        got[4] += sq[1] + plan.delta;
        got[5] += sq[0] + sq[2];
        got[6] += sq[1] + sq[3];
        got[7] += sq[0] + sq[1] + sq[2] + sq[3];
        assert_eq!(got, expected, "{}: dickson quad sums", kernel.name);
    }
}
