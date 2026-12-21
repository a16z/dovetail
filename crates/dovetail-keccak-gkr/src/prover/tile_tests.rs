use super::*;
use crate::basis::PolyEval;
use crate::kernels::embed;
use crate::primitives::test_rng::Rng;

#[test]
fn tiled_factor_dots_match_scalar_field_relation_including_direct_endpoint() {
    let mut rng = Rng::new(831);
    let s = rng.ext();
    let kappa = rng.ext();
    let claim = Claim {
        value: F::ZERO,
        mu: [F::ZERO; crate::rmfe::PACK],
        point: vec![],
        weights: (0..BITS).map(|_| rng.ext()).collect(),
    };
    let round = Round::new(&claim, s, kappa);
    let rows: [Vec<F>; 2] = std::array::from_fn(|_| (0..BITS).map(|_| rng.ext()).collect());
    let mut pair = vec![0; 2 * ROW];
    for half in 0..2 {
        #[allow(clippy::needless_range_loop)]
        for j in 0..BITS {
            set(
                &mut pair[half * ROW..][..ROW],
                BITS,
                j,
                &rows[half][j].limbs(),
            );
        }
    }
    let relation = |t: &[F]| -> F {
        (0..BITS)
            .map(|j| {
                (claim.weights[j] * (kappa + t[along(j, 1)]) + kappa * claim.weights[along(j, 2)])
                    * t[along(j, 2)]
            })
            .sum()
    };
    let slope: Vec<_> = rows[0].iter().zip(&rows[1]).map(|(&a, &b)| a + b).collect();
    let infinity: F = (0..BITS)
        .map(|j| claim.weights[j] * slope[along(j, 1)] * slope[along(j, 2)])
        .sum();
    for weight in [F::ZERO, F::ONE, rng.ext()] {
        for one in [One::Direct, One::Derived] {
            let mut sums = RoundSums::default();
            round.add_pair(&mut sums, &pair, weight, one);
            let actual = round.finish(&sums);
            let endpoint = if matches!(one, One::Direct) {
                weight * relation(&rows[1])
            } else {
                F::ZERO
            };
            assert_eq!(
                actual,
                (weight * relation(&rows[0]), weight * infinity, endpoint)
            );
        }
    }
}

#[test]
fn table_fold_bytes_matches_embed_fold_group_and_reduce() {
    let mut rng = Rng::new(919);
    let s = rng.ext();
    let eval = PolyEval::new(s, 4);
    let rhos: Vec<F> = (0..SKIP).map(|_| rng.ext()).collect();
    let fold = eq_table(&rhos);
    let byte_tables_vec = std_gf128::build_table_fold_bytes(s, &rhos);
    let byte_tables: &[[Element; 256]; 2 * GROUP] = byte_tables_vec.as_slice().try_into().unwrap();
    let block: Vec<u64> = (0..BITS * BLOCK_WORDS).map(|_| rng.next_u64()).collect();
    let mut out_lo = vec![[0_u64; KECCAK_ROW_BITS]; crate::kernels::GROUPS_PER_BLOCK];
    let mut out_hi = vec![[0_u64; KECCAK_ROW_BITS]; crate::kernels::GROUPS_PER_BLOCK];
    let [l0, l1, l2, l3] = out_lo.as_mut_slice() else {
        unreachable!()
    };
    let [h0, h1, h2, h3] = out_hi.as_mut_slice() else {
        unreachable!()
    };
    std_gf128::fold_keccak_row_groups(
        &block,
        0,
        byte_tables,
        [(l0, h0), (l1, h1), (l2, h2), (l3, h3)],
    );
    for j in 0..KECCAK_ROW_BITS {
        let bw: [u64; BLOCK_WORDS] = block[j * BLOCK_WORDS..(j + 1) * BLOCK_WORDS]
            .try_into()
            .unwrap();
        let e = embed(&bw);
        for grp in 0..crate::kernels::GROUPS_PER_BLOCK {
            let expected: F = (0..GROUP)
                .map(|q| fold[q] * eval.eval(&[u64::from(e[grp * GROUP + q])]))
                .sum();
            let got = F::new(out_lo[grp][j], out_hi[grp][j]);
            assert_eq!(got, expected, "j={j}, grp={grp}");
        }
    }
}
