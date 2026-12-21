use super::*;
use crate::basis::carry;
use crate::kernels::embed;
use crate::primitives::test_rng::Rng;

#[test]
fn tiled_factor_dots_match_scalar_field_relation_including_direct_endpoint() {
    let mut rng = Rng::new(831);
    let s = rng.ext();
    let field = PowerField::new(s).unwrap();
    let kappa = rng.ext();
    let claim = Claim {
        value: F::ZERO,
        mu: [F::ZERO; crate::rmfe::PACK],
        point: vec![],
        weights: (0..BITS).map(|_| rng.ext()).collect(),
    };
    let round = Round::new(&field, &claim, s, kappa);
    let rows: [Vec<F>; 2] = std::array::from_fn(|_| (0..BITS).map(|_| rng.ext()).collect());
    let mut pair = vec![0; 2 * ROW];
    for half in 0..2 {
        #[allow(clippy::needless_range_loop)]
        for j in 0..BITS {
            set(
                &mut pair[half * ROW..][..ROW],
                BITS,
                j,
                &field.encode(rows[half][j]),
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
    let field = PowerField::new(s).unwrap();
    let rhos: Vec<F> = (0..SKIP).map(|_| rng.ext()).collect();
    let byte_tables_vec = build_table_fold_bytes(&field, &rhos);
    let byte_tables: &[[Element; 256]; 2 * GROUP] = byte_tables_vec.as_slice().try_into().unwrap();
    let fold_enc: Vec<Element> = eq_table(&rhos).iter().map(|&e| field.encode(e)).collect();
    let fold: [[u64; GROUP]; FIELD_WORDS] =
        std::array::from_fn(|k| std::array::from_fn(|q| fold_enc[q][k]));
    for _ in 0..32 {
        let block_words: [u64; BLOCK_WORDS] = std::array::from_fn(|_| rng.next_u64());
        let e = embed(&block_words);
        for half in 0..2 {
            let group: &[u32; GROUP] = e[GROUP * half..][..GROUP].try_into().unwrap();
            let wide: [u64; TABLE_WORDS] = carry(&crate::kernels::fold_group(group, &fold));
            let mut ref_row = [0u64; FIELD_WORDS];
            field.reduce_row(&mut ref_row, &wide, 1);
            let got = fold_block_half(
                block_words[4 * half..4 * (half + 1)].try_into().unwrap(),
                byte_tables,
            );
            assert_eq!(got, ref_row);
        }
    }
}
