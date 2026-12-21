//! Equality tables shared by all parameter sets.
use dovetail_keccak_gkr::F;
#[cfg(any(feature = "prover", feature = "parallel-verifier"))]
use rayon::prelude::*;

fn eq_table_serial(r: &[F]) -> Vec<F> {
    let mut out = vec![F::ZERO; 1 << r.len()];
    out[0] = F::ONE;
    for (i, &r) in r.iter().enumerate() {
        for j in 0..1 << i {
            let hi = out[j] * r;
            out[j + (1 << i)] = hi;
            out[j] += hi;
        }
    }
    out
}

/// LSB-first multilinear equality table: `table[i] = prod_j (bit_j(i) ? r_j : 1 + r_j)`.
#[must_use]
pub(crate) fn eq_table(r: &[F]) -> Vec<F> {
    #[cfg(any(feature = "prover", feature = "parallel-verifier"))]
    if r.len() >= 12 && rayon::current_num_threads() > 1 {
        let split = r.len() - 4;
        let sub_len = 1_usize << split;
        let hi_weights = eq_table_serial(&r[split..]);
        let lo_coords = &r[..split];
        let mut out = vec![F::ZERO; 1_usize << r.len()];
        out.par_chunks_exact_mut(sub_len)
            .zip(hi_weights.par_iter())
            .for_each(|(chunk, &root)| {
                chunk[0] = root;
                for (i, &coord) in lo_coords.iter().enumerate() {
                    let half = 1_usize << i;
                    for j in 0..half {
                        let hi = chunk[j] * coord;
                        chunk[j + half] = hi;
                        chunk[j] += hi;
                    }
                }
            });
        return out;
    }
    eq_table_serial(r)
}

#[cfg(test)]
mod eq_parallel_tests {
    use super::*;

    #[test]
    fn eq_table_matches_serial_reference_for_large_points() {
        for &vars in &[12_usize, 15] {
            let r: Vec<F> = (0..vars)
                .map(|i| F::new((i as u64).wrapping_mul(0x9e37_79b9) + 11, (i as u64) + 3))
                .collect();
            let expected = eq_table_serial(&r);
            assert_eq!(eq_table(&r), expected, "vars={vars}");
            #[cfg(any(feature = "prover", feature = "parallel-verifier"))]
            {
                let run_on = |threads: usize| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap()
                        .install(|| eq_table(&r))
                };
                assert_eq!(run_on(1), expected, "1t vars={vars}");
                assert_eq!(run_on(4), expected, "4t vars={vars}");
            }
        }
    }
}
