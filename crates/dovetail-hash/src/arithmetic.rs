//! Dense sumcheck arithmetic independent of source geometry and transcript labels.
use dovetail_keccak_gkr::F;
#[cfg(feature = "prover")]
use rayon::prelude::*;

pub(crate) fn next_claim(old: F, message: [F; 2], r: F) -> F {
    // p(0) + p(1) = c1 + c2 in characteristic two, so c1 = claim + c2.
    message[0] + r * (old + message[1] + r * message[1])
}

#[cfg(feature = "prover")]
pub(crate) fn fold(v: &mut Vec<F>, r: F) {
    let n = v.len() / 2;
    let (lo, hi) = v.split_at_mut(n);
    if n >= 4096 {
        lo.par_iter_mut()
            .with_min_len(1024)
            .zip(hi.par_iter())
            .for_each(|(a, b)| *a += r * (*a + *b));
        v.truncate(n);
        return;
    }
    for (a, b) in lo.iter_mut().zip(hi) {
        *a += r * (*a + *b);
    }
    v.truncate(n);
}

#[cfg(feature = "prover")]
pub(crate) fn round(a: &[F], b: &[F]) -> [F; 2] {
    let n = a.len() / 2;
    if n >= 4096 {
        return (0..n.div_ceil(1024))
            .into_par_iter()
            .map(|chunk| {
                let mut result = [F::ZERO; 2];
                for i in chunk * 1024..((chunk + 1) * 1024).min(n) {
                    result[0] += a[i] * b[i];
                    result[1] += (a[i] + a[n + i]) * (b[i] + b[n + i]);
                }
                result
            })
            .reduce(|| [F::ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
    }
    let mut c0 = F::ZERO;
    let mut c2 = F::ZERO;
    for i in 0..n {
        c0 += a[i] * b[i];
        c2 += (a[i] + a[n + i]) * (b[i] + b[n + i]);
    }
    [c0, c2]
}

/// The round message of the combined functional: the sum over the queries of
/// the coefficient times the round message of the query's own product.
#[cfg(feature = "prover")]
pub(crate) fn combined_round(coefficients: &[F], sources: &[Vec<F>], weights: &[Vec<F>]) -> [F; 2] {
    coefficients.iter().zip(sources).zip(weights).fold(
        [F::ZERO; 2],
        |sum, ((&coefficient, a), b)| {
            let part = round(a, b);
            [
                sum[0] + coefficient * part[0],
                sum[1] + coefficient * part[1],
            ]
        },
    )
}

/// The right-hand side of the final check: the sum over the queries of the
/// coefficient, the final weight and the declared source value.
pub(crate) fn combine(coefficients: &[F], weights: &[F], values: &[F]) -> F {
    coefficients
        .iter()
        .zip(weights)
        .zip(values)
        .fold(F::ZERO, |acc, ((&coefficient, &weight), &value)| {
            acc + coefficient * weight * value
        })
}

#[inline]
pub(crate) fn dot_sparse(weights: &[F], table: &[F]) -> F {
    weights.iter().zip(table).fold(
        F::ZERO,
        |acc, (&w, &e)| {
            if w == F::ZERO {
                acc
            } else {
                acc + w * e
            }
        },
    )
}

#[cfg(test)]
mod dot_tests {
    use super::*;

    fn dot_dense(weights: &[F], table: &[F]) -> F {
        weights
            .iter()
            .zip(table)
            .fold(F::ZERO, |acc, (&w, &e)| acc + w * e)
    }

    #[test]
    fn dot_sparse_matches_dense_dot() {
        let table: Vec<F> = (0..256u64)
            .map(|i| F::new(i.wrapping_mul(0x9e37_79b9) + 3, i ^ 0xa5))
            .collect();
        let dense_w: Vec<F> = (0..256u64)
            .map(|i| F::new(i.wrapping_mul(0x517c_c1b7) + 1, i + 7))
            .collect();
        assert_eq!(dot_sparse(&dense_w, &table), dot_dense(&dense_w, &table));

        let mut sparse_w = vec![F::ZERO; 256];
        for &idx in &[0usize, 13, 64, 127, 255] {
            sparse_w[idx] = dense_w[idx];
        }
        assert_eq!(dot_sparse(&sparse_w, &table), dot_dense(&sparse_w, &table));
        assert_eq!(dot_sparse(&[F::ZERO; 256], &table), F::ZERO);
        assert_eq!(dot_sparse(&[], &[]), F::ZERO);
    }
}
