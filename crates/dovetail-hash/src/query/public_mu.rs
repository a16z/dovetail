//! Exact public contribution, with no transcript state on worker threads.

use dovetail_keccak_gkr::F;
#[cfg(any(feature = "prover", feature = "parallel-verifier"))]
use rayon::prelude::*;

type ByteTable = (usize, [F; 256]);

fn byte_tables(mu_weights: &[F]) -> Vec<ByteTable> {
    let mut tables = Vec::with_capacity(mu_weights.len().div_ceil(8));
    for (byte_idx, chunk) in mu_weights.chunks(8).enumerate() {
        if chunk.iter().all(|&w| w == F::ZERO) {
            continue;
        }
        let mut table = [F::ZERO; 256];
        for bit in 0..8 {
            let w = chunk.get(bit).copied().unwrap_or(F::ZERO);
            let step = 1usize << bit;
            for idx in 0..step {
                table[idx + step] = table[idx] + w;
            }
        }
        tables.push((byte_idx, table));
    }
    tables
}

#[inline]
fn record_contribution(mu: &[u8; 64], rw: F, tables: &[ByteTable]) -> F {
    let mut acc0 = F::ZERO;
    let mut acc1 = F::ZERO;
    let mut acc2 = F::ZERO;
    let mut acc3 = F::ZERO;
    let (groups, remainder) = tables.as_chunks::<4>();
    for group in groups {
        acc0 += group[0].1[usize::from(mu[group[0].0])];
        acc1 += group[1].1[usize::from(mu[group[1].0])];
        acc2 += group[2].1[usize::from(mu[group[2].0])];
        acc3 += group[3].1[usize::from(mu[group[3].0])];
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    for (byte_idx, table) in remainder {
        acc += table[usize::from(mu[*byte_idx])];
    }
    rw * acc
}

pub(super) fn contribution(mus: &[[u8; 64]], eq_record: &[F], mu_weights: &[F]) -> F {
    let tables = byte_tables(mu_weights);
    if tables.is_empty() || mus.is_empty() || eq_record.is_empty() {
        return F::ZERO;
    }
    // Binary-field addition is exact XOR, associative and commutative.
    #[cfg(any(feature = "prover", feature = "parallel-verifier"))]
    if rayon::current_num_threads() > 1 {
        return mus
            .par_iter()
            .zip(eq_record.par_iter())
            .map(|(mu, &rw)| record_contribution(mu, rw, &tables))
            .reduce(|| F::ZERO, |left, right| left + right);
    }
    mus.iter().zip(eq_record).fold(F::ZERO, |acc, (mu, &rw)| {
        acc + record_contribution(mu, rw, &tables)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_contribution(mus: &[[u8; 64]], eq_record: &[F], mu_weights: &[F]) -> F {
        mus.iter().zip(eq_record).fold(F::ZERO, |sum, (mu, &rw)| {
            let mut acc = F::ZERO;
            for (bit, &w) in mu_weights.iter().enumerate() {
                if mu[bit / 8] >> (bit % 8) & 1 != 0 {
                    acc += w;
                }
            }
            sum + rw * acc
        })
    }

    #[allow(
        clippy::cast_sign_loss,
        reason = "the index is a nonnegative loop counter"
    )]
    fn sample_inputs(count: usize) -> (Vec<[u8; 64]>, Vec<F>, Vec<F>) {
        let mus = (0..count)
            .map(|r| {
                core::array::from_fn(|j| {
                    ((r.wrapping_mul(131) ^ j.wrapping_mul(17) ^ (r >> 3)) & 0xff) as u8
                })
            })
            .collect();
        let eq = (0..count)
            .map(|r| F::new((r as u64).wrapping_mul(0x9e37_79b9) + 1, (r as u64) + 3))
            .collect();
        let weights = (0..512)
            .map(|b| F::new((b as u64).wrapping_mul(0x517c_c1b7) + 5, (b as u64) ^ 0xa5))
            .collect();
        (mus, eq, weights)
    }

    #[test]
    fn byte_table_matches_bitwise_reference() {
        let (mus, eq, weights) = sample_inputs(256);
        assert_eq!(
            contribution(&mus, &eq, &weights),
            reference_contribution(&mus, &eq, &weights)
        );

        let mut sparse = vec![F::ZERO; 512];
        for &bit in &[0usize, 7, 8, 19, 63, 64, 255, 504, 511] {
            sparse[bit] = weights[bit];
        }
        assert_eq!(
            contribution(&mus, &eq, &sparse),
            reference_contribution(&mus, &eq, &sparse)
        );

        // Partial trailing byte and empty cases.
        assert_eq!(
            contribution(&mus[..17], &eq[..17], &weights[..29]),
            reference_contribution(&mus[..17], &eq[..17], &weights[..29])
        );
        assert_eq!(contribution(&[], &[], &weights), F::ZERO);
        assert_eq!(contribution(&mus, &eq, &[F::ZERO; 512]), F::ZERO);
    }
}
