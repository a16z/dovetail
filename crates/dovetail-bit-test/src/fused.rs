//! Prefix contractions, output claims and norm checks for the round prover.
use crate::{
    engine::eq_table,
    field::{centered, from_base, from_i64, scale, E, F},
    prefix::{Prefix, Values},
};
use jolt_field::Zero;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(crate) fn fold_rows(table: &mut Vec<E>, radix: usize, r: E) {
    let half = radix / 2;
    let channels = table.len() / radix;
    for c in 0..channels {
        for a in 0..half {
            let lo = table[c * radix + a];
            let hi = table[c * radix + half + a];
            table[c * half + a] = lo + r * (hi - lo);
        }
    }
    table.truncate(channels * half);
}
pub(crate) fn prefix_at_tail(
    prefix: &Prefix,
    channels: usize,
    radix: usize,
    point: &[E],
) -> Vec<E> {
    let weights = eq_table(point);
    match &prefix.values {
        Values::I8(v) => prefix_at_tail_typed(v, prefix.lo, prefix.hi, channels, radix, &weights),
        Values::I16(v) => prefix_at_tail_typed(v, prefix.lo, prefix.hi, channels, radix, &weights),
        Values::I32(v) => prefix_at_tail_typed(v, prefix.lo, prefix.hi, channels, radix, &weights),
        Values::I64(v) => prefix_at_tail_typed(v, prefix.lo, prefix.hi, channels, radix, &weights),
    }
}

// Tail positions of one task of the table contraction, a multiple of its
// tile. A tail of at most one run is contracted on the calling thread.
const TAIL_RUN: usize = 32;

#[allow(clippy::items_after_statements)] // Only the table lookup path uses this tile size.
fn prefix_at_tail_typed<T: Copy + Into<i64> + Sync>(
    prefix: &[T],
    lo: i64,
    hi: i64,
    channels: usize,
    radix: usize,
    weights: &[E],
) -> Vec<E> {
    let tail = weights.len();
    assert_eq!(prefix.len(), channels * radix * tail);
    if tail == 1 {
        return prefix
            .iter()
            .copied()
            .map(|v| from_base(from_i64(v.into())))
            .collect();
    }
    let cells = channels * radix;
    // Construction checked every entry and retained the exact extrema. No
    // full field re-expansion or bounds scan is needed at proof time.
    let range = i128::from(hi) - i128::from(lo) + 1;
    if range <= 0 || range > 2048 || range > (cells / 2) as i128 {
        return prefix_at_tail_typed_direct(
            prefix,
            channels,
            radix,
            weights,
            lo.unsigned_abs().max(hi.unsigned_abs()),
        );
    }
    let range = range as usize;
    // Four adjacent tail positions share a tile. This keeps the output and
    // weight tables small while reading short contiguous source spans.
    const TILE: usize = 4;
    // The contraction over the tail positions of one run, with tables of
    // its own. Every output cell is a sum of field elements over the tail,
    // so the outputs of the runs add up to the whole contraction.
    let run = |begin: usize| -> Vec<E> {
        let end = (begin + TAIL_RUN).min(tail);
        let mut h = vec![E::zero(); cells];
        let mut tables = vec![E::zero(); TILE * range];
        for first in (begin..end).step_by(TILE) {
            let count = (end - first).min(TILE);
            for t in 0..count {
                let w = weights[first + t];
                let table = &mut tables[t * range..(t + 1) * range];
                table[0] = scale(w, from_i64(lo));
                for j in 1..range {
                    table[j] = crate::simd_field::add(table[j - 1], w);
                }
            }
            for c in 0..channels {
                let out = &mut h[c * radix..(c + 1) * radix];
                for t in 0..count {
                    let start = (c * tail + first + t) * radix;
                    let table = &tables[t * range..(t + 1) * range];
                    for (dst, &value) in out.iter_mut().zip(&prefix[start..start + radix]) {
                        let index = (value.into() - lo) as usize;
                        *dst = crate::simd_field::add(*dst, table[index]);
                    }
                }
            }
        }
        h
    };
    if tail <= TAIL_RUN {
        return run(0);
    }
    let begins: Vec<usize> = (0..tail).step_by(TAIL_RUN).collect();
    #[cfg(feature = "parallel")]
    let runs: Vec<Vec<E>> = begins.into_par_iter().map(run).collect();
    #[cfg(not(feature = "parallel"))]
    let runs: Vec<Vec<E>> = begins.into_iter().map(run).collect();
    let mut h = vec![E::zero(); cells];
    for part in &runs {
        for (dst, &value) in h.iter_mut().zip(part) {
            *dst = crate::simd_field::add(*dst, value);
        }
    }
    h
}

fn prefix_at_tail_typed_direct<T: Copy + Into<i64>>(
    prefix: &[T],
    channels: usize,
    radix: usize,
    weights: &[E],
    max_abs: u64,
) -> Vec<E> {
    let tail = weights.len();
    if prefix_delayed_bound(max_abs, tail) {
        let mut h = Vec::with_capacity(channels * radix);
        for c in 0..channels {
            let source = &prefix[c * tail * radix..(c + 1) * tail * radix];
            for a in 0..radix {
                let (mut sum0, mut sum1) = (0i128, 0i128);
                for (t, &weight) in weights.iter().enumerate() {
                    let value = i128::from(source[t * radix + a].into());
                    sum0 += value * i128::from(weight.c0().to_canonical_u64());
                    sum1 += value * i128::from(weight.c1().to_canonical_u64());
                }
                h.push(E::new(
                    reduce_signed_prefix(sum0),
                    reduce_signed_prefix(sum1),
                ));
            }
        }
        return h;
    }
    let mut h = vec![E::zero(); channels * radix];
    for c in 0..channels {
        for t in 0..tail {
            for a in 0..radix {
                h[c * radix + a] += scale(
                    weights[t],
                    from_i64(prefix[(c * tail + t) * radix + a].into()),
                );
            }
        }
    }
    h
}

fn prefix_delayed_bound(max_abs: u64, tail: usize) -> bool {
    // Each weight coordinate is canonical and <q<2^64. Thus every
    // partial signed sum has magnitude <= max_abs*tail*(q-1) < 2^92.
    // Products and sums fit i128, and the magnitude's high u64 is <2^28,
    // exactly the precondition of reduce_wide. unsigned_abs handles i64::MIN
    // when computing max_abs; it fails this gate and takes the field fallback.
    u128::from(max_abs)
        .checked_mul(tail as u128)
        .is_some_and(|bound| bound < (1u128 << 28))
}

#[inline(always)]
fn reduce_signed_prefix(value: i128) -> F {
    let reduced = crate::verifier_lookup::reduce_wide(value.unsigned_abs());
    if value < 0 {
        -reduced
    } else {
        reduced
    }
}

pub fn output_claim(outputs: &[F], lambda: &[E]) -> Result<E, String> {
    if outputs.len() != lambda.len() {
        return Err("wrong output weight count".into());
    }
    Ok(outputs
        .iter()
        .zip(lambda)
        .fold(E::zero(), |v, (&y, &l)| v + scale(l, y)))
}
/// Verify each revealed chain's exact centered integer norm with early rejection.
pub fn check_norms(
    outputs: &[F],
    groups: usize,
    width: usize,
    cap: u128,
) -> Result<Vec<u128>, String> {
    if groups == 0 || width == 0 || groups.checked_mul(width) != Some(outputs.len()) {
        return Err("wrong revealed output shape".into());
    }
    let mut energies = Vec::with_capacity(groups);
    for ys in outputs.chunks(width) {
        let mut energy = 0u128;
        for &y in ys {
            let z = centered(y).unsigned_abs();
            let square = z * z;
            if square > cap || energy > cap - square {
                return Err("revealed norm exceeds cap".into());
            }
            energy += square;
        }
        energies.push(energy);
    }
    Ok(energies)
}
#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::One;
    fn prefix_at_tail_direct(prefix: &[F], channels: usize, radix: usize, weights: &[E]) -> Vec<E> {
        let tail = weights.len();
        let mut h = vec![E::zero(); channels * radix];
        for c in 0..channels {
            for t in 0..tail {
                for a in 0..radix {
                    h[c * radix + a] += scale(weights[t], prefix[(c * tail + t) * radix + a]);
                }
            }
        }
        h
    }

    #[test]
    #[allow(clippy::cast_possible_wrap)] // The largest test shape bounds i below 172 * 16 * 64.
    fn adaptive_prefix_contraction_matches_field_reference() {
        // The last two shapes have a tail of more than one run of the table
        // contraction.
        const _: () = assert!(TAIL_RUN < 1 << 6);
        for (channels, radix, log_tail) in [
            (3, 4, 0),
            (3, 4, 1),
            (8, 16, 3),
            (172, 16, 4),
            (8, 16, 7),
            (172, 16, 6),
        ] {
            for mode in 0..8 {
                let prefix: Vec<F> = (0..channels * radix * (1 << log_tail))
                    .map(|i| match mode {
                        0 => from_i64((i % 5) as i64 - 2),
                        1 => from_i64((i % 101) as i64 - 50),
                        2 => from_i64(i64::MAX - 40 + (i % 5) as i64),
                        3 => <F as jolt_field::Ring>::from_u64(
                            (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) % crate::field::MODULUS,
                        ),
                        4 => from_i64((i % 401) as i64 - 200),
                        5 => from_i64((i % 5) as i64 + 100_000),
                        6 => from_i64((i % 5) as i64 + (1i64 << 40)),
                        _ => from_i64((i as i64) * 100_000 - 100_000),
                    })
                    .collect();
                for point in [
                    vec![E::zero(); log_tail],
                    vec![E::one(); log_tail],
                    (0..log_tail)
                        .map(|i| {
                            E::new(
                                <F as jolt_field::Ring>::from_u64(7 + i as u64),
                                <F as jolt_field::Ring>::from_u64(29),
                            )
                        })
                        .collect(),
                ] {
                    assert_eq!(
                        prefix_at_tail(
                            &Prefix::from_fields(prefix.clone()),
                            channels,
                            radix,
                            &point
                        ),
                        prefix_at_tail_direct(&prefix, channels, radix, &eq_table(&point))
                    );
                }
            }
        }
    }

    #[test]
    #[allow(clippy::cast_possible_wrap)] // Both offsets are remainders modulo 5, at most 4.
    fn raw_i64_prefix_contraction_preserves_modular_representatives() {
        let (channels, radix) = (8, 16);
        let point = vec![E::new(from_i64(7), from_i64(29)); 3];
        for mode in 0..3 {
            let values: Vec<i64> = (0..channels * radix * (1 << point.len()))
                .map(|i| match mode {
                    0 => i64::MIN + (i % 5) as i64,
                    1 => i64::MAX - (i % 5) as i64,
                    _ => {
                        if i % 2 == 0 {
                            i64::MIN
                        } else {
                            i64::MAX
                        }
                    }
                })
                .collect();
            let fields: Vec<F> = values.iter().copied().map(from_i64).collect();
            assert_eq!(
                prefix_at_tail(&Prefix::from_integers(values), channels, radix, &point),
                prefix_at_tail_direct(&fields, channels, radix, &eq_table(&point))
            );
        }
    }

    #[test]
    #[allow(clippy::cast_possible_wrap)] // The test fixes the tail length at 8.
    fn delayed_direct_prefix_matches_field_across_accumulation_bound() {
        let (channels, radix, tail) = (3, 4, 8);
        let limit = (1i64 << 28) / tail as i64;
        assert!(prefix_delayed_bound((limit - 1) as u64, tail));
        assert!(!prefix_delayed_bound(limit as u64, tail));
        assert!(!prefix_delayed_bound(i64::MIN.unsigned_abs(), tail));
        let q = crate::field::MODULUS;
        for magnitude in [limit - 1, limit, limit + 1, i64::MAX] {
            for sign_pattern in 0..3 {
                let values: Vec<i64> = (0..channels * radix * tail)
                    .map(|i| match sign_pattern {
                        0 => magnitude,
                        1 => -magnitude,
                        _ => {
                            if i % 3 == 0 {
                                -magnitude
                            } else {
                                magnitude
                            }
                        }
                    })
                    .collect();
                let fields: Vec<F> = values.iter().copied().map(from_i64).collect();
                // Maximal canonical coordinates exercise the accumulator's
                // high limb and both modular sign corrections, not small
                // challenge values that could hide a carry/reduction error.
                let weights: Vec<E> = (0..tail)
                    .map(|i| {
                        E::new(
                            <F as jolt_field::Ring>::from_u64(q - 1 - i as u64),
                            <F as jolt_field::Ring>::from_u64(q - 3 - 7 * i as u64),
                        )
                    })
                    .collect();
                assert_eq!(
                    prefix_at_tail_typed_direct(
                        &values,
                        channels,
                        radix,
                        &weights,
                        magnitude as u64,
                    ),
                    prefix_at_tail_direct(&fields, channels, radix, &weights),
                );
            }
        }
        let values = vec![i64::MIN; channels * radix * tail];
        let fields: Vec<F> = values.iter().copied().map(from_i64).collect();
        let weights = vec![E::new(from_i64(-1), from_i64(-2)); tail];
        assert_eq!(
            prefix_at_tail_typed_direct(
                &values,
                channels,
                radix,
                &weights,
                i64::MIN.unsigned_abs(),
            ),
            prefix_at_tail_direct(&fields, channels, radix, &weights),
        );
    }

    #[test]
    fn exact_centered_norm_and_overflow_rejection() {
        let ys = [crate::field::from_i64(-3), crate::field::from_i64(4)];
        assert_eq!(check_norms(&ys, 1, 2, 25).unwrap(), vec![25]);
        assert!(check_norms(&ys, 1, 2, 24).is_err());
        let ys = vec![<F as jolt_field::Ring>::from_u64(crate::field::MODULUS / 2); 160];
        assert!(check_norms(&ys, 1, 160, u128::MAX).is_err());
    }
}
