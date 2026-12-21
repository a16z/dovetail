//! Dense independent ternary tensor cores. Addresses use a1 as the fastest
//! radix; multilinear points are MSB first (aL bits through a1 bits).
use crate::field::{from_i64, E, F};
use jolt_field::{One, Ring, Zero};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Config {
    pub groups: usize,
    pub widths: Vec<usize>,
    pub radices: Vec<usize>,
}
impl Config {
    pub fn validate(&self) -> Result<usize, String> {
        if self.groups == 0 || self.widths.is_empty() || self.widths.len() != self.radices.len() {
            return Err("nonempty matching widths/radices and positive groups required".into());
        }
        let mut n = 1usize;
        let mut prev = 1usize;
        let mut total = 0usize;
        for (&c, &d) in self.widths.iter().zip(&self.radices) {
            if c == 0 || !d.is_power_of_two() {
                return Err("positive widths and power-of-two radices required".into());
            }
            n = n.checked_mul(d).ok_or("source size overflow")?;
            let len = self
                .groups
                .checked_mul(c)
                .and_then(|v| v.checked_mul(prev))
                .and_then(|v| v.checked_mul(d))
                .ok_or("core size overflow")?;
            total = total.checked_add(len).ok_or("core size overflow")?;
            prev = c;
        }
        if total > (1usize << 28) || (n as u64) > (1u64 << 33) {
            return Err("projection allocation limit exceeded".into());
        }
        let mut remaining = n;
        for (&width, &radix) in self.widths.iter().zip(&self.radices) {
            remaining /= radix;
            let len = self
                .groups
                .checked_mul(width)
                .and_then(|v| v.checked_mul(remaining))
                .ok_or("prefix size overflow")?;
            if len > (1usize << 29) {
                return Err("projection intermediate allocation limit exceeded".into());
            }
        }
        Ok(n)
    }
    /// Minimize `V + weight * S` over power-of-two radices with product
    /// `2^log_n`, keeping widths and groups fixed. `S` counts nonterminal
    /// retained table entries. Ties choose lexicographically smaller radix
    /// exponents. The arithmetic optimum must also pass the allocation limits;
    /// rejection leaves this configuration unchanged.
    pub fn tune_radices(&mut self, log_n: usize, weight: u64) -> Result<(), String> {
        if log_n > 30 || self.groups == 0 || self.widths.is_empty() || self.widths.contains(&0) {
            return Err("tuning requires log_n <= 30 and positive groups/widths".into());
        }
        let mut states: Vec<Option<(u128, Vec<usize>)>> = vec![None; log_n + 1];
        states[0] = Some((0, vec![]));
        let mut previous_width = 1usize;
        for (level, &width) in self.widths.iter().enumerate() {
            let matrix_factor = (self.groups as u128)
                .checked_mul(previous_width as u128)
                .and_then(|v| v.checked_mul(width as u128))
                .ok_or("tuning cost overflow")?;
            let prefix_factor = (self.groups as u128)
                .checked_mul(width as u128)
                .and_then(|v| v.checked_mul(u128::from(weight)))
                .ok_or("tuning cost overflow")?;
            let mut next: Vec<Option<(u128, Vec<usize>)>> = vec![None; log_n + 1];
            for (used, state) in states.iter().enumerate() {
                let Some((cost, exponents)) = state else {
                    continue;
                };
                for (new_used, next_state) in next.iter_mut().enumerate().skip(used) {
                    let exponent = new_used - used;
                    let matrix = matrix_factor
                        .checked_mul(1u128 << exponent)
                        .ok_or("tuning cost overflow")?;
                    let prefix = if level + 1 == self.widths.len() {
                        0
                    } else {
                        prefix_factor
                            .checked_mul(1u128 << (log_n - new_used))
                            .ok_or("tuning cost overflow")?
                    };
                    let new_cost = cost
                        .checked_add(matrix)
                        .and_then(|v| v.checked_add(prefix))
                        .ok_or("tuning cost overflow")?;
                    let mut path = exponents.clone();
                    path.push(exponent);
                    let improve = match &next_state {
                        None => true,
                        Some((old_cost, old_path)) => {
                            new_cost < *old_cost || (new_cost == *old_cost && path < *old_path)
                        }
                    };
                    if improve {
                        *next_state = Some((new_cost, path));
                    }
                }
            }
            states = next;
            previous_width = width;
        }
        let (_, exponents) = states[log_n].take().ok_or("no radix decomposition")?;
        let candidate = Self {
            groups: self.groups,
            widths: self.widths.clone(),
            radices: exponents.iter().map(|&k| 1usize << k).collect(),
        };
        candidate.validate()?;
        self.radices = candidate.radices;
        Ok(())
    }
    pub fn balanced160(log_n: usize) -> Result<Self, String> {
        if !(13..=30).contains(&log_n) {
            return Err("balanced preset requires 13 <= log_n <= 30".into());
        }
        let config = Self {
            groups: 4,
            widths: vec![43, 43, 43, 43, 40],
            radices: vec![1usize << (log_n - 13), 16, 8, 8, 8],
        };
        config.validate()?;
        Ok(config)
    }
    pub fn verifier160(log_n: usize) -> Result<Self, String> {
        if !(16..=30).contains(&log_n) {
            return Err("verifier preset requires 16 <= log_n <= 30".into());
        }
        let config = Self {
            groups: 5,
            widths: vec![35, 35, 35, 32],
            radices: vec![1usize << (log_n - 16), 32, 32, 64],
        };
        config.validate()?;
        Ok(config)
    }
    #[must_use]
    pub fn outputs(&self) -> usize {
        self.groups * self.widths.last().copied().unwrap_or(0)
    }
}
#[derive(Clone, Debug)]
pub struct Core {
    pub groups: usize,
    pub output_width: usize,
    pub input_width: usize,
    pub radix: usize,
    pub coefficients: Vec<i8>,
}
impl Core {
    #[must_use]
    pub fn at(&self, g: usize, o: usize, i: usize, a: usize) -> i8 {
        self.coefficients[((g * self.output_width + o) * self.input_width + i) * self.radix + a]
    }
}
#[derive(Clone, Debug)]
pub struct Projection {
    pub config: Config,
    pub cores: Vec<Core>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardStrategy {
    Scalar,
    PackedBits,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifierStrategy {
    Reference,
    Adaptive,
    Subset8,
}
#[derive(Clone, Debug)]
pub struct Forward {
    /// All levels including terminal, indexed `[group][channel][remaining address]`.
    pub prefixes: Vec<crate::prefix::Prefix>,
    pub outputs: Vec<F>,
}
impl Forward {
    pub fn prefix_allocation_bytes(&self) -> usize {
        self.prefixes
            .iter()
            .map(crate::prefix::Prefix::allocation_bytes)
            .sum()
    }
    pub fn prefix_storage_bytes(&self) -> usize {
        self.prefixes
            .iter()
            .map(crate::prefix::Prefix::storage_bytes)
            .sum()
    }
}
fn add_signed<T: Ring>(sum: &mut T, v: T, s: i8) {
    if s == 1 {
        *sum += v;
    } else if s == -1 {
        *sum -= v;
    }
}
fn eq_weights(point: &[E]) -> Vec<E> {
    let mut w = vec![E::one()];
    for &r in point {
        let mut next = Vec::with_capacity(2 * w.len());
        for x in w {
            let xr = x * r;
            next.push(x - xr);
            next.push(xr);
        }
        w = next;
    }
    w
}
fn fold(mut values: Vec<E>, point: &[E]) -> E {
    for &r in point {
        let half = values.len() / 2;
        for j in 0..half {
            values[j] = values[j] + r * (values[j + half] - values[j]);
        }
        values.truncate(half);
    }
    values[0]
}
/// Compute signed dot products with a shared 8-bit subset table. Coefficients
/// retain their sampled distribution; this is only a local arithmetic lookup.
fn subset_tables(weights: &[E]) -> Vec<Vec<E>> {
    weights
        .chunks(8)
        .map(|w| {
            let mut table = vec![E::zero(); 1usize << w.len()];
            for mask in 1..table.len() {
                let bit = mask.trailing_zeros() as usize;
                table[mask] = table[mask & (mask - 1)] + w[bit];
            }
            table
        })
        .collect()
}
fn subset_dot(tables: &[Vec<E>], coefficients: &[i8]) -> E {
    let mut result = E::zero();
    for (table, c) in tables.iter().zip(coefficients.chunks(8)) {
        let mut plus = 0;
        let mut minus = 0;
        for (j, &s) in c.iter().enumerate() {
            if s == 1 {
                plus |= 1 << j;
            } else if s == -1 {
                minus |= 1 << j;
            }
        }
        result += table[plus] - table[minus];
    }
    result
}
impl Projection {
    pub fn forward(&self, source: &[F], _strategy: ForwardStrategy) -> Result<Forward, String> {
        if source.len() != self.config.validate()? {
            return Err("source length mismatch".into());
        }
        self.finish_forward(source, None)
    }
    pub fn forward_bits(
        &self,
        source: &[u8],
        strategy: ForwardStrategy,
    ) -> Result<Forward, String> {
        if source.len() != self.config.validate()? || source.iter().any(|&b| b > 1) {
            return Err("expected source bits of configured length".into());
        }
        if strategy == ForwardStrategy::PackedBits {
            self.finish_forward(&[], Some(source))
        } else {
            let v: Vec<_> = source.iter().map(|&b| F::from_u64(u64::from(b))).collect();
            self.finish_forward(&v, None)
        }
    }
    fn finish_forward(&self, source: &[F], bits: Option<&[u8]>) -> Result<Forward, String> {
        let mut remaining = self.config.validate()?;
        let mut prefixes: Vec<crate::prefix::Prefix> = vec![];
        for (level, core) in self.cores.iter().enumerate() {
            let next = remaining / core.radix;
            let mut dst = vec![F::zero(); core.groups * core.output_width * next];
            // Pack source and coefficient signs once, then use word popcounts.
            let packed = if level == 0 {
                bits.map(|b| {
                    let words = core.radix.div_ceil(64);
                    let mut p = vec![0u64; next * words];
                    for rem in 0..next {
                        for a in 0..core.radix {
                            p[rem * words + a / 64] |=
                                u64::from(b[rem * core.radix + a]) << (a % 64);
                        }
                    }
                    p
                })
            } else {
                None
            };
            for g in 0..core.groups {
                for o in 0..core.output_width {
                    if let Some(ref packed) = packed {
                        let words = core.radix.div_ceil(64);
                        let mut pos = vec![0u64; words];
                        let mut neg = vec![0u64; words];
                        for a in 0..core.radix {
                            match core.at(g, o, 0, a) {
                                1 => pos[a / 64] |= 1 << (a % 64),
                                -1 => neg[a / 64] |= 1 << (a % 64),
                                _ => {}
                            }
                        }
                        for rem in 0..next {
                            let mut total = 0i64;
                            for w in 0..words {
                                let x = packed[rem * words + w];
                                total += i64::from((x & pos[w]).count_ones())
                                    - i64::from((x & neg[w]).count_ones());
                            }
                            dst[(g * core.output_width + o) * next + rem] = from_i64(total);
                        }
                    } else {
                        for i in 0..core.input_width {
                            for rem in 0..next {
                                for a in 0..core.radix {
                                    let value = if level == 0 {
                                        source[rem * core.radix + a]
                                    } else {
                                        prefixes[level - 1].field_at(
                                            (g * core.input_width + i) * remaining
                                                + rem * core.radix
                                                + a,
                                        )
                                    };
                                    add_signed(
                                        &mut dst[(g * core.output_width + o) * next + rem],
                                        value,
                                        core.at(g, o, i, a),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            prefixes.push(crate::prefix::Prefix::from_fields(dst));
            remaining = next;
        }
        Ok(Forward {
            outputs: prefixes.last().unwrap().to_fields(),
            prefixes,
        })
    }
    fn point_blocks<'a>(&self, point: &'a [E]) -> Result<Vec<&'a [E]>, String> {
        if point.len() != self.config.validate()?.ilog2() as usize {
            return Err("point length mismatch".into());
        }
        let mut end = point.len();
        let mut blocks = vec![];
        for &d in &self.config.radices {
            let start = end - d.ilog2() as usize;
            blocks.push(&point[start..end]);
            end = start;
        }
        Ok(blocks)
    }
    /// Boundary `[group][out]` contracted through a core, returning `[group][in][address]`.
    pub fn contract_boundary(&self, level: usize, boundary: &[E]) -> Result<Vec<E>, String> {
        let c = self.cores.get(level).ok_or("invalid level")?;
        if boundary.len() != c.groups * c.output_width {
            return Err("boundary length mismatch".into());
        }
        let mut v = vec![E::zero(); c.groups * c.input_width * c.radix];
        for g in 0..c.groups {
            for i in 0..c.input_width {
                for a in 0..c.radix {
                    for o in 0..c.output_width {
                        add_signed(
                            &mut v[(g * c.input_width + i) * c.radix + a],
                            boundary[g * c.output_width + o],
                            c.at(g, o, i, a),
                        );
                    }
                }
            }
        }
        Ok(v)
    }
    fn contract_boundary_subset(&self, level: usize, boundary: &[E]) -> Result<Vec<E>, String> {
        let c = self.cores.get(level).ok_or("invalid level")?;
        if boundary.len() != c.groups * c.output_width {
            return Err("boundary length mismatch".into());
        }
        let mut result = vec![E::zero(); c.groups * c.input_width * c.radix];
        for g in 0..c.groups {
            let tables = subset_tables(&boundary[g * c.output_width..(g + 1) * c.output_width]);
            let mut coefficients = vec![0i8; c.output_width];
            for i in 0..c.input_width {
                for a in 0..c.radix {
                    for (o, s) in coefficients.iter_mut().enumerate() {
                        *s = c.at(g, o, i, a);
                    }
                    result[(g * c.input_width + i) * c.radix + a] =
                        subset_dot(&tables, &coefficients);
                }
            }
        }
        Ok(result)
    }
    /// Boundaries before address folding at each level: entry i has width `c_i`;
    /// the final entry is lambda. Entry zero has one scalar per group.
    pub fn backward_boundaries(&self, point: &[E], lambda: &[E]) -> Result<Vec<Vec<E>>, String> {
        let blocks = self.point_blocks(point)?;
        if lambda.len() != self.config.outputs() {
            return Err("lambda length mismatch".into());
        }
        let mut boundaries = vec![vec![]; self.cores.len() + 1];
        boundaries[self.cores.len()] = lambda.to_vec();
        for l in (0..self.cores.len()).rev() {
            let c = &self.cores[l];
            let v = self.contract_boundary(l, &boundaries[l + 1])?;
            boundaries[l] = v
                .chunks(c.radix)
                .map(|v| fold(v.to_vec(), blocks[l]))
                .collect();
        }
        Ok(boundaries)
    }
    pub fn verifier_eval(
        &self,
        point: &[E],
        lambda: &[E],
        strategy: VerifierStrategy,
    ) -> Result<E, String> {
        let blocks = self.point_blocks(point)?;
        if lambda.len() != self.config.outputs() {
            return Err("lambda length mismatch".into());
        }
        let mut boundary = lambda.to_vec();
        for l in (0..self.cores.len()).rev() {
            let c = &self.cores[l];
            if l == 0 {
                let v = if strategy == VerifierStrategy::Subset8 {
                    self.contract_boundary_subset(l, &boundary)?
                } else {
                    self.contract_boundary(l, &boundary)?
                };
                let mut combined = vec![E::zero(); c.radix];
                for group in v.chunks(c.radix) {
                    for (dst, &x) in combined.iter_mut().zip(group) {
                        *dst += x;
                    }
                }
                return Ok(fold(combined, blocks[l]));
            }
            let boundary_cost = c.groups * c.input_width * (c.radix - 1);
            let mle_cost = c.radix - 1 + c.groups * c.input_width * c.output_width;
            if strategy != VerifierStrategy::Reference && boundary_cost <= mle_cost {
                let v = if strategy == VerifierStrategy::Subset8 {
                    self.contract_boundary_subset(l, &boundary)?
                } else {
                    self.contract_boundary(l, &boundary)?
                };
                boundary = v
                    .chunks(c.radix)
                    .map(|x| fold(x.to_vec(), blocks[l]))
                    .collect();
            } else {
                let weights = eq_weights(blocks[l]);
                let tables = if strategy == VerifierStrategy::Subset8 {
                    Some(subset_tables(&weights))
                } else {
                    None
                };
                let mut next = vec![E::zero(); c.groups * c.input_width];
                for g in 0..c.groups {
                    for o in 0..c.output_width {
                        for i in 0..c.input_width {
                            let start = ((g * c.output_width + o) * c.input_width + i) * c.radix;
                            let coeff = &c.coefficients[start..start + c.radix];
                            let val = if strategy == VerifierStrategy::Subset8 {
                                subset_dot(tables.as_ref().unwrap(), coeff)
                            } else {
                                let mut v = E::zero();
                                for (&w, &s) in weights.iter().zip(coeff) {
                                    add_signed(&mut v, w, s);
                                }
                                v
                            };
                            next[g * c.input_width + i] += boundary[g * c.output_width + o] * val;
                        }
                    }
                }
                boundary = next;
            }
        }
        unreachable!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::from_base;
    #[test]
    fn tensor_contractions_and_packed_bits_agree() {
        for radices in [vec![8, 2, 4], vec![1, 4, 2], vec![128, 2]] {
            let widths = if radices.len() == 3 {
                vec![3, 5, 2]
            } else {
                vec![3, 2]
            };
            let p = crate::packed_projection::PackedProjection::sample(
                Config {
                    groups: 2,
                    widths,
                    radices,
                },
                [7; 32],
                crate::engine::SAMPLER,
            )
            .unwrap()
            .as_eager_reference();
            let n = p.config.validate().unwrap();
            let bits: Vec<u8> = (0..n).map(|i| ((i * 7 + i / 3) % 2) as u8).collect();
            let plain = p.forward_bits(&bits, ForwardStrategy::Scalar).unwrap();
            let packed = p.forward_bits(&bits, ForwardStrategy::PackedBits).unwrap();
            assert_eq!(plain.prefixes, packed.prefixes);
            let point: Vec<E> = (0..n.ilog2())
                .map(|i| E::new(F::from_u64(u64::from(i) + 2), F::one()))
                .collect();
            let lambda: Vec<E> = (0..p.config.outputs())
                .map(|i| E::new(F::from_u64(i as u64 + 3), F::from_u64(2)))
                .collect();
            // Build every column of the full operator independently by forward evaluation.
            let mut expected = E::zero();
            let weights = eq_weights(&point);
            for a in 0..n {
                let mut unit = vec![F::zero(); n];
                unit[a] = F::one();
                let col = p.forward(&unit, ForwardStrategy::Scalar).unwrap().outputs;
                for (&v, &l) in col.iter().zip(&lambda) {
                    expected += weights[a] * from_base(v) * l;
                }
            }
            for strategy in [
                VerifierStrategy::Reference,
                VerifierStrategy::Adaptive,
                VerifierStrategy::Subset8,
            ] {
                assert_eq!(
                    p.verifier_eval(&point, &lambda, strategy).unwrap(),
                    expected
                );
            }
            assert_eq!(
                p.backward_boundaries(&point, &lambda).unwrap()[0]
                    .iter()
                    .copied()
                    .fold(E::zero(), |a, b| a + b),
                expected
            );
        }
    }
    fn cost(config: &Config, log_n: usize, weight: u64) -> u128 {
        let mut previous = 1u128;
        let mut remaining = 1u128 << log_n;
        let mut total = 0;
        for (i, (&c, &d)) in config.widths.iter().zip(&config.radices).enumerate() {
            total += config.groups as u128 * previous * c as u128 * d as u128;
            remaining /= d as u128;
            if i + 1 < config.widths.len() {
                total += u128::from(weight) * config.groups as u128 * c as u128 * remaining;
            }
            previous = c as u128;
        }
        total
    }
    #[test]
    fn radix_dp_matches_exhaustive_compositions() {
        fn enumerate(
            config: &mut Config,
            level: usize,
            left: usize,
            log_n: usize,
            weight: u64,
            best: &mut Option<(u128, Vec<usize>)>,
        ) {
            if level == config.widths.len() {
                if left == 0 {
                    let candidate = (cost(config, log_n, weight), config.radices.clone());
                    if best.as_ref().is_none_or(|old| candidate < *old) {
                        *best = Some(candidate);
                    }
                }
                return;
            }
            for exponent in 0..=left {
                config.radices[level] = 1usize << exponent;
                enumerate(config, level + 1, left - exponent, log_n, weight, best);
            }
        }
        for widths in [vec![2, 3], vec![3, 1, 2], vec![1, 1, 1, 1]] {
            for groups in [1, 3] {
                for log_n in 0..=7 {
                    for weight in [0, 1, 4, 100] {
                        let mut config = Config {
                            groups,
                            radices: vec![1; widths.len()],
                            widths: widths.clone(),
                        };
                        let mut best = None;
                        enumerate(&mut config, 0, log_n, log_n, weight, &mut best);
                        config.tune_radices(log_n, weight).unwrap();
                        assert_eq!(config.radices.iter().product::<usize>(), 1usize << log_n);
                        assert_eq!(
                            (cost(&config, log_n, weight), config.radices),
                            best.unwrap()
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn failed_tuning_does_not_modify_configuration() {
        let mut config = Config {
            groups: 1,
            widths: vec![1usize << 29],
            radices: vec![1],
        };
        let original = config.clone();
        assert!(config.tune_radices(0, 0).is_err());
        assert_eq!(config, original);
        assert!(config.tune_radices(31, 0).is_err());
    }
    #[test]
    fn rejects_bad_shapes() {
        assert!(Config {
            groups: 0,
            widths: vec![2],
            radices: vec![4]
        }
        .validate()
        .is_err());
        assert!(Config {
            groups: 1,
            widths: vec![2],
            radices: vec![3]
        }
        .validate()
        .is_err());
    }
    #[test]
    fn validates_up_to_two_to_the_33_and_refuses_two_to_the_34() {
        let valid = Config {
            groups: 4,
            widths: vec![43, 43, 43, 43, 40],
            radices: vec![1 << 17, 1 << 6, 1 << 4, 1 << 3, 1 << 3],
        };
        match 1usize.checked_shl(33) {
            Some(n) => assert_eq!(valid.validate().unwrap(), n),
            None => assert_eq!(valid.validate().unwrap_err(), "source size overflow"),
        }
        let too_large = Config {
            groups: 4,
            widths: vec![43, 43, 43, 43, 40],
            radices: vec![1 << 17, 1 << 6, 1 << 4, 1 << 3, 1 << 4],
        };
        assert!(too_large.validate().is_err());
    }
}
