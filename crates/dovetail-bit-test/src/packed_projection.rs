//! Packed independent ternary tensor cores. Each byte is a base-three selector
//! for four output channels. No full i8 matrix is built in verifier paths.
use crate::field::E;
use crate::projection::{Config, Core, Projection};
use jolt_field::{One, Zero};

/// First-layer arithmetic only: every option computes the same integer map.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FirstLayerKernel {
    #[default]
    Baseline,
    Sha3,
    Avx2,
    Avx512,
    Avx512Vl,
    Auto,
}
impl FirstLayerKernel {
    #[must_use]
    pub fn available(self) -> bool {
        self.resolve().is_ok()
    }
    pub fn backend(self) -> Result<&'static str, String> {
        Ok(match self.resolve()? {
            Self::Sha3 => "neon-grid-bcax-one-popcount",
            Self::Avx2 => "avx2-grid-nibble-shuffle-popcount",
            Self::Avx512 => "avx512-grid-ternarylogic-vpopcntdq",
            Self::Avx512Vl => "avx512vl-grid-256-ternarylogic-vpopcntdq",
            Self::Baseline => crate::simd_projection::streamed_backend(),
            Self::Auto => unreachable!("Auto resolves to a concrete kernel"),
        })
    }
    fn resolve(self) -> Result<Self, String> {
        use crate::simd_projection::{
            avx2_available, avx512_available, avx512vl_available, sha3_available,
        };
        match self {
            Self::Baseline => Ok(Self::Baseline),
            Self::Auto => Ok(if avx512_available() {
                Self::Avx512
            } else if avx2_available() {
                Self::Avx2
            } else if sha3_available() {
                Self::Sha3
            } else {
                Self::Baseline
            }),
            Self::Sha3 if sha3_available() => Ok(self),
            Self::Avx2 if avx2_available() => Ok(self),
            Self::Avx512 if avx512_available() => Ok(self),
            Self::Avx512Vl if avx512vl_available() => Ok(self),
            Self::Sha3 => Err("SHA3 first-layer kernel requires AArch64 SHA3 instructions".into()),
            Self::Avx2 => Err("AVX2 first-layer kernel requires x86-64 AVX2 instructions".into()),
            Self::Avx512Vl => Err("AVX512VL first-layer kernel requires x86-64 AVX512F, AVX512VL and AVX512VPOPCNTDQ instructions".into()),
            Self::Avx512 => Err("AVX512 first-layer kernel requires x86-64 AVX512F and AVX512VPOPCNTDQ instructions".into()),
        }
    }
}
#[must_use]
pub fn first_layer_sha3_available() -> bool {
    crate::simd_projection::sha3_available()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FirstLayerOptions {
    pub kernel: FirstLayerKernel,
    /// Zero preserves row-major traversal. Otherwise process this many packed
    /// source bytes before moving to the next source macroblock. Rounded down
    /// to a source-tile multiple, with at least one source tile per macroblock.
    pub source_block_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampler {
    Aes,
}
impl Sampler {
    #[must_use]
    pub fn version(self) -> &'static str {
        match self {
            Self::Aes => "dovetail/bit-test/packed/ternary4-aes128ctr/v1",
        }
    }
}
#[derive(Clone, Debug)]
pub(crate) struct PackedCore {
    pub(crate) groups: usize,
    pub(crate) output: usize,
    pub(crate) input: usize,
    pub(crate) radix: usize,
    // [group][ceil(output/4)][input][address], high base-three digit first.
    selectors: Vec<u8>,
}
impl PackedCore {
    #[allow(clippy::cast_possible_wrap)] // The base-three digit is at most 2 before subtraction.
    fn at(&self, g: usize, o: usize, i: usize, a: usize) -> i8 {
        let idx = ((g * self.output.div_ceil(4) + o / 4) * self.input + i) * self.radix + a;
        ((self.selectors[idx] / [27, 9, 3, 1][o % 4]) % 3) as i8 - 1
    }
}
#[derive(Clone, Debug)]
pub struct PackedProjection {
    pub config: Config,
    cores: Vec<PackedCore>,
    sampler: Sampler,
}
const fn decode_byte(byte: u8) -> u8 {
    let mut result = 0;
    let mut j = 0;
    while j < 4 {
        let pair = (byte >> (2 * j)) & 3;
        // digit is coefficient + 1, where coefficient is first bit - second bit.
        result = result * 3 + 1 + (pair & 1) - ((pair >> 1) & 1);
        j += 1;
    }
    result
}
const DECODE: [u8; 256] = {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = decode_byte(i as u8);
        i += 1;
    }
    t
};
#[allow(unsafe_code)]
fn decode_selectors(bytes: &mut [u8]) {
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    #[cfg(target_arch = "aarch64")]
    let done = {
        // SAFETY: the supported AArch64 ABI includes NEON. The exclusive
        // slice may be short since decode_neon rounds down to whole vectors.
        unsafe { decode_neon(bytes) }
    };
    for byte in &mut bytes[done..] {
        *byte = DECODE[*byte as usize];
    }
}
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
unsafe fn decode_neon(bytes: &mut [u8]) -> usize {
    use std::arch::aarch64::{
        vaddq_u8, vandq_u8, vdupq_n_u8, vld1q_u8, vmulq_u8, vshrq_n_u8, vst1q_u8, vsubq_u8,
    };
    let done = bytes.len() / 16 * 16;
    // SAFETY: AArch64 NEON loads and stores need only byte alignment here.
    // Rounding down gives each iteration 16 initialized, exclusively borrowed bytes.
    unsafe {
        let one = vdupq_n_u8(1);
        let three = vdupq_n_u8(3);
        for chunk in bytes[..done].as_chunks_mut::<16>().0 {
            let mut v = vld1q_u8(chunk.as_ptr());
            let mut out = vdupq_n_u8(0);
            for _ in 0..4 {
                let first = vandq_u8(v, one);
                let second = vandq_u8(vshrq_n_u8::<1>(v), one);
                let digit = vsubq_u8(vaddq_u8(one, first), second);
                out = vaddq_u8(vmulq_u8(out, three), digit);
                v = vshrq_n_u8::<2>(v);
            }
            vst1q_u8(chunk.as_mut_ptr(), out);
        }
    }
    done
}

// Decode on the calling thread below two tasks of this many selectors.
#[cfg(feature = "parallel")]
const PARALLEL_SELECTORS: usize = 1 << 16;

/// Each selector decodes independently, so partitioning preserves the result.
fn decode_core(bytes: &mut [u8]) {
    #[cfg(feature = "parallel")]
    {
        if bytes.len() >= 2 * PARALLEL_SELECTORS {
            use rayon::prelude::*;
            bytes
                .par_chunks_mut(PARALLEL_SELECTORS)
                .for_each(decode_selectors);
            return;
        }
    }
    decode_selectors(bytes);
}
fn lut(weights: &[E]) -> [E; 81] {
    let mut table = [E::zero(); 81];
    let mut used = 1;
    for lane in 0..4 {
        let w = weights.get(lane).copied().unwrap_or_else(E::zero);
        for j in (0..used).rev() {
            let x = table[j];
            table[3 * j] = x - w;
            table[3 * j + 1] = x;
            table[3 * j + 2] = x + w;
        }
        used *= 3;
    }
    table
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
fn fold_slice(values: &mut [E], point: &[E]) -> E {
    let mut len = values.len();
    for &r in point {
        let half = len / 2;
        for i in 0..half {
            values[i] = values[i] + r * (values[i + half] - values[i]);
        }
        len = half;
    }
    values[0]
}
fn fold(mut values: Vec<E>, point: &[E]) -> E {
    fold_slice(&mut values, point)
}

fn core_domain(
    config: &Config,
    seed: &[u8; 32],
    sampler: Sampler,
    level: usize,
    input: usize,
) -> Vec<u8> {
    let mut domain = b"dovetail/bit-test/packed/core/v1".to_vec();
    domain.extend_from_slice(seed);
    for x in [
        level,
        config.groups,
        config.widths[level],
        input,
        config.radices[level],
    ] {
        domain.extend_from_slice(&(x as u64).to_le_bytes());
    }
    domain.extend_from_slice(sampler.version().as_bytes());
    domain
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifierSchedule {
    Stream,
    Tiled,
    TiledCursors,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifierAccumulation {
    Scalar,
    Simd,
    Delayed,
    DelayedSimd,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifierOptions {
    pub schedule: VerifierSchedule,
    pub accumulation: VerifierAccumulation,
    /// Number of contracted extension-field coordinates kept hot per tile.
    pub tile: usize,
}
impl Default for VerifierOptions {
    fn default() -> Self {
        Self {
            schedule: VerifierSchedule::Stream,
            accumulation: VerifierAccumulation::Scalar,
            tile: 4096,
        }
    }
}

pub fn verifier_eval_seeded(
    config: &Config,
    seed: [u8; 32],
    sampler: Sampler,
    point: &[E],
    lambda: &[E],
) -> Result<E, String> {
    verifier_eval_seeded_with_options(
        config,
        seed,
        sampler,
        point,
        lambda,
        VerifierOptions::default(),
    )
}

/// Check the geometry and the last selector byte of each AES stream at the
/// projection-seed event. A contiguous counter stream that reaches its last
/// byte also covers each earlier piece of the materialized projection.
pub fn check_seeded_projection(
    config: &Config,
    seed: &[u8; 32],
    sampler: Sampler,
) -> Result<(), String> {
    config.validate()?;
    let mut input = 1;
    for (level, (&output, &radix)) in config.widths.iter().zip(&config.radices).enumerate() {
        let domain = core_domain(config, seed, sampler, level, input);
        let len = config.groups * output.div_ceil(4) * input * radix;
        let mut stream = crate::aes_expand::Expansion::new(&domain);
        stream.seek(len - 1)?;
        stream.fill(&mut [0])?;
        input = output;
    }
    Ok(())
}

/// Reconstruct public coefficients only when the terminal challenge is known.
/// Expansion, decoding and lookup contraction share a bounded selector buffer.
/// No sampled matrices or full length-n coefficient vector are retained.
#[allow(clippy::too_many_lines)] // Expansion and contraction share a bounded selector buffer.
pub fn verifier_eval_seeded_with_options(
    config: &Config,
    seed: [u8; 32],
    sampler: Sampler,
    point: &[E],
    lambda: &[E],
    options: VerifierOptions,
) -> Result<E, String> {
    if point.len() != config.validate()?.ilog2() as usize {
        return Err("point length mismatch".into());
    }
    if lambda.len() != config.outputs() {
        return Err("lambda length mismatch".into());
    }
    if options.tile == 0 {
        return Err("verifier tile must be positive".into());
    }
    let mut boundary = lambda.to_vec();
    let mut offset = 0;
    let mut bytes = [0u8; 4096];
    for level in (0..config.widths.len()).rev() {
        let input = if level == 0 {
            1
        } else {
            config.widths[level - 1]
        };
        let output = config.widths[level];
        let radix = config.radices[level];
        let width = input * radix;
        let block_point = &point[offset..offset + radix.ilog2() as usize];
        offset += block_point.len();
        let domain = core_domain(config, &seed, sampler, level, input);
        // First core has one input channel: merge groups immediately by linearity.
        let len = if level == 0 {
            radix
        } else {
            config.groups * width
        };
        let mut values = match options.schedule {
            VerifierSchedule::Stream => {
                let mut stream = crate::aes_expand::Expansion::new(&domain);
                let mut accumulator =
                    crate::verifier_lookup::Accumulator::new(options.accumulation, len);
                for g in 0..config.groups {
                    for block in 0..output.div_ceil(4) {
                        let start = block * 4;
                        let table = lut(
                            &boundary[g * output + start..g * output + (start + 4).min(output)]
                        );
                        let base = if level == 0 { 0 } else { g * width };
                        for offset in (0..width).step_by(bytes.len()) {
                            let count = bytes.len().min(width - offset);
                            let selectors = &mut bytes[..count];
                            stream.fill(selectors)?;
                            decode_selectors(selectors);
                            accumulator.add(base + offset, selectors, &table);
                        }
                    }
                }
                accumulator.finish()
            }
            VerifierSchedule::Tiled | VerifierSchedule::TiledCursors => {
                let blocks = output.div_ceil(4);
                let tables: Vec<_> = (0..config.groups)
                    .flat_map(|g| {
                        let boundary = &boundary;
                        (0..blocks).map(move |block| {
                            let start = block * 4;
                            lut(&boundary[g * output + start..g * output + (start + 4).min(output)])
                        })
                    })
                    .collect();
                let key = crate::aes_expand::ExpansionKey::new(&domain);
                let mut stream = key.stream();
                let mut cursors = (options.schedule == VerifierSchedule::TiledCursors)
                    .then(|| key.cursors(config.groups * blocks, width))
                    .transpose()?;
                let mut values = vec![E::zero(); len];
                // Keep one output tile hot across every contributing output block;
                // at level zero, also across every independent group.
                let destinations = if level == 0 { 1 } else { config.groups };
                #[cfg(feature = "parallel")]
                let tiled_parallel = level == 0
                    && options.schedule == VerifierSchedule::Tiled
                    && options.tile <= width / 2
                    && rayon::current_num_threads() > 1;
                #[cfg(not(feature = "parallel"))]
                let tiled_parallel = false;
                if tiled_parallel {
                    #[cfg(feature = "parallel")]
                    {
                        use rayon::prelude::*;
                        values
                            .par_chunks_mut(options.tile)
                            .enumerate()
                            .try_for_each(|(tile_idx, dst)| -> Result<(), String> {
                                let offset = tile_idx * options.tile;
                                let count = dst.len();
                                let mut local_stream = key.stream();
                                let mut local_bytes = [0u8; 4096];
                                let mut accumulator = crate::verifier_lookup::Accumulator::new(
                                    options.accumulation,
                                    count,
                                );
                                for g in 0..config.groups {
                                    for block in 0..blocks {
                                        local_stream.seek((g * blocks + block) * width + offset)?;
                                        for chunk_offset in (0..count).step_by(local_bytes.len()) {
                                            let chunk_len =
                                                local_bytes.len().min(count - chunk_offset);
                                            let selectors = &mut local_bytes[..chunk_len];
                                            local_stream.fill(selectors)?;
                                            decode_selectors(selectors);
                                            accumulator.add(
                                                chunk_offset,
                                                selectors,
                                                &tables[g * blocks + block],
                                            );
                                        }
                                    }
                                }
                                dst.copy_from_slice(&accumulator.finish());
                                Ok(())
                            })?;
                    }
                } else {
                    for destination in 0..destinations {
                        for offset in (0..width).step_by(options.tile) {
                            let count = options.tile.min(width - offset);
                            let mut accumulator = crate::verifier_lookup::Accumulator::new(
                                options.accumulation,
                                count,
                            );
                            let groups = if level == 0 {
                                0..config.groups
                            } else {
                                destination..destination + 1
                            };
                            for g in groups {
                                for block in 0..blocks {
                                    let stream = if let Some(cursors) = &mut cursors {
                                        &mut cursors[g * blocks + block]
                                    } else {
                                        stream.seek((g * blocks + block) * width + offset)?;
                                        &mut stream
                                    };
                                    for chunk_offset in (0..count).step_by(bytes.len()) {
                                        let chunk_len = bytes.len().min(count - chunk_offset);
                                        let selectors = &mut bytes[..chunk_len];
                                        stream.fill(selectors)?;
                                        decode_selectors(selectors);
                                        accumulator.add(
                                            chunk_offset,
                                            selectors,
                                            &tables[g * blocks + block],
                                        );
                                    }
                                }
                            }
                            let base = destination * width + offset;
                            values[base..base + count].copy_from_slice(&accumulator.finish());
                        }
                    }
                }
                values
            }
        };
        if level == 0 {
            return Ok(fold_slice(&mut values, block_point));
        }
        boundary = values
            .chunks_mut(radix)
            .map(|row| fold_slice(row, block_point))
            .collect();
    }
    unreachable!()
}

// Cells of one task of the boundary contraction. A contraction of fewer than
// two tasks runs on the calling thread.
#[cfg(feature = "parallel")]
const PARALLEL_CELLS: usize = 1 << 12;

/// The boundary contraction of one core over runs of cells of one group.
/// `boundary` holds `groups * output` weights and `out` holds
/// `groups * input * radix` zeros. A cell belongs to one run and receives its
/// blocks' table entries in ascending block order, as on the calling thread.
#[cfg(feature = "parallel")]
fn contract_boundary_runs(c: &PackedCore, boundary: &[E], out: &mut [E]) {
    use rayon::prelude::*;
    let width = c.input * c.radix;
    let blocks = c.output.div_ceil(4);
    let tables: Vec<[E; 81]> = (0..c.groups * blocks)
        .map(|t| {
            let (g, start) = (t / blocks, 4 * (t % blocks));
            lut(&boundary[g * c.output + start..g * c.output + (start + 4).min(c.output)])
        })
        .collect();
    let run_cells = |g: usize, run: usize, cells: &mut [E]| {
        let offset = run * PARALLEL_CELLS;
        for block in 0..blocks {
            let table = &tables[g * blocks + block];
            let base = (g * blocks + block) * width + offset;
            let selectors = &c.selectors[base..base + cells.len()];
            for (dst, &idx) in cells.iter_mut().zip(selectors) {
                *dst += table[idx as usize];
            }
        }
    };
    out.par_chunks_mut(width.max(1))
        .enumerate()
        .for_each(|(g, group)| {
            group
                .par_chunks_mut(PARALLEL_CELLS)
                .enumerate()
                .for_each(|(run, cells)| run_cells(g, run, cells));
        });
}

impl PackedProjection {
    pub fn sample(config: Config, seed: [u8; 32], sampler: Sampler) -> Result<Self, String> {
        config.validate()?;
        let mut input = 1;
        let mut cores = Vec::new();
        for (level, (&output, &radix)) in config.widths.iter().zip(&config.radices).enumerate() {
            let domain = core_domain(&config, &seed, sampler, level, input);
            let len = config.groups * output.div_ceil(4) * input * radix;
            let mut selectors = crate::aes_expand::expand(&domain, len)?;
            decode_core(&mut selectors);
            cores.push(PackedCore {
                groups: config.groups,
                output,
                input,
                radix,
                selectors,
            });
            input = output;
        }
        Ok(Self {
            config,
            cores,
            sampler,
        })
    }
    #[must_use]
    pub fn backend(&self) -> &'static str {
        crate::aes_expand::backend()
    }
    #[must_use]
    pub fn sampler(&self) -> Sampler {
        self.sampler
    }
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        self.cores.iter().map(|c| c.selectors.len()).sum()
    }
    #[must_use]
    pub fn selector_backend() -> &'static str {
        if cfg!(target_arch = "aarch64") {
            "neon-16"
        } else {
            "scalar-table"
        }
    }
    #[must_use]
    pub fn as_eager_reference(&self) -> Projection {
        let cores = self
            .cores
            .iter()
            .map(|c| {
                let mut coefficients = Vec::with_capacity(c.groups * c.output * c.input * c.radix);
                for g in 0..c.groups {
                    for o in 0..c.output {
                        for i in 0..c.input {
                            for a in 0..c.radix {
                                coefficients.push(c.at(g, o, i, a));
                            }
                        }
                    }
                }
                Core {
                    groups: c.groups,
                    output_width: c.output,
                    input_width: c.input,
                    radix: c.radix,
                    coefficients,
                }
            })
            .collect();
        Projection {
            config: self.config.clone(),
            cores,
        }
    }
    /// `[group][output] -> [group][input][address]`. Four output weights share
    /// one 81-entry table; every four coefficients incur one field addition.
    pub fn contract_boundary(&self, level: usize, boundary: &[E]) -> Result<Vec<E>, String> {
        let c = self.cores.get(level).ok_or("invalid level")?;
        if boundary.len() != c.groups * c.output {
            return Err("boundary length mismatch".into());
        }
        let width = c.input * c.radix;
        let mut out = vec![E::zero(); c.groups * width];
        #[cfg(feature = "parallel")]
        {
            if out.len() >= 2 * PARALLEL_CELLS {
                contract_boundary_runs(c, boundary, &mut out);
                return Ok(out);
            }
        }
        for g in 0..c.groups {
            for block in 0..c.output.div_ceil(4) {
                let start = block * 4;
                let table =
                    lut(&boundary[g * c.output + start..g * c.output + (start + 4).min(c.output)]);
                let base = (g * c.output.div_ceil(4) + block) * width;
                for (dst, &idx) in out[g * width..(g + 1) * width]
                    .iter_mut()
                    .zip(&c.selectors[base..base + width])
                {
                    *dst += table[idx as usize];
                }
            }
        }
        Ok(out)
    }
    fn blocks<'a>(&self, point: &'a [E]) -> Result<Vec<&'a [E]>, String> {
        if point.len() != self.config.validate()?.ilog2() as usize {
            return Err("point length mismatch".into());
        }
        let mut end = point.len();
        let mut blocks = Vec::new();
        for &d in &self.config.radices {
            let start = end - d.ilog2() as usize;
            blocks.push(&point[start..end]);
            end = start;
        }
        Ok(blocks)
    }
    pub fn verifier_eval(&self, point: &[E], lambda: &[E]) -> Result<E, String> {
        let blocks = self.blocks(point)?;
        if lambda.len() != self.config.outputs() {
            return Err("lambda length mismatch".into());
        }
        let mut boundary = lambda.to_vec();
        for level in (0..self.cores.len()).rev() {
            let c = &self.cores[level];
            if level == 0
                || c.groups * c.input * (c.radix - 1) <= c.radix - 1 + c.groups * c.input * c.output
            {
                let values = self.contract_boundary(level, &boundary)?;
                if level == 0 {
                    let mut combined = vec![E::zero(); c.radix];
                    for group in values.chunks(c.radix) {
                        for (dst, &v) in combined.iter_mut().zip(group) {
                            *dst += v;
                        }
                    }
                    return Ok(fold(combined, blocks[level]));
                }
                boundary = values
                    .chunks(c.radix)
                    .map(|v| fold(v.to_vec(), blocks[level]))
                    .collect();
            } else {
                let weights = eq_weights(blocks[level]);
                let tables: Vec<_> = weights.chunks(4).map(lut).collect();
                let mut next = vec![E::zero(); c.groups * c.input];
                for g in 0..c.groups {
                    for o in 0..c.output {
                        for i in 0..c.input {
                            let mut v = E::zero();
                            for (block, table) in tables.iter().enumerate() {
                                let mut index = 0usize;
                                for lane in 0..4 {
                                    let a = block * 4 + lane;
                                    index = index * 3
                                        + if a < c.radix {
                                            (c.at(g, o, i, a) + 1) as usize
                                        } else {
                                            1
                                        };
                                }
                                v += table[index];
                            }
                            next[g * c.input + i] += boundary[g * c.output + o] * v;
                        }
                    }
                }
                boundary = next;
            }
        }
        unreachable!()
    }
}

mod forward;

#[cfg(all(target_arch = "aarch64", target_os = "macos", target_endian = "little"))]
mod sme2;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod streamed_verifier_tests;
