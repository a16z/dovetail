//! The `BitTest` engine of Dovetail's prime pass.
//!
//! The engine holds the parts of `BitTest` that do not depend on Dovetail's
//! transcript: the size parameters of the balanced projection family, the
//! sampled projection, the forward projection of a packed Boolean source, a
//! round-by-round prover of
//!
//! ```text
//! sum_a x(a) (x(a) - 1 + w(a)) = <lambda, y>,   w = T^t lambda,
//! ```
//!
//! and the verifier's evaluation of `w` at the final point. The caller draws
//! every challenge and adds its own linear terms to the round coefficients.
//! Rounds bind the address bits from the most significant down; a point is in
//! that binding order.
//!
//! The prover reads the source as packed bits. A run of source blocks whose
//! words are all zero costs nothing in the first projection layer, in the
//! startup Hamming tables and in materialization: Dovetail's hash source has a
//! zero upper half.
use crate::field::{scale, E, F};
use crate::packed_bits::PackedBits;
use crate::packed_projection::{
    verifier_eval_seeded_with_options, FirstLayerKernel, FirstLayerOptions, PackedProjection,
    Sampler, VerifierAccumulation, VerifierOptions, VerifierSchedule,
};
use crate::projection::{Config, Forward};

use jolt_field::{One, Ring as _, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[allow(unsafe_code)] // A private assembly leaf checks streaming state before accessing ZA.
mod hamming_sme;

#[must_use]
pub(crate) fn eq_table(point: &[E]) -> Vec<E> {
    let mut out = vec![E::one()];
    for &r in point {
        let mut next = vec![E::zero(); out.len() * 2];
        for (i, &v) in out.iter().enumerate() {
            let vr = v * r;
            next[2 * i] = v - vr;
            next[2 * i + 1] = vr;
        }
        out = next;
    }
    out
}

/// Groups of the balanced 160-output family.
pub const GROUPS: usize = 4;
/// Output widths of the cores of the balanced family.
pub const WIDTHS: [usize; 5] = [43, 43, 43, 43, 40];
/// Revealed outputs: `GROUPS * WIDTHS[4]`.
pub const OUTPUTS: usize = 160;
/// Smallest source dimension accepted by [`Parameters::new`].
pub const MIN_LOG_N: usize = 8;
/// Largest engine dimension and last row in `parameters/sizes.json`.
/// The protocol determines which dimensions it admits separately.
pub const MAX_LOG_N: usize = 33;
/// First row in `parameters/sizes.json`. Smaller dimensions reuse its cap.
pub const CHECKED_MIN_LOG_N: usize = 20;
/// Default number of top address bits for Hamming tables. Callers can request up to 9.
pub const STARTUP: usize = 7;
/// The matrix sampler. Its byte stream is part of the protocol.
pub const SAMPLER: Sampler = Sampler::Aes;

/// `(log_n, cap per group, radix exponents)` of the balanced family for
/// `log_n` in `20..=33`: the minimal per-group cap at moment order 20 and
/// the `V + S` optimal geometry. The rows are stored in
/// `parameters/sizes.json`.
/// The arithmetic bounds for each row are projection
/// failure at most `2^-136`, honest abort at most `2^-40` and no wrap of
/// the canonical defect modulo `p`.
const BALANCED: [(usize, u128, [usize; 5]); 14] = [
    (20, 111_789_273_740_375, [10, 3, 3, 2, 2]),
    (21, 223_578_547_480_749, [11, 3, 3, 2, 2]),
    (22, 447_157_094_961_498, [11, 3, 3, 2, 3]),
    (23, 894_314_189_922_996, [12, 3, 3, 2, 3]),
    (24, 1_788_628_379_845_992, [12, 4, 3, 2, 3]),
    (25, 3_577_256_759_691_983, [13, 4, 3, 2, 3]),
    (26, 7_154_513_519_383_966, [13, 4, 3, 3, 3]),
    (27, 14_309_027_038_767_932, [14, 4, 3, 3, 3]),
    (28, 28_618_054_077_535_863, [14, 5, 3, 3, 3]),
    (29, 57_236_108_155_071_725, [15, 5, 3, 3, 3]),
    (30, 114_472_216_310_143_449, [15, 5, 4, 3, 3]),
    (31, 228_944_432_620_286_897, [16, 5, 4, 3, 3]),
    (32, 457_888_865_240_573_794, [16, 6, 4, 3, 3]),
    (33, 915_777_730_481_147_587, [17, 6, 4, 3, 3]),
];

/// The public parameters of one source dimension.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parameters {
    pub log_n: usize,
    pub config: Config,
    /// Exact bound on each group's centered squared output norm.
    pub cap: u128,
}

impl Parameters {
    /// Build parameters for `log_n` in `8..=33`. The source length `2^log_n`
    /// must fit in `usize` (so 32-bit targets support at most `log_n = 31`).
    ///
    /// Sources below `2^20` reuse the `2^20` cap: the failure bound does not
    /// depend on `n`, the honest abort bound only improves, and the no-wrap
    /// inequality `n * Q < (q - Q)^2` holds for every smaller `n`.
    pub fn new(log_n: usize) -> Result<Self, String> {
        if !(MIN_LOG_N..=MAX_LOG_N).contains(&log_n) {
            return Err(format!(
                "BitTest source dimension outside {MIN_LOG_N}..={MAX_LOG_N}"
            ));
        }
        let row = BALANCED[log_n.max(CHECKED_MIN_LOG_N) - CHECKED_MIN_LOG_N];
        let exponents: Vec<usize> = if log_n >= CHECKED_MIN_LOG_N {
            row.2.to_vec()
        } else if log_n >= 12 {
            vec![log_n - 8, 2, 2, 2, 2]
        } else {
            vec![log_n - 4, 1, 1, 1, 1]
        };
        let config = Config {
            groups: GROUPS,
            widths: WIDTHS.to_vec(),
            radices: exponents.iter().map(|&e| 1usize << e).collect(),
        };
        if config.validate()? != 1usize << log_n {
            return Err("BitTest geometry does not cover the source".into());
        }
        Ok(Self {
            log_n,
            config,
            cap: row.1,
        })
    }

    /// Address bits above the first core.
    #[must_use]
    pub fn above_first_core(&self) -> usize {
        self.log_n - self.config.radices[0].ilog2() as usize
    }

    /// Bytes that bind the parameters into a transcript.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for x in [self.log_n, self.config.groups]
            .into_iter()
            .chain(self.config.widths.iter().copied())
            .chain(self.config.radices.iter().copied())
        {
            out.extend_from_slice(&(x as u64).to_le_bytes());
        }
        out.extend_from_slice(&self.cap.to_le_bytes());
        out.extend_from_slice(SAMPLER.version().as_bytes());
        out
    }
}

/// Sample the projection from a transcript seed.
pub fn sample(parameters: &Parameters, seed: [u8; 32]) -> Result<PackedProjection, String> {
    PackedProjection::sample(parameters.config.clone(), seed, SAMPLER)
}

fn forward_tile_shape() -> (usize, usize, usize) {
    if crate::simd_projection::avx512_available() || crate::simd_projection::sha3_available() {
        // AVX-512 and AArch64 NEON+SHA3 both provide 32 vector registers,
        // fitting a 4x4 accumulator grid plus source/mask registers without
        // spills while halving mask and source loads; 256 KiB of source blocks
        // stays L2-resident alongside the 4-row mask tile and local output
        // buffer.
        (4, 4, 262_144)
    } else {
        (2, 2, 65_536)
    }
}

/// The integer forward projection of a packed Boolean source.
pub fn forward(projection: &PackedProjection, bits: &PackedBits) -> Result<Forward, String> {
    let (row_tile, source_tile, source_block_bytes) = forward_tile_shape();
    projection.forward_packed_streamed_with_options(
        bits,
        row_tile,
        source_tile,
        FirstLayerOptions {
            kernel: FirstLayerKernel::Auto,
            source_block_bytes,
        },
    )
}

/// Check every group's exact centered squared norm against the cap.
pub fn check_outputs(parameters: &Parameters, outputs: &[F]) -> Result<(), String> {
    crate::fused::check_norms(outputs, GROUPS, WIDTHS[4], parameters.cap).map(|_| ())
}

/// `<lambda, y>`.
pub fn output_claim(outputs: &[F], lambda: &[E]) -> Result<E, String> {
    crate::fused::output_claim(outputs, lambda)
}

/// The verifier's `w(point) = (T^t lambda)~(point)`, point in binding order.
pub fn projection_weight(
    projection: &PackedProjection,
    point: &[E],
    lambda: &[E],
) -> Result<E, String> {
    projection.verifier_eval(point, lambda)
}

/// Evaluate `w(point) = (T^t lambda)~(point)` directly from `(parameters, seed)`
/// without materializing the packed projection cores or full intermediate
/// boundary vectors. Uses L1-resident tiles with delayed carry accumulation.
pub fn projection_weight_seeded(
    parameters: &Parameters,
    seed: [u8; 32],
    point: &[E],
    lambda: &[E],
) -> Result<E, String> {
    verifier_eval_seeded_with_options(
        &parameters.config,
        seed,
        SAMPLER,
        point,
        lambda,
        VerifierOptions {
            schedule: VerifierSchedule::Tiled,
            accumulation: VerifierAccumulation::Delayed,
            tile: 2048,
        },
    )
}

/// Round-by-round prover of `sum_a x(a)(x(a) - 1 + w(a))`.
pub struct Prover<'a> {
    projection: &'a PackedProjection,
    forward: &'a Forward,
    source: Source<'a>,
    level: usize,
    radix: usize,
    channels: usize,
    // Public boundary weights of the current level, folded.
    c: Vec<E>,
    // Retained prefix contracted with the bound point, folded.
    h: Vec<E>,
    point: Vec<E>,
    done: bool,
}

impl<'a> Prover<'a> {
    /// `startup` top bits use Hamming tables; it must be at most the address
    /// bits above the first core and leave blocks of at least 64 bits.
    pub fn new(
        bits: &'a PackedBits,
        projection: &'a PackedProjection,
        forward: &'a Forward,
        lambda: &[E],
        startup: usize,
    ) -> Result<Self, String> {
        let config = &projection.config;
        let n = config.validate()?;
        if bits.len() != n || forward.prefixes.len() != config.widths.len() {
            return Err("wrong source or prefix shape".into());
        }
        if lambda.len() != config.outputs() {
            return Err("wrong output weight count".into());
        }
        if config.radices[0] < 2 {
            return Err("the first core needs an address bit".into());
        }
        let above = (n / config.radices[0]).ilog2() as usize;
        if startup > above || (startup > 0 && n >> startup < 64) {
            return Err("startup must finish before the first core".into());
        }
        let top = config.widths.len() - 1;
        let mut prover = Self {
            projection,
            forward,
            source: Source::new(bits, startup)?,
            level: top,
            radix: 1,
            channels: 0,
            c: Vec::new(),
            h: Vec::new(),
            point: Vec::new(),
            done: false,
        };
        prover.enter(top, lambda)?;
        prover.skip_empty_levels()?;
        Ok(prover)
    }

    fn enter(&mut self, level: usize, boundary: &[E]) -> Result<(), String> {
        let config = &self.projection.config;
        self.level = level;
        self.radix = config.radices[level];
        self.channels = config.groups
            * if level == 0 {
                1
            } else {
                config.widths[level - 1]
            };
        let mut c = self.projection.contract_boundary(level, boundary)?;
        if level == 0 {
            let mut combined = vec![E::zero(); self.radix];
            for row in c.chunks(self.radix) {
                for (x, &v) in combined.iter_mut().zip(row) {
                    *x += v;
                }
            }
            c = combined;
            self.h = Vec::new();
        } else {
            self.h = crate::fused::prefix_at_tail(
                &self.forward.prefixes[level - 1],
                self.channels,
                self.radix,
                &self.point,
            );
        }
        self.c = c;
        Ok(())
    }

    fn skip_empty_levels(&mut self) -> Result<(), String> {
        while self.radix == 1 {
            if self.level == 0 {
                self.done = true;
                return Ok(());
            }
            let boundary = std::mem::take(&mut self.c);
            self.enter(self.level - 1, &boundary)?;
        }
        Ok(())
    }

    /// Rounds still to bind.
    #[must_use]
    pub fn remaining(&self) -> usize {
        let config = &self.projection.config;
        config.validate().map_or(0, |n| n.ilog2() as usize) - self.point.len()
    }

    /// Constant and quadratic coefficients of this round's polynomial.
    pub fn coefficients(&self) -> Result<(E, E), String> {
        if self.done {
            return Err("all rounds are bound".into());
        }
        let half = self.radix / 2;
        if self.level == 0 {
            let xs = self.source.dense().ok_or("source startup unfinished")?;
            if xs.len() != self.radix {
                return Err("last block/source layout mismatch".into());
            }
            let c = &self.c;
            let part = |start: usize, end: usize| {
                let (mut c0, mut c2) = (E::zero(), E::zero());
                for a in start..end {
                    let x = xs[a];
                    let dx = xs[a + half] - x;
                    let dc = c[a + half] - c[a];
                    c0 += x * (x + c[a] - E::one());
                    c2 += dx * (dx + dc);
                }
                (c0, c2)
            };
            #[cfg(feature = "parallel")]
            if half >= 2 * PARALLEL_PAIRS {
                let starts: Vec<usize> = (0..half).step_by(PARALLEL_PAIRS).collect();
                let (c0, c2) = starts
                    .into_par_iter()
                    .map(|s| part(s, (s + PARALLEL_PAIRS).min(half)))
                    .reduce(|| (E::zero(), E::zero()), |(a, b), (c, d)| (a + c, b + d));
                return Ok((c0, c2));
            }
            return Ok(part(0, half));
        }
        let (mut c0, mut c2) = self.source.coefficients();
        let (h, c, radix) = (&self.h, &self.c, self.radix);
        for ch in 0..self.channels {
            for a in 0..half {
                let i = ch * radix + a;
                let dh = h[i + half] - h[i];
                let dc = c[i + half] - c[i];
                c0 += h[i] * c[i];
                c2 += dh * dc;
            }
        }
        Ok((c0, c2))
    }

    /// Bind the current top address bit to `r`.
    pub fn bind(&mut self, r: E) -> Result<(), String> {
        if self.done {
            return Err("all rounds are bound".into());
        }
        let cache_next = self.level > 1 || (self.level == 1 && self.radix > 2);
        self.source.bind(r, cache_next);
        if self.level > 0 {
            crate::fused::fold_rows(&mut self.h, self.radix, r);
        }
        crate::fused::fold_rows(&mut self.c, self.radix, r);
        self.point.push(r);
        self.radix /= 2;
        self.skip_empty_levels()
    }

    /// The source folded over the bound bits, once materialized.
    #[must_use]
    pub fn dense(&self) -> Option<&[E]> {
        self.source.dense()
    }

    /// The source's value at the bound point, after the last round.
    #[must_use]
    pub fn terminal(&self) -> Option<E> {
        if self.done {
            self.source.dense().map(|xs| xs[0])
        } else {
            None
        }
    }
}

// Below this many pairs a kernel runs on one thread.
const PARALLEL_PAIRS: usize = 1 << 14;

/// The Boolean source and its folds: Hamming tables over the top `startup`
/// bits, then a materialized extension table.
struct Source<'a> {
    bits: &'a PackedBits,
    startup: usize,
    distances: Vec<Vec<u64>>,
    zero: Vec<bool>,
    point: Vec<E>,
    dense: Option<Vec<E>>,
    cached_coefficients: Option<(E, E)>,
}

impl<'a> Source<'a> {
    fn new(bits: &'a PackedBits, startup: usize) -> Result<Self, String> {
        if bits.is_empty() || !bits.len().is_power_of_two() {
            return Err("source must be a nonempty power-of-two bit table".into());
        }
        if startup > 9 || startup > bits.len().ilog2() as usize {
            return Err("startup must fit the source and be at most 9 bits".into());
        }
        if startup == 0 {
            let dense = (0..bits.len())
                .map(|i| E::from_u64(u64::from(bits.bit(i))))
                .collect();
            return Ok(Self {
                bits,
                startup,
                distances: Vec::new(),
                zero: Vec::new(),
                point: Vec::new(),
                dense: Some(dense),
                cached_coefficients: None,
            });
        }
        let (distances, zero) = hamming_tables(bits, startup);
        Ok(Self {
            bits,
            startup,
            distances,
            zero,
            point: Vec::new(),
            dense: None,
            cached_coefficients: None,
        })
    }

    fn dense(&self) -> Option<&[E]> {
        self.dense.as_deref()
    }

    /// Constant and quadratic coefficients of `sum x(t)(x(t) - 1)`.
    fn coefficients(&self) -> (E, E) {
        if let Some(cached) = self.cached_coefficients {
            return cached;
        }
        if let Some(xs) = &self.dense {
            return dense_coefficients(xs);
        }
        let weights = eq_table(&self.point);
        let b = weights.len();
        let slices = 2 * b;
        let delta = &self.distances[self.point.len()];
        let get = |u: usize, v: usize| F::from_u64(delta[u * slices + v]);
        let (mut c0, mut c2) = (E::zero(), E::zero());
        for u in 0..b {
            c2 += scale(weights[u].square(), get(2 * u, 2 * u + 1));
            for v in u + 1..b {
                let w = weights[u] * weights[v];
                c0 -= scale(w, get(2 * u, 2 * v));
                let pos = get(2 * u + 1, 2 * v) + get(2 * u, 2 * v + 1);
                let neg = get(2 * u + 1, 2 * v + 1) + get(2 * u, 2 * v);
                c2 += scale(w, pos - neg);
            }
        }
        (c0, c2)
    }

    fn bind(&mut self, r: E, cache_next: bool) {
        self.point.push(r);
        if let Some(xs) = &mut self.dense {
            if cache_next && xs.len() >= 4 {
                self.cached_coefficients = Some(fold_and_coefficients(xs, r));
            } else {
                fold(xs, r);
                self.cached_coefficients = None;
            }
            return;
        }
        if self.point.len() == self.startup {
            let weights = eq_table(&self.point);
            self.dense = Some(materialize(self.bits, &weights, &self.zero));
            self.distances.clear();
            self.cached_coefficients = None;
        }
    }
}

fn dense_coefficients(xs: &[E]) -> (E, E) {
    if xs.len() <= 1 {
        return (E::zero(), E::zero());
    }
    let half = xs.len() / 2;
    let (low, high) = xs.split_at(half);
    if half < 2 * PARALLEL_PAIRS {
        return crate::extension_kernels::dense_coefficients_slice(low, high);
    }
    let part = |(l, h): (&[E], &[E])| crate::extension_kernels::dense_coefficients_slice(l, h);
    #[cfg(feature = "parallel")]
    {
        low.par_chunks(PARALLEL_PAIRS)
            .zip(high.par_chunks(PARALLEL_PAIRS))
            .map(part)
            .reduce(|| (E::zero(), E::zero()), |(a, b), (c, d)| (a + c, b + d))
    }
    #[cfg(not(feature = "parallel"))]
    {
        low.chunks(PARALLEL_PAIRS)
            .zip(high.chunks(PARALLEL_PAIRS))
            .map(part)
            .fold((E::zero(), E::zero()), |(a, b), (c, d)| (a + c, b + d))
    }
}

/// Fold the top bit and compute the next round's Booleanity coefficients in one
/// parallel pass over the four quarters of `xs`.
#[allow(clippy::items_after_statements)] // The alias names the four slices just split.
fn fold_and_coefficients(xs: &mut Vec<E>, r: E) -> (E, E) {
    let quarter = xs.len() / 4;
    let (low, high) = xs.split_at_mut(2 * quarter);
    let (q0, q1) = low.split_at_mut(quarter);
    let (q2, q3) = high.split_at(quarter);
    type QuarterSlices<'a> = (((&'a mut [E], &'a mut [E]), &'a [E]), &'a [E]);
    let kernel = |(((a, b), c), d): QuarterSlices<'_>| {
        crate::extension_kernels::fold_and_coefficients_quarters(a, b, c, d, r)
    };
    let res = if quarter < 2 * PARALLEL_PAIRS {
        crate::extension_kernels::fold_and_coefficients_quarters(q0, q1, q2, q3, r)
    } else {
        #[cfg(feature = "parallel")]
        {
            q0.par_chunks_mut(PARALLEL_PAIRS)
                .zip(q1.par_chunks_mut(PARALLEL_PAIRS))
                .zip(q2.par_chunks(PARALLEL_PAIRS))
                .zip(q3.par_chunks(PARALLEL_PAIRS))
                .map(kernel)
                .reduce(|| (E::zero(), E::zero()), |(a, b), (c, d)| (a + c, b + d))
        }
        #[cfg(not(feature = "parallel"))]
        {
            q0.chunks_mut(PARALLEL_PAIRS)
                .zip(q1.chunks_mut(PARALLEL_PAIRS))
                .zip(q2.chunks(PARALLEL_PAIRS))
                .zip(q3.chunks(PARALLEL_PAIRS))
                .map(kernel)
                .fold((E::zero(), E::zero()), |(a, b), (c, d)| (a + c, b + d))
        }
    };
    xs.truncate(2 * quarter);
    res
}

/// Fold the top bit: `xs[i] <- xs[i] + r (xs[i + half] - xs[i])`.
pub fn fold(xs: &mut Vec<E>, r: E) {
    let half = xs.len() / 2;
    let (low, high) = xs.split_at_mut(half);
    let kernel = |(l, h): (&mut [E], &[E])| {
        crate::extension_kernels::fold_chunk(l, h, r);
    };
    #[cfg(feature = "parallel")]
    low.par_chunks_mut(PARALLEL_PAIRS)
        .zip(high.par_chunks(PARALLEL_PAIRS))
        .for_each(kernel);
    #[cfg(not(feature = "parallel"))]
    low.chunks_mut(PARALLEL_PAIRS)
        .zip(high.chunks(PARALLEL_PAIRS))
        .for_each(kernel);
    xs.truncate(half);
}

fn block(bits: &PackedBits, u: usize, words: usize) -> &[u64] {
    &bits.words()[u * words..(u + 1) * words]
}

// Words of the buffer of one tile of the pairwise distances.
// On non-aarch64, ~720 KiB fits comfortably inside a 1 MiB L2 cache, giving
// 320-word (40-vector) AVX-512 inner loops per 4x4 block at 283 slices.
// On aarch64, ~272 KiB yields 120-word (960 B, 15 cache lines) rows at 283
// slices: buffer + upper-triangular counts + streaming source fit inside
// a 1 MiB/core shared L2 slice, 60 vectors split into 31 + 29 byte chunks,
// and the odd cache-line stride avoids power-of-2 L1d set conflicts.
#[cfg(not(target_arch = "aarch64"))]
const DISTANCE_TILE_WORDS: usize = 92_160;
#[cfg(target_arch = "aarch64")]
const DISTANCE_TILE_WORDS: usize = 34_816;
// Tiles of one parallel task of the pairwise distances.
#[cfg(not(target_arch = "aarch64"))]
const DISTANCE_TASK_TILES: usize = 8;
#[cfg(target_arch = "aarch64")]
const DISTANCE_TASK_TILES: usize = 2;

/// The Hamming distances between the listed blocks of `words` words each,
/// together with each listed block's exact bit popcount computed in the same
/// pass over the table.
#[allow(clippy::too_many_lines)] // One table pass computes both distances and popcounts.
fn pair_distances_and_popcounts(
    bits: &PackedBits,
    words: usize,
    list: &[usize],
) -> (Vec<u64>, Vec<u64>) {
    let blocks = list.len();
    if blocks == 0 || words == 0 {
        return (vec![0u64; blocks * blocks], vec![0u64; blocks]);
    }
    if blocks == 1 {
        let pop = crate::simd_hamming::popcount_words(block(bits, list[0], words));
        return (vec![0u64; 1], vec![pop]);
    }
    // Amortize packing and streaming transitions over several strips.
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    if blocks >= 64 && words >= 128 {
        if let Some(found) = hamming_sme::distances(bits, words, list) {
            return found;
        }
    }
    let raw_tile = (DISTANCE_TILE_WORDS / blocks).clamp(1, words);
    let tile = if raw_tile >= 8 {
        raw_tile & !7
    } else {
        raw_tile
    };
    let span = tile * DISTANCE_TASK_TILES;
    let starts: Vec<usize> = (0..words).step_by(span).collect();

    let process_span = |acc: &mut (Vec<u64>, Vec<u64>, Vec<u64>), &start: &usize| {
        let (counts, pops, buffer) = acc;
        let end = (start + span).min(words);
        for first in (start..end).step_by(tile) {
            let len = tile.min(end - first);
            for (row_idx, (row, &u)) in buffer.chunks_exact_mut(tile).zip(list).enumerate() {
                pops[row_idx] += crate::simd_hamming::copy_and_popcount(
                    &block(bits, u, words)[first..first + len],
                    &mut row[..len],
                );
            }
            if crate::simd_hamming::accumulate_tile_pairs(buffer, blocks, tile, len, counts) {
                continue;
            }
            for i in 0..blocks - 1 {
                let own = &buffer[i * tile..i * tile + len];
                let mut j = i + 1;
                while j + 4 <= blocks {
                    let found = crate::simd_hamming::xor_popcount_four(
                        own,
                        std::array::from_fn(|k| &buffer[(j + k) * tile..(j + k) * tile + len]),
                    );
                    for (k, count) in found.into_iter().enumerate() {
                        counts[i * blocks + j + k] += count;
                    }
                    j += 4;
                }
                while j < blocks {
                    counts[i * blocks + j] +=
                        crate::simd_integer::xor_popcount(own, &buffer[j * tile..j * tile + len]);
                    j += 1;
                }
            }
        }
    };

    #[cfg(all(feature = "parallel", target_arch = "aarch64"))]
    let (total, total_pops) = {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let next_task = AtomicUsize::new(0);
        let workers = rayon::current_num_threads().clamp(1, starts.len());
        (0..workers)
            .into_par_iter()
            .filter_map(|_| {
                let first_idx = next_task.fetch_add(1, Ordering::Relaxed);
                if first_idx >= starts.len() {
                    return None;
                }
                let mut acc = (
                    vec![0u64; blocks * blocks],
                    vec![0u64; blocks],
                    vec![0u64; blocks * tile],
                );
                process_span(&mut acc, &starts[first_idx]);
                loop {
                    let idx = next_task.fetch_add(1, Ordering::Relaxed);
                    if idx >= starts.len() {
                        break;
                    }
                    process_span(&mut acc, &starts[idx]);
                }
                Some((acc.0, acc.1))
            })
            .reduce(
                || (vec![0u64; blocks * blocks], vec![0u64; blocks]),
                |(mut ca, mut pa), (cb, pb)| {
                    for (a, b) in ca.iter_mut().zip(cb) {
                        *a += b;
                    }
                    for (a, b) in pa.iter_mut().zip(pb) {
                        *a += b;
                    }
                    (ca, pa)
                },
            )
    };
    #[cfg(all(feature = "parallel", not(target_arch = "aarch64")))]
    let (total, total_pops) = {
        let (counts, pops, _) = starts
            .par_iter()
            .fold(
                || {
                    (
                        vec![0u64; blocks * blocks],
                        vec![0u64; blocks],
                        vec![0u64; blocks * tile],
                    )
                },
                |mut acc, start| {
                    process_span(&mut acc, start);
                    acc
                },
            )
            .reduce(
                || (vec![0u64; blocks * blocks], vec![0u64; blocks], Vec::new()),
                |(mut ca, mut pa, _), (cb, pb, _)| {
                    for (a, b) in ca.iter_mut().zip(cb) {
                        *a += b;
                    }
                    for (a, b) in pa.iter_mut().zip(pb) {
                        *a += b;
                    }
                    (ca, pa, Vec::new())
                },
            );
        (counts, pops)
    };
    #[cfg(not(feature = "parallel"))]
    let (total, total_pops) = {
        let mut acc = (
            vec![0u64; blocks * blocks],
            vec![0u64; blocks],
            vec![0u64; blocks * tile],
        );
        for start in &starts {
            process_span(&mut acc, start);
        }
        (acc.0, acc.1)
    };
    (total, total_pops)
}

/// The Hamming distances between the `2^startup` top blocks and, for each
/// block, whether it is all zero. A distance to a zero block is the other
/// block's popcount. A block that starts at or above the live words of the
/// table is zero by the table's constructor and is not read.
fn hamming_tables(bits: &PackedBits, startup: usize) -> (Vec<Vec<u64>>, Vec<bool>) {
    let mut slices = 1usize << startup;
    let words = bits.len() / slices / 64;
    let live = bits.live_words();
    // Short-circuit check for all-zero blocks (reads 1 word for live nonzero
    // blocks), deferring exact popcounts to the single pairwise-distance pass.
    let zero: Vec<bool> = (0..slices)
        .map(|u| u * words >= live || block(bits, u, words).iter().all(|&w| w == 0))
        .collect();
    // The blocks with a set bit, in ascending order, and the place of each
    // in that list.
    let nonzero: Vec<usize> = (0..slices).filter(|&u| !zero[u]).collect();
    let mut rank = vec![0usize; slices];
    for (place, &u) in nonzero.iter().enumerate() {
        rank[u] = place;
    }
    let (pairs, pops) = pair_distances_and_popcounts(bits, words, &nonzero);
    let mut deepest = vec![0u64; slices * slices];
    for u in 0..slices {
        for v in u + 1..slices {
            let count = if zero[u] && zero[v] {
                0
            } else if zero[u] {
                pops[rank[v]]
            } else if zero[v] {
                pops[rank[u]]
            } else {
                pairs[rank[u] * nonzero.len() + rank[v]]
            };
            deepest[u * slices + v] = count;
            deepest[v * slices + u] = count;
        }
    }
    // A shallower row concatenates its two children.
    let mut reverse = Vec::with_capacity(startup);
    reverse.push(deepest);
    while slices > 2 {
        let parent_slices = slices / 2;
        let child = reverse.last().expect("deepest table");
        let mut parent = vec![0u64; parent_slices * parent_slices];
        for u in 0..parent_slices {
            for v in u + 1..parent_slices {
                let count =
                    child[(2 * u) * slices + 2 * v] + child[(2 * u + 1) * slices + 2 * v + 1];
                parent[u * parent_slices + v] = count;
                parent[v * parent_slices + u] = count;
            }
        }
        reverse.push(parent);
        slices = parent_slices;
    }
    reverse.reverse();
    (reverse, zero)
}

/// `xs[i] = sum_u weights[u] * bit(u * tail + i)` through subset sums of
/// eight weights at a time. Groups of eight zero blocks are skipped.
#[allow(clippy::items_after_statements)] // The tile size applies only to the scalar fallback.
pub(crate) fn materialize(bits: &PackedBits, weights: &[E], zero: &[bool]) -> Vec<E> {
    if let Some(xs) = crate::simd_materialize::materialize_parallel(bits, weights, zero) {
        return xs;
    }
    const TILE: usize = 512;
    let tail = bits.len() / weights.len();
    let words = tail / 64;
    let live = bits.live_words();
    let active: Vec<(usize, Vec<E>)> = weights
        .chunks(8)
        .enumerate()
        .filter(|(chunk, ws)| (0..ws.len()).any(|j| !zero[8 * chunk + j]))
        .map(|(chunk, ws)| {
            let mut table = vec![E::zero(); 1 << ws.len()];
            for mask in 1..table.len() {
                let b = mask.trailing_zeros() as usize;
                table[mask] = crate::simd_field::add(table[mask & (mask - 1)], ws[b]);
            }
            (chunk, table)
        })
        .collect();
    let mut xs = vec![E::zero(); tail];
    let tile = |(tile_index, output): (usize, &mut [E])| {
        let first_word = tile_index * (TILE / 64);
        for (chunk, table) in &active {
            let row_count = (weights.len() - 8 * chunk).min(8);
            for (local_word, values) in output.chunks_mut(64).enumerate() {
                let word = first_word + local_word;
                let mut rows = [0u64; 8];
                for (j, row) in rows.iter_mut().enumerate().take(row_count) {
                    if !zero[8 * chunk + j] {
                        let idx = (8 * chunk + j) * words + word;
                        if idx < live {
                            *row = bits.words()[idx];
                        }
                    }
                }
                if rows.iter().all(|&r| r == 0) {
                    continue;
                }
                for byte in 0..8 {
                    let mut row_bytes = 0u64;
                    for (j, &row) in rows.iter().enumerate() {
                        row_bytes |= ((row >> (8 * byte)) & 255) << (8 * j);
                    }
                    let masks = crate::packed_bits::transpose8(row_bytes).to_le_bytes();
                    for (j, &mask) in masks.iter().enumerate() {
                        let value = &mut values[byte * 8 + j];
                        *value = crate::simd_field::add(*value, table[mask as usize]);
                    }
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    xs.par_chunks_mut(TILE).enumerate().for_each(tile);
    #[cfg(not(feature = "parallel"))]
    xs.chunks_mut(TILE).enumerate().for_each(tile);
    xs
}

#[cfg(test)]
mod tests;
