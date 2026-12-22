use super::{FirstLayerKernel, FirstLayerOptions, PackedCore, PackedProjection};
use crate::packed_bits::PackedBits;
use crate::prefix::{Prefix, Values};
use crate::projection::Forward;

impl PackedProjection {
    pub fn forward_packed(&self, source: &PackedBits) -> Result<Forward, String> {
        self.forward_impl(source, 1, 0, FirstLayerOptions::default())
    }
    /// Optional two/four-row source-load reuse. Tile1 is the original
    /// independently dispatched popcount kernel; no default is changed.
    pub fn forward_packed_tiled(
        &self,
        source: &PackedBits,
        tile_rows: usize,
    ) -> Result<Forward, String> {
        if !matches!(tile_rows, 1 | 2 | 4) {
            return Err("row tile must be 1, 2, or 4".into());
        }
        self.forward_impl(source, tile_rows, 0, FirstLayerOptions::default())
    }
    /// One-popcount signed identity plus optional two-dimensional load reuse.
    /// Independent row/source tiles of1,2,4 permit arithmetic-only comparisons.
    pub fn forward_packed_streamed(
        &self,
        source: &PackedBits,
        row_tile: usize,
        source_tile: usize,
    ) -> Result<Forward, String> {
        self.forward_packed_streamed_with_options(
            source,
            row_tile,
            source_tile,
            FirstLayerOptions::default(),
        )
    }
    pub fn forward_packed_streamed_with_options(
        &self,
        source: &PackedBits,
        row_tile: usize,
        source_tile: usize,
        options: FirstLayerOptions,
    ) -> Result<Forward, String> {
        if !matches!(row_tile, 1 | 2 | 4) || !matches!(source_tile, 1 | 2 | 4) {
            return Err("row and source tiles must be 1, 2, or 4".into());
        }
        options.kernel.resolve()?;
        self.forward_impl(source, row_tile, source_tile, options)
    }
    #[allow(clippy::too_many_lines)] // All layers share the live column count and prefix list.
    fn forward_impl(
        &self,
        source: &PackedBits,
        tile_rows: usize,
        source_tile: usize,
        options: FirstLayerOptions,
    ) -> Result<Forward, String> {
        let kernel = options.kernel.resolve()?;
        let mut remaining = self.config.validate()?;
        if source.len() != remaining {
            return Err("source length mismatch".into());
        }
        let mut prefixes: Vec<Prefix> = Vec::new();
        let mut live_cols = remaining;
        for (level, c) in self.cores.iter().enumerate() {
            let next = remaining / c.radix;
            let live_next = if level == 0 {
                if c.radix >= 64 {
                    source.live_words().div_ceil(c.radix / 64).min(next)
                } else {
                    source
                        .live_words()
                        .saturating_mul(64)
                        .div_ceil(c.radix)
                        .min(next)
                }
            } else {
                live_cols.div_ceil(c.radix).min(next)
            };
            if level == 0 && source_tile > 0 {
                #[cfg(all(target_arch = "aarch64", target_os = "macos", target_endian = "little"))]
                if options.kernel == FirstLayerKernel::Auto {
                    if let Some(prefix) = super::sme2::try_first_layer_sme2(
                        c,
                        source.words(),
                        source.live_words(),
                        next,
                    ) {
                        prefixes.push(prefix);
                        remaining = next;
                        live_cols = live_next;
                        continue;
                    }
                }
                let prefix = first_layer_parallel_prefix(
                    tile_rows,
                    source_tile,
                    c,
                    source.words(),
                    source.live_words(),
                    next,
                    kernel,
                    options.source_block_bytes,
                );
                prefixes.push(prefix);
                remaining = next;
                live_cols = live_next;
                continue;
            }
            let mut dst = vec![0i64; c.groups * c.output * next];
            if level == 0 && tile_rows > 1 {
                if tile_rows == 2 {
                    first_layer_tiled::<2>(c, source, next, &mut dst);
                } else {
                    first_layer_tiled::<4>(c, source, next, &mut dst);
                }
            } else if level == 0 {
                let words = c.radix.div_ceil(64);
                let mut positive = vec![0u64; words];
                let mut negative = vec![0u64; words];
                for g in 0..c.groups {
                    for o in 0..c.output {
                        positive.fill(0);
                        negative.fill(0);
                        for a in 0..c.radix {
                            match c.at(g, o, 0, a) {
                                1 => positive[a / 64] |= 1 << (a % 64),
                                -1 => negative[a / 64] |= 1 << (a % 64),
                                _ => {}
                            }
                        }
                        for rem in 0..next {
                            let sum = if c.radix >= 64 {
                                crate::simd_integer::ternary_popcount(
                                    &source.words()[rem * words..(rem + 1) * words],
                                    &positive,
                                    &negative,
                                )
                            } else {
                                let offset = rem * c.radix;
                                let mask = if c.radix == 64 {
                                    u64::MAX
                                } else {
                                    (1u64 << c.radix) - 1
                                };
                                let bits = (source.words()[offset / 64] >> (offset % 64)) & mask;
                                i64::from((bits & positive[0]).count_ones())
                                    - i64::from((bits & negative[0]).count_ones())
                            };
                            dst[(g * c.output + o) * next + rem] = sum;
                        }
                    }
                }
            } else {
                let previous = prefixes.last().unwrap();
                let max = previous.max_abs();
                let bound = u128::from(max) * (c.input as u128) * (c.radix as u128);
                if bound > i64::MAX as u128 {
                    return Err("integer projection exceeds i64 safe accumulation bound".into());
                }
                // Reuse one group-sized transpose workspace and pack
                // all coefficient rows once per group. Four-row i16 dots reuse
                // each source load across independent output accumulators.
                match &previous.values {
                    Values::I8(values) => middle_layer_narrow(
                        c,
                        values,
                        remaining,
                        next,
                        live_next,
                        &mut dst,
                        crate::simd_integer::dot_i8,
                        None,
                    ),
                    Values::I16(values) => middle_layer_narrow(
                        c,
                        values,
                        remaining,
                        next,
                        live_next,
                        &mut dst,
                        crate::simd_integer::dot_i16,
                        Some(crate::simd_integer::dot_i16_rows4),
                    ),
                    Values::I32(values) => middle_layer_narrow(
                        c,
                        values,
                        remaining,
                        next,
                        live_next,
                        &mut dst,
                        crate::simd_integer::dot_i32,
                        None,
                    ),
                    Values::I64(values) => {
                        // The checked ternary absolute-sum bound above covers
                        // this fallback when inputs cannot be narrowed safely.
                        for g in 0..c.groups {
                            for o in 0..c.output {
                                for rem in 0..live_next {
                                    let mut sum = 0i64;
                                    for i in 0..c.input {
                                        for a in 0..c.radix {
                                            sum += i64::from(c.at(g, o, i, a))
                                                * values[(g * c.input + i) * remaining
                                                    + rem * c.radix
                                                    + a];
                                        }
                                    }
                                    dst[(g * c.output + o) * next + rem] = sum;
                                }
                            }
                        }
                    }
                }
            }
            {
                prefixes.push(Prefix::from_integers(dst));
            }
            remaining = next;
            live_cols = live_next;
        }
        Ok(Forward {
            outputs: prefixes.last().unwrap().to_fields(),
            prefixes,
        })
    }
}

type FourRowDot<T> = fn([&[i8]; 4], &[T]) -> [i64; 4];

// A single narrowed source workspace is reused across groups. Source slices
// stay contiguous along addresses; destination slices match coefficient rows.
#[allow(clippy::too_many_arguments)]
fn middle_layer_narrow<T: Copy + Default + Send + Sync>(
    c: &PackedCore,
    previous: &[T],
    remaining: usize,
    next: usize,
    live_next: usize,
    dst: &mut [i64],
    dot: fn(&[i8], &[T]) -> i64,
    dot4: Option<FourRowDot<T>>,
) {
    if live_next == 0 {
        return;
    }
    let span = c.output * next;
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        dst.par_chunks_mut(span).enumerate().for_each(|(g, out)| {
            middle_layer_group(c, previous, remaining, next, live_next, g, out, dot, dot4);
        });
    }
    #[cfg(not(feature = "parallel"))]
    for (g, out) in dst.chunks_mut(span).enumerate() {
        middle_layer_group(c, previous, remaining, next, live_next, g, out, dot, dot4);
    }
}

// One group of a middle layer; `dst` is that group's rows only. Columns at or
// above `live_next` are known to be identically zero from the zero-above source
// invariant and are skipped without packing or multiplying.
#[allow(clippy::too_many_arguments)]
fn middle_layer_group<T: Copy + Default + Send + Sync>(
    c: &PackedCore,
    previous: &[T],
    remaining: usize,
    next: usize,
    live_next: usize,
    g: usize,
    dst: &mut [i64],
    dot: fn(&[i8], &[T]) -> i64,
    dot4: Option<FourRowDot<T>>,
) {
    let width = c.input * c.radix;
    let mut packed = vec![T::default(); live_next * width];
    let mut coeff = vec![0i8; c.output * width];
    {
        #[cfg(feature = "parallel")]
        if live_next * width >= (1 << 15) {
            use rayon::prelude::*;
            packed
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(rem, dst_row)| {
                    for i in 0..c.input {
                        let base = (g * c.input + i) * remaining + rem * c.radix;
                        dst_row[i * c.radix..(i + 1) * c.radix]
                            .copy_from_slice(&previous[base..base + c.radix]);
                    }
                });
        } else {
            for i in 0..c.input {
                let source =
                    &previous[(g * c.input + i) * remaining..(g * c.input + i + 1) * remaining];
                for (rem, input) in source.chunks_exact(c.radix).take(live_next).enumerate() {
                    let start = rem * width + i * c.radix;
                    packed[start..start + c.radix].copy_from_slice(input);
                }
            }
        }
        #[cfg(not(feature = "parallel"))]
        for i in 0..c.input {
            let source =
                &previous[(g * c.input + i) * remaining..(g * c.input + i + 1) * remaining];
            for (rem, input) in source.chunks_exact(c.radix).take(live_next).enumerate() {
                let start = rem * width + i * c.radix;
                packed[start..start + c.radix].copy_from_slice(input);
            }
        }
        for o in 0..c.output {
            for i in 0..c.input {
                for a in 0..c.radix {
                    coeff[o * width + i * c.radix + a] = c.at(g, o, i, a);
                }
            }
        }
    }
    // The rows from `4 * quad` on: a whole quad through the four-row dot when
    // there is one, any other row through the single dot.
    let quad_rows = |(quad, out): (usize, &mut [i64])| {
        let o = 4 * quad;
        match dot4 {
            Some(dot4) if out.len() == 4 * next => {
                let rows: [&[i8]; 4] =
                    std::array::from_fn(|r| &coeff[(o + r) * width..(o + r + 1) * width]);
                for (rem, input) in packed.chunks_exact(width).enumerate() {
                    let sums = dot4(rows, input);
                    for (r, sum) in sums.into_iter().enumerate() {
                        out[r * next + rem] = sum;
                    }
                }
            }
            _ => {
                for (r, out) in out.chunks_mut(next).enumerate() {
                    let row = &coeff[(o + r) * width..(o + r + 1) * width];
                    for (rem, input) in packed.chunks_exact(width).enumerate() {
                        out[rem] = dot(row, input);
                    }
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        dst.par_chunks_mut(4 * next).enumerate().for_each(quad_rows);
    }
    #[cfg(not(feature = "parallel"))]
    dst.chunks_mut(4 * next).enumerate().for_each(quad_rows);
}

/// The bit planes of the first core that the streamed first layer reads: for
/// each row, padded to whole tiles of rows, the addresses with a nonzero
/// coefficient, those with a negative one, and the number of the latter.
struct StreamedPlanes {
    active: Vec<u64>,
    negative: Vec<u64>,
    negative_counts: Vec<u64>,
}

/// The planes for tiles of `tile_rows` rows and the resolved `kernel`. They
/// depend on the core, the tile and the kernel alone, so one copy serves every
/// run of source blocks of a projection.
fn streamed_planes(c: &PackedCore, tile_rows: usize, kernel: FirstLayerKernel) -> StreamedPlanes {
    let padded_rows = (c.groups * c.output).div_ceil(tile_rows) * tile_rows;
    let (mut active, negative, negative_counts) =
        crate::packed_plane::pack(&c.selectors, c.radix, c.groups, c.output, padded_rows);
    if kernel == FirstLayerKernel::Sha3 {
        // BCAX(N, X, !A) = N XOR (X AND A). Complement even padding:
        // inactive padding remains zero after the BCAX expression.
        for word in &mut active {
            *word = !*word;
        }
    }
    StreamedPlanes {
        active,
        negative,
        negative_counts,
    }
}

fn first_layer_streamed<const R: usize, const S: usize>(
    c: &PackedCore,
    source: &[u64],
    next: usize,
    dst: &mut [i64],
    kernel: FirstLayerKernel,
    source_block_bytes: usize,
    planes: &StreamedPlanes,
) {
    // Dispatch outside all tile loops, then specialize the traversal so that
    // even the baseline path has no indirect call or ISA branch in its hot loop.
    match kernel {
        FirstLayerKernel::Baseline => {
            first_layer_streamed_impl::<R, S, 0>(c, source, next, dst, source_block_bytes, planes);
        }
        FirstLayerKernel::Sha3 => {
            first_layer_streamed_impl::<R, S, 1>(c, source, next, dst, source_block_bytes, planes);
        }
        FirstLayerKernel::Avx2 => {
            first_layer_streamed_impl::<R, S, 2>(c, source, next, dst, source_block_bytes, planes);
        }
        FirstLayerKernel::Avx512 => {
            first_layer_streamed_impl::<R, S, 3>(c, source, next, dst, source_block_bytes, planes);
        }
        FirstLayerKernel::Avx512Vl => {
            first_layer_streamed_impl::<R, S, 4>(c, source, next, dst, source_block_bytes, planes);
        }
        FirstLayerKernel::Auto => unreachable!("kernel was resolved before traversal"),
    }
}

// K=0 baseline, K=1 SHA3, K=2 AVX2, K=3 AVX512, K=4 AVX512VL. Dispatch is
// reachable only after runtime feature detection in forward_impl. `planes`
// are those of `streamed_planes` for tiles of `R` rows and the kernel of `K`.
fn first_layer_streamed_impl<const R: usize, const S: usize, const K: usize>(
    c: &PackedCore,
    source: &[u64],
    next: usize,
    dst: &mut [i64],
    source_block_bytes: usize,
    planes: &StreamedPlanes,
) {
    let rows = c.groups * c.output;
    let words = c.radix.div_ceil(64);
    let padded_rows = rows.div_ceil(R) * R;
    let (active, negative) = (planes.active.as_slice(), planes.negative.as_slice());
    let negative_counts = planes.negative_counts.as_slice();
    assert_eq!(active.len(), padded_rows * words);
    assert_eq!(negative.len(), padded_rows * words);
    assert_eq!(negative_counts.len(), padded_rows);
    let source_block = if source_block_bytes == 0 {
        next
    } else {
        let sources = source_block_bytes / c.radix.div_ceil(8);
        (sources / S).max(1).saturating_mul(S).min(next)
    };
    for block_start in (0..next).step_by(source_block) {
        let block_end = block_start.saturating_add(source_block).min(next);
        for start in (0..rows).step_by(R) {
            let ap: [&[u64]; R] =
                std::array::from_fn(|r| &active[(start + r) * words..(start + r + 1) * words]);
            let np: [&[u64]; R] =
                std::array::from_fn(|r| &negative[(start + r) * words..(start + r + 1) * words]);
            let nc: [u64; R] = std::array::from_fn(|r| negative_counts[start + r]);
            for rem in (block_start..block_end).step_by(S) {
                let sums = if c.radix >= 64 {
                    // Missing tail blocks reuse any valid input; their outputs are
                    // ignored. This avoids allocating a whole zero source block.
                    let sources: [&[u64]; S] = std::array::from_fn(|s| {
                        let index = (rem + s).min(next - 1);
                        &source[index * words..(index + 1) * words]
                    });
                    // SAFETY: kernel resolution established runtime ISA support.
                    unsafe { first_layer_grid::<R, S, K>(&sources, &ap, &np, &nc) }
                } else {
                    let bits: [u64; S] = std::array::from_fn(|s| {
                        let offset = (rem + s).min(next - 1) * c.radix;
                        (source[offset / 64] >> (offset % 64)) & ((1u64 << c.radix) - 1)
                    });
                    let sources: [&[u64]; S] =
                        std::array::from_fn(|s| std::slice::from_ref(&bits[s]));
                    // SAFETY: kernel resolution established runtime ISA support.
                    unsafe { first_layer_grid::<R, S, K>(&sources, &ap, &np, &nc) }
                };
                for (r, row) in sums.iter().enumerate().take((rows - start).min(R)) {
                    for (s, &value) in row.iter().enumerate().take((next - rem).min(S)) {
                        dst[(start + r) * next + rem + s] = value;
                    }
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn first_layer_grid<const R: usize, const S: usize, const K: usize>(
    sources: &[&[u64]; S],
    active: &[&[u64]; R],
    negative: &[&[u64]; R],
    counts: &[u64; R],
) -> [[i64; S]; R] {
    // SAFETY: private caller is selected after feature detection. K is a compile-
    // time constant, so the match introduces no per-tile dispatch operation.
    unsafe {
        match K {
            0 => crate::simd_projection::centered_popcount_grid(sources, active, negative, counts),
            1 => crate::simd_projection::centered_popcount_grid_sha3(
                sources, active, negative, counts,
            ),
            2 => crate::simd_projection::centered_popcount_grid_avx2(
                sources, active, negative, counts,
            ),
            3 => crate::simd_projection::centered_popcount_grid_avx512(
                sources, active, negative, counts,
            ),
            4 => crate::simd_projection::centered_popcount_grid_avx512vl(
                sources, active, negative, counts,
            ),
            _ => unreachable!("unknown kernel specialization"),
        }
    }
}

fn first_layer_tiled<const R: usize>(
    c: &PackedCore,
    source: &PackedBits,
    next: usize,
    dst: &mut [i64],
) {
    let rows = c.groups * c.output;
    let words = c.radix.div_ceil(64);
    let padded_rows = rows.div_ceil(R) * R;
    let mut positive = vec![0u64; padded_rows * words];
    let mut negative = vec![0u64; padded_rows * words];
    {
        for row in 0..rows {
            let g = row / c.output;
            let o = row % c.output;
            for a in 0..c.radix {
                match c.at(g, o, 0, a) {
                    1 => positive[row * words + a / 64] |= 1 << (a % 64),
                    -1 => negative[row * words + a / 64] |= 1 << (a % 64),
                    _ => {}
                }
            }
        }
    }
    for start in (0..rows).step_by(R) {
        let pp: [&[u64]; R] =
            std::array::from_fn(|r| &positive[(start + r) * words..(start + r + 1) * words]);
        let nn: [&[u64]; R] =
            std::array::from_fn(|r| &negative[(start + r) * words..(start + r + 1) * words]);
        for rem in 0..next {
            let sums = if c.radix >= 64 {
                crate::simd_projection::ternary_popcount_rows(
                    &source.words()[rem * words..(rem + 1) * words],
                    &pp,
                    &nn,
                )
            } else {
                let offset = rem * c.radix;
                let bits = (source.words()[offset / 64] >> (offset % 64)) & ((1u64 << c.radix) - 1);
                crate::simd_projection::ternary_popcount_rows(&[bits], &pp, &nn)
            };
            for (r, &sum) in sums.iter().enumerate().take((rows - start).min(R)) {
                dst[(start + r) * next + rem] = sum;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn first_layer_any(
    tile_rows: usize,
    source_tile: usize,
    c: &PackedCore,
    words: &[u64],
    next: usize,
    dst: &mut [i64],
    kernel: FirstLayerKernel,
    bytes: usize,
    planes: &StreamedPlanes,
) {
    match (tile_rows, source_tile) {
        (1, 1) => first_layer_streamed::<1, 1>(c, words, next, dst, kernel, bytes, planes),
        (1, 2) => first_layer_streamed::<1, 2>(c, words, next, dst, kernel, bytes, planes),
        (1, 4) => first_layer_streamed::<1, 4>(c, words, next, dst, kernel, bytes, planes),
        (2, 1) => first_layer_streamed::<2, 1>(c, words, next, dst, kernel, bytes, planes),
        (2, 2) => first_layer_streamed::<2, 2>(c, words, next, dst, kernel, bytes, planes),
        (2, 4) => first_layer_streamed::<2, 4>(c, words, next, dst, kernel, bytes, planes),
        (4, 1) => first_layer_streamed::<4, 1>(c, words, next, dst, kernel, bytes, planes),
        (4, 2) => first_layer_streamed::<4, 2>(c, words, next, dst, kernel, bytes, planes),
        (4, 4) => first_layer_streamed::<4, 4>(c, words, next, dst, kernel, bytes, planes),
        _ => unreachable!(),
    }
}

/// The first layer over independent runs of source blocks, scattered directly
/// into the narrowest lossless [`Prefix`] without allocating an intermediate
/// full-width `Vec<i64>`. A run whose words are all zero or start at or above
/// `live` is skipped without reading its words.
/// Runs are word aligned, so radices below 64 keep the serial traversal.
#[allow(clippy::too_many_arguments)]
fn first_layer_parallel_prefix(
    tile_rows: usize,
    source_tile: usize,
    c: &PackedCore,
    words: &[u64],
    live: usize,
    next: usize,
    kernel: FirstLayerKernel,
    bytes: usize,
) -> Prefix {
    let rows = c.groups * c.output;
    // One copy of the planes for all the runs: they do not depend on the run.
    let planes = streamed_planes(c, tile_rows, kernel);
    if c.radix < 64 || next < 2 {
        let mut dst = vec![0i64; rows * next];
        first_layer_any(
            tile_rows,
            source_tile,
            c,
            words,
            next,
            &mut dst,
            kernel,
            bytes,
            &planes,
        );
        return Prefix::from_integers(dst);
    }
    let per = c.radix / 64;
    let live_blocks = live.div_ceil(per).min(next);
    let target_run = (next / 256).max(1);
    let block_unit = if bytes == 0 {
        source_tile
    } else {
        let sources = bytes / c.radix.div_ceil(8);
        (sources / source_tile).max(1).saturating_mul(source_tile)
    };
    let run = target_run
        .div_ceil(block_unit)
        .saturating_mul(block_unit)
        .max(1);
    let runs: Vec<usize> = (0..live_blocks).step_by(run).collect();
    let compute = |&start: &usize| {
        let end = (start + run).min(live_blocks);
        let slice = &words[start * per..end * per];
        if slice.iter().all(|&w| w == 0) {
            return None;
        }
        let mut local = vec![0i64; rows * (end - start)];
        first_layer_any(
            tile_rows,
            source_tile,
            c,
            slice,
            end - start,
            &mut local,
            kernel,
            bytes,
            &planes,
        );
        let (rlo, rhi) = local
            .iter()
            .fold((i64::MAX, i64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        Some((start, end, local, rlo, rhi))
    };
    #[cfg(feature = "parallel")]
    let parts: Vec<_> = {
        use rayon::prelude::*;
        runs.par_iter().map(compute).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let parts: Vec<_> = runs.iter().map(compute).collect();

    let mut covered = 0usize;
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    let mut kept = Vec::with_capacity(parts.len());
    for (start, end, local, rlo, rhi) in parts.into_iter().flatten() {
        covered += end - start;
        lo = lo.min(rlo);
        hi = hi.max(rhi);
        kept.push((start, end, local));
    }
    if covered < next {
        lo = lo.min(0);
        hi = hi.max(0);
    }
    if rows * next == 0 {
        lo = 0;
        hi = 0;
    }
    Prefix::from_row_parts(rows, next, lo, hi, &kept)
}
