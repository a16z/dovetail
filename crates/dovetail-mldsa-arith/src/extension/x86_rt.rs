//! The kernels of the tables of elements, chosen when the program runs.
//!
//! Every `x86_64` build of the prover holds this module. The table sums,
//! folds, grouped folds and scaling come from the parent module. The wide
//! round's `init_backward_diffs`, `step_backward_diffs` and `fold_block_wide`
//! come from `native_sumcheck` in `dovetail`. Each operation is implemented at
//! three levels:
//!
//! * `portable`: the build's own instruction set;
//! * `avx2`: explicit AVX2 intrinsics, four 64-bit products per YMM register;
//! * `avx512`: explicit AVX-512F/BW/DQ/VL intrinsics, eight 64-bit products
//!   per ZMM register.
//!
//! All levels compute the exact same residues modulo `q` as the scalar
//! Barrett operations, so they agree word for word. `process` reads the choice
//! once and uses the best level the CPU supports or the one `LEVEL_VARIABLE`
//! names. Verifier-only builds and non-`x86_64` targets omit this module.

use super::{BaseGroupedSumTask, BaseGroupedTask, Ext6, FoldSumTask, FoldTask, Planes, DEGREE};
use crate::quotient_native::PreparedLambda;
use dovetail_mldsa::params::RING_DEGREE;
use std::sync::OnceLock;

pub use super::wide_round::{MODULE_K, WIDE_FOLD};

/// Optional level for tests and same-machine comparisons. See [`process`].
pub const LEVEL_VARIABLE: &str = "DOVETAIL_MLDSA_NATIVE_KERNELS";

/// A set of kernels, in increasing order of what it asks of the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// No CPU feature beyond the build's own.
    Portable,
    /// AVX2.
    Avx2,
    /// AVX-512F, AVX-512BW, AVX-512DQ and AVX-512VL.
    Avx512,
}

impl Level {
    /// Every level, the least demanding first.
    pub const ALL: [Self; 3] = [Self::Portable, Self::Avx2, Self::Avx512];

    /// The value of [`LEVEL_VARIABLE`] that names the level.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }

    /// The CPU features the level's kernels are compiled for.
    #[must_use]
    pub const fn features(self) -> &'static str {
        match self {
            Self::Portable => "none",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512f, avx512bw, avx512dq, avx512vl",
        }
    }

    /// Whether this CPU, under this operating system, has every feature of
    /// the level.
    #[must_use]
    pub fn supported(self) -> bool {
        match self {
            Self::Portable => true,
            Self::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
            Self::Avx512 => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512dq")
                    && std::arch::is_x86_feature_detected!("avx512vl")
            }
        }
    }
}

/// A level whose features this CPU was seen to have. The only way to one is
/// [`Checked::new`], so holding a value is the proof that the level's
/// kernels may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checked(Level);

impl Checked {
    /// The level, when [`Level::supported`] admits it on this CPU.
    #[must_use]
    pub fn new(level: Level) -> Option<Self> {
        level.supported().then_some(Self(level))
    }

    /// The level that was checked.
    #[must_use]
    pub const fn level(self) -> Level {
        self.0
    }
}

/// The level a process runs: the one `forced` names when it is given, else
/// the most demanding one that `supported` admits.
///
/// # Errors
/// A forced value that names no level, or names one that `supported` does
/// not admit.
pub fn select(forced: Option<&str>, supported: impl Fn(Level) -> bool) -> Result<Level, String> {
    let Some(name) = forced else {
        return Ok(Level::ALL
            .into_iter()
            .rev()
            .find(|&level| supported(level))
            .unwrap_or(Level::Portable));
    };
    let Some(level) = Level::ALL.into_iter().find(|level| level.name() == name) else {
        return Err(format!(
            "{LEVEL_VARIABLE}={name}: not one of portable, avx2, avx512"
        ));
    };
    if supported(level) {
        Ok(level)
    } else {
        Err(format!(
            "{LEVEL_VARIABLE}={name}: this CPU lacks a feature the level needs ({})",
            level.features()
        ))
    }
}

fn level_for(forced: Option<&str>, strict: bool) -> Level {
    crate::kernel_level(
        LEVEL_VARIABLE,
        forced,
        strict,
        |name| select(name, Level::supported),
        Level::Portable,
    )
}

/// The process caches the detected level unless a supported override is set.
///
/// # Panics
/// In unit tests only, an invalid or unsupported override panics.
#[must_use]
pub fn process() -> Checked {
    static LEVEL: OnceLock<Checked> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = level_for(None, cfg!(test));
        Checked::new(level).expect("the selection admits only a level the CPU supports")
    })
}

/// Kernels at a checked level, including the parent's table operations
/// and the aggregate's three wide-round functions.
pub mod at {
    use super::{
        avx2, avx512, portable, BaseGroupedSumTask, BaseGroupedTask, Checked, Ext6, FoldSumTask,
        FoldTask, Level, Planes, DEGREE,
    };
    use super::{PreparedLambda, MODULE_K, RING_DEGREE, WIDE_FOLD};

    /// The two sums of a round over the pairs `start..end`.
    #[must_use]
    pub fn pair_sums(
        checked: Checked,
        weights: &Planes,
        values: &Planes,
        start: usize,
        end: usize,
    ) -> [Ext6; 2] {
        match checked.0 {
            Level::Portable => portable::pair_sums(weights, values, start, end),
            // SAFETY: a `Checked` holds a level only after `Level::supported` saw every
            // feature of its kernels on this CPU.
            Level::Avx2 => unsafe { avx2::pair_sums(weights, values, start, end) },
            // SAFETY: as for the level above.
            Level::Avx512 => unsafe { avx512::pair_sums(weights, values, start, end) },
        }
    }

    /// The sum of the products of the cells of two tables.
    #[must_use]
    pub fn inner_product(checked: Checked, weights: &Planes, values: &Planes) -> Ext6 {
        match checked.0 {
            Level::Portable => portable::inner_product(weights, values),
            // SAFETY: a `Checked` holds a level only after `Level::supported` saw every
            // feature of its kernels on this CPU.
            Level::Avx2 => unsafe { avx2::inner_product(weights, values) },
            // SAFETY: as for the level above.
            Level::Avx512 => unsafe { avx512::inner_product(weights, values) },
        }
    }

    /// The products of the cells of six planes by one element.
    ///
    /// # Panics
    /// If the planes of `src` and `dst` do not all have one length.
    pub fn scale_plane_slices(
        checked: Checked,
        src: &[&[u32]; DEGREE],
        factor: Ext6,
        dst: &mut [&mut [u32]; DEGREE],
    ) {
        match checked.0 {
            Level::Portable => portable::scale_plane_slices(src, factor, dst),
            // SAFETY: a `Checked` holds a level only after `Level::supported` saw every
            // feature of its kernels on this CPU.
            Level::Avx2 => unsafe { avx2::scale_plane_slices(src, factor, dst) },
            // SAFETY: as for the level above.
            Level::Avx512 => unsafe { avx512::scale_plane_slices(src, factor, dst) },
        }
    }

    /// The fold of the cells of one task.
    pub fn fold_task(checked: Checked, task: FoldTask<'_>) {
        match checked.0 {
            Level::Portable => portable::fold_task(task),
            // SAFETY: a `Checked` holds a level only after `Level::supported` saw every
            // feature of its kernels on this CPU.
            Level::Avx2 => unsafe { avx2::fold_task(task) },
            // SAFETY: as for the level above.
            Level::Avx512 => unsafe { avx512::fold_task(task) },
        }
    }

    /// The fold of the cells of one task with its part of the sums of the
    /// next round.
    #[must_use]
    pub fn fold_sum_task(checked: Checked, task: FoldSumTask<'_>) -> [Ext6; 2] {
        match checked.0 {
            Level::Portable => portable::fold_sum_task(task),
            // SAFETY: a `Checked` holds a level only after `Level::supported` saw every
            // feature of its kernels on this CPU.
            Level::Avx2 => unsafe { avx2::fold_sum_task(task) },
            // SAFETY: as for the level above.
            Level::Avx512 => unsafe { avx512::fold_sum_task(task) },
        }
    }

    /// The grouped fold of the residues of one task.
    pub fn grouped_task<const M: usize>(checked: Checked, task: BaseGroupedTask<'_, M>) {
        match checked.0 {
            Level::Portable => portable::grouped_task(task),
            // SAFETY: a `Checked` holds a level only after `Level::supported` saw every
            // feature of its kernels on this CPU.
            Level::Avx2 => unsafe { avx2::grouped_task(task) },
            // SAFETY: as for the level above.
            Level::Avx512 => unsafe { avx512::grouped_task(task) },
        }
    }

    /// The grouped fold of the residues of one task with its part of the
    /// sums of the next round.
    #[must_use]
    pub fn grouped_sum_task<const M: usize>(
        checked: Checked,
        task: BaseGroupedSumTask<'_, M>,
    ) -> [Ext6; 2] {
        match checked.0 {
            Level::Portable => portable::grouped_sum_task(task),
            // SAFETY: a `Checked` holds a level only after `Level::supported` saw every
            // feature of its kernels on this CPU.
            Level::Avx2 => unsafe { avx2::grouped_sum_task(task) },
            // SAFETY: as for the level above.
            Level::Avx512 => unsafe { avx512::grouped_sum_task(task) },
        }
    }

    /// The values `f(0), ..., f(3)` of every slot of `d`, in place, as the
    /// backward differences at the last point: `d[3 - k]` becomes the
    /// difference of order `k`.
    pub fn init_backward_diffs(checked: Checked, d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
        match checked.0 {
            Level::Portable => portable::init_backward_diffs(d),
            // SAFETY: a `Checked` holds a level only after `Level::supported` saw every
            // feature of its kernels on this CPU.
            Level::Avx2 => unsafe { avx2::init_backward_diffs(d) },
            // SAFETY: as for the level above.
            Level::Avx512 => unsafe { avx512::init_backward_diffs(d) },
        }
    }

    /// One step of the table of backward differences `d`: `d[3]` becomes
    /// the value at the next point.
    pub fn step_backward_diffs(checked: Checked, d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
        match checked.0 {
            Level::Portable => portable::step_backward_diffs(d),
            // SAFETY: a `Checked` holds a level only after `Level::supported` saw every
            // feature of its kernels on this CPU.
            Level::Avx2 => unsafe { avx2::step_backward_diffs(d) },
            // SAFETY: as for the level above.
            Level::Avx512 => unsafe { avx512::step_backward_diffs(d) },
        }
    }

    /// The fold of the four polynomials of four records by the planes of
    /// `lam_fold`, one reduction a slot and plane, negated when `negate`
    /// holds, then the product by `eq_scale` into `dst`. Every word of
    /// `polys` is below `2^24`.
    ///
    /// # Panics
    /// If a plane of `dst` does not hold 256 words.
    pub fn fold_block_wide(
        checked: Checked,
        polys: &[[[u32; RING_DEGREE]; MODULE_K]; WIDE_FOLD],
        lam_fold: &[PreparedLambda; WIDE_FOLD],
        eq_scale: Ext6,
        negate: bool,
        dst: &mut [&mut [u32]; DEGREE],
    ) {
        match checked.0 {
            Level::Portable => portable::fold_block_wide(polys, lam_fold, eq_scale, negate, dst),
            // SAFETY: a `Checked` holds a level only after `Level::supported` saw every
            // feature of its kernels on this CPU.
            Level::Avx2 => unsafe { avx2::fold_block_wide(polys, lam_fold, eq_scale, negate, dst) },
            // SAFETY: as for the level above.
            Level::Avx512 => unsafe {
                avx512::fold_block_wide(polys, lam_fold, eq_scale, negate, dst);
            },
        }
    }
}

/// The backward differences of the wide round at the last point, in place,
/// at the level of the process.
pub fn init_backward_diffs(d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
    at::init_backward_diffs(process(), d);
}

/// One step of the backward differences of the wide round, at the level of
/// the process.
pub fn step_backward_diffs(d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
    at::step_backward_diffs(process(), d);
}

/// The fold of one block of the wide round, at the level of the process.
///
/// # Panics
/// If a plane of `dst` does not hold 256 words.
pub fn fold_block_wide(
    polys: &[[[u32; RING_DEGREE]; MODULE_K]; WIDE_FOLD],
    lam_fold: &[PreparedLambda; WIDE_FOLD],
    eq_scale: Ext6,
    negate: bool,
    dst: &mut [&mut [u32]; DEGREE],
) {
    at::fold_block_wide(process(), polys, lam_fold, eq_scale, negate, dst);
}

/// The parent's two sums of a round, at the level of the process.
#[cfg(not(test))]
#[must_use]
pub fn pair_sums(weights: &Planes, values: &Planes, start: usize, end: usize) -> [Ext6; 2] {
    at::pair_sums(process(), weights, values, start, end)
}

/// The parent's sum of products of two tables, at the level of the process.
#[cfg(not(test))]
#[must_use]
pub fn inner_product(weights: &Planes, values: &Planes) -> Ext6 {
    at::inner_product(process(), weights, values)
}

/// The parent's product of six planes by one element, at the level of the
/// process. The words of `src` are below `q`.
///
/// # Panics
/// If the planes of `src` and `dst` do not all have one length.
#[cfg(not(test))]
pub fn scale_plane_slices(src: &[&[u32]; DEGREE], factor: Ext6, dst: &mut [&mut [u32]; DEGREE]) {
    at::scale_plane_slices(process(), src, factor, dst);
}

#[cfg(not(test))]
impl FoldTask<'_> {
    /// Fold the cells of the task, at the level of the process.
    pub fn run(self) {
        at::fold_task(process(), self);
    }
}

#[cfg(not(test))]
impl FoldSumTask<'_> {
    /// Fold the cells of the task and return their part of the two sums of
    /// the next round, at the level of the process.
    #[must_use]
    pub fn run(self) -> [Ext6; 2] {
        at::fold_sum_task(process(), self)
    }
}

#[cfg(not(test))]
impl<const M: usize> BaseGroupedTask<'_, M> {
    /// Fold `M` contiguous records of residues a block, at the level of the
    /// process.
    pub fn run(self) {
        at::grouped_task(process(), self);
    }
}

#[cfg(not(test))]
impl<const M: usize> BaseGroupedSumTask<'_, M> {
    /// Fold both halves of a grouped run of blocks and return their part of
    /// the two sums of the next round, at the level of the process.
    #[must_use]
    pub fn run(self) -> [Ext6; 2] {
        at::grouped_sum_task(process(), self)
    }
}

/// The table and wide-round kernels compiled for one level. [`at`] calls
/// the selected level's functions only after a check of its CPU features.
macro_rules! level_kernels {
    ($module:ident $(, $features:literal)?) => {
        pub(super) mod $module {
            use super::super::{
                head, multiplication_matrix, reduce55, BaseGroupedSumTask, BaseGroupedTask, Ext6,
                FoldPairs, FoldSumTask, FoldTask, FoldedValues, Lazy, PlaneChunk, Planes, BLOCK,
                DEGREE, PRODUCT, Q,
            };
            use super::super::{add_residues, sub_residues};
            use super::{PreparedLambda, MODULE_K, RING_DEGREE, WIDE_FOLD};

            #[inline]
            $(#[target_feature(enable = $features)])?
            fn dot_slice(x: &[u32], y: &[u32]) -> u64 {
                let mut sum = 0_u64;
                for (&a, &b) in x.iter().zip(y) {
                    sum += u64::from(a) * u64::from(b);
                }
                sum
            }

            #[inline]
            $(#[target_feature(enable = $features)])?
            fn add_products(left: [&[u32]; DEGREE], right: [&[u32]; DEGREE], sums: &mut [u64; PRODUCT]) {
                let count = left[0].len();
                debug_assert!(count <= BLOCK);
                debug_assert!(left.iter().all(|s| s.len() == count));
                debug_assert!(right.iter().all(|s| s.len() >= count));
                let mut p0 = [0_u64; 5];
                let mut p1 = [0_u64; 5];
                let mut p2 = [0_u64; 5];
                let mut l_sum = [[0_u32; BLOCK]; 3];
                let mut r_sum = [[0_u32; BLOCK]; 3];
                for i in 0..3 {
                    let (la, lb) = (left[i], left[i + 3]);
                    let (ra, rb) = (right[i], right[i + 3]);
                    let ls = &mut l_sum[i][..count];
                    let rs = &mut r_sum[i][..count];
                    for c in 0..count {
                        ls[c] = la[c] + lb[c];
                        rs[c] = ra[c] + rb[c];
                    }
                }
                for i in 0..3 {
                    for j in 0..3 {
                        p0[i + j] += dot_slice(left[i], right[j]);
                        p1[i + j] += dot_slice(left[i + 3], right[j + 3]);
                        p2[i + j] += dot_slice(&l_sum[i][..count], &r_sum[j][..count]);
                    }
                }
                for k in 0..5 {
                    sums[k] += p0[k];
                    sums[k + 3] += p2[k] - p0[k] - p1[k];
                    sums[k + 6] += p1[k];
                }
            }

            #[inline]
            $(#[target_feature(enable = $features)])?
            fn difference(high: &[u32], low: &[u32], out: &mut [u32; BLOCK]) {
                for ((out, &high), &low) in out.iter_mut().zip(high).zip(low) {
                    *out = high + Q - low;
                }
            }

            #[inline]
            $(#[target_feature(enable = $features)])?
            fn fold_cells(
                pairs: &mut FoldPairs<'_>,
                matrix: &[[u64; DEGREE]; DEGREE],
                start: usize,
                end: usize,
                differences: &mut [[u32; BLOCK]; DEGREE],
            ) {
                let count = end - start;
                for (block, pair) in differences.iter_mut().zip(pairs.iter()) {
                    difference(&pair.1[start..end], &pair.0[start..end], block);
                }
                let (d0, d1, d2, d3, d4, d5) = (
                    &differences[0][..count],
                    &differences[1][..count],
                    &differences[2][..count],
                    &differences[3][..count],
                    &differences[4][..count],
                    &differences[5][..count],
                );
                for (pair, row) in pairs.iter_mut().zip(matrix) {
                    let (r0, r1, r2, r3, r4, r5) = (row[0], row[1], row[2], row[3], row[4], row[5]);
                    let low = &mut pair.0[start..end];
                    for cell in 0..count {
                        let value = u64::from(low[cell])
                            + r0 * u64::from(d0[cell])
                            + r1 * u64::from(d1[cell])
                            + r2 * u64::from(d2[cell])
                            + r3 * u64::from(d3[cell])
                            + r4 * u64::from(d4[cell])
                            + r5 * u64::from(d5[cell]);
                        low[cell] = reduce55(value);
                    }
                }
            }

            #[inline]
            $(#[target_feature(enable = $features)])?
            fn fold_base_cells(
                low: &[u32],
                high: &[u32],
                out: &mut PlaneChunk<'_>,
                challenge: Ext6,
                start: usize,
                end: usize,
            ) {
                let (low, high) = (&low[start..end], &high[start..end]);
                for (coordinate, (plane, factor)) in out.iter_mut().zip(challenge.0).enumerate() {
                    let factor = u64::from(factor);
                    for ((word, &low), &high) in plane[start..end].iter_mut().zip(low).zip(high) {
                        let step = u64::from(high + Q - low);
                        let constant = if coordinate == 0 { u64::from(low) } else { 0 };
                        *word = reduce55(constant + factor * step);
                    }
                }
            }

            #[must_use]
            $(#[target_feature(enable = $features)])?
            pub(in crate::extension) fn pair_sums(weights: &Planes, values: &Planes, start: usize, end: usize) -> [Ext6; 2] {
                assert_eq!(weights.len, values.len, "tables of one product");
                let half = weights.len / 2;
                assert!(start <= end && end <= half, "pairs of the top variable");
                let (mut constant, mut leading) = (Lazy::new(), Lazy::new());
                let mut weight_steps = [[0_u32; BLOCK]; DEGREE];
                let mut value_steps = [[0_u32; BLOCK]; DEGREE];
                let mut at = start;
                while at < end {
                    let count = BLOCK.min(end - at);
                    let (w0, w1) = (
                        weights.range(at, at + count),
                        weights.range(half + at, half + at + count),
                    );
                    let (f0, f1) = (
                        values.range(at, at + count),
                        values.range(half + at, half + at + count),
                    );
                    let mut sums = [0_u64; PRODUCT];
                    add_products(w0, f0, &mut sums);
                    constant.absorb(&sums);
                    for k in 0..DEGREE {
                        difference(w1[k], w0[k], &mut weight_steps[k]);
                        difference(f1[k], f0[k], &mut value_steps[k]);
                    }
                    let mut sums = [0_u64; PRODUCT];
                    add_products(
                        head(&weight_steps, count),
                        head(&value_steps, count),
                        &mut sums,
                    );
                    leading.absorb(&sums);
                    at += count;
                }
                [constant.finish(), leading.finish()]
            }

            #[must_use]
            $(#[target_feature(enable = $features)])?
            pub(in crate::extension) fn inner_product(weights: &Planes, values: &Planes) -> Ext6 {
                assert_eq!(weights.len, values.len, "tables of one product");
                let mut total = Lazy::new();
                let mut at = 0;
                while at < weights.len {
                    let count = BLOCK.min(weights.len - at);
                    let mut sums = [0_u64; PRODUCT];
                    add_products(
                        weights.range(at, at + count),
                        values.range(at, at + count),
                        &mut sums,
                    );
                    total.absorb(&sums);
                    at += count;
                }
                total.finish()
            }

            $(#[target_feature(enable = $features)])?
            pub(in crate::extension) fn scale_plane_slices(src: &[&[u32]; DEGREE], factor: Ext6, dst: &mut [&mut [u32]; DEGREE]) {
                let len = src[0].len();
                assert!(
                    src.iter().all(|s| s.len() == len) && dst.iter().all(|d| d.len() == len),
                    "planes of one length"
                );
                let matrix = multiplication_matrix(factor);
                let (s0, s1, s2, s3, s4, s5) = (src[0], src[1], src[2], src[3], src[4], src[5]);
                for (out, row) in dst.iter_mut().zip(&matrix) {
                    let (r0, r1, r2, r3, r4, r5) = (row[0], row[1], row[2], row[3], row[4], row[5]);
                    for i in 0..len {
                        let acc = r0 * u64::from(s0[i])
                            + r1 * u64::from(s1[i])
                            + r2 * u64::from(s2[i])
                            + r3 * u64::from(s3[i])
                            + r4 * u64::from(s4[i])
                            + r5 * u64::from(s5[i]);
                        out[i] = reduce55(acc);
                    }
                }
            }

            $(#[target_feature(enable = $features)])?
            pub(in crate::extension) fn fold_task(task: FoldTask<'_>) {
                let FoldTask { mut pairs, matrix } = task;
                let cells = pairs[0].0.len();
                let mut differences = [[0_u32; BLOCK]; DEGREE];
                let mut start = 0;
                while start < cells {
                    let end = start + BLOCK.min(cells - start);
                    fold_cells(&mut pairs, &matrix, start, end, &mut differences);
                    start = end;
                }
            }

            #[must_use]
            $(#[target_feature(enable = $features)])?
            pub(in crate::extension) fn fold_sum_task(task: FoldSumTask<'_>) -> [Ext6; 2] {
                let FoldSumTask {
                    mut weights,
                    mut values,
                    matrix,
                } = task;
                let cells = weights[0][0].0.len();
                let (mut constant, mut leading) = (Lazy::new(), Lazy::new());
                let mut weight_steps = [[0_u32; BLOCK]; DEGREE];
                let mut value_steps = [[0_u32; BLOCK]; DEGREE];
                let mut start = 0;
                while start < cells {
                    let count = BLOCK.min(cells - start);
                    let end = start + count;
                    for pairs in &mut weights {
                        fold_cells(pairs, &matrix, start, end, &mut weight_steps);
                    }
                    match &mut values {
                        FoldedValues::Bound(quarters) => {
                            for pairs in quarters.iter_mut() {
                                fold_cells(pairs, &matrix, start, end, &mut value_steps);
                            }
                        }
                        FoldedValues::Base {
                            low,
                            high,
                            out,
                            challenge,
                        } => {
                            for ((low, high), out) in low.iter().zip(high.iter()).zip(out.iter_mut()) {
                                fold_base_cells(low, high, out, *challenge, start, end);
                            }
                        }
                    }
                    let w0: [&[u32]; DEGREE] = core::array::from_fn(|k| &weights[0][k].0[start..end]);
                    let w1: [&[u32]; DEGREE] = core::array::from_fn(|k| &weights[1][k].0[start..end]);
                    let (f0, f1): ([&[u32]; DEGREE], [&[u32]; DEGREE]) = match &values {
                        FoldedValues::Bound(quarters) => (
                            core::array::from_fn(|k| &quarters[0][k].0[start..end]),
                            core::array::from_fn(|k| &quarters[1][k].0[start..end]),
                        ),
                        FoldedValues::Base { out, .. } => (
                            core::array::from_fn(|k| &out[0][k][start..end]),
                            core::array::from_fn(|k| &out[1][k][start..end]),
                        ),
                    };
                    let mut sums = [0_u64; PRODUCT];
                    add_products(w0, f0, &mut sums);
                    constant.absorb(&sums);
                    for k in 0..DEGREE {
                        difference(w1[k], w0[k], &mut weight_steps[k]);
                        difference(f1[k], f0[k], &mut value_steps[k]);
                    }
                    let mut sums = [0_u64; PRODUCT];
                    add_products(
                        head(&weight_steps, count),
                        head(&value_steps, count),
                        &mut sums,
                    );
                    leading.absorb(&sums);
                    start = end;
                }
                [constant.finish(), leading.finish()]
            }

            $(#[target_feature(enable = $features)])?
            pub(in crate::extension) fn grouped_task<const M: usize>(task: BaseGroupedTask<'_, M>) {
                let BaseGroupedTask {
                    src,
                    mut out,
                    stride,
                    weights,
                } = task;
                let blocks = out[0].len() / stride;
                let block_src = M * stride;
                for (coord, plane) in out.iter_mut().enumerate() {
                    let w: [u64; M] = core::array::from_fn(|m| u64::from(weights[m].0[coord]));
                    for b in 0..blocks {
                        let s_base = b * block_src;
                        let dst = &mut plane[b * stride..(b + 1) * stride];
                        for i in 0..stride {
                            let mut acc = 0_u64;
                            for m in 0..M {
                                acc += w[m] * u64::from(src[s_base + m * stride + i]);
                            }
                            dst[i] = reduce55(acc);
                        }
                    }
                }
            }

            #[must_use]
            #[allow(
                clippy::needless_range_loop,
                reason = "the loop is written over the index"
            )]
            $(#[target_feature(enable = $features)])?
            pub(in crate::extension) fn grouped_sum_task<const M: usize>(task: BaseGroupedSumTask<'_, M>) -> [Ext6; 2] {
                let BaseGroupedSumTask {
                    src_lo,
                    src_hi,
                    out_lo,
                    out_hi,
                    w_lo,
                    w_hi,
                    stride,
                    weights,
                } = task;
                let blocks = out_lo[0].len() / stride;
                let block_src = M * stride;
                let w_coords: [[u64; M]; DEGREE] =
                    core::array::from_fn(|coord| core::array::from_fn(|m| u64::from(weights[m].0[coord])));
                let (mut constant, mut leading) = (Lazy::new(), Lazy::new());
                let mut weight_steps = [[0_u32; BLOCK]; DEGREE];
                let mut value_steps = [[0_u32; BLOCK]; DEGREE];

                for b in 0..blocks {
                    let s_base = b * block_src;
                    let o_base = b * stride;
                    let mut offset = 0;
                    while offset < stride {
                        let count = BLOCK.min(stride - offset);
                        let out_start = o_base + offset;
                        let out_end = out_start + count;
                        for coord in 0..DEGREE {
                            let w = &w_coords[coord];
                            let dst_lo = &mut out_lo[coord][out_start..out_end];
                            let dst_hi = &mut out_hi[coord][out_start..out_end];
                            for i in 0..count {
                                let cell = offset + i;
                                let mut lo_acc = 0_u64;
                                let mut hi_acc = 0_u64;
                                for m in 0..M {
                                    let idx = s_base + m * stride + cell;
                                    lo_acc += w[m] * u64::from(src_lo[idx]);
                                    hi_acc += w[m] * u64::from(src_hi[idx]);
                                }
                                let vlo = reduce55(lo_acc);
                                let vhi = reduce55(hi_acc);
                                dst_lo[i] = vlo;
                                dst_hi[i] = vhi;
                                value_steps[coord][i] = vhi + Q - vlo;
                            }
                            difference(
                                &w_hi[coord][out_start..out_end],
                                &w_lo[coord][out_start..out_end],
                                &mut weight_steps[coord],
                            );
                        }
                        let wl: [&[u32]; DEGREE] = core::array::from_fn(|k| &w_lo[k][out_start..out_end]);
                        let fl: [&[u32]; DEGREE] = core::array::from_fn(|k| &out_lo[k][out_start..out_end]);
                        let mut sums = [0_u64; PRODUCT];
                        add_products(wl, fl, &mut sums);
                        constant.absorb(&sums);
                        let mut sums = [0_u64; PRODUCT];
                        add_products(
                            head(&weight_steps, count),
                            head(&value_steps, count),
                            &mut sums,
                        );
                        leading.absorb(&sums);
                        offset += count;
                    }
                }
                [constant.finish(), leading.finish()]
            }

            #[allow(
                clippy::needless_range_loop,
                reason = "the loop is written over the index"
            )]
            $(#[target_feature(enable = $features)])?
            pub(in crate::extension) fn init_backward_diffs(d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
                for k in 1..WIDE_FOLD {
                    for j in 0..(WIDE_FOLD - k) {
                        let (left, right) = d.split_at_mut(j + 1);
                        let dst = &mut left[j];
                        let src = &right[0];
                        for s in 0..RING_DEGREE {
                            dst[s] = sub_residues(src[s], dst[s]);
                        }
                    }
                }
            }

            #[allow(
                clippy::needless_range_loop,
                reason = "the loop is written over the index"
            )]
            $(#[target_feature(enable = $features)])?
            pub(in crate::extension) fn step_backward_diffs(d: &mut [[u32; RING_DEGREE]; WIDE_FOLD]) {
                for j in 1..WIDE_FOLD {
                    let (left, right) = d.split_at_mut(j);
                    let prev = &left[j - 1];
                    let cur = &mut right[0];
                    for s in 0..RING_DEGREE {
                        cur[s] = add_residues(cur[s], prev[s]);
                    }
                }
            }

            #[allow(
                clippy::needless_range_loop,
                reason = "the loop is written over the index"
            )]
            $(#[target_feature(enable = $features)])?
            pub(in crate::extension) fn fold_block_wide(
                polys: &[[[u32; RING_DEGREE]; MODULE_K]; WIDE_FOLD],
                lam_fold: &[PreparedLambda; WIDE_FOLD],
                eq_scale: Ext6,
                negate: bool,
                dst: &mut [&mut [u32]; DEGREE],
            ) {
                let mut raw = [[0_u32; RING_DEGREE]; DEGREE];
                for k in 0..DEGREE {
                    let mut acc = [0_u64; RING_DEGREE];
                    for m in 0..WIDE_FOLD {
                        let (l0, l1, l2, l3) = (
                            lam_fold[m].row_plane(0, k),
                            lam_fold[m].row_plane(1, k),
                            lam_fold[m].row_plane(2, k),
                            lam_fold[m].row_plane(3, k),
                        );
                        let (p0, p1, p2, p3) = (&polys[m][0], &polys[m][1], &polys[m][2], &polys[m][3]);
                        for s in 0..RING_DEGREE {
                            acc[s] += u64::from(l0[s]) * u64::from(p0[s])
                                + u64::from(l1[s]) * u64::from(p1[s])
                                + u64::from(l2[s]) * u64::from(p2[s])
                                + u64::from(l3[s]) * u64::from(p3[s]);
                        }
                    }
                    let out = &mut raw[k];
                    if negate {
                        for s in 0..RING_DEGREE {
                            out[s] = sub_residues(0, reduce55(acc[s]));
                        }
                    } else {
                        for s in 0..RING_DEGREE {
                            out[s] = reduce55(acc[s]);
                        }
                    }
                }
                let raw_refs: [&[u32]; DEGREE] = core::array::from_fn(|k| raw[k].as_slice());
                scale_plane_slices(&raw_refs, eq_scale, dst);
            }
        }
    };
}

level_kernels!(portable);

pub(super) mod avx2;

pub(super) mod avx512;

#[cfg(test)]
mod tests;
