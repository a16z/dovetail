use super::{
    multiplication_matrix, reduce55, BaseFoldTask, BaseGroupedSumTask, BaseGroupedTask, Ext6,
    FoldPairs, FoldSumTask, FoldTask, FoldedValues, PlaneChunk, Planes, BLOCK, DEGREE,
};

impl Planes {
    /// A table of `len` zeros.
    #[must_use]
    pub fn zeroed(len: usize) -> Self {
        Self {
            planes: core::array::from_fn(|_| vec![0; len]),
            len,
        }
    }

    /// The table of the elements of the base field with these residues,
    /// each below `q`.
    #[must_use]
    pub fn from_base(residues: &[u32]) -> Self {
        let mut table = Self::zeroed(residues.len());
        table.planes[0].copy_from_slice(residues);
        table
    }

    /// The table of these elements.
    #[must_use]
    pub fn from_elements(elements: &[Ext6]) -> Self {
        let mut table = Self::zeroed(elements.len());
        for (index, &element) in elements.iter().enumerate() {
            table.set(index, element);
        }
        table
    }

    /// Number of live cells.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether no cell is live.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The element of one live cell.
    #[must_use]
    pub fn get(&self, index: usize) -> Ext6 {
        assert!(index < self.len, "cell of a table of elements");
        Ext6(core::array::from_fn(|k| self.planes[k][index]))
    }

    /// Write one live cell.
    pub fn set(&mut self, index: usize, value: Ext6) {
        assert!(index < self.len, "cell of a table of elements");
        for (plane, word) in self.planes.iter_mut().zip(value.0) {
            plane[index] = word;
        }
    }

    /// Multiply every live cell by `factor`.
    pub fn scale(&mut self, factor: Ext6) {
        for index in 0..self.len {
            let scaled = self.get(index) * factor;
            self.set(index, scaled);
        }
    }

    pub(super) fn range(&self, start: usize, end: usize) -> [&[u32]; DEGREE] {
        core::array::from_fn(|k| &self.planes[k][start..end])
    }

    /// The live cells in runs of `cells`, the last one shorter when the
    /// length is no multiple: the words of every coordinate of a run, to be
    /// written by one task. Panics if `cells` is zero.
    pub fn chunks_mut(&mut self, cells: usize) -> Vec<PlaneChunk<'_>> {
        let len = self.len;
        let mut planes: Vec<core::slice::ChunksMut<'_, u32>> = self
            .planes
            .iter_mut()
            .map(|plane| plane[..len].chunks_mut(cells))
            .collect();
        (0..len.div_ceil(cells))
            .map(|_| {
                let chunk: PlaneChunk<'_> = core::array::from_fn(|k| {
                    planes[k]
                        .next()
                        .expect("every coordinate has one run per task")
                });
                chunk
            })
            .collect()
    }

    /// Bind the top variable of the table to `challenge`: cell `c` of the
    /// lower half becomes `low_c + challenge (high_c - low_c)` and the
    /// length halves. The cells are handed to `run` as tasks of `cells`
    /// pairs, each of which must be run once, on any thread. Panics if
    /// `cells` is zero.
    pub fn fold_with(
        &mut self,
        challenge: Ext6,
        cells: usize,
        run: impl FnOnce(Vec<FoldTask<'_>>),
    ) {
        let half = self.len / 2;
        let matrix = multiplication_matrix(challenge);
        {
            let mut planes: Vec<_> = self
                .planes
                .iter_mut()
                .map(|plane| {
                    let (low, high) = plane[..2 * half].split_at_mut(half);
                    let high: &[u32] = high;
                    low.chunks_mut(cells).zip(high.chunks(cells))
                })
                .collect();
            let tasks: Vec<FoldTask<'_>> = (0..half.div_ceil(cells))
                .map(|_| {
                    let pairs: [(&mut [u32], &[u32]); DEGREE] = core::array::from_fn(|k| {
                        planes[k]
                            .next()
                            .expect("every coordinate has one run per task")
                    });
                    FoldTask { pairs, matrix }
                })
                .collect();
            run(tasks);
        }
        self.len = half;
    }

    /// Bind the top variable of this table of weights and of the table
    /// `values` to `challenge`, as [`Self::fold_with`] does, and give `run`
    /// the tasks whose results add up to the two sums of the next round,
    /// those that [`super::pair_sums`] has on the folded tables. Both tables are
    /// read once. A task holds `cells` pairs of the next round and must be
    /// run once, on any thread.
    ///
    /// Panics if the tables differ in length, if the length is below four
    /// or no multiple of four, or if `cells` is zero.
    pub fn fold_sum_with<R>(
        &mut self,
        values: &mut Self,
        challenge: Ext6,
        cells: usize,
        run: impl FnOnce(Vec<FoldSumTask<'_>>) -> R,
    ) -> R {
        assert_eq!(self.len, values.len, "tables of one product");
        assert!(
            self.len >= 4 && self.len.is_multiple_of(4),
            "two variables to bind"
        );
        let half = self.len / 2;
        let matrix = multiplication_matrix(challenge);
        let result = {
            let [mut w0, mut w1] = quarter_runs(&mut self.planes, half, cells);
            let [mut f0, mut f1] = quarter_runs(&mut values.planes, half, cells);
            let tasks: Vec<FoldSumTask<'_>> = (0..(half / 2).div_ceil(cells))
                .map(|_| FoldSumTask {
                    weights: [next_pairs(&mut w0), next_pairs(&mut w1)],
                    values: FoldedValues::Bound([next_pairs(&mut f0), next_pairs(&mut f1)]),
                    matrix,
                })
                .collect();
            run(tasks)
        };
        self.len = half;
        values.len = half;
        result
    }

    /// [`Self::fold_sum_with`] for values that are the residues `base`,
    /// each below `q`: the folded values are returned as a new table, as
    /// [`Self::folded_base`] gives them.
    ///
    /// Panics as [`Self::fold_sum_with`] does.
    pub fn fold_sum_base_with<R>(
        &mut self,
        base: &[u32],
        challenge: Ext6,
        cells: usize,
        run: impl FnOnce(Vec<FoldSumTask<'_>>) -> R,
    ) -> (Self, R) {
        assert_eq!(self.len, base.len(), "tables of one product");
        assert!(
            self.len >= 4 && self.len.is_multiple_of(4),
            "two variables to bind"
        );
        let half = self.len / 2;
        let quarter = half / 2;
        let matrix = multiplication_matrix(challenge);
        let mut out = Self::zeroed(half);
        let result = {
            let [mut w0, mut w1] = quarter_runs(&mut self.planes, half, cells);
            let (low, high) = base.split_at(half);
            let (low0, low1) = low.split_at(quarter);
            let (high0, high1) = high.split_at(quarter);
            let mut first = Vec::with_capacity(DEGREE);
            let mut second = Vec::with_capacity(DEGREE);
            for plane in &mut out.planes {
                let (out0, out1) = plane.split_at_mut(quarter);
                first.push(out0.chunks_mut(cells));
                second.push(out1.chunks_mut(cells));
            }
            let tasks: Vec<FoldSumTask<'_>> = low0
                .chunks(cells)
                .zip(high0.chunks(cells))
                .zip(low1.chunks(cells).zip(high1.chunks(cells)))
                .map(|((low0, high0), (low1, high1))| FoldSumTask {
                    weights: [next_pairs(&mut w0), next_pairs(&mut w1)],
                    values: FoldedValues::Base {
                        low: [low0, low1],
                        high: [high0, high1],
                        out: [next_chunk(&mut first), next_chunk(&mut second)],
                        challenge,
                    },
                    matrix,
                })
                .collect();
            run(tasks)
        };
        self.len = half;
        (out, result)
    }

    /// The table of residues `base` with its top variable bound to
    /// `challenge`: cell `c` is `low_c + challenge (high_c - low_c)`, an
    /// element of the extension. The cells are handed to `run` as tasks of
    /// `cells` pairs, each of which must be run once, on any thread.
    /// Panics if `cells` is zero.
    #[must_use]
    pub fn folded_base(
        base: &[u32],
        challenge: Ext6,
        cells: usize,
        run: impl FnOnce(Vec<BaseFoldTask<'_>>),
    ) -> Self {
        let half = base.len() / 2;
        let mut out = Self::zeroed(half);
        {
            let (low, high) = base[..2 * half].split_at(half);
            let mut planes: Vec<core::slice::ChunksMut<'_, u32>> = out
                .planes
                .iter_mut()
                .map(|plane| plane.chunks_mut(cells))
                .collect();
            let tasks: Vec<BaseFoldTask<'_>> = low
                .chunks(cells)
                .zip(high.chunks(cells))
                .map(|(low, high)| {
                    let out: PlaneChunk<'_> = core::array::from_fn(|k| {
                        planes[k]
                            .next()
                            .expect("every coordinate has one run per task")
                    });
                    BaseFoldTask {
                        low,
                        high,
                        out,
                        challenge,
                    }
                })
                .collect();
            run(tasks);
        }
        out
    }
    /// Combine two half-tables of `h_count` records (`stride` cells per record)
    /// in place into the lower half: for each record `h`, cell `c` becomes
    /// `factors[h][0] * self[h * stride + c] + factors[h][1] * self[(h + h_count) * stride + c]`.
    pub fn combine_two_records_with(
        &mut self,
        stride: usize,
        factors: &[[Ext6; 2]],
        run: impl FnOnce(Vec<CombineTwoTask<'_>>),
    ) {
        assert!(stride > 0, "record stride");
        let half = factors.len() * stride;
        assert_eq!(self.len, 2 * half, "two halves of records");
        {
            let mut h0_it: Vec<_> = Vec::with_capacity(DEGREE);
            let mut h1_it: Vec<_> = Vec::with_capacity(DEGREE);
            for plane in &mut self.planes {
                let (p0, p1) = plane[..2 * half].split_at_mut(half);
                h0_it.push(p0.chunks_exact_mut(stride));
                h1_it.push(p1.chunks_exact(stride));
            }
            let tasks: Vec<CombineTwoTask<'_>> = factors
                .iter()
                .map(|&f| {
                    let dst: [&mut [u32]; DEGREE] =
                        core::array::from_fn(|k| h0_it[k].next().expect("half 0 chunk"));
                    let src: [&[u32]; DEGREE] =
                        core::array::from_fn(|k| h1_it[k].next().expect("half 1 chunk"));
                    let matrices = f.map(multiplication_matrix);
                    CombineTwoTask { dst, src, matrices }
                })
                .collect();
            run(tasks);
        }
        self.len = half;
    }

    /// Fold `M` contiguous base-residue records per block (`base` of length
    /// `M * blocks * stride`, record `m` of block `q` at `(q * M + m) * stride`)
    /// into a table of `blocks * stride` extension elements using `weights`.
    #[must_use]
    pub fn folded_base_grouped<const M: usize>(
        base: &[u32],
        stride: usize,
        weights: [Ext6; M],
        cells: usize,
        run: impl FnOnce(Vec<BaseGroupedTask<'_, M>>),
    ) -> Self {
        assert!(M >= 1 && M <= 64, "grouped fold width");
        assert!(stride > 0 && cells > 0, "stride and task cells");
        assert!(
            base.len().is_multiple_of(M * stride),
            "grouped base length must be a multiple of M * stride"
        );
        let blocks = base.len() / (M * stride);
        let total = blocks * stride;
        let mut out = Self::zeroed(total);
        if blocks == 0 {
            return out;
        }
        let task_blocks = (cells / stride).max(1);
        let chunk_cells = task_blocks * stride;
        let mut out_it: Vec<_> = out
            .planes
            .iter_mut()
            .map(|plane| plane.chunks_mut(chunk_cells))
            .collect();
        let tasks: Vec<BaseGroupedTask<'_, M>> = base
            .chunks(M * chunk_cells)
            .map(|src| {
                let dst: PlaneChunk<'_> =
                    core::array::from_fn(|k| out_it[k].next().expect("grouped plane chunk"));
                BaseGroupedTask {
                    src,
                    out: dst,
                    stride,
                    weights,
                }
            })
            .collect();
        run(tasks);
        out
    }

    /// Fold `M` contiguous base-residue records per block into a `blocks * stride`
    /// table and simultaneously compute the `[c0, c2]` pair sums against
    /// `weights_tbl` for the first multilinear round over the folded blocks.
    #[must_use]
    pub fn fold_base_grouped_sum_with<const M: usize, R>(
        weights_tbl: &Self,
        base: &[u32],
        stride: usize,
        weights: [Ext6; M],
        cells: usize,
        run: impl FnOnce(Vec<BaseGroupedSumTask<'_, M>>) -> R,
    ) -> (Self, R) {
        assert!(M >= 1 && M <= 64, "grouped fold width");
        assert!(stride > 0 && cells > 0, "stride and task cells");
        let total = weights_tbl.len;
        assert!(total.is_multiple_of(stride), "weights table stride");
        let blocks = total / stride;
        assert!(blocks >= 2 && blocks.is_multiple_of(2), "even block count");
        assert_eq!(base.len(), M * total, "grouped base length");
        let half_blocks = blocks / 2;
        let half_cells = half_blocks * stride;
        let task_blocks = (cells / stride).max(1);
        let chunk_cells = task_blocks * stride;

        let mut out = Self::zeroed(total);
        let result = {
            let (base_lo, base_hi) = base.split_at(M * half_cells);
            let mut out_lo_it: Vec<_> = Vec::with_capacity(DEGREE);
            let mut out_hi_it: Vec<_> = Vec::with_capacity(DEGREE);
            let mut w_lo_it: Vec<_> = Vec::with_capacity(DEGREE);
            let mut w_hi_it: Vec<_> = Vec::with_capacity(DEGREE);
            for (o_plane, w_plane) in out.planes.iter_mut().zip(&weights_tbl.planes) {
                let (olo, ohi) = o_plane.split_at_mut(half_cells);
                out_lo_it.push(olo.chunks_mut(chunk_cells));
                out_hi_it.push(ohi.chunks_mut(chunk_cells));
                let (wlo, whi) = w_plane[..total].split_at(half_cells);
                w_lo_it.push(wlo.chunks(chunk_cells));
                w_hi_it.push(whi.chunks(chunk_cells));
            }

            let tasks: Vec<BaseGroupedSumTask<'_, M>> = base_lo
                .chunks(M * chunk_cells)
                .zip(base_hi.chunks(M * chunk_cells))
                .map(|(src_lo, src_hi)| {
                    let out_lo: PlaneChunk<'_> = core::array::from_fn(|k| {
                        out_lo_it[k].next().expect("lower grouped plane chunk")
                    });
                    let out_hi: PlaneChunk<'_> = core::array::from_fn(|k| {
                        out_hi_it[k].next().expect("upper grouped plane chunk")
                    });
                    let w_lo: [&[u32]; DEGREE] = core::array::from_fn(|k| {
                        w_lo_it[k].next().expect("lower grouped weight chunk")
                    });
                    let w_hi: [&[u32]; DEGREE] = core::array::from_fn(|k| {
                        w_hi_it[k].next().expect("upper grouped weight chunk")
                    });
                    BaseGroupedSumTask {
                        src_lo,
                        src_hi,
                        out_lo,
                        out_hi,
                        w_lo,
                        w_hi,
                        stride,
                        weights,
                    }
                })
                .collect();
            run(tasks)
        };
        (out, result)
    }
}

/// One task of [`Planes::combine_two_records_with`].
#[derive(Debug)]
pub struct CombineTwoTask<'a> {
    dst: [&'a mut [u32]; DEGREE],
    src: [&'a [u32]; DEGREE],
    matrices: [[[u64; DEGREE]; DEGREE]; 2],
}

impl CombineTwoTask<'_> {
    /// Combine two records in place into `dst`: 12 products of words per
    /// coordinate, below `12 q^2 < 2^50 < 2^55` before one reduction.
    pub fn run(self) {
        let Self { dst, src, matrices } = self;
        let len = dst[0].len();
        let mut buf0 = [[0_u32; BLOCK]; DEGREE];
        let mut start = 0;
        while start < len {
            let count = BLOCK.min(len - start);
            let end = start + count;
            for k in 0..DEGREE {
                buf0[k][..count].copy_from_slice(&dst[k][start..end]);
            }
            for k in 0..DEGREE {
                let row0 = &matrices[0][k];
                let row1 = &matrices[1][k];
                let out = &mut dst[k][start..end];
                for cell in 0..count {
                    let mut acc = 0_u64;
                    for m in 0..DEGREE {
                        acc += row0[m] * u64::from(buf0[m][cell])
                            + row1[m] * u64::from(src[m][start + cell]);
                    }
                    out[cell] = reduce55(acc);
                }
            }
            start = end;
        }
    }
}

/// The runs of one coordinate of a quarter of a table, each with the cells
/// half the table above it.
type Runs<'a> = core::iter::Zip<core::slice::ChunksMut<'a, u32>, core::slice::Chunks<'a, u32>>;

/// The first `2 * half` cells of every plane as the runs of `cells` cells
/// of the first and of the second quarter, each run with the cells `half`
/// above it.
fn quarter_runs(planes: &mut [Vec<u32>; DEGREE], half: usize, cells: usize) -> [Vec<Runs<'_>>; 2] {
    let quarter = half / 2;
    let mut first = Vec::with_capacity(DEGREE);
    let mut second = Vec::with_capacity(DEGREE);
    for plane in planes.iter_mut() {
        let (low, high) = plane[..2 * half].split_at_mut(half);
        let high: &[u32] = high;
        let (low0, low1) = low.split_at_mut(quarter);
        let (high0, high1) = high.split_at(quarter);
        first.push(low0.chunks_mut(cells).zip(high0.chunks(cells)));
        second.push(low1.chunks_mut(cells).zip(high1.chunks(cells)));
    }
    [first, second]
}

/// The next run of every coordinate.
fn next_pairs<'a>(runs: &mut [Runs<'a>]) -> FoldPairs<'a> {
    core::array::from_fn(|k| {
        runs[k]
            .next()
            .expect("every coordinate has one run per task")
    })
}

/// The next run of every coordinate of a table that is written.
fn next_chunk<'a>(runs: &mut [core::slice::ChunksMut<'a, u32>]) -> PlaneChunk<'a> {
    core::array::from_fn(|k| {
        runs[k]
            .next()
            .expect("every coordinate has one run per task")
    })
}
