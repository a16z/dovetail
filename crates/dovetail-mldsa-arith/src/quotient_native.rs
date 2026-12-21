//! Public data of the module congruence in the transform domain, over the
//! extension of degree six ([`crate::extension`]).
//!
//! The congruence `y = A z - c t1 2^13` modulo `q` of one record holds
//! coefficient by coefficient exactly when it holds slot by slot after the
//! forward transform of every polynomial: with `^` the transform and `s` a
//! slot,
//!
//! ```text
//! sum_b A^[a][b][s] z^[b][s] - t^[a][s] c^[s] - y^[a][s] = 0  (mod q)
//! ```
//!
//! for every row `a`. The expansion of a key gives `A^` and `t^` in this
//! form: an entry of the matrix is sampled in the transform domain, and the
//! key keeps the transform of `t1 2^13`. A slot is an index of the array
//! that the forward transform writes; nothing here reorders it.
//!
//! One element `lambda[a][s]` of the extension per row and slot and one
//! factor per record batch all rows, slots and records into one sum. This
//! module holds the parts of that sum that read a key: the weights of one
//! record on its response and on its challenge ([`record_weights`]), which
//! the prover writes, and the sums of the keys' values under one factor a
//! key ([`KeySums`]), from which the verifier evaluates the same weights at
//! a point without a table of them.

use crate::extension::{reduce55, scale_plane_slices, scaled_planes, sub_residues, Ext6, DEGREE};
use crate::quotient_weights::{squeeze_residues, SampleError, SQUEEZE_BYTES};
use dovetail_keccak::{Backend, BackendClosure};
use dovetail_mldsa::hoisted::TransformedKey;
use dovetail_mldsa::params::{Params, Q, RING_DEGREE};
use dovetail_mldsa::primitives::{
    expand_matrices_with_usage_on, freeze, ntt, pk_split, shift_left_d, unpack_t1, Coefficients,
};
use dovetail_mldsa::{Error, ParameterSet, Result};

/// Requests beyond those that hold one candidate per word.
const SPARE_BLOCKS: usize = 2;
/// Keys that [`KeySums`] adds between two reductions of its sums.
const LAZY_KEYS: usize = 1 << 8;
/// Largest count of terms below `q^2 < 2^46` that a sum of [`KeySums`]
/// holds: the sum is then below `2^55`.
const LAZY_LIMIT: usize = (1 << 9) - 1;

const _: () = assert!(LAZY_KEYS < LAZY_LIMIT);

/// Rows of the matrix of the largest parameter set, the bound of the
/// scratch of [`record_weights`].
pub const MAX_ROWS: usize = 8;

/// Number of requests of [`SQUEEZE_BYTES`] bytes that [`sample_elements`]
/// makes for `count` elements: those that hold one candidate per word, and
/// two more. A function of `count` alone.
#[must_use]
pub const fn draw_blocks(count: usize) -> usize {
    (DEGREE * count).div_ceil(RING_DEGREE) + SPARE_BLOCKS
}

/// Draw `count` elements of the extension from a byte source by a draw of
/// fixed, public length.
///
/// `squeeze` is called exactly [`draw_blocks`] times, whatever the bytes
/// are. The stream is read as the functionals of the module congruence read
/// theirs ([`crate::quotient_weights::QuotientFunctionals::sample`]): in
/// order, as triples, a triple being a candidate of 23 bits that is
/// accepted when it is below `q`. The first `6 count` accepted candidates
/// are the coordinates of the elements, six an element in order, and later
/// candidates are ignored. For uniform bytes the elements of a draw that
/// succeeds are uniform and independent, by the argument given there.
///
/// The draw fails with [`SampleError::Insufficient`] when fewer candidates
/// are accepted. The requests hold at least 512 candidates more than are
/// needed, so a failure takes at least 513 rejections. With at most 27
/// requests, which holds for up to 1066 elements, there are at most 6912
/// candidates, each rejected with probability `8191 / 2^23`, and the union
/// bound over the sets of 513 candidates is
/// `binom(6912, 513) (8191 / 2^23)^513 < 2^-2499`.
pub fn sample_elements<E>(
    count: usize,
    squeeze: impl FnMut(&mut [u8; SQUEEZE_BYTES]) -> core::result::Result<(), E>,
) -> core::result::Result<Vec<Ext6>, SampleError<E>> {
    let residues = squeeze_residues(DEGREE * count, draw_blocks(count), squeeze)?;
    Ok(residues
        .as_chunks::<DEGREE>()
        .0
        .iter()
        .map(|words| Ext6::reduced(core::array::from_fn(|k| u64::from(words[k]))))
        .collect())
}

/// The forward transform of a polynomial as residues in `[0, q)`, slot `s`
/// at index `s`. Every coefficient must be below `q` in magnitude.
#[must_use]
pub fn slot_residues(coefficients: &[i32; RING_DEGREE]) -> [u32; RING_DEGREE] {
    let mut values = *coefficients;
    ntt(&mut values);
    values.map(residue)
}

/// The residue in `[0, q)` of a value of the transform domain, below `9q`
/// in magnitude.
#[inline]
fn residue(value: i32) -> u32 {
    freeze(value) as u32
}

/// The residues of one polynomial of the transform domain.
#[inline]
fn residues(polynomial: &Coefficients) -> [u32; RING_DEGREE] {
    polynomial.map(residue)
}

/// The words of one coordinate of the batching elements of a row, slot by
/// slot, for every coordinate.
type RowPlanes = [[u32; RING_DEGREE]; DEGREE];

/// The sums of one polynomial of weights, slot by slot, for every
/// coordinate, before their reduction.
type SlotSums = [[u64; RING_DEGREE]; DEGREE];

/// `sums[c][s] += weights[c][s] * words[s]`: six products of words a slot,
/// over contiguous words.
#[inline]
fn add_row(sums: &mut SlotSums, weights: &RowPlanes, words: &[u32; RING_DEGREE]) {
    for (sums, weights) in sums.iter_mut().zip(weights) {
        for ((sum, &weight), &word) in sums.iter_mut().zip(weights).zip(words) {
            *sum += u64::from(weight) * u64::from(word);
        }
    }
}

/// Pre-extracted coordinate planes of the batching vector `lambda`, shared
/// across all records so unscaled record weights pay zero per-record `lambda`
/// scaling.
#[derive(Clone, Debug)]
pub struct PreparedLambda {
    rows: usize,
    planes: Vec<RowPlanes>,
}

impl PreparedLambda {
    /// Extract `lambda` (`rows * 256` elements, `rows <= MAX_ROWS`) into
    /// row-major, coordinate-major word planes.
    #[must_use]
    pub fn new(rows: usize, lambda: &[Ext6]) -> Self {
        assert!(rows <= MAX_ROWS, "rows of a key");
        assert_eq!(lambda.len(), rows * RING_DEGREE, "batching elements");
        let mut planes = vec![[[0_u32; RING_DEGREE]; DEGREE]; rows];
        for (row_planes, elements) in planes.iter_mut().zip(lambda.as_chunks::<RING_DEGREE>().0) {
            for (slot, element) in elements.iter().enumerate() {
                let words = element.words();
                for (plane, word) in row_planes.iter_mut().zip(words) {
                    plane[slot] = word;
                }
            }
        }
        Self { rows, planes }
    }
    #[cfg_attr(feature = "prover", doc = "Enters the prover's run-time kernels.")]
    /// Return a new [`PreparedLambda`] scaled by `factor` in `E`.
    #[must_use]
    #[allow(
        clippy::redundant_closure_for_method_calls,
        reason = "the closure keeps the receiver visible"
    )]
    pub fn scaled(&self, factor: Ext6) -> Self {
        let mut planes = vec![[[0_u32; RING_DEGREE]; DEGREE]; self.rows];
        for (dst_row, src_row) in planes.iter_mut().zip(&self.planes) {
            let src_refs: [&[u32]; DEGREE] = core::array::from_fn(|k| src_row[k].as_slice());
            let mut dst_refs: [&mut [u32]; DEGREE] = dst_row.each_mut().map(|p| p.as_mut_slice());
            scale_plane_slices(&src_refs, factor, &mut dst_refs);
        }
        Self {
            rows: self.rows,
            planes,
        }
    }

    /// The 256 words of coordinate `coord` for matrix row `row`.
    #[inline]
    #[must_use]
    pub fn row_plane(&self, row: usize, coord: usize) -> &[u32; RING_DEGREE] {
        &self.planes[row][coord]
    }
}

/// Bytes per 3-byte-packed polynomial (`256 * 3 = 768` bytes).
pub const PACKED_POLY_BYTES: usize = RING_DEGREE * 3;

/// Bytes per 3-byte-packed expanded key (matrix `A^` followed by vector `t1^`:
/// `(k * l + k) * 768` bytes; `15,360` bytes for ML-DSA-44).
#[must_use]
pub const fn packed_key_bytes(set: ParameterSet) -> usize {
    let params = set.params();
    (params.k() * params.l() + params.k()) * PACKED_POLY_BYTES
}

/// Number of public keys squeezed together per batched `ExpandA` call.
const EXPAND_BATCH_KEYS: usize = 4;

#[inline]
fn pack_four_words(a: u32, b: u32, c: u32, d: u32, out: &mut [u8]) {
    let w0 = u64::from(a) | (u64::from(b) << 24) | (u64::from(c) << 48);
    let w1 = (c >> 16) | (d << 8);
    out[0..8].copy_from_slice(&w0.to_le_bytes());
    out[8..12].copy_from_slice(&w1.to_le_bytes());
}

#[inline]
fn pack_canonical_poly(poly: &Coefficients, dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), PACKED_POLY_BYTES);
    for (out, chunk) in dst
        .as_chunks_mut::<12>()
        .0
        .iter_mut()
        .zip(poly.as_chunks::<4>().0)
    {
        debug_assert!(chunk.iter().all(|&c| c >= 0 && (c as u32) < Q));
        pack_four_words(
            chunk[0] as u32,
            chunk[1] as u32,
            chunk[2] as u32,
            chunk[3] as u32,
            out,
        );
    }
}

#[inline]
fn pack_residues_poly(poly: &Coefficients, dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), PACKED_POLY_BYTES);
    for (out, chunk) in dst
        .as_chunks_mut::<12>()
        .0
        .iter_mut()
        .zip(poly.as_chunks::<4>().0)
    {
        pack_four_words(
            residue(chunk[0]),
            residue(chunk[1]),
            residue(chunk[2]),
            residue(chunk[3]),
            out,
        );
    }
}

/// Expand a batch of canonical raw public keys into 3-byte-packed storage
/// (`pks.len() * packed_key_bytes(set)` bytes: `k * l` matrix entries followed
/// by `k` transformed `t1 * 2^13` polynomials per key), squeezing
/// `EXPAND_BATCH_KEYS = 4` keys at a time and enforcing canonical key length
/// and the bounded `ExpandA` matrix budget.
#[allow(
    clippy::items_after_statements,
    reason = "the helper is declared where it is used"
)]
#[allow(clippy::too_many_lines)]
pub fn expand_packed_keys_batch(set: ParameterSet, pks: &[&[u8]], dst: &mut [u8]) -> Result<()> {
    let params = set.params();
    let key_bytes = packed_key_bytes(set);
    assert_eq!(dst.len(), pks.len() * key_bytes, "packed key batch length");

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if dovetail_keccak::Sha3Token::detect().is_some() {
        let cells = params.k() * params.l();
        let mat_bytes = cells * PACKED_POLY_BYTES;
        let mut scratch = vec![[0_i32; RING_DEGREE]; EXPAND_BATCH_KEYS * cells];
        let mut seeds = [[0_u8; 32]; EXPAND_BATCH_KEYS];
        let mut t1_poly = [0_i32; RING_DEGREE];

        for (pk_chunk, out_chunk) in pks
            .chunks(EXPAND_BATCH_KEYS)
            .zip(dst.chunks_mut(EXPAND_BATCH_KEYS * key_bytes))
        {
            let count = pk_chunk.len();
            for (idx, &pk) in pk_chunk.iter().enumerate() {
                let (rho, _) = pk_split(params, pk)?;
                seeds[idx] = rho;
            }
            let used_polys = &mut scratch[..count * cells];
            let verdicts = {
                let mut refs: Vec<&mut Coefficients> = used_polys.iter_mut().collect();
                dovetail_mldsa::primitives::expand_matrices_with_usage(
                    params,
                    &seeds[..count],
                    &mut refs,
                )
            };
            for verdict in verdicts {
                let _ = verdict?;
            }
            for (idx, (&pk, key_dst)) in pk_chunk
                .iter()
                .zip(out_chunk.chunks_exact_mut(key_bytes))
                .enumerate()
            {
                let (mat_dst, t1_dst) = key_dst.split_at_mut(mat_bytes);
                for (poly, dst_poly) in used_polys[idx * cells..(idx + 1) * cells]
                    .iter()
                    .zip(mat_dst.as_chunks_mut::<PACKED_POLY_BYTES>().0)
                {
                    pack_canonical_poly(poly, dst_poly);
                }
                let Ok((_, packed_t1)) = pk_split(params, pk) else {
                    unreachable!("already validated pk_split above");
                };
                for (t1_chunk, dst_poly) in packed_t1
                    .iter()
                    .zip(t1_dst.as_chunks_mut::<PACKED_POLY_BYTES>().0)
                {
                    unpack_t1(t1_chunk, &mut t1_poly);
                    shift_left_d(&mut t1_poly);
                    ntt(&mut t1_poly);
                    pack_residues_poly(&t1_poly, dst_poly);
                }
            }
        }
        return Ok(());
    }

    struct Run<'a> {
        params: &'static Params,
        pks: &'a [&'a [u8]],
        dst: &'a mut [u8],
        result: &'a mut Result<()>,
    }

    impl BackendClosure for Run<'_> {
        fn call_once<B: Backend>(self) {
            let cells = self.params.k() * self.params.l();
            let mat_bytes = cells * PACKED_POLY_BYTES;
            let key_bytes = (cells + self.params.k()) * PACKED_POLY_BYTES;
            let mut scratch = vec![[0_i32; RING_DEGREE]; EXPAND_BATCH_KEYS * cells];
            let mut seeds = [[0_u8; 32]; EXPAND_BATCH_KEYS];
            let mut t1_poly = [0_i32; RING_DEGREE];

            for (pk_chunk, out_chunk) in self
                .pks
                .chunks(EXPAND_BATCH_KEYS)
                .zip(self.dst.chunks_mut(EXPAND_BATCH_KEYS * key_bytes))
            {
                let count = pk_chunk.len();
                for (idx, &pk) in pk_chunk.iter().enumerate() {
                    match pk_split(self.params, pk) {
                        Ok((rho, _)) => seeds[idx] = rho,
                        Err(err) => {
                            *self.result = Err(err);
                            return;
                        }
                    }
                }
                let used_polys = &mut scratch[..count * cells];
                let verdicts = {
                    let mut refs: Vec<&mut Coefficients> = used_polys.iter_mut().collect();
                    expand_matrices_with_usage_on::<B>(self.params, &seeds[..count], &mut refs)
                };
                for verdict in verdicts {
                    if let Err(err) = verdict {
                        *self.result = Err(err);
                        return;
                    }
                }
                for (idx, (&pk, key_dst)) in pk_chunk
                    .iter()
                    .zip(out_chunk.chunks_exact_mut(key_bytes))
                    .enumerate()
                {
                    let (mat_dst, t1_dst) = key_dst.split_at_mut(mat_bytes);
                    for (poly, dst_poly) in used_polys[idx * cells..(idx + 1) * cells]
                        .iter()
                        .zip(mat_dst.as_chunks_mut::<PACKED_POLY_BYTES>().0)
                    {
                        pack_canonical_poly(poly, dst_poly);
                    }
                    let Ok((_, packed_t1)) = pk_split(self.params, pk) else {
                        unreachable!("already validated pk_split above");
                    };
                    for (t1_chunk, dst_poly) in packed_t1
                        .iter()
                        .zip(t1_dst.as_chunks_mut::<PACKED_POLY_BYTES>().0)
                    {
                        unpack_t1(t1_chunk, &mut t1_poly);
                        shift_left_d(&mut t1_poly);
                        ntt(&mut t1_poly);
                        pack_residues_poly(&t1_poly, dst_poly);
                    }
                }
            }
            *self.result = Ok(());
        }
    }

    let mut result = Ok(());
    dovetail_keccak::with_backend(Run {
        params,
        pks,
        dst,
        result: &mut result,
    });
    result
}

/// Pack an already-expanded [`TransformedKey`] (`A^` followed by `t1^`) into
/// `packed_key_bytes(key.params().parameter_set())` bytes.
pub fn pack_transformed_key(key: TransformedKey<'_>, dst: &mut [u8]) {
    let (matrix, vector) = key.transformed();
    assert_eq!(
        dst.len(),
        (matrix.len() + vector.len()) * PACKED_POLY_BYTES,
        "packed key length"
    );
    for (poly, dst_poly) in matrix
        .iter()
        .chain(vector)
        .zip(dst.as_chunks_mut::<PACKED_POLY_BYTES>().0)
    {
        pack_residues_poly(poly, dst_poly);
    }
}

/// Unpack one 3-byte-packed polynomial (`768` bytes) into 256 `u32` residues.
#[inline]
pub fn unpack_poly_3b(packed: &[u8], words: &mut [u32; RING_DEGREE]) {
    debug_assert_eq!(packed.len(), PACKED_POLY_BYTES);
    for (dst, chunk) in words
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(packed.as_chunks::<12>().0)
    {
        let w0 = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let w1 = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        dst[0] = (w0 as u32) & 0x00ff_ffff;
        dst[1] = ((w0 >> 24) as u32) & 0x00ff_ffff;
        dst[2] = ((w0 >> 48) as u32) | ((w1 & 0xff) << 16);
        dst[3] = w1 >> 8;
    }
}

/// Write the weights of one record of the key `key`.
///
/// `lambda` holds the element of row `a < k` and slot `s` at `a * 256 + s`.
/// `response` receives, for column `b < l` and slot `s`, at `b * 256 + s`,
///
/// ```text
/// scale * sum_a lambda[a][s] A^[a][b][s] ,
/// ```
///
/// and `sampled` receives at `s` the value
/// `-scale * sum_a lambda[a][s] t^[a][s]`. Both tables are given as the
/// six planes of their coordinates. Nothing is allocated.
///
/// The batching elements are multiplied by `scale` once, 36 products of
/// words an element, and a cell is then a sum over the rows of products of
/// a scaled element and a residue of the key: six products of words a row.
/// At most [`MAX_ROWS`] products below `q^2 < 2^46` meet in a word, below
/// `2^49` before its reduction.
///
/// Panics if the key has more than [`MAX_ROWS`] rows, if `lambda` does not
/// hold `256 k` elements, a plane of `response` `256 l` words or a plane of
/// `sampled` 256 words.
pub fn record_weights(
    key: TransformedKey<'_>,
    lambda: &[Ext6],
    scale: Ext6,
    response: &mut [&mut [u32]; DEGREE],
    sampled: &mut [&mut [u32]; DEGREE],
) {
    let params = key.params();
    let (rows, columns) = (params.k(), params.l());
    assert!(rows <= MAX_ROWS, "rows of a key");
    assert_eq!(lambda.len(), rows * RING_DEGREE, "batching elements");
    assert!(
        response
            .iter()
            .all(|plane| plane.len() == columns * RING_DEGREE),
        "response weights"
    );
    assert!(
        sampled.iter().all(|plane| plane.len() == RING_DEGREE),
        "challenge weights"
    );
    let mut scaled = vec![[[0_u32; RING_DEGREE]; DEGREE]; rows];
    for (planes, elements) in scaled.iter_mut().zip(lambda.as_chunks::<RING_DEGREE>().0) {
        let mut planes = planes.each_mut().map(<[u32; RING_DEGREE]>::as_mut_slice);
        scaled_planes(elements, scale, &mut planes);
    }
    let (matrix, vector) = key.transformed();
    for column in 0..columns {
        let mut sums = [[0_u64; RING_DEGREE]; DEGREE];
        let entries = matrix.chunks_exact(columns).map(|row| &row[column]);
        for (weights, polynomial) in scaled.iter().zip(entries) {
            add_row(&mut sums, weights, &residues(polynomial));
        }
        let cells = column * RING_DEGREE..(column + 1) * RING_DEGREE;
        for (plane, sums) in response.iter_mut().zip(&sums) {
            for (word, &sum) in plane[cells.clone()].iter_mut().zip(sums) {
                *word = reduce55(sum);
            }
        }
    }
    let mut sums = [[0_u64; RING_DEGREE]; DEGREE];
    for (weights, polynomial) in scaled.iter().zip(vector.iter()) {
        add_row(&mut sums, weights, &residues(polynomial));
    }
    for (plane, sums) in sampled.iter_mut().zip(&sums) {
        for (word, &sum) in plane.iter_mut().zip(sums) {
            *word = sub_residues(0, reduce55(sum));
        }
    }
}

/// Sums over keys of the values of a key in the transform domain, each key
/// under a factor of its own in the extension:
///
/// ```text
/// S_A[a][b][s] = sum_keys factor_key A^_key[a][b][s] ,
/// S_t[a][s]    = sum_keys factor_key t^_key[a][s] .
/// ```
///
/// A key costs six products of words a value and no reduction: a product
/// is below `q^2 < 2^46`, the sums are kept in 64 bits and are reduced
/// after 256 keys. The sums of two runs of keys add ([`Self::merge`]), and
/// the result is exact whatever the order.
#[derive(Clone, Debug)]
pub struct KeySums {
    params: &'static Params,
    /// Coordinate `c` of the sum at polynomial `p` and slot `s` at
    /// `(c * polynomials + p) * 256 + s`, the entries of the matrix in
    /// row-major order and then the vector.
    sums: Vec<u64>,
    /// Every sum is below `2^46` times this count.
    pending: usize,
}

impl KeySums {
    /// The sums of no key of a parameter set.
    #[must_use]
    pub fn new(set: ParameterSet) -> Self {
        let params = set.params();
        Self {
            params,
            sums: vec![0; DEGREE * Self::polynomials(params) * RING_DEGREE],
            pending: 0,
        }
    }

    /// Polynomials of a key: the entries of its matrix and its vector.
    const fn polynomials(params: &Params) -> usize {
        params.k() * params.l() + params.k()
    }

    /// Reduce every sum below `q`.
    fn reduce(&mut self) {
        for sum in &mut self.sums {
            *sum = u64::from(crate::extension::reduce55(*sum));
        }
        self.pending = 1;
    }

    /// Add the values of `key` under `factor`. A key of another parameter
    /// set is refused and adds nothing.
    pub fn add(&mut self, key: TransformedKey<'_>, factor: Ext6) -> Result<()> {
        if key.params().parameter_set() != self.params.parameter_set() {
            return Err(Error::BatchParameterMismatch);
        }
        if self.pending >= LAZY_KEYS {
            self.reduce();
        }
        let polynomials = Self::polynomials(self.params);
        let (matrix, vector) = key.transformed();
        for (index, polynomial) in matrix.iter().chain(vector).enumerate() {
            let words = residues(polynomial);
            for (coordinate, factor) in factor.words().into_iter().enumerate() {
                let start = (coordinate * polynomials + index) * RING_DEGREE;
                let factor = u64::from(factor);
                for (sum, &word) in self.sums[start..start + RING_DEGREE].iter_mut().zip(&words) {
                    *sum += factor * u64::from(word);
                }
            }
        }
        self.pending += 1;
        Ok(())
    }

    /// Add the sums of another run of keys. Sums of another parameter set
    /// are refused and add nothing.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if other.params.parameter_set() != self.params.parameter_set() {
            return Err(Error::BatchParameterMismatch);
        }
        if self.pending + other.pending > LAZY_LIMIT {
            self.reduce();
        }
        if self.pending + other.pending > LAZY_LIMIT {
            // The other sums alone are near the limit: add their residues.
            for (sum, &term) in self.sums.iter_mut().zip(&other.sums) {
                *sum += u64::from(crate::extension::reduce55(term));
            }
            self.pending += 1;
        } else {
            for (sum, &term) in self.sums.iter_mut().zip(&other.sums) {
                *sum += term;
            }
            self.pending += other.pending;
        }
        Ok(())
    }

    /// The sum at one polynomial and slot.
    fn element(&self, polynomial: usize, slot: usize) -> Ext6 {
        let polynomials = Self::polynomials(self.params);
        Ext6::from_sums(&core::array::from_fn(|coordinate| {
            self.sums[(coordinate * polynomials + polynomial) * RING_DEGREE + slot]
        }))
    }

    /// The two sums that the weights of [`record_weights`] have at a point
    /// of the cells of a record, when `factor_key` is the sum over the
    /// records of the key of the record's factor at the point:
    ///
    /// ```text
    /// sum_(a,b,s) S_A[a][b][s] lambda[a][s] low[b * 256 + s] ,
    /// sum_(a,s)   S_t[a][s]    lambda[a][s] low[s] ,
    /// ```
    ///
    /// with `low` the equality weights of the point over the `256 l` cells.
    ///
    /// Panics if `lambda` does not hold `256 k` elements or `low` does not
    /// hold `256 l`.
    #[must_use]
    pub fn openings(&self, lambda: &[Ext6], low: &[Ext6]) -> [Ext6; 2] {
        let (rows, columns) = (self.params.k(), self.params.l());
        assert_eq!(lambda.len(), rows * RING_DEGREE, "batching elements");
        assert_eq!(low.len(), columns * RING_DEGREE, "equality weights");
        let mut response = Ext6::ZERO;
        let mut sampled = Ext6::ZERO;
        for row in 0..rows {
            for slot in 0..RING_DEGREE {
                let weight = lambda[row * RING_DEGREE + slot];
                for column in 0..columns {
                    let cell = weight * low[column * RING_DEGREE + slot];
                    response = response + self.element(row * columns + column, slot) * cell;
                }
                let cell = weight * low[slot];
                sampled = sampled + self.element(rows * columns + row, slot) * cell;
            }
        }
        [response, sampled]
    }
}

const _: () = assert!(LAZY_LIMIT == 511);

/// Term count used by the bridge to check the envelope for merged key sums.
pub(crate) const LAZY_TERMS: usize = LAZY_LIMIT;

#[cfg(test)]
mod tests {
    use super::*;
    use dovetail_mldsa::hoisted::ExpandedVerifyingKey;
    use dovetail_mldsa::params::Q;

    const SET: ParameterSet = ParameterSet::MlDsa44;

    struct Lcg(u64);

    impl Lcg {
        fn word(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 11
        }

        fn element(&mut self) -> Ext6 {
            Ext6::reduced(core::array::from_fn(|_| self.word()))
        }

        fn elements(&mut self, count: usize) -> Vec<Ext6> {
            (0..count).map(|_| self.element()).collect()
        }

        fn key(&mut self) -> ExpandedVerifyingKey {
            let bytes: Vec<u8> = (0..SET.params().public_key_bytes())
                .map(|_| self.word() as u8)
                .collect();
            ExpandedVerifyingKey::new(SET, &bytes).expect("any bytes of the length are a key")
        }
    }

    /// The weights of one record as elements: the response, then the
    /// challenge.
    fn weights(key: &ExpandedVerifyingKey, lambda: &[Ext6], scale: Ext6) -> (Vec<Ext6>, Vec<Ext6>) {
        let cells = SET.params().l() * RING_DEGREE;
        let mut response: [Vec<u32>; DEGREE] = core::array::from_fn(|_| vec![0; cells]);
        let mut sampled: [Vec<u32>; DEGREE] = core::array::from_fn(|_| vec![0; RING_DEGREE]);
        {
            let mut response = response.each_mut().map(Vec::as_mut_slice);
            let mut sampled = sampled.each_mut().map(Vec::as_mut_slice);
            record_weights(
                key.transformed_key(),
                lambda,
                scale,
                &mut response,
                &mut sampled,
            );
        }
        let element = |planes: &[Vec<u32>; DEGREE], cell: usize| {
            Ext6::new(core::array::from_fn(|k| planes[k][cell])).expect("words below q")
        };
        (
            (0..cells).map(|cell| element(&response, cell)).collect(),
            (0..RING_DEGREE)
                .map(|cell| element(&sampled, cell))
                .collect(),
        )
    }

    fn dot(left: &[Ext6], right: &[Ext6]) -> Ext6 {
        left.iter()
            .zip(right)
            .fold(Ext6::ZERO, |sum, (&x, &y)| sum + x * y)
    }

    #[test]
    fn the_transform_of_a_product_is_the_product_of_the_transforms() {
        let mut lcg = Lcg(3);
        let mut left = [0_i32; RING_DEGREE];
        let mut right = [0_i32; RING_DEGREE];
        for (x, y) in left.iter_mut().zip(&mut right) {
            *x = (lcg.word() % u64::from(Q)) as i32;
            *y = (lcg.word() % 5) as i32 - 2;
        }
        // The product modulo `x^256 + 1`, coefficient by coefficient.
        let mut product = [0_i64; RING_DEGREE];
        for (i, &x) in left.iter().enumerate() {
            for (j, &y) in right.iter().enumerate() {
                let term = i64::from(x) * i64::from(y);
                if i + j < RING_DEGREE {
                    product[i + j] += term;
                } else {
                    product[i + j - RING_DEGREE] -= term;
                }
            }
        }
        let product = product.map(|value| value.rem_euclid(i64::from(Q)) as i32);
        let (left, right) = (slot_residues(&left), slot_residues(&right));
        for (slot, &word) in slot_residues(&product).iter().enumerate() {
            let expected = u64::from(left[slot]) * u64::from(right[slot]) % u64::from(Q);
            assert_eq!(u64::from(word), expected, "slot {slot}");
        }
    }

    #[test]
    fn a_draw_reads_its_blocks_and_refuses_a_stream_of_rejections() {
        assert_eq!(draw_blocks(1024), 26);
        assert_eq!(draw_blocks(1024 + 8), 27);
        assert_eq!(draw_blocks(1024 + 15), 27);
        let mut calls = 0;
        let mut lcg = Lcg(5);
        let elements = sample_elements::<()>(40, |block| {
            calls += 1;
            block.fill_with(|| lcg.word() as u8);
            Ok(())
        })
        .expect("a stream with few rejections");
        assert_eq!((elements.len(), calls), (40, draw_blocks(40)));
        // Every candidate of this stream is `2^23 - 1`, which is refused.
        let refused = sample_elements::<()>(1, |block| {
            block.fill(0xff);
            Ok(())
        });
        assert!(matches!(refused, Err(SampleError::Insufficient)));
        let failed = sample_elements::<u8>(1, |_| Err(7));
        assert!(matches!(failed, Err(SampleError::Source(7))));
    }

    #[test]
    fn the_sums_of_keys_open_the_weights_of_their_records() {
        let mut lcg = Lcg(7);
        let params = SET.params();
        let lambda = lcg.elements(params.k() * RING_DEGREE);
        let low = lcg.elements(params.l() * RING_DEGREE);
        let keys = [lcg.key(), lcg.key(), lcg.key()];
        let factors = lcg.elements(keys.len());
        let mut sums = KeySums::new(SET);
        let mut expected = [Ext6::ZERO; 2];
        for (key, &factor) in keys.iter().zip(&factors) {
            sums.add(key.transformed_key(), factor).expect("one set");
            // The table of the challenge holds the negative of its sum.
            let (response, sampled) = weights(key, &lambda, factor);
            expected[0] = expected[0] + dot(&response, &low);
            expected[1] = expected[1] - dot(&sampled, &low[..RING_DEGREE]);
        }
        assert_eq!(sums.openings(&lambda, &low), expected);
        // Two runs of keys add up to one, in either order.
        let mut first = KeySums::new(SET);
        let mut second = KeySums::new(SET);
        first
            .add(keys[2].transformed_key(), factors[2])
            .expect("one set");
        second
            .add(keys[0].transformed_key(), factors[0])
            .expect("one set");
        second
            .add(keys[1].transformed_key(), factors[1])
            .expect("one set");
        first.merge(&second).expect("one set");
        assert_eq!(first.openings(&lambda, &low), expected);
    }

    #[test]
    fn the_weights_of_a_record_are_the_scaled_sums_over_the_rows_cell_by_cell() {
        let mut lcg = Lcg(13);
        let params = SET.params();
        let (rows, columns) = (params.k(), params.l());
        let lambda = lcg.elements(rows * RING_DEGREE);
        let key = lcg.key();
        let view = key.transformed_key();
        let (matrix, vector) = view.transformed();
        // The largest element, a random one and zero.
        let largest = Ext6::new([Q - 1; DEGREE]).expect("words below q");
        for scale in [largest, lcg.element(), Ext6::ZERO] {
            let (response, sampled) = weights(&key, &lambda, scale);
            for slot in 0..RING_DEGREE {
                let weight = |row: usize| lambda[row * RING_DEGREE + slot];
                for column in 0..columns {
                    let mut sum = Ext6::ZERO;
                    for row in 0..rows {
                        let word = residue(matrix[row * columns + column][slot]);
                        sum = sum + weight(row) * Ext6::from_base(word);
                    }
                    assert_eq!(response[column * RING_DEGREE + slot], scale * sum);
                }
                let mut sum = Ext6::ZERO;
                for (row, vec_row) in vector.iter().enumerate().take(rows) {
                    sum = sum + weight(row) * Ext6::from_base(residue(vec_row[slot]));
                }
                assert_eq!(sampled[slot], -(scale * sum));
            }
        }
    }

    #[test]
    fn the_sums_stay_exact_across_their_reductions() {
        let mut lcg = Lcg(9);
        let params = SET.params();
        let lambda = lcg.elements(params.k() * RING_DEGREE);
        let low = lcg.elements(params.l() * RING_DEGREE);
        let key = lcg.key();
        // The largest factor, more often than one run and two merged runs
        // hold without a reduction.
        let factor = Ext6::new([Q - 1; DEGREE]).expect("words below q");
        let count = 2 * LAZY_KEYS + 3;
        let mut total = Ext6::ZERO;
        let mut sums = KeySums::new(SET);
        let mut halves = [KeySums::new(SET), KeySums::new(SET)];
        for index in 0..count {
            sums.add(key.transformed_key(), factor).expect("one set");
            halves[index % 2]
                .add(key.transformed_key(), factor)
                .expect("one set");
            total = total + factor;
        }
        let mut once = KeySums::new(SET);
        once.add(key.transformed_key(), total).expect("one set");
        let expected = once.openings(&lambda, &low);
        assert_eq!(sums.openings(&lambda, &low), expected);
        let [mut left, right] = halves;
        left.merge(&right).expect("one set");
        left.merge(&sums).expect("one set");
        let twice = [expected[0] + expected[0], expected[1] + expected[1]];
        assert_eq!(left.openings(&lambda, &low), twice);
    }

    #[test]
    fn a_key_of_another_set_is_refused() {
        let mut lcg = Lcg(11);
        let key = lcg.key();
        let mut sums = KeySums::new(ParameterSet::MlDsa65);
        assert!(matches!(
            sums.add(key.transformed_key(), Ext6::ONE),
            Err(Error::BatchParameterMismatch)
        ));
        assert!(matches!(
            sums.merge(&KeySums::new(SET)),
            Err(Error::BatchParameterMismatch)
        ));
    }

    #[test]
    fn pack_and_unpack_poly_3b_roundtrip_extremes_and_random() {
        let mut lcg = Lcg(19);
        let mut packed = [0_u8; PACKED_POLY_BYTES];
        let mut unpacked = [0_u32; RING_DEGREE];

        // Canonical packer: all zeros, all q - 1, and random canonical residues.
        for poly in [
            [0_i32; RING_DEGREE],
            [(Q - 1) as i32; RING_DEGREE],
            core::array::from_fn(|_| (lcg.word() % u64::from(Q)) as i32),
        ] {
            pack_canonical_poly(&poly, &mut packed);
            unpack_poly_3b(&packed, &mut unpacked);
            for s in 0..RING_DEGREE {
                assert_eq!(unpacked[s], poly[s] as u32, "canonical slot {s}");
            }
        }

        // Residue packer: handles signed NTT-domain values in (-9q, 9q).
        let signed: Coefficients = core::array::from_fn(|i| {
            let q = Q as i32;
            match i % 5 {
                0 => 0,
                1 => q - 1,
                2 => -1,
                3 => 8 * q - 1,
                _ => -8 * q + 1,
            }
        });
        pack_residues_poly(&signed, &mut packed);
        unpack_poly_3b(&packed, &mut unpacked);
        for s in 0..RING_DEGREE {
            assert_eq!(unpacked[s], residue(signed[s]), "residue slot {s}");
            assert!(unpacked[s] < Q);
        }

        // Unpacker lossless over full 24-bit words (up to 2^24 - 1).
        packed.fill(0xff);
        unpack_poly_3b(&packed, &mut unpacked);
        assert!(unpacked.iter().all(|&w| w == (1_u32 << 24) - 1));
    }

    #[test]
    fn prepared_lambda_scaled_matches_elementwise_multiplication() {
        let mut lcg = Lcg(23);
        let rows = SET.params().k();
        let lambda = lcg.elements(rows * RING_DEGREE);
        let prepared = PreparedLambda::new(rows, &lambda);
        let top = Ext6::new([Q - 1; DEGREE]).expect("canonical");
        for factor in [Ext6::ZERO, Ext6::ONE, top, lcg.element()] {
            let scaled = prepared.scaled(factor);
            for row in 0..rows {
                for slot in 0..RING_DEGREE {
                    let got = Ext6::new(core::array::from_fn(|c| scaled.row_plane(row, c)[slot]))
                        .expect("canonical");
                    assert_eq!(got, lambda[row * RING_DEGREE + slot] * factor);
                }
            }
        }
    }

    #[test]
    fn expand_packed_keys_batch_matches_single_key_packing_across_batch_sizes() {
        let mut lcg = Lcg(29);
        let pk_len = SET.params().public_key_bytes();
        let key_bytes = packed_key_bytes(SET);

        // Cover non-full 4-key batches (1, 2, 3), exact batch (4), and multi-batch
        // with non-full tail (5 = 4 + 1, 17 = 4 * 4 + 1).
        for count in [1_usize, 2, 3, 4, 5, 17] {
            let raw_keys: Vec<Vec<u8>> = (0..count)
                .map(|_| (0..pk_len).map(|_| lcg.word() as u8).collect())
                .collect();
            let pk_refs: Vec<&[u8]> = raw_keys.iter().map(Vec::as_slice).collect();

            let mut batched = vec![0_u8; count * key_bytes];
            expand_packed_keys_batch(SET, &pk_refs, &mut batched).expect("batch expand");

            let mut reference = vec![0_u8; count * key_bytes];
            for (idx, pk) in raw_keys.iter().enumerate() {
                let expanded = ExpandedVerifyingKey::new(SET, pk).expect("single expand");
                pack_transformed_key(
                    expanded.transformed_key(),
                    &mut reference[idx * key_bytes..(idx + 1) * key_bytes],
                );
            }
            assert_eq!(batched, reference, "count={count}");
        }

        // A truncated key in a partial batch must be refused.
        let valid: Vec<u8> = (0..pk_len).map(|_| lcg.word() as u8).collect();
        let short = &valid[..pk_len - 1];
        let mut out = vec![0_u8; 2 * key_bytes];
        assert!(expand_packed_keys_batch(SET, &[&valid, short], &mut out).is_err());
    }
}
