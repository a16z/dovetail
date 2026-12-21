//! Public weights of the module congruence checked by one quotient per row.
//!
//! We use the following notation for the weights of the module congruence.
//! `R = Z[X]/(X^256 + 1)`, `K = 256 k`, and for `h` in
//! `R` the adjoint `h^adj(X) = h(1/X)`, that is `h^adj_0 = h_0` and
//! `h^adj_j = -h_(256 - j)`. `ctr_q` is the representative in
//! `[-(q-1)/2, (q-1)/2]`.
//!
//! The quotient check draws six functionals `lambda^(1..6)`, uniform
//! and independent in `F_q^K`, shared by all records. They are six separate
//! draws: no functional is derived from another, so this module takes all
//! `6 K` residues and derives nothing; [`QuotientFunctionals::sample`] draws
//! them from a byte source by rejection. Each functional is read
//! as `k` elements `lambda_a` of `R_q`. For a record with matrix `A`
//! (`k` rows, `l` columns) and public vector `t1`, the weights of functional
//! `r` are:
//!
//! ```text
//! a_r = ( ctr_q( sum_{a<k} (A_{a,b})^adj lambda_a ) )_{b<l}     in Z^(256 l)
//! b_r =   ctr_q( sum_{a<k} (2^13 t1_a)^adj lambda_a )           in Z^256
//! l_r =   ctr_q( lambda )                                       in Z^K
//! ```
//!
//! By the adjoint identity, for integer vectors `z`, `c`, `y`:
//!
//! ```text
//! <z, a_r> - <c, b_r> - <y, l_r>  ==  <A z - 2^13 c t1 - y, lambda>   (mod q)
//! ```
//!
//! so the left side is `q` times an integer exactly when the functional
//! vanishes on the residual of the module congruence. The weights are
//! integers because the check (Q1) is an identity of integers before it is
//! read in a larger field; a caller embeds them where it needs to.
//!
//! In the transform domain the adjoint is an index reversal: the forward
//! transform puts the value at the root `zeta^(2 brv8(i) + 1)` at index `i`,
//! and the inverse of that root is the root of index `255 - i`. One weight
//! polynomial is therefore `k` pointwise products against the cached
//! expansion of the key, read backwards, and one inverse transform:
//! `6 (l + 1)` inverse transforms per record and no forward transform. The
//! functionals are transformed once for all records.
use dovetail_mldsa::hoisted::{ExpandedVerifyingKey, TransformedKey};
use dovetail_mldsa::params::{Params, Q, RING_DEGREE};
use dovetail_mldsa::primitives::{
    add_reversed_products, center, freeze, invntt_tomont, ntt, reduce32,
};
use dovetail_mldsa::public::uniform_residue;
use dovetail_mldsa::{Error, ParameterSet, Result};

/// Number of functionals, and of live quotient rows per record.
pub const QUOTIENT_ROWS: usize = 6;

/// Weights on the challenge polynomial of one record: one polynomial per
/// functional.
pub const CHALLENGE_WEIGHTS: usize = QUOTIENT_ROWS * RING_DEGREE;

/// Bytes of one request of [`QuotientFunctionals::sample`] to its byte
/// source: 256 candidates.
pub const SQUEEZE_BYTES: usize = 3 * RING_DEGREE;

/// Requests beyond the `6 k` that hold one candidate per residue.
const SPARE_BLOCKS: usize = 2;

/// Number of requests of [`SQUEEZE_BYTES`] bytes that
/// [`QuotientFunctionals::sample`] makes: `6 k + 2`, a function of the
/// parameter set alone (26, 38 and 50 for ML-DSA-44, 65 and 87). The
/// requests hold `6 k 256` candidates for the residues and 512 spare ones.
#[must_use]
pub const fn squeeze_blocks(set: ParameterSet) -> usize {
    QUOTIENT_ROWS * set.params().k() + SPARE_BLOCKS
}

/// Failure of [`QuotientFunctionals::sample`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleError<E> {
    /// The byte source failed; no functional was built.
    Source(E),
    /// Fewer than `6 k 256` candidates of the fixed-length draw were below
    /// `q`. For uniform bytes this has probability below `2^-2041`.
    Insufficient,
}

impl<E: core::fmt::Display> core::fmt::Display for SampleError<E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Source(error) => error.fmt(f),
            Self::Insufficient => f.write_str("too few accepted functional residues"),
        }
    }
}

impl<E: core::fmt::Debug + core::fmt::Display> std::error::Error for SampleError<E> {}

type Polynomial = [i32; RING_DEGREE];

/// The six functionals of step (St2), prepared once for all records.
#[derive(Debug)]
pub struct QuotientFunctionals {
    params: &'static Params,
    /// Polynomial `a` of functional `r` at `r * k + a`, transform domain,
    /// magnitudes below `9q`.
    transformed: Vec<Polynomial>,
    /// `l_r` at `r * 256 k`: the functionals in the coefficient domain,
    /// centered.
    centered: Vec<i32>,
    /// `sum_j l_(r,j)` per functional.
    sums: [i64; QUOTIENT_ROWS],
}

impl QuotientFunctionals {
    /// Prepare the functionals from their residues: functional `r`, module
    /// coordinate `a < k` and coefficient `j` at `(r * k + a) * 256 + j`,
    /// each in `[0, q)`. This runs `6 k` forward transforms.
    ///
    /// The residues must be the exactly uniform draws of step (St2), as
    /// [`Self::sample`] makes them.
    pub fn new(set: ParameterSet, residues: &[u32]) -> Result<Self> {
        let params = set.params();
        if residues.len() != QUOTIENT_ROWS * params.k() * RING_DEGREE {
            return Err(Error::NonCanonical("quotient functional count"));
        }
        if residues.iter().any(|&residue| residue >= Q) {
            return Err(Error::NonCanonical("quotient functional residue"));
        }
        Ok(Self::prepared(params, residues))
    }

    /// Draw the functionals of step (St2) from a byte source by a draw of
    /// fixed, public length.
    ///
    /// `squeeze` is called exactly [`squeeze_blocks`] times, whatever the
    /// bytes are, and each call fills the next [`SQUEEZE_BYTES`] bytes of the
    /// stream; the result depends on the stream alone. The stream is read in
    /// order as triples `(b0, b1, b2)`. A triple is the candidate
    /// `b0 + 2^8 b1 + 2^16 (b2 mod 128)`, and a candidate below `q` is
    /// accepted ([`dovetail_mldsa::public::uniform_residue`], the rule that expands the
    /// public matrix). The first `6 k 256` accepted candidates, in order, are
    /// the residues in the order of [`Self::new`]: functional `r`, module
    /// coordinate `a`, coefficient `j` at `(r * k + a) * 256 + j`. Later
    /// candidates are ignored. If fewer are accepted the draw fails with
    /// [`SampleError::Insufficient`], after all the requests; an error of the
    /// source ends the draw at once as [`SampleError::Source`].
    ///
    /// For uniform and independent bytes:
    ///
    /// 1. Given success, the residues are uniform and independent in
    ///    `[0, q)`. The candidates are independent and uniform in
    ///    `[0, 2^23)`. Fix which of them are below `q`: each of those is then
    ///    uniform in `[0, q)` and they stay independent, and success and the
    ///    positions of the residues are functions of that pattern alone. So
    ///    for every pattern with success the residues have the uniform
    ///    product law, and so has their mixture over such patterns.
    /// 2. The draw fails when at least 513 of the `(6 k + 2) 256` candidates
    ///    are rejected. A candidate is rejected with probability
    ///    `8191 / 2^23`, about `9.76e-4`, so the mean is 6.5, 9.5 and 12.5
    ///    rejections for ML-DSA-44, 65 and 87, and the Chernoff bound
    ///    `exp(-n KL(513 / n, 8191 / 2^23))` on the binomial tail is
    ///    `2^-2531`, `2^-2245` and `2^-2041`.
    /// 3. A failed draw yields no functionals, so a verifier that rejects on
    ///    it accepts only inside the success event, where item 1 gives the
    ///    exact law that the bound `q^-6` of the quotient lemma assumes; the
    ///    failure probability is a completeness term. Read without that
    ///    rejection, conditioning on success moves the probability of any
    ///    event by at most the failure probability.
    pub fn sample<E>(
        set: ParameterSet,
        squeeze: impl FnMut(&mut [u8; SQUEEZE_BYTES]) -> core::result::Result<(), E>,
    ) -> core::result::Result<Self, SampleError<E>> {
        let params = set.params();
        let residues = squeeze_residues(
            QUOTIENT_ROWS * params.k() * RING_DEGREE,
            squeeze_blocks(set),
            squeeze,
        )?;
        Ok(Self::prepared(params, &residues))
    }

    /// The functionals of `6 k 256` residues in `[0, q)`.
    fn prepared(params: &'static Params, residues: &[u32]) -> Self {
        let functional = params.k() * RING_DEGREE;
        let transformed = residues
            .as_chunks::<RING_DEGREE>()
            .0
            .iter()
            .map(|chunk| {
                let mut poly = [0_i32; RING_DEGREE];
                for (value, &residue) in poly.iter_mut().zip(chunk) {
                    *value = residue as i32;
                }
                ntt(&mut poly);
                poly
            })
            .collect();
        let centered: Vec<i32> = residues
            .iter()
            .map(|&residue| center(residue as i32))
            .collect();
        let mut sums = [0_i64; QUOTIENT_ROWS];
        for (sum, row) in sums.iter_mut().zip(centered.chunks_exact(functional)) {
            *sum = row.iter().map(|&weight| i64::from(weight)).sum();
        }
        Self {
            params,
            transformed,
            centered,
            sums,
        }
    }

    /// Parameter set of the keys these functionals apply to.
    #[must_use]
    pub fn parameter_set(&self) -> ParameterSet {
        self.params.parameter_set()
    }

    /// `l_r = ctr_q(lambda^(r))`: `256 k` weights in `[-(q-1)/2, (q-1)/2]`,
    /// module coordinate `a` and coefficient `j` at `a * 256 + j`. The same
    /// for every record.
    #[must_use]
    pub fn centered(&self, row: usize) -> &[i32] {
        let functional = self.params.k() * RING_DEGREE;
        &self.centered[row * functional..(row + 1) * functional]
    }

    /// `sum_j l_(r,j)`, the factor of functional `r` in the constant `kappa`
    /// of the batching identity. Its magnitude is at most
    /// `256 k (q-1)/2`.
    #[must_use]
    pub fn centered_sum(&self, row: usize) -> i64 {
        self.sums[row]
    }

    /// Weights on the response of one record: `l` polynomials per functional.
    #[must_use]
    pub fn response_weights(&self) -> usize {
        QUOTIENT_ROWS * self.params.l() * RING_DEGREE
    }

    /// Write the weights of one record.
    ///
    /// `a` receives `a_r` for `r = 0..6`: functional `r`, column `b < l` and
    /// coefficient `j` at `(r * l + b) * 256 + j`. `b` receives `b_r`:
    /// functional `r` and coefficient `j` at `r * 256 + j`. Every value is in
    /// `[-(q-1)/2, (q-1)/2]`. Nothing is allocated.
    ///
    /// Fails if the key belongs to another parameter set. Panics if `a` does
    /// not hold [`Self::response_weights`] values or `b` does not hold
    /// [`CHALLENGE_WEIGHTS`].
    pub fn record_weights(
        &self,
        key: &ExpandedVerifyingKey,
        a: &mut [i32],
        b: &mut [i32],
    ) -> Result<()> {
        self.weights_of(key.transformed_key(), a, b)
    }

    /// [`Self::record_weights`] from the transform-domain values of the
    /// key, wherever they are held: the weights are a function of those
    /// values and of the functionals alone, so a key that is kept and the
    /// same key expanded into a reused buffer give the same weights.
    pub fn weights_of(&self, key: TransformedKey<'_>, a: &mut [i32], b: &mut [i32]) -> Result<()> {
        if key.params().parameter_set() != self.params.parameter_set() {
            return Err(Error::BatchParameterMismatch);
        }
        assert_eq!(a.len(), self.response_weights(), "response weights");
        assert_eq!(b.len(), CHALLENGE_WEIGHTS, "challenge weights");
        self.fill(key, a, b);
        Ok(())
    }

    /// The weights of one admitted key into slices of the right lengths.
    fn fill(&self, key: TransformedKey<'_>, a: &mut [i32], b: &mut [i32]) {
        let (matrix, vector) = key.transformed();
        let rows = a
            .chunks_exact_mut(self.params.l() * RING_DEGREE)
            .zip(b.as_chunks_mut::<RING_DEGREE>().0)
            .zip(self.transformed.chunks_exact(self.params.k()));
        for ((a_row, b_row), lambda) in rows {
            for (column, out) in a_row
                .as_chunks_mut::<RING_DEGREE>()
                .0
                .iter_mut()
                .enumerate()
            {
                pull_back(
                    matrix.chunks_exact(self.params.l()).map(|row| &row[column]),
                    lambda,
                    out,
                );
            }
            pull_back(vector.iter(), lambda, b_row);
        }
    }
}

/// The first `count` accepted candidates of the `blocks` blocks that
/// `squeeze` serves, all of which are requested.
pub(crate) fn squeeze_residues<E>(
    count: usize,
    blocks: usize,
    mut squeeze: impl FnMut(&mut [u8; SQUEEZE_BYTES]) -> core::result::Result<(), E>,
) -> core::result::Result<Vec<u32>, SampleError<E>> {
    let mut residues = Vec::with_capacity(count);
    let mut block = [0_u8; SQUEEZE_BYTES];
    for _ in 0..blocks {
        squeeze(&mut block).map_err(SampleError::Source)?;
        let missing = count - residues.len();
        residues.extend(
            block
                .as_chunks::<3>()
                .0
                .iter()
                .filter_map(|bytes| uniform_residue([bytes[0], bytes[1], bytes[2]]))
                .take(missing),
        );
    }
    if residues.len() == count {
        Ok(residues)
    } else {
        Err(SampleError::Insufficient)
    }
}

/// `out = ctr_q(sum_a entry_a^adj * lambda_a)` in the coefficient domain.
/// `entries` and `lambda` are in the transform domain with magnitudes below
/// `9q`, so each product is below `81 q^2 < 2^31 q`; at most eight reduced
/// products are summed, which stays inside the input range of `reduce32`.
/// The pointwise products carry `2^-32`, which the inverse transform removes.
fn pull_back<'a>(
    entries: impl Iterator<Item = &'a Polynomial>,
    lambda: &[Polynomial],
    out: &mut Polynomial,
) {
    out.fill(0);
    for (entry, functional) in entries.zip(lambda) {
        add_reversed_products(out, entry, functional);
    }
    for value in out.iter_mut() {
        *value = reduce32(*value);
    }
    invntt_tomont(out);
    for value in out.iter_mut() {
        *value = center(freeze(*value));
    }
}

#[cfg(test)]
mod tests;
