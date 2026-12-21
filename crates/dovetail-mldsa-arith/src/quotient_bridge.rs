//! Integers that tie three values of the transform domain to the cells of
//! the records.
//!
//! The sum-check of the module congruence over the transform domain
//! ([`crate::quotient_native`]) ends in three values over the extension of
//! degree six: the multilinear extensions, at one point `r`, of the forward
//! transforms of the response `z`, of the lifted commitment `y` and of the
//! challenge `c`, every cell reduced modulo `q`. No commitment holds those
//! transforms. This module holds the arithmetic that states the three values
//! as sums over the cells themselves, which are committed, and that turns
//! the statement into identities over the integers.
//!
//! Write `r = (r_rec, r_low)`, `r_low` the ten coordinates of a block and a
//! slot, and `psi_s` for the value at slot `s` of the transform of the
//! polynomial `X`, so that the transform of `w` at `s` is
//! `sum_j w_j psi_s^j`. With
//!
//! ```text
//! g[b][j] = sum_s eq(r_low, (b, s)) psi_s^j ,
//! ```
//!
//! the value of the transform of the response at `r` is
//! `Z = sum_i eq(r_rec, i) sum_(b,j) g[b][j] z_(i,b,j)`, the same sum on
//! `y` gives `Y`, and `C = sum_i eq(r_rec, i) sum_j g[0][j] c_(i,j)`: the
//! transform of the challenge fills block 0 and is zero on the other
//! blocks. For a pair `(alpha, alpha')` the element
//! `T = Z + alpha Y + alpha' C` is therefore
//!
//! ```text
//! T = sum_i eq(r_rec, i) v_i ,
//! v_i = sum g[b][j] z_(i,b,j) + sum (alpha g[a][j]) y_(i,a,j)
//!     + sum (alpha' g[0][j]) c_(i,j) .
//! ```
//!
//! An element has six coordinates below `q`. Coordinate `t` of `v_i` is the
//! residue modulo `q` of the integer
//!
//! ```text
//! I_(i,t) = <ctr(g)_t, z_i> + <ctr(alpha g)_t, y_i> + <ctr(alpha' g_0)_t, c_i> ,
//! ```
//!
//! with `ctr` the lift of a coordinate to `[-(q - 1) / 2, (q - 1) / 2]`
//! ([`ColumnWeights`], [`ColumnWeights::record_integers`]). The prover
//! splits it as `I = v + q V` with `v` the centred residue ([`split`]). The
//! coordinates of `T` then follow from the residues of all records by a
//! second family of integer identities, one per coordinate `t`:
//!
//! ```text
//! sum_(i,u) ctr([eq(r_rec, i) x^u]_t) v_(i,u) = T_t + q V2_t ,
//! ```
//!
//! with `x` the generator of the extension, `T_t` in `[0, q)` and one clear
//! integer `V2_t` ([`factor_lifts`], [`combined`], [`clear_quotients`]).
//!
//! Both families are identities between integers below the modulus
//! `2^64 - 59` of the field in which they are checked, so that a check
//! there is a check over the integers: the constants below state the two
//! bounds and the build refuses a parameter set that breaks them. The
//! bounds use the centred lift; with weights lifted to `[0, q)` the second
//! one fails. Nothing here checks a range, draws a challenge or reads a
//! proof: the functions give the honest values and the public weights.

use crate::extension::{reduce46, Ext6, DEGREE, NON_RESIDUE};
use crate::quotient_native::slot_residues;
use dovetail_mldsa::params::{Q, RING_DEGREE};
use dovetail_mldsa::ParameterSet;

/// Bits of a committed residue: the centred residue plus
/// [`RESIDUE_SHIFT`] is below `2^23`.
pub const RESIDUE_BITS: u32 = 23;

/// What is added to a centred residue to make it a non-negative integer of
/// [`RESIDUE_BITS`] bits.
pub const RESIDUE_SHIFT: i32 = 1 << (RESIDUE_BITS - 1);

/// `(q - 1) / 2`, the greatest magnitude of a centred lift.
pub const HALF: i32 = ((Q - 1) / 2) as i32;

/// Bits of a committed quotient `V` of a record: the quotient plus
/// [`QUOTIENT_LIMIT`] is below `2^35`.
pub const QUOTIENT_BITS: u32 = 35;

/// Greatest magnitude of a committed quotient `V` of a record: a cell of
/// [`QUOTIENT_BITS`] bits holds `V + 2^34`, so `V` lies in
/// `[-2^34, 2^34 - 1]`.
pub const QUOTIENT_LIMIT: u64 = 1 << (QUOTIENT_BITS - 1);

/// Greatest number of record coordinates for which the bounds of the two
/// families of identities are stated.
pub const MAX_RECORD_VARIABLES: u32 = 16;

/// Modulus of the field in which the identities are checked.
const CHECK_MODULUS: u128 = (1 << 64) - 59;

/// Greatest magnitude of a cell of the response: `gamma1 - beta - 1`.
pub const RESPONSE_LIMIT: u128 = {
    let params = ParameterSet::MlDsa44.params();
    (params.gamma1() - params.beta() - 1) as u128
};

/// Greatest magnitude of a cell of the lifted commitment
/// `Gamma w1 + gamma2 s + L - Gamma delta - e + (1 - gamma2)` under the
/// ranges of its parts: `129 Gamma + 1`.
pub const LIFTED_LIMIT: u128 = {
    let params = ParameterSet::MlDsa44.params();
    129 * 2 * params.gamma2() as u128 + 1
};

/// Greatest magnitude of a clear quotient `V2_t` of honest residues for
/// `N = 2^record_variables` records:
/// `floor((6 N ((q - 1) / 2)^2 + q - 1) / q)`. A verifier refuses a
/// greater one.
#[must_use]
pub const fn quotient_bound(record_variables: u32) -> u64 {
    assert!(record_variables <= MAX_RECORD_VARIABLES);
    let half = HALF as u128;
    let sum = ((DEGREE as u128) << record_variables) * half * half;
    sum.div_ceil(Q as u128) as u64
}

// The first family: the magnitude of `I - v - q V` is below the modulus of
// the check, with `v` any integer of `RESIDUE_BITS` bits and `V` any integer
// of `QUOTIENT_BITS` bits after their shifts, and the quotient of honest
// cells fits its bits.
const _: () = {
    let params = ParameterSet::MlDsa44.params();
    let cells = (params.l() * RING_DEGREE) as u128;
    assert!(params.k() == params.l());
    let weighted = HALF as u128 * (cells * (RESPONSE_LIMIT + LIFTED_LIMIT) + RING_DEGREE as u128);
    let split = RESIDUE_SHIFT as u128 + Q as u128 * QUOTIENT_LIMIT as u128;
    assert!(weighted + split < CHECK_MODULUS);
    assert!((weighted + HALF as u128) / (Q as u128) < QUOTIENT_LIMIT as u128);
    // The integer itself fits the 64-bit sums of `record_integers`.
    assert!(weighted < 1 << 62);
};

// The second family: the magnitude of `sum Omega v - T_t - q V2_t` is below
// the modulus of the check, with `v` any integer of `RESIDUE_BITS` bits
// after the shift.
const _: () = {
    let terms = (DEGREE as u128) << MAX_RECORD_VARIABLES;
    let weighted = terms * HALF as u128 * RESIDUE_SHIFT as u128;
    let quotient = Q as u128 * quotient_bound(MAX_RECORD_VARIABLES) as u128;
    assert!(weighted + (Q as u128 - 1) + quotient < CHECK_MODULUS);
};

// A centred residue fits its bits.
const _: () = assert!(HALF < RESIDUE_SHIFT);

/// The lift of a residue in `[0, q)` to `[-(q - 1) / 2, (q - 1) / 2]`.
#[inline]
#[must_use]
pub const fn centred(word: u32) -> i32 {
    debug_assert!(word < Q);
    let word = word as i32;
    if word > HALF {
        word - Q as i32
    } else {
        word
    }
}

/// `(v, V)` with `value = v + q V` and `v` the centred residue of `value`.
#[inline]
#[must_use]
pub fn split(value: i64) -> (i32, i64) {
    let modulus = i64::from(Q);
    let mut residue = value.rem_euclid(modulus);
    if residue > i64::from(HALF) {
        residue -= modulus;
    }
    (residue as i32, (value - residue) / modulus)
}

/// The values `psi_s`: slot `s` of the transform of the polynomial `X`.
fn slot_roots() -> [u32; RING_DEGREE] {
    let mut monomial = [0_i32; RING_DEGREE];
    monomial[1] = 1;
    slot_residues(&monomial)
}

/// The transposed transform of 256 elements: entry `j` is
/// `sum_s values[s] psi_s^j`.
///
/// Panics if `values` does not hold 256 elements.
#[must_use]
pub fn transposed(values: &[Ext6]) -> Vec<Ext6> {
    assert_eq!(values.len(), RING_DEGREE);
    let roots = slot_roots();
    let words: Vec<[u32; DEGREE]> = values.iter().map(Ext6::words).collect();
    let mut powers = [1_u32; RING_DEGREE];
    (0..RING_DEGREE)
        .map(|_| {
            // 256 products of two residues a coordinate: below 2^54.
            let mut sums = [0_u64; DEGREE];
            for ((word, power), &root) in words.iter().zip(powers.iter_mut()).zip(&roots) {
                for (sum, &coordinate) in sums.iter_mut().zip(word) {
                    *sum += u64::from(coordinate) * u64::from(*power);
                }
                *power = reduce46(u64::from(*power) * u64::from(root));
            }
            Ext6::from_sums(&sums)
        })
        .collect()
}

/// The centred lifts of the coordinates of `elements`, coordinate `t` of
/// element `cell` at `t * elements.len() + cell`.
fn lifts(elements: &[Ext6]) -> Vec<i32> {
    let mut out = Vec::with_capacity(DEGREE * elements.len());
    for coordinate in 0..DEGREE {
        out.extend(
            elements
                .iter()
                .map(|element| centred(element.words()[coordinate])),
        );
    }
    out
}

/// The public integer weights of the cells of one record, for the six
/// coordinates of an element: the same for every record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnWeights {
    cells: usize,
    response: Vec<i32>,
    lifted: Vec<i32>,
    sampled: Vec<i32>,
}

impl ColumnWeights {
    /// The weights for the equality weights `low` of the point's block and
    /// slot coordinates, block `b` and slot `s` at `b * 256 + s`, and for
    /// the pair `scales = [alpha, alpha']`.
    ///
    /// Panics if the length of `low` is zero or no multiple of 256.
    #[must_use]
    pub fn new(low: &[Ext6], scales: [Ext6; 2]) -> Self {
        assert!(!low.is_empty() && low.len().is_multiple_of(RING_DEGREE));
        let response: Vec<Ext6> = low
            .as_chunks::<RING_DEGREE>()
            .0
            .iter()
            .flat_map(|row| transposed(row))
            .collect();
        let lifted: Vec<Ext6> = response.iter().map(|&g| scales[0] * g).collect();
        let sampled: Vec<Ext6> = response[..RING_DEGREE]
            .iter()
            .map(|&g| scales[1] * g)
            .collect();
        Self {
            cells: low.len(),
            response: lifts(&response),
            lifted: lifts(&lifted),
            sampled: lifts(&sampled),
        }
    }

    /// Cells of the response and of the lifted commitment of a record.
    #[must_use]
    pub const fn cells(&self) -> usize {
        self.cells
    }

    /// The weights of coordinate `t` on the cells of the response:
    /// `ctr(g[b][j])_t` at `b * 256 + j`.
    #[must_use]
    pub fn response(&self, coordinate: usize) -> &[i32] {
        &self.response[coordinate * self.cells..][..self.cells]
    }

    /// The weights of coordinate `t` on the cells of the lifted commitment:
    /// `ctr(alpha g[a][j])_t` at `a * 256 + j`.
    #[must_use]
    pub fn lifted(&self, coordinate: usize) -> &[i32] {
        &self.lifted[coordinate * self.cells..][..self.cells]
    }

    /// The weights of coordinate `t` on the 256 cells of the challenge:
    /// `ctr(alpha' g[0][j])_t` at `j`.
    #[must_use]
    pub fn sampled(&self, coordinate: usize) -> &[i32] {
        &self.sampled[coordinate * RING_DEGREE..][..RING_DEGREE]
    }

    /// The six integers `I_t` of one record: the weighted sums of its
    /// cells. `response` and `lifted` hold the cells of the response and of
    /// the lifted commitment with its constant, `sampled` the 256 cells of
    /// the challenge. The cells are integers within the ranges of the
    /// relation, for which no sum leaves 64 bits.
    ///
    /// Panics if a slice does not have the length of its weights.
    #[must_use]
    pub fn record_integers(
        &self,
        response: &[i32],
        lifted: &[i32],
        sampled: &[i32],
    ) -> [i64; DEGREE] {
        assert_eq!(response.len(), self.cells);
        assert_eq!(lifted.len(), self.cells);
        assert_eq!(sampled.len(), RING_DEGREE);
        core::array::from_fn(|coordinate| {
            dot(self.response(coordinate), response)
                + dot(self.lifted(coordinate), lifted)
                + dot(self.sampled(coordinate), sampled)
        })
    }
}

/// `sum_j weights[j] cells[j]` over the integers.
#[inline]
fn dot(weights: &[i32], cells: &[i32]) -> i64 {
    weights
        .iter()
        .zip(cells)
        .map(|(&weight, &cell)| i64::from(weight) * i64::from(cell))
        .sum()
}

/// The weights of the six residues of one record in the six identities on
/// the coordinates of `T`: entry `[t][u]` is the centred lift of
/// coordinate `t` of `factor x^u`, with `factor` the equality weight of the
/// record at the point's record coordinates. The bit test verifier evaluates
/// the eleven diagonals of this matrix directly. A unit test compares its
/// result with this function entry by entry.
#[must_use]
pub fn factor_lifts(factor: Ext6) -> [[i32; DEGREE]; DEGREE] {
    let mut out = [[0; DEGREE]; DEGREE];
    let mut words = factor.words();
    for power in 0..DEGREE {
        for (row, &word) in out.iter_mut().zip(&words) {
            row[power] = centred(word);
        }
        // The product with the generator: `x^6` is the non-residue.
        let top = words[DEGREE - 1];
        words.copy_within(0..DEGREE - 1, 1);
        words[0] = reduce46(u64::from(top) * u64::from(NON_RESIDUE));
    }
    debug_assert!((1..DEGREE).all(|t| out[t][1..] == out[t - 1][..DEGREE - 1]));
    out
}

/// What one record adds to the left sides of the six identities on the
/// coordinates of `T`: entry `t` is `sum_u lifts[t][u] residues[u]`.
/// `residues` are integers of at most [`RESIDUE_BITS`] bits in magnitude.
#[must_use]
pub fn combined(lifts: &[[i32; DEGREE]; DEGREE], residues: &[i32; DEGREE]) -> [i64; DEGREE] {
    core::array::from_fn(|coordinate| dot(&lifts[coordinate], residues))
}

/// The six clear quotients `V2_t = (sums[t] - T_t) / q` for the element
/// `target = T`, or `None` when a division is not exact or a quotient
/// leaves 64 bits: the residues behind `sums` are then not those of the
/// records for `target`.
#[must_use]
pub fn clear_quotients(sums: &[i128; DEGREE], target: Ext6) -> Option<[i64; DEGREE]> {
    let modulus = i128::from(Q);
    let words = target.words();
    let mut out = [0; DEGREE];
    for ((quotient, &sum), word) in out.iter_mut().zip(sums).zip(words) {
        let difference = sum - i128::from(word);
        if difference % modulus != 0 {
            return None;
        }
        *quotient = i64::try_from(difference / modulus).ok()?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extension::equality_table;

    const RECORD_VARIABLES: usize = 1;
    const BLOCKS: usize = 4;
    const CELLS: usize = BLOCKS * RING_DEGREE;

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

        /// An integer of magnitude at most `limit`.
        fn signed(&mut self, limit: i64) -> i32 {
            ((self.word() % (2 * limit as u64 + 1)) as i64 - limit) as i32
        }

        fn cells(&mut self, count: usize, limit: i64) -> Vec<i32> {
            (0..count).map(|_| self.signed(limit)).collect()
        }
    }

    /// The transform of every block of 256 cells, each cell reduced modulo
    /// `q` first.
    fn transform(cells: &[i32]) -> Vec<u32> {
        cells
            .as_chunks::<RING_DEGREE>()
            .0
            .iter()
            .flat_map(|block| {
                let reduced: [i32; RING_DEGREE] =
                    core::array::from_fn(|j| block[j].rem_euclid(Q as i32));
                slot_residues(&reduced)
            })
            .collect()
    }

    /// `sum weights[x] values[x]` with residues as values.
    fn weighted(weights: &[Ext6], values: &[u32]) -> Ext6 {
        weights
            .iter()
            .zip(values)
            .fold(Ext6::ZERO, |sum, (&weight, &value)| {
                sum + weight.mul_base(value)
            })
    }

    struct Instance {
        point: Vec<Ext6>,
        scales: [Ext6; 2],
        response: Vec<Vec<i32>>,
        lifted: Vec<Vec<i32>>,
        sampled: Vec<Vec<i32>>,
    }

    impl Instance {
        fn new(seed: u64) -> Self {
            let mut rng = Lcg(seed);
            let records = 1 << RECORD_VARIABLES;
            Self {
                point: rng.elements(RECORD_VARIABLES + 10),
                scales: [rng.element(), rng.element()],
                response: (0..records)
                    .map(|_| rng.cells(CELLS, RESPONSE_LIMIT as i64))
                    .collect(),
                lifted: (0..records)
                    .map(|_| rng.cells(CELLS, LIFTED_LIMIT as i64))
                    .collect(),
                sampled: (0..records).map(|_| rng.cells(RING_DEGREE, 1)).collect(),
            }
        }

        /// `Z + alpha Y + alpha' C` from the transforms of the columns, the
        /// transform of the challenge on block 0 of its record.
        fn target(&self) -> Ext6 {
            let weights = equality_table(&self.point);
            let mut values = [Ext6::ZERO; 3];
            for (record, weights) in weights.as_chunks::<CELLS>().0.iter().enumerate() {
                values[0] = values[0] + weighted(weights, &transform(&self.response[record]));
                values[1] = values[1] + weighted(weights, &transform(&self.lifted[record]));
                values[2] = values[2]
                    + weighted(&weights[..RING_DEGREE], &transform(&self.sampled[record]));
            }
            values[0] + self.scales[0] * values[1] + self.scales[1] * values[2]
        }

        /// The residues and the quotients of every record, and the sums of
        /// the six identities on the coordinates of the target.
        fn integers(&self) -> (Vec<[i32; DEGREE]>, Vec<[i64; DEGREE]>, [i128; DEGREE]) {
            let weights = ColumnWeights::new(
                &equality_table(&self.point[RECORD_VARIABLES..]),
                self.scales,
            );
            let factors = equality_table(&self.point[..RECORD_VARIABLES]);
            let mut residues = Vec::new();
            let mut quotients = Vec::new();
            let mut sums = [0_i128; DEGREE];
            for (record, &factor) in factors.iter().enumerate() {
                let integers = weights.record_integers(
                    &self.response[record],
                    &self.lifted[record],
                    &self.sampled[record],
                );
                let parts = integers.map(split);
                let residue = parts.map(|(residue, _)| residue);
                for (sum, term) in sums
                    .iter_mut()
                    .zip(combined(&factor_lifts(factor), &residue))
                {
                    *sum += i128::from(term);
                }
                residues.push(residue);
                quotients.push(parts.map(|(_, quotient)| quotient));
            }
            (residues, quotients, sums)
        }
    }

    #[test]
    fn the_transposed_transform_is_the_transform_under_a_weight() {
        let mut rng = Lcg(3);
        let weights = rng.elements(RING_DEGREE);
        let cells = rng.cells(RING_DEGREE, i64::from(HALF));
        let direct = weighted(&weights, &transform(&cells));
        let through = transposed(&weights)
            .iter()
            .zip(&cells)
            .fold(Ext6::ZERO, |sum, (&g, &cell)| {
                sum + g.mul_base(cell.rem_euclid(Q as i32) as u32)
            });
        assert_eq!(direct, through);
    }

    #[test]
    fn a_split_is_a_centred_residue_and_an_exact_quotient() {
        for value in [
            0_i64,
            1,
            -1,
            i64::from(HALF),
            i64::from(HALF) + 1,
            -i64::from(HALF) - 1,
            i64::from(Q) * 5 + 7,
            -i64::from(Q) * 5 - 7,
            1 << 58,
            -(1 << 58),
        ] {
            let (residue, quotient) = split(value);
            assert!(residue.abs() <= HALF);
            assert_eq!(i64::from(residue) + i64::from(Q) * quotient, value);
        }
        assert_eq!(centred(0), 0);
        assert_eq!(centred(HALF as u32), HALF);
        assert_eq!(centred(HALF as u32 + 1), -HALF);
        assert_eq!(centred(Q - 1), -1);
    }

    #[test]
    fn the_lifts_of_a_factor_are_those_of_its_products_with_the_generator() {
        let mut rng = Lcg(5);
        let factor = rng.element();
        let generator = Ext6::new([0, 1, 0, 0, 0, 0]).expect("words below q");
        let lifts = factor_lifts(factor);
        let mut product = factor;
        #[allow(clippy::needless_range_loop)]
        for power in 0..DEGREE {
            for (coordinate, word) in product.words().into_iter().enumerate() {
                assert_eq!(lifts[coordinate][power], centred(word));
            }
            product = product * generator;
        }
    }

    #[test]
    fn the_integers_of_honest_records_give_the_target() {
        for seed in 1..=4 {
            let instance = Instance::new(seed);
            let (residues, quotients, sums) = instance.integers();
            for (residue, quotient) in residues.iter().zip(&quotients) {
                assert!(residue.iter().all(|residue| residue.abs() <= HALF));
                assert!(quotient
                    .iter()
                    .all(|quotient| quotient.unsigned_abs() <= QUOTIENT_LIMIT));
            }
            let clear = clear_quotients(&sums, instance.target())
                .expect("the residues of the records give the target");
            let bound = quotient_bound(RECORD_VARIABLES as u32);
            assert!(clear
                .iter()
                .all(|quotient| quotient.unsigned_abs() <= bound));
        }
    }

    #[test]
    fn another_target_has_no_clear_quotients() {
        let instance = Instance::new(9);
        let (_, _, sums) = instance.integers();
        let target = instance.target();
        for coordinate in 0..DEGREE {
            let mut words = target.words();
            words[coordinate] = (words[coordinate] + 1) % Q;
            let other = Ext6::new(words).expect("words below q");
            assert_eq!(clear_quotients(&sums, other), None);
        }
    }

    #[test]
    fn a_changed_cell_moves_the_target() {
        let mut instance = Instance::new(11);
        let (_, _, sums) = instance.integers();
        instance.response[1][300] += 1;
        assert_eq!(clear_quotients(&sums, instance.target()), None);
    }

    #[test]
    fn the_bound_of_a_clear_quotient_at_the_stated_sizes() {
        assert_eq!(quotient_bound(15), 411_914_158_081);
        assert_eq!(quotient_bound(16), 823_828_316_161);
        assert_eq!(QUOTIENT_LIMIT, 17_179_869_184);
    }

    // Set, live rows, live columns and number of physical cube coordinates.
    const PROFILES: [(ParameterSet, usize, usize, usize); 3] = [
        (ParameterSet::MlDsa44, 4, 4, 10),
        (ParameterSet::MlDsa65, 6, 5, 11),
        (ParameterSet::MlDsa87, 8, 7, 11),
    ];

    // Recover each coefficient's weight from its forward-transformed unit
    // polynomial. Centre after scaling, before multiplying by the cell.
    fn centred_prefix_dot(low: &[Ext6], scale: Ext6, cells: &[i32]) -> [i64; DEGREE] {
        assert_eq!(low.len(), cells.len());
        let mut sums = [0_i64; DEGREE];
        for power in 0..RING_DEGREE {
            let mut unit = [0; RING_DEGREE];
            unit[power] = 1;
            let slots = slot_residues(&unit);
            let blocks = low.as_chunks::<RING_DEGREE>().0.iter();
            for (block, values) in blocks.zip(cells.as_chunks::<RING_DEGREE>().0) {
                let weight = scale * weighted(block, &slots);
                for (sum, word) in sums.iter_mut().zip(weight.words()) {
                    let half = (Q - 1) / 2;
                    let signed = i64::from((word + half) % Q) - i64::from(half);
                    *sum += signed * i64::from(values[power]);
                }
            }
        }
        sums
    }

    #[test]
    fn first_reduction_uses_live_row_and_column_prefixes() {
        let mut rng = Lcg(17);
        for (set, rows, columns, variables) in PROFILES {
            let low = equality_table(&rng.elements(variables));
            let scales = [rng.element(), rng.element()];
            let weights = ColumnWeights::for_params(set.params(), &low, scales);
            assert_eq!(weights.cells(), low.len());
            if set == ParameterSet::MlDsa44 {
                assert_eq!(weights, ColumnWeights::new(&low, scales));
            }
            let response = rng.cells(low.len(), 31);
            let lifted = rng.cells(low.len(), 63);
            let sampled = rng.cells(RING_DEGREE, 1);
            let zero = vec![0; low.len()];
            let zero_sampled = [0; RING_DEGREE];
            let column_end = columns * RING_DEGREE;
            let row_end = rows * RING_DEGREE;
            assert_eq!(
                weights.record_integers(&response, &zero, &zero_sampled),
                centred_prefix_dot(&low[..column_end], Ext6::ONE, &response[..column_end])
            );
            assert_eq!(
                weights.record_integers(&zero, &lifted, &zero_sampled),
                centred_prefix_dot(&low[..row_end], scales[0], &lifted[..row_end])
            );
            assert_eq!(
                weights.record_integers(&zero, &zero, &sampled),
                centred_prefix_dot(&low[..RING_DEGREE], scales[1], &sampled)
            );
        }
    }

    #[test]
    fn native_terminal_zeros_dead_blocks() {
        for (set, rows, columns, variables) in PROFILES {
            let low = equality_table(&vec![Ext6::from_base(2); variables]);
            let scales = [Ext6::reduced([3; DEGREE]), Ext6::reduced([5; DEGREE])];
            let weights = ColumnWeights::for_params(set.params(), &low, scales);
            let blocks = low.len() / RING_DEGREE;
            // One constant polynomial per block gives a nonzero projection
            // on the extra row or rows in either wrong prefix at 65.
            let mut constants = vec![0; low.len()];
            for block in constants.as_chunks_mut::<RING_DEGREE>().0 {
                block[0] = 1;
            }
            let slots = transform(&constants);
            for coordinate in 0..DEGREE {
                let sampled: Vec<_> = weights.sampled_padded(coordinate).collect();
                let views = [
                    (columns, rows, Ext6::ONE, weights.response(coordinate)),
                    (rows, blocks, scales[0], weights.lifted(coordinate)),
                    (1, 1, scales[1], sampled.as_slice()),
                ];
                for (live, wrong, scale, plane) in views {
                    let end = live * RING_DEGREE;
                    assert_eq!(plane.len(), low.len());
                    assert!(plane[end..].iter().all(|&weight| weight == 0));
                    let project = |end| scale * weighted(&low[..end], &slots[..end]);
                    let expected = project(end);
                    if set == ParameterSet::MlDsa65 && wrong != live {
                        assert_ne!(expected, project(wrong * RING_DEGREE));
                    }
                    let mut backing = constants.clone();
                    backing[end..].fill(0);
                    let honest = dot(plane, &backing);
                    let word = i64::from(expected.words()[coordinate]);
                    assert_eq!(honest.rem_euclid(i64::from(Q)), word);
                    backing[end..].fill(37);
                    assert_eq!(dot(plane, &backing), honest);
                }
            }
        }
    }
}

mod set_limits {
    use super::{
        ParameterSet, CHECK_MODULUS, HALF, LIFTED_LIMIT, Q, QUOTIENT_BITS, QUOTIENT_LIMIT,
        RESIDUE_SHIFT, RESPONSE_LIMIT, RING_DEGREE,
    };

    const fn response_limit(set: ParameterSet) -> u128 {
        let params = set.params();
        (params.gamma1() - params.beta() - 1) as u128
    }

    // For ML-DSA-65 and ML-DSA-87, assume the response planes cover twice
    // the response shift, the low planes cover gamma2 - 1, and the lift
    // adds 1 - gamma2.
    // Adding the magnitudes of the parts separately gives a loose cell bound.
    const fn lifted_limit(set: ParameterSet) -> u128 {
        let params = set.params();
        let gamma2 = params.gamma2() as u128;
        let low_range = gamma2 - 1;
        2 * gamma2 * (1 << params.w1_bits()) + gamma2 + low_range + 1 + (gamma2 - 1)
    }

    // Returns first-family no-wrap, honest quotient fit and accumulator fit, in order.
    const fn first_family_with_limits(
        response_cells: u128,
        lifted_cells: u128,
        response: u128,
        lifted: u128,
        quotient_bits: u32,
    ) -> (bool, bool, bool) {
        let weighted = HALF as u128
            * (response_cells * response + lifted_cells * lifted + RING_DEGREE as u128);
        let quotient_limit = 1_u128 << (quotient_bits - 1);
        let split = RESIDUE_SHIFT as u128 + Q as u128 * quotient_limit;
        (
            weighted + split < CHECK_MODULUS,
            (weighted + HALF as u128) / (Q as u128) < quotient_limit,
            weighted < 1 << 62,
        )
    }

    const fn first_family(
        set: ParameterSet,
        response_cells: u128,
        lifted_cells: u128,
        quotient_bits: u32,
    ) -> (bool, bool, bool) {
        first_family_with_limits(
            response_cells,
            lifted_cells,
            response_limit(set),
            lifted_limit(set),
            quotient_bits,
        )
    }

    const _: () = {
        let set = ParameterSet::MlDsa44;
        let cells = (set.params().l() * RING_DEGREE) as u128;
        assert!(response_limit(set) == RESPONSE_LIMIT);
        assert!(lifted_limit(set) == 12_475_391);
        assert!(lifted_limit(set) <= LIFTED_LIMIT);
        assert!(1_u128 << (QUOTIENT_BITS - 1) == QUOTIENT_LIMIT as u128);
        let (no_wrap, fits, accumulates) =
            first_family_with_limits(cells, cells, RESPONSE_LIMIT, LIFTED_LIMIT, QUOTIENT_BITS);
        assert!(no_wrap && fits && accumulates);
        let (no_wrap, fits, accumulates) = first_family(set, cells, cells, QUOTIENT_BITS);
        assert!(no_wrap && fits && accumulates);
    };

    const _: () = {
        let cells = 2_048;
        let sets = [ParameterSet::MlDsa65, ParameterSet::MlDsa87];
        let mut i = 0;
        while i < sets.len() {
            let set = sets[i];
            assert!(lifted_limit(set) == 9_166_079);
            let (no_wrap, fits, accumulates) = first_family(set, cells, cells, QUOTIENT_BITS);
            assert!(no_wrap && fits && accumulates);
            let (_, fits, _) = first_family(set, cells, cells, QUOTIENT_BITS - 1);
            assert!(!fits);

            // Carrying the 44 multiplier over makes the honest bound too large.
            let literal = 129 * 2 * set.params().gamma2() as u128 + 1;
            let (_, fits, _) =
                first_family_with_limits(cells, cells, response_limit(set), literal, QUOTIENT_BITS);
            assert!(!fits);
            i += 1;
        }
    };
}

/// Response magnitude and additive lifted-cell limit for the integer
/// certificate. The lift entries are pinned by the three `set_limits`
/// assertions above. The response is the native signed interval radius.
#[inline]
#[must_use]
pub const fn record_cell_limits(set: ParameterSet) -> (u128, u128) {
    let params = set.params();
    let response = params.gamma1() - params.beta() - 1;
    let lift = match set {
        ParameterSet::MlDsa44 => 12_475_391,
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => 9_166_079,
    };
    (response as u128, lift)
}

#[inline]
const fn live_record_fits(rows: usize, columns: usize, response: u128, lift: u128) -> bool {
    let ring = RING_DEGREE as u128;
    let responses = ring * columns as u128;
    let lifts = ring * rows as u128;
    let weighted = HALF as u128 * (responses * response + lifts * lift + ring);
    let residual = weighted + RESIDUE_SHIFT as u128 + Q as u128 * QUOTIENT_LIMIT as u128;
    residual < CHECK_MODULUS
        && (weighted + HALF as u128) / (Q as u128) < QUOTIENT_LIMIT as u128
        && weighted < 1 << 62
}

#[inline]
const fn second_family_fits(terms_per_record: u128, variables: u32) -> bool {
    let terms = terms_per_record << variables;
    // Evaluate the arithmetic also at 17, beyond quotient_bound's input contract.
    let honest = terms * (HALF as u128) * (HALF as u128);
    let cap = honest.div_ceil(Q as u128);
    let committed = terms * (HALF as u128) * (RESIDUE_SHIFT as u128);
    terms_per_record == DEGREE as u128
        && committed + (Q as u128 - 1) + Q as u128 * cap < CHECK_MODULUS
        && (variables > MAX_RECORD_VARIABLES || cap == quotient_bound(variables) as u128)
}

#[inline]
const fn delayed_sums_fit(rows: u128, columns: u128, fold: u128, bind: u128) -> bool {
    let word = Q as u128 - 1;
    let product = word * word;
    let live = RING_DEGREE as u128 * rows;
    let fold_bits = if rows == 4 { 50 } else { 51 };
    let dot_bits = if rows == 4 { 56 } else { 57 };
    fold * rows * product < 1 << fold_bits
        && fold * rows * word * ((1 << 24) - 1) < 1 << (fold_bits + 1)
        && (columns + 1) * product < 1 << 49
        && live * product < 1 << dot_bits
        && bind * product < 1 << 55
}

#[inline]
const fn lazy_sums_fit(lazy_terms: u128, weight_rows: u128) -> bool {
    let word = Q as u128 - 1;
    lazy_terms * word * word < 1 << 55 && weight_rows * word * word < 1 << 49
}

/// Integer bounds for one native shape. Dead blocks contribute zero to
/// each view, and the challenge occupies one ring polynomial.
#[inline]
#[must_use]
pub const fn native_bounds_hold(set: ParameterSet, rows: usize, columns: usize) -> bool {
    let params = set.params();
    let (response, triangle) = record_cell_limits(set);
    let lift = match set {
        ParameterSet::MlDsa44 => LIFTED_LIMIT,
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => triangle,
    };
    rows == params.k()
        && columns == params.l()
        && live_record_fits(rows, columns, response, lift)
        && second_family_fits(DEGREE as u128, MAX_RECORD_VARIABLES)
        && delayed_sums_fit(rows as u128, columns as u128, 4, 512)
        && lazy_sums_fit(511, 8)
}

const _: () = {
    let shapes = [
        (ParameterSet::MlDsa44, 4, 4, 130_993, 27),
        (ParameterSet::MlDsa65, 6, 5, 524_091, 39),
        (ParameterSet::MlDsa87, 8, 7, 524_167, 51),
    ];
    assert!(QUOTIENT_BITS == 35 && RESIDUE_BITS == 23 && HALF < RESIDUE_SHIFT);
    assert!(RING_DEGREE == 256 && DEGREE == 6 && MAX_RECORD_VARIABLES == 16);
    assert!(!second_family_fits(6, 17));
    let mut i = 0;
    while i < shapes.len() {
        let (set, rows, columns, shift, requests) = shapes[i];
        assert!(record_cell_limits(set).0 == shift);
        assert!(native_bounds_hold(set, rows, columns));
        let count = RING_DEGREE * rows + MAX_RECORD_VARIABLES as usize - 2;
        assert!(crate::quotient_native::draw_blocks(count) == requests);
        i += 1;
    }
};

impl ColumnWeights {
    /// Weights on the padded block-and-slot cube. Each response plane uses
    /// the first `l` blocks and each lifted plane uses the first `k` blocks.
    /// The challenge uses block zero, with its full plane available through
    /// [`Self::sampled_padded`].
    ///
    /// # Panics
    ///
    /// Panics unless `low` holds 256 equality weights per padded block.
    #[inline]
    #[must_use]
    pub fn for_params(
        params: &dovetail_mldsa::params::Params,
        low: &[Ext6],
        scales: [Ext6; 2],
    ) -> Self {
        let blocks = params.k().max(params.l()).next_power_of_two();
        let cells = blocks * RING_DEGREE;
        assert_eq!(low.len(), cells);
        let mut weights = Self::new(low, scales);
        for (plane, live) in [
            (&mut weights.response, params.l()),
            (&mut weights.lifted, params.k()),
        ] {
            for coordinate in plane.chunks_exact_mut(cells) {
                coordinate[live * RING_DEGREE..].fill(0);
            }
        }
        weights
    }

    /// The centred sampled weights of one coordinate on the full physical
    /// cube, with a zero weight at every cell after block zero.
    ///
    /// # Panics
    ///
    /// Panics if `coordinate` is outside the extension degree.
    #[inline]
    pub fn sampled_padded(&self, coordinate: usize) -> impl Iterator<Item = i32> + '_ {
        self.sampled(coordinate)
            .iter()
            .copied()
            .chain(core::iter::repeat_n(0, self.cells - RING_DEGREE))
    }
}

const _: () = {
    let rows = crate::quotient_native::MAX_ROWS;
    assert!(rows == ParameterSet::MlDsa87.params().k());
    assert!(rows.is_power_of_two());
    assert!(lazy_sums_fit(511, 1 << rows.ilog2()));
};

const LAZY_TERMS: u128 = {
    let limit = crate::quotient_native::LAZY_TERMS;
    assert!(limit == 511);
    // The pinned count is all low ones. Form the same mask at the proof width.
    (1_u128 << limit.trailing_ones()) - 1
};

const _: () = {
    let rows = crate::quotient_native::MAX_ROWS;
    assert!(lazy_sums_fit(LAZY_TERMS, 8));
    assert!(lazy_sums_fit(LAZY_TERMS, 1 << rows.ilog2()));
};

#[cfg(test)]
mod envelope_tests {
    use super::*;

    #[test]
    fn the_legacy_lift_loses_the_live_quotient_certificate() {
        let set = ParameterSet::MlDsa65;
        let (response, _) = record_cell_limits(set);
        let legacy = 129 * 2 * u128::from(set.params().gamma2()) + 1;
        assert!(!live_record_fits(6, 5, response, legacy));
    }

    #[test]
    fn seventeen_record_variables_exceed_the_second_residual() {
        assert!(!second_family_fits(6, 17));
    }

    #[test]
    fn an_extra_row_exceeds_the_wide_fold_envelope() {
        assert!(!native_bounds_hold(ParameterSet::MlDsa65, 7, 5));
        assert!(!delayed_sums_fit(9, 7, 4, 512));
        assert!(!lazy_sums_fit(511, 9));
    }
}
