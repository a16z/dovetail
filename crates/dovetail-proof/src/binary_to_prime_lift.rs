//! A parity bridge from GF(2^128) to the prime field.
//!
//! A table of bits `U` on a cube of `m` variables has the binary claim
//! `y = sum_x eq(r, x) U(x)` in GF(2^128). The cube is split into three
//! chunks of variables, so `eq(r, x)` is a product of three chunk factors.
//! Each factor's 128 polynomial-basis coefficients are read as a 0/1 integer
//! polynomial of degree at most 127, its lift. The prover row computes the
//! integer polynomial `C(X) = sum_x lift_1 lift_2 lift_3 U(x)`, of degree at
//! most 381. The verifier row decodes 382 canonical prime-field limbs, checks
//! that `C` reduced modulo 2 and then modulo `x^128 + x^7 + x^2 + x + 1`
//! equals `y`, evaluates `C` at an extension point `xi`, and evaluates the
//! multilinear extension of the weight `x -> lift_1 lift_2 lift_3` at `xi`.
//!
//! Layout. Bit `x` of the table is bit `x % 64` of word `x / 64`. Variable
//! `i` of the point is bit `i` of `x`. The first chunk is the low variables,
//! the third chunk the high ones.
//!
//! The module commits nothing, opens nothing, runs no sum-check and touches
//! no transcript: the claim `sum_x weight(x) U(x) = C(xi)` is left to its
//! caller, and so are the order of the message and of the draw of `xi`, the
//! proof that `U` is a table of bits, and its commitment. The parity check
//! says nothing of a table that is not of bits or of a message read before
//! `r` is fixed.

use crate::field::{Ext2, Fp, Gf128, MODULUS};
use jolt_field::{ExtField, One, Ring, Zero};

#[cfg(test)]
mod tests;

/// Coefficients in the lift of one field element.
pub const LIFT_TERMS: usize = 128;
/// Coefficients of the product of two lifts.
pub const INNER_TERMS: usize = 2 * LIFT_TERMS - 1;
/// Coefficients of the product of three lifts: degree at most `3 * 127`.
pub const COEFFICIENTS: usize = 3 * (LIFT_TERMS - 1) + 1;
/// Encoded message: one canonical eight-byte prime-field limb per coefficient.
pub const MESSAGE_BYTES: usize = 8 * COEFFICIENTS;
/// Largest admitted cube.
pub const MAX_VARIABLES: usize = 32;
/// Largest number of exponent triples in `[0, 127]^3` with one fixed sum.
///
/// The number of triples with sum `k` is the coefficient of `X^k` in
/// `(1 + X + ... + X^127)^3`. By inclusion and exclusion it is
/// `C(k + 2, 2) - 3 C(k - 126, 2)` for `128 <= k <= 254`, largest at
/// `k = 190` and `k = 191`: `C(192, 2) - 3 C(64, 2) = 18336 - 6048`.
pub const MAX_EXPONENT_TRIPLES: u64 = 12_288;

const WORD_VARIABLES: usize = 6;
const LIFT_BYTES: usize = LIFT_TERMS / 8;

/// A refusal of the bridge's prover or verifier row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BridgeError {
    /// The chunk widths, the table or a point do not fit the shape.
    Shape,
    /// The message is not exactly [`MESSAGE_BYTES`] long.
    Length,
    /// A limb of the message is not below the prime modulus.
    NonCanonical,
    /// The message's parity image differs from the binary claim.
    Parity,
}

impl core::fmt::Display for BridgeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Shape => "parity bridge shape mismatch",
            Self::Length => "parity bridge message length",
            Self::NonCanonical => "noncanonical parity bridge coefficient",
            Self::Parity => "parity bridge image differs from the binary claim",
        })
    }
}
impl std::error::Error for BridgeError {}

/// The three chunk widths of the cube, low variables first.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Shape {
    first: usize,
    second: usize,
    third: usize,
}

impl Shape {
    /// Admit chunk widths whose exact integer sums fit their accumulators.
    ///
    /// The first chunk covers whole words. A row of the first chunk has at
    /// most `2^first` one bits, so each of its 128 counts is at most
    /// `2^first`. For a fixed second chunk, coefficient `j` of the sum over
    /// the third chunk of count polynomial times lift has at most 128 pairs
    /// of exponents per third-chunk value, so it is at most
    /// `2^(first + third + 7)`; `first + third + 7 <= 31` keeps it in a
    /// `u32`. A final coefficient is at most [`Self::coefficient_bound`],
    /// below `2^46` for at most [`MAX_VARIABLES`] variables, so a `u64` sum
    /// and every partial sum of it are exact and below the prime modulus.
    pub const fn new(first: usize, second: usize, third: usize) -> Result<Self, BridgeError> {
        let Some(row_bits) = first.checked_add(third) else {
            return Err(BridgeError::Shape);
        };
        if first < WORD_VARIABLES || row_bits > 31 - 7 || second > MAX_VARIABLES - row_bits {
            return Err(BridgeError::Shape);
        }
        Ok(Self {
            first,
            second,
            third,
        })
    }

    /// Variables of the cube.
    #[must_use]
    pub const fn variables(self) -> usize {
        self.first + self.second + self.third
    }

    /// Variables of the first chunk, the low ones.
    #[must_use]
    pub const fn first(self) -> usize {
        self.first
    }

    /// Variables of the second chunk.
    #[must_use]
    pub const fn second(self) -> usize {
        self.second
    }

    /// Variables of the third chunk, the high ones.
    #[must_use]
    pub const fn third(self) -> usize {
        self.third
    }

    /// The three chunk widths, low variables first.
    #[must_use]
    pub const fn widths(self) -> [usize; 3] {
        [self.first, self.second, self.third]
    }

    /// Packed words of the table.
    #[must_use]
    pub const fn words(self) -> usize {
        1 << (self.variables() - WORD_VARIABLES)
    }

    /// Upper bound of every coefficient of the true polynomial.
    ///
    /// Each cube point contributes, to the coefficient of `X^k`, the number
    /// of exponent triples with sum `k` whose three lift coefficients are
    /// one; that is at most [`MAX_EXPONENT_TRIPLES`], and there are
    /// `2^variables` points with a table bit of at most one.
    #[must_use]
    pub const fn coefficient_bound(self) -> u64 {
        MAX_EXPONENT_TRIPLES << self.variables()
    }

    /// Packed words in one row of the first chunk.
    #[must_use]
    pub const fn row_words(self) -> usize {
        1 << (self.first - WORD_VARIABLES)
    }
}

const _: () = {
    assert!((MAX_EXPONENT_TRIPLES << 31) < (1 << 45));
    assert!((MAX_EXPONENT_TRIPLES << MAX_VARIABLES) < (1 << 46) && (1 << 46) < MODULUS);
};

/// LSB-first equality table in characteristic two: `1 + r` at bit zero.
///
/// Both rows use this on individual chunks of an admitted [`Shape`].
#[doc(hidden)]
#[must_use]
pub fn equality_table(point: &[Gf128]) -> Vec<Gf128> {
    let mut table = vec![Gf128::ZERO; 1 << point.len()];
    table[0] = Gf128::ONE;
    for (variable, &coordinate) in point.iter().enumerate() {
        let (low, high) = table.split_at_mut(1 << variable);
        for (low, high) in low.iter_mut().zip(high) {
            *high = *low * coordinate;
            *low += *high;
        }
    }
    table
}

/// Encode coefficients below the prime modulus as canonical limbs.
///
/// # Panics
/// Panics for a coefficient that is not below the modulus; the prover row's
/// coefficients are below `2^46`.
#[must_use]
pub fn encode(coefficients: &[u64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 * coefficients.len());
    for &coefficient in coefficients {
        assert!(coefficient < MODULUS);
        bytes.extend_from_slice(&coefficient.to_le_bytes());
    }
    bytes
}

/// A decoded message: each coefficient is the unique integer in `[0, p)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Coefficients(Vec<u64>);

impl Coefficients {
    /// Decode exactly [`COEFFICIENTS`] limbs and refuse any limb not below `p`.
    ///
    /// The refusal is what makes the parity image a function of the field
    /// elements: `c` and `c + p` are one field element with opposite
    /// parities, because `p` is odd. The parity is read from the checked
    /// limb itself, never from a reduced or internal form of the element.
    pub fn decode(bytes: &[u8]) -> Result<Self, BridgeError> {
        if bytes.len() != MESSAGE_BYTES {
            return Err(BridgeError::Length);
        }
        let mut limbs = Vec::with_capacity(COEFFICIENTS);
        for chunk in bytes.as_chunks::<8>().0 {
            let limb = u64::from_le_bytes(*chunk);
            if limb >= MODULUS {
                return Err(BridgeError::NonCanonical);
            }
            limbs.push(limb);
        }
        Ok(Self(limbs))
    }

    /// The integer coefficients, constant term first.
    #[must_use]
    pub fn integers(&self) -> &[u64] {
        &self.0
    }

    /// Reduce modulo 2, then modulo `x^128 + x^7 + x^2 + x + 1`.
    #[must_use]
    pub fn parity_image(&self) -> Gf128 {
        let mut words = [0_u64; COEFFICIENTS.div_ceil(64)];
        for (term, &coefficient) in self.0.iter().enumerate() {
            words[term / 64] |= (coefficient & 1) << (term % 64);
        }
        // x^term = x^(term - 128) (x^7 + x^2 + x + 1); a target of a high
        // term is a lower term, so one descending pass clears every high term.
        for term in (LIFT_TERMS..COEFFICIENTS).rev() {
            if (words[term / 64] >> (term % 64)) & 1 == 1 {
                words[term / 64] ^= 1 << (term % 64);
                for tap in [0, 1, 2, 7] {
                    let target = term - LIFT_TERMS + tap;
                    words[target / 64] ^= 1 << (target % 64);
                }
            }
        }
        Gf128::new(words[0], words[1])
    }

    /// Evaluate the polynomial at an extension point.
    #[must_use]
    pub fn evaluate(&self, xi: Ext2) -> Ext2 {
        let mut value = Ext2::zero();
        for &limb in self.0.iter().rev() {
            value = value * xi + Ext2::lift_base(Fp::from_u64(limb));
        }
        value
    }
}

/// Decode the message and check its parity image against the binary claim.
pub fn check_message(bytes: &[u8], claim: Gf128) -> Result<Coefficients, BridgeError> {
    let coefficients = Coefficients::decode(bytes)?;
    if coefficients.parity_image() != claim {
        return Err(BridgeError::Parity);
    }
    Ok(coefficients)
}

// Entry `256 * b + v` is the sum of `xi^(8 b + j)` over the one bits `j` of `v`.
fn lift_tables(xi: Ext2) -> Vec<Ext2> {
    let mut tables = vec![Ext2::zero(); 256 * LIFT_BYTES];
    let mut power = Ext2::one();
    for byte in 0..LIFT_BYTES {
        let base = 256 * byte;
        for bit in 0..8 {
            let span = 1 << bit;
            for low in 0..span {
                tables[base + span + low] = tables[base + low] + power;
            }
            power *= xi;
        }
    }
    tables
}

// The lift of one field element evaluated at the point of the tables.
fn lifted_value(tables: &[Ext2], entry: Gf128) -> Ext2 {
    let mut value = Ext2::zero();
    for (position, byte) in entry.to_le_bytes().into_iter().enumerate() {
        value += tables[256 * position + usize::from(byte)];
    }
    value
}

fn multilinear(mut table: Vec<Ext2>, point: &[Ext2]) -> Ext2 {
    for &coordinate in point {
        let half = table.len() / 2;
        for index in 0..half {
            let low = table[2 * index];
            table[index] = low + coordinate * (table[2 * index + 1] - low);
        }
        table.truncate(half);
    }
    table[0]
}

/// The verifier's weight `x -> lift_1 lift_2 lift_3` at one extension point.
pub struct Weight {
    shape: Shape,
    xi: Ext2,
    chunks: [Vec<Ext2>; 3],
}

impl Weight {
    /// Build the three chunk tables of lifts evaluated at `xi`.
    pub fn new(shape: Shape, point: &[Gf128], xi: Ext2) -> Result<Self, BridgeError> {
        if point.len() != shape.variables() {
            return Err(BridgeError::Shape);
        }
        let tables = lift_tables(xi);
        let (first, rest) = point.split_at(shape.first);
        let (second, third) = rest.split_at(shape.second);
        let chunks: [Vec<Ext2>; 3] = [first, second, third].map(|chunk| {
            equality_table(chunk)
                .into_iter()
                .map(|entry| lifted_value(&tables, entry))
                .collect()
        });
        Ok(Self { shape, xi, chunks })
    }

    /// The chunk widths of the cube of the weight.
    #[must_use]
    pub const fn shape(&self) -> Shape {
        self.shape
    }

    /// The extension point of the weight.
    #[must_use]
    pub const fn xi(&self) -> Ext2 {
        self.xi
    }

    /// The factor of the first chunk at each of its values.
    #[must_use]
    pub fn first(&self) -> &[Ext2] {
        &self.chunks[0]
    }

    /// The product of the factors of the second and third chunks: entry `j`
    /// is the factor of every cube point `x` with `x >> first == j`, so the
    /// weight at `x` is the first chunk's factor at the low variables of `x`
    /// times entry `j`.
    #[must_use]
    pub fn upper(&self) -> Vec<Ext2> {
        let mut upper = Vec::with_capacity(self.chunks[1].len() * self.chunks[2].len());
        for &third in &self.chunks[2] {
            for &second in &self.chunks[1] {
                upper.push(second * third);
            }
        }
        upper
    }

    /// The weight at one cube point.
    ///
    /// # Panics
    /// Panics for an index outside the cube.
    #[must_use]
    pub fn at(&self, index: usize) -> Ext2 {
        let first = index & ((1 << self.shape.first) - 1);
        let rest = index >> self.shape.first;
        let second = rest & ((1 << self.shape.second) - 1);
        let third = rest >> self.shape.second;
        self.chunks[0][first] * self.chunks[1][second] * self.chunks[2][third]
    }

    /// The multilinear extension of the weight at `point`, extended by zero
    /// to a larger cube whose additional high variables are at `upper`.
    ///
    /// The chunks depend on disjoint variables, so the extension is the
    /// product of the three chunk extensions and of `1 - u` for each
    /// additional coordinate `u`.
    pub fn extension(&self, point: &[Ext2], upper: &[Ext2]) -> Result<Ext2, BridgeError> {
        if point.len() != self.shape.variables() {
            return Err(BridgeError::Shape);
        }
        let (first, rest) = point.split_at(self.shape.first);
        let (second, third) = rest.split_at(self.shape.second);
        let mut value = Ext2::one();
        for &coordinate in upper {
            value *= Ext2::one() - coordinate;
        }
        for (chunk, table) in [first, second, third].into_iter().zip(&self.chunks) {
            value *= multilinear(table.clone(), chunk);
        }
        Ok(value)
    }
}

impl Weight {
    /// The factor of the second chunk at each of its values.
    #[must_use]
    pub fn second(&self) -> &[Ext2] {
        &self.chunks[1]
    }

    /// The factor of the third chunk at each of its values.
    #[must_use]
    pub fn third(&self) -> &[Ext2] {
        &self.chunks[2]
    }
}
