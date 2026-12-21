//! Borrowed integer columns for the protocol quotient computation.
/// Integer cells that (Q1) reads, borrowed from the committed columns. Every
/// column has the lane's cell order: coefficient low, module coordinate
/// next, record high. The columns `s`, `delta`, `e` and `w1` have cells of
/// one type `T`, the columns `z` and `L` cells of one type `W`, and the
/// challenge cells of a type `C`.
#[derive(Clone, Copy, Debug)]
pub struct QuotientWitness<'a, T = i64, W = i64, C = i64> {
    /// `z`, the centred response: one padded module vector per record.
    pub response: &'a [W],
    /// `c`, the challenge, 256 cells per record. The committed sampler cell
    /// is `c1 = c + 1`.
    pub challenge: &'a [C],
    /// `s`, the sign bit of the low part.
    pub sign: &'a [T],
    /// `L`, the shifted low part.
    pub low: &'a [W],
    /// `delta`, the hint step.
    pub step: &'a [T],
    /// `e`, the wrap.
    pub wrap: &'a [T],
    /// `w1`, the high part: the content bridge's virtual table.
    pub high: &'a [T],
}
