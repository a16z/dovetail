//! Signed integer tables of a prover, in cells of 64 bits, of 16 bits or of
//! one byte.

mod sealed {
    pub trait Sealed {}
    impl Sealed for i64 {}
    impl Sealed for i32 {}
    impl Sealed for i16 {}
    impl Sealed for i8 {}
}

/// A cell of a signed integer table that a reader takes as a 64-bit integer:
/// a signed integer of 64, 32 or 16 bits or of one byte, and no other type.
/// An unsigned integer or a truth value also widens into a 64-bit integer,
/// and neither is a cell of a table here.
pub trait SignedCell: sealed::Sealed + Copy + Into<i64> + Send + Sync {}
impl SignedCell for i64 {}
impl SignedCell for i32 {}
impl SignedCell for i16 {}
impl SignedCell for i8 {}

/// The cells of one signed integer table, in cell order. A table whose
/// values fit 16 bits or one byte may be held in cells of that width; a
/// reader takes every cell as a 64-bit integer, so the forms of a table are
/// read alike. Two tables are equal when they hold equal cells of the same
/// width.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SignedCells<'a> {
    /// Cells of 64 bits.
    Wide(&'a [i64]),
    /// Cells of 16 bits.
    Short(&'a [i16]),
    /// Cells of one byte.
    Narrow(&'a [i8]),
}

impl<'a> SignedCells<'a> {
    /// The number of cells.
    #[must_use]
    pub const fn len(self) -> usize {
        match self {
            Self::Wide(cells) => cells.len(),
            Self::Short(cells) => cells.len(),
            Self::Narrow(cells) => cells.len(),
        }
    }

    /// Whether the table has no cell.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// The cells in order, each as a 64-bit integer.
    pub fn values(self) -> impl Iterator<Item = i64> + 'a {
        let (wide, short, narrow): (&'a [i64], &'a [i16], &'a [i8]) = match self {
            Self::Wide(cells) => (cells, &[], &[]),
            Self::Short(cells) => (&[], cells, &[]),
            Self::Narrow(cells) => (&[], &[], cells),
        };
        wide.iter()
            .copied()
            .chain(short.iter().copied().map(i64::from))
            .chain(narrow.iter().copied().map(i64::from))
    }
}
