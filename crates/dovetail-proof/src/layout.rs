//! Coordinate order and physical zero extension, independent of PCS floor policy.
//!
//! Logical tables occupy the initial cells in LSB-first Boolean indexing. A
//! non-power-of-two live length is first padded to its logical Boolean cube;
//! additional physical variables follow the logical coordinates. Fixing those
//! additional coordinates to zero preserves the logical evaluation exactly.

/// Checked layout or point construction failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayoutError {
    /// A table must contain at least one live cell.
    Empty,
    /// A dimension overflows `usize`, or the physical cube is too small.
    Capacity,
    /// The supplied logical point or table has an unexpected length.
    Length,
}
impl core::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Empty => "empty logical table",
            Self::Capacity => "invalid physical cube capacity",
            Self::Length => "layout length mismatch",
        })
    }
}
impl std::error::Error for LayoutError {}

/// A logical point whose first coordinate corresponds to the highest index bit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MsbPoint<F>(Vec<F>);
impl<F> MsbPoint<F> {
    /// Declare the order of a caller-owned logical coordinate vector.
    #[must_use]
    pub fn new(coordinates: Vec<F>) -> Self {
        Self(coordinates)
    }
}

/// A physical point whose first coordinate corresponds to the lowest index bit.
///
/// This type intentionally has no conversion back through [`MsbPoint`]: callers
/// convert once at the bridge boundary and pass this point to the PCS.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LsbPoint<F>(Vec<F>);
impl<F> LsbPoint<F> {
    /// Borrow the LSB-first coordinates, including trailing physical padding.
    #[must_use]
    pub fn coordinates(&self) -> &[F] {
        &self.0
    }
}

/// Live table length and checked logical/physical Boolean cube dimensions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Layout {
    live_cells: usize,
    logical_variables: usize,
    physical_variables: usize,
    physical_cells: usize,
}
impl Layout {
    /// Construct a layout; the physical cube must hold every live cell.
    pub fn new(live_cells: usize, physical_variables: usize) -> Result<Self, LayoutError> {
        if live_cells == 0 {
            return Err(LayoutError::Empty);
        }
        let logical_cells = live_cells
            .checked_next_power_of_two()
            .ok_or(LayoutError::Capacity)?;
        let logical_variables = logical_cells.trailing_zeros() as usize;
        let shift = u32::try_from(physical_variables).map_err(|_| LayoutError::Capacity)?;
        let physical_cells = 1_usize.checked_shl(shift).ok_or(LayoutError::Capacity)?;
        if logical_variables > physical_variables {
            return Err(LayoutError::Capacity);
        }
        Ok(Self {
            live_cells,
            logical_variables,
            physical_variables,
            physical_cells,
        })
    }
    /// Number of live table entries before Boolean and physical padding.
    #[must_use]
    pub const fn live_cells(self) -> usize {
        self.live_cells
    }
    /// Minimum number of logical variables covering all live cells.
    #[must_use]
    pub const fn logical_variables(self) -> usize {
        self.logical_variables
    }
    /// Number of coordinates consumed by the physical commitment.
    #[must_use]
    pub const fn physical_variables(self) -> usize {
        self.physical_variables
    }
    /// Total table length after zero extension.
    #[must_use]
    pub const fn physical_cells(self) -> usize {
        self.physical_cells
    }
    /// Reverse an MSB-first logical point once, then append zero pad coordinates.
    pub fn physical_point<F: Clone>(
        self,
        point: MsbPoint<F>,
        zero: F,
    ) -> Result<LsbPoint<F>, LayoutError> {
        let mut coordinates = point.0;
        coordinates.reverse();
        self.pad_lsb_point(coordinates, zero)
    }
    /// Append zero pad coordinates to an already LSB-first logical point.
    /// Root Y/W points already in physical order must bypass this conversion.
    pub fn pad_lsb_point<F: Clone>(
        self,
        mut coordinates: Vec<F>,
        zero: F,
    ) -> Result<LsbPoint<F>, LayoutError> {
        if coordinates.len() != self.logical_variables {
            return Err(LayoutError::Length);
        }
        coordinates.resize(self.physical_variables, zero);
        Ok(LsbPoint(coordinates))
    }
    /// Copy live values and append zeros through the full physical cube.
    /// The explicit zero supports both prime and binary stock field types.
    pub fn zero_extend<F: Clone>(self, values: &[F], zero: F) -> Result<Vec<F>, LayoutError> {
        if values.len() != self.live_cells {
            return Err(LayoutError::Length);
        }
        let mut physical = values.to_vec();
        physical.resize(self.physical_cells, zero);
        Ok(physical)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::Fp;
    use jolt_field::{One, Ring, Zero};

    fn evaluate(mut table: Vec<Fp>, point: &[Fp]) -> Fp {
        assert_eq!(table.len(), 1 << point.len());
        for &r in point {
            table = table
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| p[0] + r * (p[1] - p[0]))
                .collect();
        }
        table[0]
    }
    #[test]
    fn asymmetric_orders_padding_and_non_power_of_two_live_sizes() {
        for (live, physical_variables) in [(1, 3), (3, 5), (5, 4), (9, 6)] {
            let layout = Layout::new(live, physical_variables).unwrap();
            let logical: Vec<_> = (0..layout.logical_variables())
                .map(|i| Fp::from_u64((2 * i + 3) as u64))
                .collect();
            let msb = MsbPoint::new(logical.iter().rev().copied().collect());
            let point = layout.physical_point(msb, Fp::zero()).unwrap();
            assert_eq!(&point.coordinates()[..logical.len()], logical);
            assert!(point.coordinates()[logical.len()..]
                .iter()
                .all(|x| *x == Fp::zero()));
            let values: Vec<_> = (0..live)
                .map(|i| Fp::from_u64((i * i + 7) as u64))
                .collect();
            let physical = layout.zero_extend(&values, Fp::zero()).unwrap();
            let mut logical_table = values;
            logical_table.resize(1 << logical.len(), Fp::zero());
            let logical_value = evaluate(logical_table, &logical);
            assert_eq!(
                evaluate(physical.clone(), point.coordinates()),
                logical_value
            );
            let pads: Vec<_> = (logical.len()..physical_variables)
                .map(|i| Fp::from_u64((i + 2) as u64))
                .collect();
            let mut arbitrary = logical.clone();
            arbitrary.extend_from_slice(&pads);
            let factor = pads.iter().fold(Fp::one(), |acc, r| acc * (Fp::one() - r));
            assert_eq!(evaluate(physical, &arbitrary), factor * logical_value);
        }
    }
    #[test]
    fn invalid_layouts_and_lengths_reject() {
        assert_eq!(Layout::new(0, 0), Err(LayoutError::Empty));
        assert_eq!(Layout::new(5, 2), Err(LayoutError::Capacity));
        assert_eq!(
            Layout::new(1, usize::BITS as usize),
            Err(LayoutError::Capacity)
        );
        let layout = Layout::new(3, 4).unwrap();
        assert_eq!(layout.zero_extend(&[1, 2], 0), Err(LayoutError::Length));
        assert_eq!(
            layout.physical_point(MsbPoint::new(vec![1]), 0),
            Err(LayoutError::Length)
        );
    }
}
