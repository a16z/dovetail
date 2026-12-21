//! One-digit ordinary roster; separate from signed-width research artifacts.
//! These necessary capacity checks neither admit a setup nor count range auxiliaries.

use super::AggregateSize;

/// Akita `BinaryRootGroupTotals::validate`, `akita-types/src/binary/group_plan.rs`
/// at dev 174d2011: aggregate ordinary input coefficients, before compression.
pub const MAX_ORDINARY_INPUT_CELLS: u64 = 1 << 28;
/// The same Akita validator limits each ordinary polynomial to 25 variables.
pub const MAX_ORDINARY_VARIABLES: u32 = 25;
/// Largest supported conversion depth; all interval arithmetic fits in i64.
pub const MAX_DIGIT_DEPTH: u32 = 12;

/// Exact inclusive balanced base-eight interval; depth zero represents only zero.
#[inline]
#[must_use]
pub const fn digit_interval(depth: u32) -> Option<(i64, i64)> {
    if depth > MAX_DIGIT_DEPTH {
        return None;
    }
    let sum = ((1_i64 << (3 * depth)) - 1) / 7;
    Some((-4 * sum, 3 * sum))
}

/// Original slot and least-significant-first digit within one ordinary group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DigitSlot {
    pub original_slot: usize,
    pub digit: u32,
}

/// Public digit rule of one semantic column. Every cell `x` of the cube, padding
/// included, is committed as the `depth` balanced base-eight digits `d_j` of
/// `(x - offset) / scale`, so that `x = scale * sum_j 8^j d_j + offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnDigits {
    pub name: &'static str,
    pub depth: u32,
    pub scale: i64,
    pub offset: i64,
}

impl ColumnDigits {
    /// Exact inclusive hull `scale * I_depth + offset` of the committed values.
    #[inline]
    #[must_use]
    pub const fn committed_interval(self) -> (i64, i64) {
        let (lo, hi) = digit_interval(self.depth).expect("supported column digit depth");
        (self.scale * lo + self.offset, self.scale * hi + self.offset)
    }

    /// Whether the digits of this column represent `value` exactly: it lies in
    /// the committed interval and `value - offset` is a multiple of the scale.
    #[inline]
    #[must_use]
    pub const fn contains(self, value: i64) -> bool {
        let (lo, hi) = self.committed_interval();
        lo <= value && value <= hi && (self.scale == 1 || (value - self.offset) % self.scale == 0)
    }

    /// `(value - offset) / scale` plus four at each of its `depth` lowest
    /// base-eight positions. Base-eight digit `j < depth` of the sum, less
    /// four, is balanced digit `j` of the quotient, whatever the quotient: the
    /// fours below position `j` are the rounding bias of that digit, the four
    /// at `j` is its balancing shift, and the fours above `j` do not reach it.
    #[inline]
    const fn raised(self, value: i64, depth: u32) -> u64 {
        let shifted = value - self.offset;
        // The common unit scale costs no division per cell.
        let reduced = if self.scale == 1 {
            shifted
        } else {
            shifted / self.scale
        };
        (reduced + 4 * ((1_i64 << (3 * depth)) - 1) / 7) as u64
    }

    /// Balanced digit `digit` of `(value - offset) / scale`, least significant
    /// first. Exact for every value that `contains` accepts; with
    /// [`Self::digit_planes`], which writes the same digits a column at a
    /// time, the sole decomposition behind every committed digit table.
    #[inline]
    #[must_use]
    pub const fn digit(self, value: i64, digit: u32) -> i8 {
        ((self.raised(value, digit + 1) >> (3 * digit)) & 7) as i8 - 4
    }

    /// [`Self::digit`] of every cell of `values`, for the `depth` digits of
    /// the column: digit `j` of cell `i` is written to `planes[j][i]`. Each
    /// plane has the length of `values`.
    #[inline]
    pub fn digit_planes(self, values: &[i64], planes: &mut [&mut [i8]]) {
        debug_assert_eq!(planes.len(), self.depth as usize);
        for (digit, plane) in (0..self.depth).zip(planes.iter_mut()) {
            debug_assert_eq!(plane.len(), values.len());
            let shift = 3 * digit;
            for (cell, &value) in plane.iter_mut().zip(values) {
                *cell = ((self.raised(value, self.depth) >> shift) & 7) as i8 - 4;
            }
        }
    }
}

/// Source envelope and expansion, with original columns in canonical order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrdinaryDigits {
    pub columns: &'static [ColumnDigits],
    /// None selects the committed interval of the group's first column.
    pub signed_width: Option<u32>,
}

impl OrdinaryDigits {
    /// Every committed interval must lie inside `I_containing`, the interval
    /// that the group's range statement was written for.
    pub(super) const fn new(
        columns: &'static [ColumnDigits],
        signed_width: Option<u32>,
        containing: u32,
    ) -> Self {
        let Some((floor, ceiling)) = digit_interval(containing) else {
            panic!("unsupported ordinary digit depth");
        };
        if let Some(width) = signed_width {
            assert!(width > 0 && width <= 33);
        }
        let mut index = 0;
        while index < columns.len() {
            let column = columns[index];
            assert!(
                column.depth > 0 && column.depth <= MAX_DIGIT_DEPTH,
                "unsupported ordinary digit depth"
            );
            assert!(column.scale >= 1);
            let (lo, hi) = column.committed_interval();
            assert!(floor <= lo && hi <= ceiling);
            index += 1;
        }
        Self {
            columns,
            signed_width,
        }
    }

    /// Original-slot-major order, then increasing digit significance.
    pub fn slots(self) -> impl Iterator<Item = DigitSlot> {
        let columns = self.columns.iter().enumerate();
        columns.flat_map(|(original_slot, column)| {
            (0..column.depth).map(move |digit| DigitSlot {
                original_slot,
                digit,
            })
        })
    }

    /// Index of the first digit polynomial of original column `column`.
    #[must_use]
    pub const fn start(self, column: usize) -> usize {
        let mut start = 0;
        let mut index = 0;
        while index < column {
            start += self.columns[index].depth as usize;
            index += 1;
        }
        start
    }

    /// Number of committed digit polynomials of the group.
    #[must_use]
    pub const fn polynomials(self) -> usize {
        self.start(self.columns.len())
    }

    /// Semantic window of the honest values; the committed intervals are per column.
    #[must_use]
    pub const fn envelope(self) -> (i64, i64) {
        match self.signed_width {
            Some(width) => {
                let bound = 1_i64 << (width - 1);
                (-bound, bound - 1)
            }
            None => self.columns[0].committed_interval(),
        }
    }

    /// Least signed width containing every committed interval of the group,
    /// including non-honest native witnesses.
    #[must_use]
    pub const fn semantic_width(self) -> u32 {
        let mut width = 1;
        let mut index = 0;
        while index < self.columns.len() {
            let (lo, hi) = self.columns[index].committed_interval();
            while lo < -(1_i64 << (width - 1)) || hi >= 1_i64 << (width - 1) {
                width += 1;
            }
            index += 1;
        }
        width
    }
}

/// Minimal depth whose positive endpoint covers every honest count (N = 1024B).
#[must_use]
pub const fn count_depth(size: AggregateSize) -> u32 {
    let mut depth = 0;
    let mut upper = 0_u64;
    while upper < 1024 * size.records() as u64 {
        depth += 1;
        upper = 8 * upper + 3;
    }
    depth
}

/// Offset of `z`. Any value in 18646..=18803 keeps the honest range
/// [-130993, 130993] inside `I_6 + offset`; 18724 makes that interval the
/// 18-bit signed window [-131072, 131071], with slack at both ends. The
/// installed layout commits `z` as bits.
pub const Z_OFFSET: i64 = 18_724;

const fn column(name: &'static str, depth: u32, offset: i64) -> ColumnDigits {
    ColumnDigits {
        name,
        depth,
        scale: 1,
        offset,
    }
}

const SMALL: &[ColumnDigits] = &[column("s", 1, 0), column("delta", 1, 0), column("e", 1, 0)];
const MID: &[ColumnDigits] = &[column("sampler_A", 3, 36)];
const LARGE: &[ColumnDigits] = &[column("sampler_B", 3, 36)];

/// The three lane groups have the same digit rules at every record count.
#[must_use]
pub const fn ordinary_digits(_: AggregateSize) -> [OrdinaryDigits; 3] {
    [
        OrdinaryDigits::new(SMALL, Some(2), 1),
        OrdinaryDigits::new(MID, Some(9), 4),
        OrdinaryDigits::new(LARGE, Some(18), 7),
    ]
}

/// Number of virtual semantic slots for each ordinary owner.
pub const SEMANTIC_SLOTS: [usize; 3] = {
    // No column of a lane group varies with the size.
    let roster = ordinary_digits(AggregateSize::N256);
    [
        roster[0].columns.len(),
        roster[1].columns.len(),
        roster[2].columns.len(),
    ]
};

/// Sampler B's semantic slot within the large ordinary group: 0 in the
/// installed roster, whose large group holds that column alone.
pub const SAMPLER_B_SLOT: usize = 0;

/// A necessary ordinary input limit failed before any source allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigitCapacityError {
    InputCells(u64),
    Variables(u32),
}

impl core::fmt::Display for DigitCapacityError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InputCells(n) => write!(f, "ordinary input cell cap exceeded: {n}"),
            Self::Variables(n) => write!(f, "ordinary per-slot variable cap exceeded: {n}"),
        }
    }
}

impl std::error::Error for DigitCapacityError {}

/// Full source cubes of small, mid and large: mN, N = 1024B, with the
/// polynomial count m taken from the roster. No auxiliary cells and no cell
/// of a group of bits.
#[must_use]
pub const fn ordinary_input_cells(size: AggregateSize) -> u64 {
    let roster = ordinary_digits(size);
    let main = roster[0].polynomials() + roster[1].polynomials() + roster[2].polynomials();
    main as u64 * 1024 * size.records() as u64
}

/// Check both necessary limits for a fixed candidate, without allocating.
pub fn check_digit_capacity(size: AggregateSize) -> Result<u64, DigitCapacityError> {
    let cells = ordinary_input_cells(size);
    check_limits(cells, 10 + size.records().ilog2())?;
    Ok(cells)
}

fn check_limits(cells: u64, variables: u32) -> Result<(), DigitCapacityError> {
    if variables > MAX_ORDINARY_VARIABLES {
        return Err(DigitCapacityError::Variables(variables));
    }
    if cells > MAX_ORDINARY_INPUT_CELLS {
        return Err(DigitCapacityError::InputCells(cells));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
