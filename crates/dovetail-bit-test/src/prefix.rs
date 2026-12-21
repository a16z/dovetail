//! Lossless signed storage for retained projection prefixes.
use crate::field::{centered, from_i64, F};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

// Entries of one task of the scan for the extrema. A table of fewer than two
// tasks is scanned and narrowed on the calling thread.
#[cfg(feature = "parallel")]
const PARALLEL_ENTRIES: usize = 1 << 16;

/// The least and the greatest entry; `(i64::MAX, i64::MIN)` for no entry.
fn extrema(values: &[i64]) -> (i64, i64) {
    let scan = |part: &[i64]| {
        part.iter()
            .fold((i64::MAX, i64::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)))
    };
    #[cfg(feature = "parallel")]
    {
        if values.len() >= 2 * PARALLEL_ENTRIES {
            return values
                .par_chunks(PARALLEL_ENTRIES)
                .map(scan)
                .reduce(|| (i64::MAX, i64::MIN), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        }
    }
    scan(values)
}

/// A fresh table of the entries under `cast`, in their order.
fn narrow<T: Send>(values: &[i64], cast: impl Fn(i64) -> T + Sync) -> Vec<T> {
    #[cfg(feature = "parallel")]
    {
        if values.len() >= 2 * PARALLEL_ENTRIES {
            return values.par_iter().map(|&x| cast(x)).collect();
        }
    }
    values.iter().map(|&x| cast(x)).collect()
}

/// Scatter disjoint column runs into one narrowed buffer, row by row.
fn scatter_parts<T: Copy + Default + Send + Sync>(
    rows: usize,
    next: usize,
    parts: &[(usize, usize, Vec<i64>)],
    cast: impl Fn(i64) -> T + Sync,
) -> Vec<T> {
    let mut dst = vec![T::default(); rows * next];
    if next == 0 || parts.is_empty() {
        return dst;
    }
    let scatter = |(row, out): (usize, &mut [T])| {
        for (start, end, local) in parts {
            let len = end - start;
            let src = &local[row * len..(row + 1) * len];
            for (d, &v) in out[*start..*end].iter_mut().zip(src) {
                *d = cast(v);
            }
        }
    };
    #[cfg(feature = "parallel")]
    dst.par_chunks_mut(next).enumerate().for_each(scatter);
    #[cfg(not(feature = "parallel"))]
    dst.chunks_mut(next).enumerate().for_each(scatter);
    dst
}

#[derive(Clone, Debug)]
pub(crate) enum Values {
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

/// The narrowest signed representation that contains every actual entry.
/// Bounds are checked on construction, never inferred from honest-input tails.
#[derive(Clone, Debug)]
pub struct Prefix {
    pub(crate) values: Values,
    pub(crate) lo: i64,
    pub(crate) hi: i64,
}

impl Prefix {
    #[must_use]
    pub fn from_integers(values: Vec<i64>) -> Self {
        let (lo, hi) = extrema(&values);
        let (lo, hi) = if values.is_empty() { (0, 0) } else { (lo, hi) };
        // Borrow while collecting to require a fresh narrow allocation. An
        // owning iterator may reuse the original i64 allocation in place.
        let values = if lo >= i64::from(i8::MIN) && hi <= i64::from(i8::MAX) {
            Values::I8(narrow(&values, |x| x as i8))
        } else if lo >= i64::from(i16::MIN) && hi <= i64::from(i16::MAX) {
            Values::I16(narrow(&values, |x| x as i16))
        } else if lo >= i64::from(i32::MIN) && hi <= i64::from(i32::MAX) {
            Values::I32(narrow(&values, |x| x as i32))
        } else {
            Values::I64(values)
        };
        Self { values, lo, hi }
    }

    /// Build the narrowest lossless prefix of shape `rows * next` directly
    /// from disjoint column runs `(start, end, local)` whose global extrema
    /// (including `0` for omitted zero runs) are `(lo, hi)`.
    pub(crate) fn from_row_parts(
        rows: usize,
        next: usize,
        lo: i64,
        hi: i64,
        parts: &[(usize, usize, Vec<i64>)],
    ) -> Self {
        let len = rows * next;
        let (lo, hi) = if len == 0 { (0, 0) } else { (lo, hi) };
        let values = if lo >= i64::from(i8::MIN) && hi <= i64::from(i8::MAX) {
            Values::I8(scatter_parts(rows, next, parts, |x| x as i8))
        } else if lo >= i64::from(i16::MIN) && hi <= i64::from(i16::MAX) {
            Values::I16(scatter_parts(rows, next, parts, |x| x as i16))
        } else if lo >= i64::from(i32::MIN) && hi <= i64::from(i32::MAX) {
            Values::I32(scatter_parts(rows, next, parts, |x| x as i32))
        } else {
            Values::I64(scatter_parts(rows, next, parts, |x| x))
        };
        Self { values, lo, hi }
    }

    #[must_use]
    pub fn from_fields(values: Vec<F>) -> Self {
        // All centered representatives of this modulus fit in i64.
        Self::from_integers(values.into_iter().map(|x| centered(x) as i64).collect())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match &self.values {
            Values::I8(v) => v.len(),
            Values::I16(v) => v.len(),
            Values::I32(v) => v.len(),
            Values::I64(v) => v.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retained element payload, excluding the small enum/header.
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        self.len()
            * match &self.values {
                Values::I8(_) => 1,
                Values::I16(_) => 2,
                Values::I32(_) => 4,
                Values::I64(_) => 8,
            }
    }

    /// Bytes reserved by retained element buffers, excluding enum/header.
    #[must_use]
    pub fn allocation_bytes(&self) -> usize {
        match &self.values {
            Values::I8(v) => v.capacity(),
            Values::I16(v) => v.capacity() * 2,
            Values::I32(v) => v.capacity() * 4,
            Values::I64(v) => v.capacity() * 8,
        }
    }

    #[must_use]
    pub fn storage_kind(&self) -> &'static str {
        match &self.values {
            Values::I8(_) => "i8",
            Values::I16(_) => "i16",
            Values::I32(_) => "i32",
            Values::I64(_) => "i64",
        }
    }

    #[must_use]
    pub fn integer_at(&self, index: usize) -> i64 {
        match &self.values {
            Values::I8(v) => i64::from(v[index]),
            Values::I16(v) => i64::from(v[index]),
            Values::I32(v) => i64::from(v[index]),
            Values::I64(v) => v[index],
        }
    }

    #[must_use]
    pub fn field_at(&self, index: usize) -> F {
        from_i64(self.integer_at(index))
    }

    #[must_use]
    pub fn to_fields(&self) -> Vec<F> {
        match &self.values {
            Values::I8(v) => v.iter().map(|&x| from_i64(i64::from(x))).collect(),
            Values::I16(v) => v.iter().map(|&x| from_i64(i64::from(x))).collect(),
            Values::I32(v) => v.iter().map(|&x| from_i64(i64::from(x))).collect(),
            Values::I64(v) => v.iter().map(|&x| from_i64(x)).collect(),
        }
    }

    pub(crate) fn max_abs(&self) -> u64 {
        self.lo.unsigned_abs().max(self.hi.unsigned_abs())
    }
}

// Scalar reference arithmetic is modular; integer forward arithmetic may use
// another representative near the i64 endpoints. Compare mathematical values.
impl PartialEq for Prefix {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && (0..self.len()).all(|i| self.field_at(i) == other.field_at(i))
    }
}
impl Eq for Prefix {}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use jolt_field::Ring as _;

    // A table of several tasks, the last of them short, keeps its extrema
    // and the order of its entries.
    #[test]
    fn long_tables_keep_extrema_and_order() {
        let values: Vec<i64> = (0..(5i64 << 15) + 3)
            .map(|i| (i * 7919) % 601 - 300)
            .collect();
        let prefix = Prefix::from_integers(values.clone());
        assert_eq!((prefix.lo, prefix.hi), (-300, 300));
        assert_eq!(prefix.storage_kind(), "i16");
        assert!((0..values.len()).all(|i| prefix.integer_at(i) == values[i]));
    }

    #[test]
    fn signed_boundaries_and_wide_fallback_are_lossless() {
        for (values, bytes) in [
            (vec![], 1),
            (vec![-128, 0, 127], 1),
            (vec![-129, 128], 2),
            (vec![i64::from(i16::MIN), i64::from(i16::MAX)], 2),
            (vec![i64::from(i16::MIN) - 1, i64::from(i16::MAX) + 1], 4),
            (vec![i64::from(i32::MIN), i64::from(i32::MAX)], 4),
            (vec![i64::from(i32::MIN) - 1, i64::from(i32::MAX) + 1], 8),
            (vec![i64::MIN, i64::MAX], 8),
        ] {
            let expected: Vec<F> = values.iter().copied().map(from_i64).collect();
            let prefix = Prefix::from_integers(values.clone());
            assert_eq!(prefix.storage_bytes(), bytes * values.len());
            assert_eq!(prefix.allocation_bytes(), bytes * values.len());
            assert_eq!(prefix.to_fields(), expected);
            assert_eq!(prefix, Prefix::from_fields(expected));
            for (i, value) in values.iter().enumerate() {
                assert_eq!(prefix.integer_at(i), *value);
            }
        }
    }

    #[test]
    #[allow(clippy::cast_possible_wrap)] // Row indices are below 5 and column indices below 3.
    fn row_parts_match_from_integers_across_zero_runs_and_widths() {
        let rows = 5;
        let next = 10;
        let mut full = vec![0i64; rows * next];
        let mut p1 = vec![0i64; rows * 3];
        let mut p2 = vec![0i64; rows * 2];
        for r in 0..rows {
            for c in 0..3 {
                let v = (r as i64 + 1) * 100 - c as i64 * 17;
                p1[r * 3 + c] = v;
                full[r * next + 1 + c] = v;
            }
            for c in 0..2 {
                let v = -200 - (r as i64) * 11 - c as i64;
                p2[r * 2 + c] = v;
                full[r * next + 6 + c] = v;
            }
        }
        let expected = Prefix::from_integers(full);
        let parts = vec![(1, 4, p1), (6, 8, p2)];
        let actual = Prefix::from_row_parts(rows, next, expected.lo, expected.hi, &parts);
        assert_eq!(actual.storage_kind(), expected.storage_kind());
        assert_eq!((actual.lo, actual.hi), (expected.lo, expected.hi));
        assert_eq!(actual, expected);

        let all_zero = Prefix::from_row_parts(rows, next, 0, 0, &[]);
        assert_eq!(all_zero.storage_kind(), "i8");
        assert_eq!(all_zero, Prefix::from_integers(vec![0; rows * next]));
    }
}
