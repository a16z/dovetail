//! Live module bounds and committed cell addresses for the linear claims.

use super::{layout::RING_COEFFICIENTS, set_roster::SetRoster};
use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
use core::marker::PhantomData;
pub use dovetail_types::bit_table::live_support::F1Family;

/// Address components of the protocol linear weights. F6 and F7 each
/// combine two components. All six residue ties use the same residue cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFamily {
    F1(F1Family),
    F2,
    F3,
    F4,
    F5,
    F6Hints,
    F6Slack,
    F7Quotient,
    F7Residue,
    ResidueTie,
    /// The protocol mask visits whole hash slices. At 12 rounds this includes
    /// coefficients 192..=255 of slice 116 (44) and slice 129 (65), and
    /// coefficients 64..=255 of slice 163 (87).
    F8,
}

/// Logical row of a weight. The index within it is, respectively, a ring
/// coefficient, high plane, draw slot, byte bit, sign index or slack bit,
/// hint coefficient, late digit, or hash coefficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightRow {
    /// (Module, bit plane) of an F1 value.
    ModulePlane(usize, usize),
    /// (Module, coefficient) whose high planes F2 reads.
    HighCoefficient(usize, usize),
    SamplerColumn(usize),
    DrawByte(usize),
    Single,
    HintModule(usize),
    LateRow(usize),
    HashSlice(usize),
}

/// One contiguous interval of committed cells.
struct AddressRun {
    first_cell: usize,
    len: usize,
}

/// Componentwise maxima. The greatest coefficient can occur in an earlier
/// slice than the greatest flat cell (`slice * 256 + coefficient`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddressMaxima {
    pub slice: usize,
    pub coefficient: usize,
    pub flat_cell: usize,
}

/// The marker pairs the private roster with its draw and sign coordinates.
pub struct LiveAddresses<P: ParamSet> {
    roster: SetRoster,
    marker: PhantomData<P>,
}

impl<P: ParamSet> LiveAddresses<P> {
    /// Address geometry for the 12-round protocol.
    pub const LAYOUT: Self = Self {
        roster: P::ROSTER,
        marker: PhantomData,
    };

    const fn run_count(&self, family: WeightFamily) -> usize {
        use super::layout::{QUOTIENT_ROWS, SAMPLER_COLUMNS};

        let r = &self.roster;
        match family {
            WeightFamily::F1(f) => r.f1_modules(f) * r.f1_planes(f),
            WeightFamily::F2 => r.f2_modules() * RING_COEFFICIENTS,
            WeightFamily::F3 => SAMPLER_COLUMNS * r.live_draws.div_ceil(RING_COEFFICIENTS),
            WeightFamily::F4 => r.live_draws,
            WeightFamily::F5 | WeightFamily::F6Slack => 1,
            WeightFamily::F6Hints => r.k,
            WeightFamily::F7Quotient | WeightFamily::F7Residue | WeightFamily::ResidueTie => {
                QUOTIENT_ROWS
            }
            WeightFamily::F8 => r.response - r.hash,
        }
    }

    /// A committed interval and its starting logical coordinates.
    const fn run(&self, family: WeightFamily, n: usize) -> (AddressRun, WeightRow, usize) {
        use super::draw_addresses::draw_byte_start;
        use super::layout::{V_BITS_PER_ROW, V_RESIDUE_BITS};
        use crate::hash::layout::BITS_PER_BYTE;

        let r = &self.roster;
        let width = RING_COEFFICIENTS;
        let mut first_index = 0;
        let (row, first_cell, len) = match family {
            WeightFamily::F1(f) => {
                let planes = r.f1_planes(f);
                let (module, plane) = (n / planes, n % planes);
                let slice = r.f1_slice(f, module, plane);
                let row = WeightRow::ModulePlane(module, plane);
                (row, slice * width, width)
            }
            WeightFamily::F2 => {
                let (module, coefficient) = (n / width, n % width);
                let (s, i) = r.f2_cell(module, coefficient, 0);
                (
                    WeightRow::HighCoefficient(module, coefficient),
                    s * width + i,
                    r.high_planes,
                )
            }
            WeightFamily::F3 => {
                let parts = r.live_draws.div_ceil(width);
                let column = n / parts;
                first_index = (n % parts) * width;
                let (s, i) = r.sampler_cell(column, first_index);
                let left = r.live_draws - first_index;
                let len = if left < width { left } else { width };
                (WeightRow::SamplerColumn(column), s * width + i, len)
            }
            WeightFamily::F4 => (
                WeightRow::DrawByte(n),
                draw_byte_start::<P>(n),
                BITS_PER_BYTE,
            ),
            WeightFamily::F5 => (WeightRow::Single, P::SIGN_BITS_OFFSET, P::TAU),
            WeightFamily::F6Hints => (WeightRow::HintModule(n), (r.hint + n) * width, width),
            WeightFamily::F6Slack => (WeightRow::Single, r.slack * width, P::SLACK_BITS),
            WeightFamily::F7Quotient | WeightFamily::F7Residue | WeightFamily::ResidueTie => {
                let (slice, digits) = if matches!(family, WeightFamily::F7Quotient) {
                    (r.quotient, V_BITS_PER_ROW)
                } else {
                    (r.residue, V_RESIDUE_BITS)
                };
                (WeightRow::LateRow(n), slice * width + n * digits, digits)
            }
            WeightFamily::F8 => {
                let slice = r.hash + n;
                (WeightRow::HashSlice(slice), slice * width, width)
            }
        };
        (AddressRun { first_cell, len }, row, first_index)
    }

    /// Visit (logical row, index in row, (committed slice, coefficient)).
    /// Rows and indices increase in logical order, including across the
    /// sampler tail and the two physically disjoint squeeze intervals.
    /// F1 orders by module then plane, F2 by module then coefficient.
    #[cfg(test)]
    fn visit(&self, family: WeightFamily, mut emit: impl FnMut(WeightRow, usize, (usize, usize))) {
        for n in 0..self.run_count(family) {
            let (run, row, first_index) = self.run(family, n);
            for delta in 0..run.len {
                let flat = run.first_cell + delta;
                let cell = (flat / RING_COEFFICIENTS, flat % RING_COEFFICIENTS);
                emit(row, first_index + delta, cell);
            }
        }
    }

    /// Exact maxima of the same contiguous intervals the visitor expands.
    #[must_use]
    pub const fn maxima(&self, family: WeightFamily) -> AddressMaxima {
        let mut flat_cell = 0;
        let mut coefficient = 0;
        let mut n = 0;
        while n < self.run_count(family) {
            let (run, _, _) = self.run(family, n);
            let end = run.first_cell + run.len - 1;
            let last = if run.first_cell / RING_COEFFICIENTS == end / RING_COEFFICIENTS {
                end % RING_COEFFICIENTS
            } else {
                RING_COEFFICIENTS - 1
            };
            if coefficient < last {
                coefficient = last;
            }
            if flat_cell < end {
                flat_cell = end;
            }
            n += 1;
        }
        AddressMaxima {
            slice: flat_cell / RING_COEFFICIENTS,
            coefficient,
            flat_cell,
        }
    }
}

const fn check_weight_bounds<P: ParamSet>(support: &LiveAddresses<P>) {
    use super::layout::{V_RESIDUE_TOTAL_BITS, V_TOTAL_BITS};
    use F1Family::{Hint, Low, Response, Sign, Tuple};
    use WeightFamily as F;

    let r = &support.roster;
    // Derive the aligned pair from the end of the sampler and its one slack slice.
    let quotient = (r.sampler + r.sampler_slices + 1).next_multiple_of(2);
    let pair_is_aligned = r.quotient == quotient && r.residue == quotient + 1;
    assert!(pair_is_aligned, "misplaced late pair");
    assert!(r.used == quotient + 2 && r.used <= r.cube);
    let families = [
        F::F1(Response),
        F::F1(Low),
        F::F1(Sign),
        F::F1(Hint),
        F::F1(Tuple),
        F::F2,
        F::F3,
        F::F4,
        F::F5,
        F::F6Hints,
        F::F6Slack,
        F::F7Quotient,
        F::F7Residue,
        F::ResidueTie,
        F::F8,
    ];
    let mut n = 0;
    while n < families.len() {
        let family = families[n];
        let count = support.run_count(family);
        assert!(count > 0, "empty weight family");
        let max = support.maxima(family);
        match family {
            F::F1(Response | Low | Sign | Hint | Tuple)
            | F::F2
            | F::F3
            | F::F4
            | F::F5
            | F::F6Hints
            | F::F6Slack
            | F::F8 => {
                assert!(max.slice < quotient, "early family reaches late pair");
                if matches!(family, F::F6Slack) {
                    assert!(max.coefficient + 1 == P::SLACK_BITS);
                }
            }
            F::F7Quotient | F::F7Residue | F::ResidueTie => {
                let (slice, bits) = if matches!(family, F::F7Quotient) {
                    (quotient, V_TOTAL_BITS)
                } else {
                    (quotient + 1, V_RESIDUE_TOTAL_BITS)
                };
                let first = slice * RING_COEFFICIENTS;
                let mut row = 0;
                while row < count {
                    assert!(support.run(family, row).0.first_cell >= first);
                    row += 1;
                }
                assert!(max.flat_cell == first + bits - 1 && max.coefficient == bits - 1);
            }
        }
        n += 1;
    }
}

const _: () = {
    check_weight_bounds(&LiveAddresses::<MlDsa44>::LAYOUT);
    check_weight_bounds(&LiveAddresses::<MlDsa65>::LAYOUT);
    check_weight_bounds(&LiveAddresses::<MlDsa87>::LAYOUT);
};

#[cfg(test)]
mod tests;
