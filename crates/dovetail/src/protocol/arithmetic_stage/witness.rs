#[cfg(test)]
use super::{AkitaError, ParamSet};
#[cfg(test)]
use crate::protocol::prover::NoHooks;
#[cfg(test)]
use dovetail_prover::arithmetic::test_support::ProjectedRecord;
#[cfg(test)]
pub(super) use dovetail_prover::arithmetic::{
    test_support::{aggregate, reduce_tile},
    QuotientAndResidueSlices,
};
use dovetail_prover::arithmetic::{ArithmeticWitness as Columns, HintColumns};

/// Raw integer witness columns read by the quotient/residue computation and
/// combined first-reduction + UseHint sum-check.
pub struct ArithmeticWitness<'a> {
    /// Centered response on live columns, with a physical record pitch.
    pub z: &'a [i32],
    /// Shifted low part on live rows, with a physical record pitch.
    pub low: &'a [i32],
    /// UseHint sign bit on live rows.
    pub sign: &'a [i8],
    /// Signed UseHint step on live rows (zero when the hint is absent).
    pub step: &'a [i8],
    /// Signed UseHint wrap on live rows (zero when there is no wrap).
    pub wrap: &'a [i8],
    /// Hinted high part on live rows.
    pub high: &'a [i8],
    /// Challenge `c` in `{-1, 0, 1}`, length `256 * N`.
    pub challenge: &'a [i8],
}

impl<'a> From<&ArithmeticWitness<'a>> for HintColumns<'a> {
    fn from(witness: &ArithmeticWitness<'a>) -> Self {
        Self {
            sign: witness.sign,
            step: witness.step,
            wrap: witness.wrap,
            high: witness.high,
        }
    }
}

// Native and arithmetic callers share this facade type, including the native
// tests' inherent validation method. Only slice references cross the boundary.
impl<'a> From<&ArithmeticWitness<'a>> for Columns<'a> {
    fn from(value: &ArithmeticWitness<'a>) -> Self {
        Self {
            z: value.z,
            low: value.low,
            hints: value.into(),
            challenge: value.challenge,
        }
    }
}

#[cfg(test)]
impl ArithmeticWitness<'_> {
    pub(super) fn validate_shape<P: ParamSet>(
        &self,
        records: usize,
        cells: usize,
    ) -> Result<(), AkitaError> {
        Columns::from(self).validate_shape::<P>(records, cells)
    }

    pub(super) fn physical_pitches<P: ParamSet>(
        records: usize,
        cells: usize,
    ) -> Result<(usize, usize), AkitaError> {
        Columns::physical_pitches::<P>(records, cells)
    }

    pub(super) fn validate_pitches<P: ParamSet>(
        &self,
        records: usize,
        cells: usize,
    ) -> Result<(), AkitaError> {
        Columns::from(self).validate_pitches::<P>(records, cells)
    }

    pub(in crate::protocol) fn validate_lengths(
        &self,
        main: usize,
        sampled: usize,
    ) -> Result<(), AkitaError> {
        Columns::from(self).validate_lengths(main, sampled)
    }

    pub(super) fn project_record<P: ParamSet, const C: usize>(
        &self,
        t: usize,
    ) -> Result<ProjectedRecord<C>, AkitaError> {
        Columns::from(self).project_with::<P, C>(t, NoHooks)
    }
}
