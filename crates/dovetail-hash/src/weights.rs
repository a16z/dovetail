//! Weights for the common 128-bit packing.
use crate::error::{Error, Result};
use dovetail_keccak_gkr::F;

/// Bit weights per packed source word.
pub const PACKING: usize = 128;

/// The 128 bit weights of one claim, in the canonical host basis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitWeights128 {
    weights: Box<[F; PACKING]>,
}

impl BitWeights128 {
    /// Admit an explicit weight vector. Zero weights are legal.
    ///
    /// # Errors
    /// [`Error::WeightCount`] when `weights` is not exactly 128 entries.
    pub fn new(weights: Vec<F>) -> Result<Self> {
        let weights: Box<[F; PACKING]> = weights
            .into_boxed_slice()
            .try_into()
            .map_err(|_| Error::WeightCount)?;
        Ok(Self { weights })
    }

    /// The multilinear equality weights of the seven low bit coordinates, which
    /// is what a full dense-bit evaluation contributes.
    ///
    /// # Errors
    /// [`Error::PointLength`] when `low` is not seven coordinates.
    pub fn from_low_point(low: &[F]) -> Result<Self> {
        if low.len() != PACKING.trailing_zeros() as usize {
            return Err(Error::PointLength);
        }
        let mut weights = vec![F::ONE; PACKING];
        for (bit, w) in weights.iter_mut().enumerate() {
            for (j, &x) in low.iter().enumerate() {
                *w *= if (bit >> j) & 1 == 1 { x } else { F::ONE + x };
            }
        }
        Self::new(weights)
    }

    /// The seven low bit coordinates whose equality weights these are, or
    /// `None` when these are not equality weights (for example all zero).
    ///
    /// Coordinate `j` is read back as the sum of the weights whose index has
    /// bit `j` set: in characteristic two that sum is exactly `x_j` for the
    /// equality weights of `x`. The result is then checked by recomputing all
    /// 128 weights, so any other weight vector returns `None`.
    #[must_use]
    pub fn low_point(&self) -> Option<Vec<F>> {
        let low: Vec<F> = (0..PACKING.trailing_zeros() as usize)
            .map(|j| {
                self.weights
                    .iter()
                    .enumerate()
                    .filter(|(bit, _)| (bit >> j) & 1 == 1)
                    .fold(F::ZERO, |acc, (_, &w)| acc + w)
            })
            .collect();
        let recomputed = Self::from_low_point(&low).ok()?;
        (recomputed == *self).then_some(low)
    }

    /// The weights, bit `b` at index `b`.
    #[must_use]
    pub fn weights(&self) -> &[F; PACKING] {
        &self.weights
    }
}
