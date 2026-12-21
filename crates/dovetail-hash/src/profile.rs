//! Trusted layout and chain schedule for this parameter set.

use super::{
    error::{Error, Result},
    layout::SELECTED,
};
use dovetail_keccak_gkr::chain::ChainShape;

/// Validated record count and chain shape for the selected dense source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    shape: ChainShape,
}

impl Profile {
    /// Admit `records` records.
    ///
    /// # Errors
    /// [`Error::Records`] when `records` is not a power of two or is outside the chain
    /// reduction's admitted range.
    pub fn new(records: usize) -> Result<Self> {
        if !records.is_power_of_two() {
            return Err(Error::Records);
        }
        let log = records.trailing_zeros() as usize;
        let shape = ChainShape::with_params(log, SELECTED.chain()).map_err(|_| Error::Records)?;
        Ok(Self { shape })
    }

    /// Records in the batch.
    #[must_use]
    pub fn records(&self) -> usize {
        self.shape.records()
    }

    /// Base-two logarithm of the record count.
    #[must_use]
    pub fn log_records(&self) -> usize {
        self.shape.n_log()
    }

    /// The chain reduction's shape: one instance per record.
    #[must_use]
    pub fn shape(&self) -> ChainShape {
        self.shape
    }

    /// Packed 128-bit source words in the batch.
    #[must_use]
    pub fn words(&self) -> usize {
        self.records() * SELECTED.words()
    }

    /// Base-two logarithm of the packed word count: the packed-word point's
    /// coordinate count.
    #[must_use]
    pub fn log_words(&self) -> usize {
        self.log_records() + SELECTED.words().trailing_zeros() as usize
    }

    /// Coordinates of a full dense bit point: word coordinates plus seven low
    /// bit coordinates.
    #[must_use]
    pub fn log_bits(&self) -> usize {
        self.log_records() + SELECTED.log_bits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admitted_counts_and_derived_dimensions() {
        let (params, width, base) = if SELECTED.k() == 8 {
            (dovetail_keccak_gkr::chain::ChainParams::ML_DSA_87, 9, 1135)
        } else if SELECTED.k() == 6 {
            (dovetail_keccak_gkr::chain::ChainParams::ML_DSA_65, 9, 1117)
        } else {
            (dovetail_keccak_gkr::chain::ChainParams::ML_DSA_44, 8, 1095)
        };
        for log in 8..=16 {
            let records = 1 << log;
            let p = Profile::new(records).unwrap();
            assert_eq!(p.records(), records);
            assert_eq!(p.shape().params(), params);
            assert_eq!(p.words(), records << width);
            assert_eq!(p.log_words(), log + width);
            assert_eq!(p.log_bits(), log + width + 7);
            assert_eq!(p.shape().proof_len(), base + 24 * log);
        }
    }

    #[test]
    fn out_of_range_and_non_power_of_two_counts_are_rejected() {
        assert_eq!(Profile::new(0), Err(Error::Records));
        assert_eq!(Profile::new(3), Err(Error::Records));
        // The chain reduction's smallest batch is 64 records.
        assert_eq!(Profile::new(32), Err(Error::Records));
        assert!(Profile::new(64).is_ok());
        assert_eq!(Profile::new(1 << 17), Err(Error::Records));
    }
}
