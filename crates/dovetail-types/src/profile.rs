//! Fixed aggregate record counts.

use crate::Error;
use dovetail_commitment::mldsa::aggregate::AggregateSize;

/// A supported record count. A supported count does not say that a layout
/// is installed for it: the verifier and the prover decide that when they
/// load the layout.
#[derive(Debug)]
pub struct AggregateProfile {
    records: usize,
}

impl AggregateProfile {
    /// Select one of the record counts of `AggregateSize::RECORD_COUNTS`.
    pub fn new(records: usize) -> Result<Self, Error> {
        if !AggregateSize::RECORD_COUNTS.contains(&records) {
            return Err(Error::RecordCount);
        }
        Ok(Self { records })
    }

    /// Number of ordered public records.
    #[must_use]
    pub const fn records(&self) -> usize {
        self.records
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_counts_are_exactly_the_powers_from_eight_through_sixteen() {
        let expected: [usize; 9] = std::array::from_fn(|i| 1 << (8 + i));
        assert_eq!(AggregateSize::RECORD_ARRAY, expected);
        assert_eq!(crate::MAX_RECORDS, 65_536);
        for count in expected {
            assert_eq!(AggregateSize::try_from(count).unwrap().records(), count);
            assert_eq!(AggregateProfile::new(count).unwrap().records(), count);
            for invalid in [count - 1, count + 1] {
                assert!(AggregateSize::try_from(invalid).is_err());
                assert_eq!(
                    AggregateProfile::new(invalid).err(),
                    Some(Error::RecordCount)
                );
            }
        }
    }
}
