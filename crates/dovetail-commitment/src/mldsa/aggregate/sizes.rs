//! Single record-count definition for transport, geometry and offline tools.
use super::AdmissionError;

macro_rules! aggregate_sizes {
    ($( $(#[$meta:meta])* $name:ident = $records:literal, )*) => {
        /// Candidate sizes; a size alone never admits a schedule.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum AggregateSize {
            $( $(#[$meta])* $name, )*
        }

        impl AggregateSize {
            pub const ALL: &'static [Self] = &[$( $(#[$meta])* Self::$name, )*];
            pub const RECORD_ARRAY: [usize; Self::ALL.len()] = [$( $(#[$meta])* $records, )*];
            pub const RECORD_COUNTS: &'static [usize] = &Self::RECORD_ARRAY;

            #[must_use]
            pub const fn records(self) -> usize {
                match self { $( $(#[$meta])* Self::$name => $records, )* }
            }
        }

        impl TryFrom<usize> for AggregateSize {
            type Error = AdmissionError;

            fn try_from(records: usize) -> Result<Self, Self::Error> {
                match records {
                    $( $(#[$meta])* $records => Ok(Self::$name), )*
                    _ => Err(AdmissionError::UnsupportedCount),
                }
            }
        }
    };
}

aggregate_sizes! {
    N256 = 256,
    N512 = 512,
    N1024 = 1024,
    N2048 = 2048,
    N4096 = 4096,
    N8192 = 8192,
    N16384 = 16384,
    N32768 = 32768,
    N65536 = 65536,
}
