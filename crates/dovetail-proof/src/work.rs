//! Dovetail v1 binds the work schedule in the aggregate session statement.
//! Its 38 bytes encode 18 (class ID, work bits) pairs in increasing ID order,
//! followed by the separate lift pair (38, 9). Retired IDs stay unused.
//! The prover and verifier determine draw order and repetition at each call
//! site. The schedule records each exponent once, regardless of record count.
//!
//! Standalone stage tests bind the same bytes under `dovetail/work-schedule/v1`
//! before the first challenge. The aggregate already binds the length and
//! bytes in its statement and needs no separate event.

use crate::transcript::absorb_event;
use akita_error::AkitaError;
use akita_transcript::ProofChannel;

/// Dovetail v1 event label for channels opened without the schedule.
pub const SCHEDULE_LABEL: &[u8] = b"dovetail/work-schedule/v1";

/// The lift has its own final pair outside [`WorkClass`].
pub const LIFT_POINT_BYTE: u8 = 38;
/// Work bits for the single lift point.
pub const LIFT_POINT_BITS: u32 = 9;

// Derive ALL from the enum so the schedule includes every class.
macro_rules! classes {
    ($(#[$meta:meta])* $name:ident { $($(#[$doc:meta])* $variant:ident = $byte:literal,)+ }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub enum $name {
            $($(#[$doc])* $variant = $byte,)+
        }

        impl $name {
            /// Every class, in declaration order.
            pub const ALL: &'static [Self] = &[$(Self::$variant,)+];
        }
    };
}

classes! {
    /// The discriminant gives the class ID in the Dovetail v1 schedule.
    WorkClass {
        /// A record or row coordinate in the arithmetic stage.
        ArithmeticPoint = 0,
        /// A native sum-check round.
        NativeRound = 1,
        /// A coordinate of the `UseHint` point.
        UseHintPoint = 2,
        /// Either `UseHint` scalar (varsigma or alpha).
        UseHintScalar = 3,
        /// A sampler point coordinate.
        SamplerPoint = 10,
        /// A sampler mixing challenge.
        SamplerGamma = 11,
        /// A sampler zero-check round.
        SamplerZeroCheckRound = 12,
        /// A group of batching scalars for the bit test.
        BitTestWeight = 22,
        /// The bit test projection seed.
        ProjectionSeed = 23,
        /// A sum-check round in the arithmetic stage or bit test.
        ArithmeticAndBitTestRound = 24,
        /// A hash layer's product point.
        HashProductPoint = 25,
        /// An equality or local round of a hash layer.
        HashLayerRound = 26,
        /// The challenge that batches a hash layer's three values.
        HashLayerBatch = 27,
        /// An instance round of a hash closing.
        HashClosingRound = 28,
        /// A hash query reduction round.
        HashReductionRound = 29,
        /// A hash source batching round.
        HashBatchRound = 30,
        /// A sampler read reduction round.
        SamplerReduceRound = 33,
        /// The first lane coordinate after the hash piece coordinates.
        HashLaneStart = 37,
    }
}

impl WorkClass {
    /// Work bits for each occurrence of this class.
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::ArithmeticPoint
            | Self::UseHintPoint
            | Self::SamplerPoint
            | Self::BitTestWeight
            | Self::ProjectionSeed
            | Self::HashLayerBatch
            | Self::HashClosingRound
            | Self::HashReductionRound
            | Self::HashBatchRound
            | Self::HashLaneStart => 1,
            Self::NativeRound | Self::SamplerReduceRound | Self::HashLayerRound => 2,
            Self::UseHintScalar | Self::SamplerZeroCheckRound | Self::ArithmeticAndBitTestRound => {
                3
            }
            Self::SamplerGamma => 4,
            Self::HashProductPoint => 6,
        }
    }
}

/// Encode the class pairs and the separate lift pair for the session statement.
#[must_use]
pub fn schedule() -> Vec<u8> {
    WorkClass::ALL
        .iter()
        .flat_map(|&class| [class as u8, class.bits() as u8])
        .chain([LIFT_POINT_BYTE, LIFT_POINT_BITS as u8])
        .collect()
}

/// Bind [`schedule`] before the first challenge on a standalone channel.
pub fn bind_schedule<C: ProofChannel + ?Sized>(channel: &mut C) -> Result<(), AkitaError> {
    absorb_event(channel, SCHEDULE_LABEL, &schedule())
}

#[cfg(any(test, feature = "test-hooks"))]
pub mod census;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_bytes_are_distinct_and_the_retired_bytes_are_unused() {
        let bytes = WorkClass::ALL.iter().map(|&class| class as u8);
        assert!(bytes.eq([0, 1, 2, 3, 10, 11, 12, 22, 23, 24, 25, 26, 27, 28, 29, 30, 33, 37]));
        let payload = schedule();
        assert_eq!(payload.len(), 38);
        let listed = payload[..36].as_chunks::<2>().0.iter().map(|pair| pair[0]);
        assert!(listed.eq(WorkClass::ALL.iter().map(|&class| class as u8)));
    }

    #[test]
    fn exponents_match_the_table() {
        use WorkClass::*;
        let expected = [
            (ArithmeticPoint, 0, 1),
            (NativeRound, 1, 2),
            (UseHintPoint, 2, 1),
            (UseHintScalar, 3, 3),
            (SamplerPoint, 10, 1),
            (SamplerGamma, 11, 4),
            (SamplerZeroCheckRound, 12, 3),
            (BitTestWeight, 22, 1),
            (ProjectionSeed, 23, 1),
            (ArithmeticAndBitTestRound, 24, 3),
            (HashProductPoint, 25, 6),
            (HashLayerRound, 26, 2),
            (HashLayerBatch, 27, 1),
            (HashClosingRound, 28, 1),
            (HashReductionRound, 29, 1),
            (HashBatchRound, 30, 1),
            (SamplerReduceRound, 33, 2),
            (HashLaneStart, 37, 1),
        ];
        assert_eq!(WorkClass::ALL.len(), expected.len());
        let payload = schedule();
        for (i, (class, id, bits)) in expected.into_iter().enumerate() {
            assert_eq!(WorkClass::ALL[i], class);
            assert_eq!((class as u8, class.bits()), (id, bits));
            assert_eq!(payload[2 * i..2 * i + 2], [id, bits as u8]);
        }
        assert_eq!((LIFT_POINT_BYTE, LIFT_POINT_BITS), (38, 9));
    }

    #[test]
    fn statement_schedule_includes_every_bound_pair() {
        assert_eq!(SCHEDULE_LABEL, b"dovetail/work-schedule/v1");
        assert_eq!(
            schedule(),
            [
                0, 1, 1, 2, 2, 1, 3, 3, 10, 1, 11, 4, 12, 3, 22, 1, 23, 1, 24, 3, 25, 6, 26, 2, 27,
                1, 28, 1, 29, 1, 30, 1, 33, 2, 37, 1, 38, 9,
            ]
        );
    }

    #[cfg(feature = "prover")]
    #[test]
    fn schedule_event_is_bound_on_both_sides() {
        use crate::field::Ext2;
        use crate::transcript::{new_prover_channel, new_verifier_channel, FieldChannel};

        let mut prover = new_prover_channel(b"work-schedule", b"").unwrap();
        bind_schedule(&mut prover).unwrap();
        assert_eq!(prover.narg_string().len(), 0);
        let bound = prover.field_challenge::<Ext2>().unwrap();

        let mut verifier = new_verifier_channel(b"work-schedule", b"", &[]).unwrap();
        bind_schedule(&mut verifier).unwrap();
        assert_eq!(verifier.field_challenge::<Ext2>().unwrap(), bound);
        verifier.check_eof().unwrap();

        // A channel without the event draws another challenge.
        let mut fresh = new_prover_channel(b"work-schedule", b"").unwrap();
        assert_ne!(fresh.field_challenge::<Ext2>().unwrap(), bound);
    }
}
