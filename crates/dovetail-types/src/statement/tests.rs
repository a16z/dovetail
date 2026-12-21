use super::add_message;
use crate::{Error, MAX_MESSAGE_BYTES, MAX_TOTAL_MESSAGE_BYTES};

/// The message of a row that the scripted check refuses as a key of a
/// wrong length.
#[cfg(feature = "parallel-verifier")]
const REFUSED_KEY: &[u8] = b"key";
/// The message of a row that the scripted check refuses as a message
/// that is too long.
#[cfg(feature = "parallel-verifier")]
const REFUSED_MESSAGE: &[u8] = b"message";

/// The refusal of the scripted check for a row with this message.
#[cfg(feature = "parallel-verifier")]
fn scripted_refusal(message: &[u8]) -> Option<Error> {
    if message == REFUSED_KEY {
        Some(Error::PublicKeyLength)
    } else if message == REFUSED_MESSAGE {
        Some(Error::MessageLength)
    } else {
        None
    }
}

#[test]
fn maximum_frames_fit_all_records_and_the_total_message_budget() {
    use super::{max_signed_input_bytes, max_statement_bytes, statement_encoded_len};
    use crate::ParameterSet::{MlDsa44, MlDsa65, MlDsa87};

    for (set, key, signature) in [
        (MlDsa44, 1312, 2420),
        (MlDsa65, 1952, 3309),
        (MlDsa87, 2592, 4627),
    ] {
        let public = 28 + 65_536 * (key + 4) + (1 << 24);
        assert_eq!(
            statement_encoded_len(set, 65_536, MAX_TOTAL_MESSAGE_BYTES),
            Some(public)
        );
        assert_eq!(max_statement_bytes(set), public);
        assert_eq!(
            max_signed_input_bytes(set),
            28 + public + 4 + 65_536 * signature
        );
    }
}

#[test]
fn budget_addition_checks_overflow_and_inclusive_limits() {
    assert_eq!(add_message(usize::MAX, 1), Err(Error::LengthOverflow));
    assert_eq!(
        add_message(MAX_TOTAL_MESSAGE_BYTES, 1),
        Err(Error::TotalMessageLength)
    );
    assert_eq!(add_message(0, MAX_MESSAGE_BYTES), Ok(MAX_MESSAGE_BYTES));
    assert_eq!(
        add_message(0, MAX_MESSAGE_BYTES + 1),
        Err(Error::MessageLength)
    );
    assert_eq!(
        add_message(MAX_TOTAL_MESSAGE_BYTES - 1, 1),
        Ok(MAX_TOTAL_MESSAGE_BYTES)
    );
}

macro_rules! statement_tests {
    ($module:ident, $marker:ident) => {
        mod $module {
            use crate::statement::{
                BinaryStatementFor, PublicRecordFor, StatementFor, StatementViewFor,
            };
            use crate::{$marker, ParamSet};

            type PublicRecord = PublicRecordFor<$marker>;
            type Statement = StatementFor<$marker>;
            type BinaryStatement<'a> = BinaryStatementFor<'a, $marker>;
            type StatementView<'a> = StatementViewFor<'a, $marker>;
            const SET: crate::ParameterSet = $marker::SET;
            const PUBLIC_KEY_BYTES: usize = crate::public_key_bytes(SET);

            include!("tests/per_set.rs");
        }
    };
}

statement_tests!(mldsa44, MlDsa44);
statement_tests!(mldsa65, MlDsa65);
statement_tests!(mldsa87, MlDsa87);
