//! Shared statement types and tests of the parameter-set APIs.
pub use dovetail_types::statement::*;

const _: () = {
    use crate::mldsa44::statement::{DIGEST_DOMAIN, MAX_STATEMENT_BYTES, PUBLIC_KEY_BYTES};
    use crate::{bytes_eq, MAX_TOTAL_MESSAGE_BYTES, SELECTED_SET};
    use dovetail_mldsa::ParameterSet;

    assert!(bytes_eq(
        digest_domain(ParameterSet::MlDsa44),
        DIGEST_DOMAIN_44
    ));
    assert!(bytes_eq(digest_domain(SELECTED_SET), DIGEST_DOMAIN));
    assert!(crate::public_key_bytes(SELECTED_SET) == PUBLIC_KEY_BYTES);
    assert!(max_statement_bytes(SELECTED_SET) == MAX_STATEMENT_BYTES);
    assert!(
        max_statement_bytes(ParameterSet::MlDsa44) < max_statement_bytes(ParameterSet::MlDsa65)
    );
    assert!(
        max_statement_bytes(ParameterSet::MlDsa65) < max_statement_bytes(ParameterSet::MlDsa87)
    );
    assert!(matches!(
        record_encoded_len(ParameterSet::MlDsa44, 0),
        Some(1316)
    ));
    assert!(matches!(
        record_encoded_len(ParameterSet::MlDsa65, 0),
        Some(1956)
    ));
    assert!(matches!(
        record_encoded_len(ParameterSet::MlDsa87, 0),
        Some(2596)
    ));
    assert!(matches!(
        statement_encoded_len(SELECTED_SET, crate::MAX_RECORDS, MAX_TOTAL_MESSAGE_BYTES),
        Some(MAX_STATEMENT_BYTES)
    ));
};

#[cfg(test)]
mod tests;
