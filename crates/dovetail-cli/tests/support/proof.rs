use super::Statement;
use dovetail_types::wire::mldsa44::{ProofEnvelope, PROOF_MAGIC};
use dovetail_types::{codec::encode_header_for, ParameterSet::MlDsa44 as SELECTED_SET};

/// Only the outer frame is valid. Transport and binding checks must reject
/// their inputs before attempting to decode the truncated body.
pub fn proof_frame(statement: &Statement) -> Vec<u8> {
    let records = statement.records().len();
    let mut bytes = encode_header_for(PROOF_MAGIC, SELECTED_SET, records)
        .unwrap()
        .to_vec();
    bytes.extend_from_slice(&statement.digest());
    bytes.extend_from_slice(&[0; 32]);
    let body = b"PROOF-V1";
    bytes.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
    bytes.extend_from_slice(body);
    let frame = ProofEnvelope::decode(&bytes).unwrap();
    assert_eq!(frame.records, records);
    assert_eq!(frame.statement, statement.digest());
    assert_eq!(frame.body, body);
    bytes
}
