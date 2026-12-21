use super::Statement;

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|&byte| {
            [
                char::from(DIGITS[usize::from(byte >> 4)]),
                char::from(DIGITS[usize::from(byte & 15)]),
            ]
        })
        .collect()
}

pub fn json(statement: &Statement) -> serde_json::Value {
    let entries: Vec<_> = statement
        .records()
        .iter()
        .map(|record| {
            serde_json::json!({
                "public_key_hex": hex(record.public_key()),
                "message_hex": hex(record.message()),
            })
        })
        .collect();
    serde_json::json!({
        "schema": "dovetail-public-v1",
        "parameter_set": "ML-DSA-44",
        "mode": "pure",
        "context_hex": "",
        "records": statement.records().len(),
        "entries": entries,
    })
}
