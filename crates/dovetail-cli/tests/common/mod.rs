use super::{PublicRecord, Statement, PUBLIC_KEY_BYTES};

// Canonical public parser inputs only; these are not signed or accepted proofs.
pub fn statement(count: usize) -> Statement {
    let records = (0..count)
        .map(|index| {
            let message = if index == 0 {
                vec![]
            } else {
                u32::try_from(index % 5).unwrap().to_le_bytes().to_vec()
            };
            PublicRecord::new(&[0; PUBLIC_KEY_BYTES], &message).unwrap()
        })
        .collect();
    Statement::new(records).unwrap()
}

mod transport;
pub use transport::json;
