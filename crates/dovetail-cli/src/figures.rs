//! Deterministic paper fixtures. These keys are public and for benchmarks only.
#![forbid(unsafe_code)]

use super::input::{SignedInput, SIGNATURE_BYTES};
use super::{PublicRecord, Statement, SELECTED_SET};
use dovetail_mldsa::{bounded::BoundedVerifyingKey, scheme, Error};
use dovetail_types::{codec::parameter_set_byte, profile::AggregateProfile};
use rayon::prelude::*;
use std::collections::HashSet;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct Record {
    public: PublicRecord,
    signature: [u8; SIGNATURE_BYTES],
    replacements: u32,
}

fn record(index: u32) -> Result<Record> {
    let message = index.to_le_bytes();
    // Keep the seed bytes from the figures, including the original project name.
    let mut seed = [0_u8; 32];
    seed[..13].copy_from_slice(b"aerie-figures");
    seed[13] = parameter_set_byte(SELECTED_SET);
    seed[16..20].copy_from_slice(&message);
    for attempt in 0..=u32::MAX {
        seed[20..24].copy_from_slice(&attempt.to_le_bytes());
        let (key, secret) = scheme::keygen_internal(SELECTED_SET, &seed);
        let bounded = match BoundedVerifyingKey::new(SELECTED_SET, &key) {
            Err(Error::MatrixCapacity) => continue,
            result => result?,
        };
        let signature = scheme::sign(SELECTED_SET, &secret, &message, b"", &[0; 32])?;
        match bounded.prepare(&message, &signature) {
            Err(Error::ChallengeCapacity) => continue,
            result => {
                result?;
            }
        }
        return Ok(Record {
            public: PublicRecord::new(&key, &message)?,
            signature: signature
                .try_into()
                .map_err(|_| "unexpected signature width")?,
            replacements: attempt,
        });
    }
    Err(Error::SigningExhausted.into())
}

/// Produce a distinct-key batch and the number of retries for the selected set.
pub fn generate(count: u32) -> Result<(SignedInput, u64)> {
    AggregateProfile::new(count as usize)?;
    let rows: Vec<Record> = (0..count)
        .into_par_iter()
        .map(record)
        .collect::<Result<_>>()?;
    let distinct = rows
        .iter()
        .map(|row| row.public.public_key())
        .collect::<HashSet<_>>()
        .len();
    if distinct != rows.len() {
        return Err("duplicate benchmark key".into());
    }
    let replacements: u64 = rows.iter().map(|row| u64::from(row.replacements)).sum();
    let (public, signatures) = rows.into_iter().map(|r| (r.public, r.signature)).unzip();
    let statement = Statement::new(public)?;
    Ok((SignedInput::new(statement, signatures)?, replacements))
}
