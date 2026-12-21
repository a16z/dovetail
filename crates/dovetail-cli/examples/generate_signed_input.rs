//! Generate the same public test fixtures used by the proof regression tests.
#![allow(
    clippy::duplicate_mod,
    reason = "each ML-DSA set specializes the same source with distinct types and compile-time dimensions"
)]
#![forbid(unsafe_code)]

macro_rules! generator {
    ($set:ident, $marker:ident) => {
        #[path = ""]
        mod $set {
            use dovetail_types::{ParamSet, $marker};
            type PublicRecord = dovetail_types::PublicRecordFor<$marker>;
            type Statement = dovetail_types::StatementFor<$marker>;
            const SELECTED_SET: dovetail_types::ParameterSet = $marker::SET;
            use dovetail_cli::$set::input;
            #[path = "../src/figures.rs"]
            mod figures;

            pub fn generate(count: u32) -> Result<(Vec<u8>, serde_json::Value), super::Error> {
                let (batch, replacements) = figures::generate(count)?;
                let public_hash = super::sha256(&batch.statement().encode());
                let input = batch.encode();
                let report = serde_json::json!({
                    "recipe": "figures-v1",
                    "parameter_set": SELECTED_SET.name(),
                    "records": count,
                    "distinct_keys": count,
                    "replacements": replacements,
                    "signed_input_sha256": super::sha256(&input),
                    "public_statement_sha256": public_hash,
                });
                Ok((input, report))
            }
        }
    };
}

generator!(mldsa44, MlDsa44);
generator!(mldsa65, MlDsa65);
generator!(mldsa87, MlDsa87);

type Error = Box<dyn std::error::Error + Send + Sync>;
use sha2::{Digest, Sha256};
use std::{env, fs::File, io::Write};

fn sha256(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(text, "{byte:02x}").expect("writing to a String cannot fail");
    }
    text
}

fn main() -> Result<(), Error> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [set, count, path] = args.as_slice() else {
        return Err("usage: generate_signed_input 44|65|87 RECORDS OUTPUT".into());
    };
    let count: u32 = count.to_str().ok_or("invalid count")?.parse()?;
    let (input, report) = match set.to_str() {
        Some("44") => mldsa44::generate(count)?,
        Some("65") => mldsa65::generate(count)?,
        Some("87") => mldsa87::generate(count)?,
        _ => return Err("expected parameter set 44, 65 or 87".into()),
    };
    File::create_new(path)?.write_all(&input)?;
    println!("{report}");
    Ok(())
}
