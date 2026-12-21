//! Regenerate and check the selected roster's protocol opening artifacts.
#![allow(
    clippy::duplicate_mod,
    reason = "each ML-DSA set specializes the same source with distinct types and compile-time dimensions"
)]
#![forbid(unsafe_code)]
#![recursion_limit = "256"]
#![warn(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#![warn(clippy::many_single_char_names)]

use std::error::Error;

#[path = ""]
mod mldsa44 {
    use dovetail_commitment::mldsa::mldsa44::protocol;
    use dovetail_types::MlDsa44 as Set;
    pub mod catalog;
    mod planning;
}

#[path = ""]
mod mldsa65 {
    use dovetail_commitment::mldsa::mldsa65::protocol;
    use dovetail_types::MlDsa65 as Set;
    pub mod catalog;
    mod planning;
}

#[path = ""]
mod mldsa87 {
    use dovetail_commitment::mldsa::mldsa87::protocol;
    use dovetail_types::MlDsa87 as Set;
    pub mod catalog;
    mod planning;
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [set, records] = args.as_slice() else {
        return Err("usage: generate_catalog 44|65|87 RECORDS".into());
    };
    let records = records.parse()?;
    match set.as_str() {
        "44" => mldsa44::catalog::run(records),
        "65" => mldsa65::catalog::run(records),
        "87" => mldsa87::catalog::run(records),
        _ => Err("expected parameter set 44, 65 or 87".into()),
    }
}
