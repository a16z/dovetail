//! Dev-only export/comparison utility. Arguments: `export FILE` or `compare A B`.
#![forbid(unsafe_code)]

use dovetail_tables::{relation, witness};

#[path = "../tests/support/mod.rs"]
mod support;
use std::{env, fs, io::Read};
use support::{Fixture, COLUMNS, MAX_BYTES, TABLES};
fn read(path: &str) -> Fixture {
    let mut bytes = Vec::new();
    fs::File::open(path)
        .expect("open fixture")
        .take((MAX_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .expect("read fixture");
    Fixture::decode(&bytes).expect("canonical fixture")
}
fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [op, path] if op == "export" => {
            fs::write(path, Fixture::native().encode()).expect("write fixture");
        }
        [op, a, b] if op == "compare" => {
            let a = read(a);
            let b = read(b);
            assert_eq!(a, b, "exact decoded fixture comparison");
            println!("Exact agreement: columns {COLUMNS:?}; tables {TABLES:?}; public statement, inputs, points and claims");
        }
        _ => panic!("usage: fixture export FILE | fixture compare A B"),
    }
}
