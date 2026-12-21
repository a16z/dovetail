//! Per-key timing harness for the fused dot-form verifier pass.
#![deny(clippy::undocumented_unsafe_blocks)]
// Use the names and signed coefficient representation from the ML-DSA arithmetic.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]
#![allow(clippy::cast_possible_wrap)]

use dovetail_mldsa::params::RING_DEGREE;
use dovetail_mldsa::ParameterSet;
use dovetail_mldsa_arith::extension::Ext6;
use dovetail_mldsa_arith::perkey::SharedVectors;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let set = ParameterSet::MlDsa44;
    let params = set.params();
    let count: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);

    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 11
    };

    let lambda: Vec<Ext6> = (0..params.k() * RING_DEGREE)
        .map(|_| Ext6::reduced(core::array::from_fn(|_| next())))
        .collect();
    let low: Vec<Ext6> = (0..params.l() * RING_DEGREE)
        .map(|_| Ext6::reduced(core::array::from_fn(|_| next())))
        .collect();
    let shared = SharedVectors::new(set, &lambda, &low);

    let keys: Vec<Vec<u8>> = (0..count)
        .map(|_| {
            (0..params.public_key_bytes())
                .map(|_| next() as u8)
                .collect()
        })
        .collect();
    let key_refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let mut out = vec![[Ext6::ZERO; 2]; count];

    let start = Instant::now();
    shared
        .eval_keys_batch(&key_refs, &mut out)
        .expect("all keys within budget");
    let elapsed = start.elapsed();
    let acc = out
        .iter()
        .fold(Ext6::ZERO, |sum, pair| sum + pair[0] + pair[1]);
    black_box(acc);

    let us_per_key =
        elapsed.as_secs_f64() * 1e6 / f64::from(u32::try_from(count).expect("count fits u32"));
    println!(
        "perkey_dot_bench keys={count} total_ms={:.2} us_per_key={us_per_key:.3}",
        elapsed.as_secs_f64() * 1e3
    );
}
