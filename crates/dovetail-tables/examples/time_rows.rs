//! Measure shared-key rows and cached-tr hashing. `--memory` reports advisory
//! RSS deltas and retained allocation sizes.
#![forbid(unsafe_code)]
// Match related row and column names to the witness equations.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]

use dovetail_mldsa::{
    bounded::BoundedVerifyingKey, params::RING_DEGREE, public, scheme, ParameterSet,
};
use dovetail_tables::relation::key_public;
use dovetail_tables::witness::{check_row, row_from_prepared, row_witness, ProverKey};
use std::{sync::Arc, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn minimum(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

fn main() -> Result<()> {
    if std::env::args().any(|a| a == "--memory") {
        return memory();
    }
    println!(
        "backend {} (SIMD width {})",
        dovetail_keccak::backend_name(),
        dovetail_keccak::backend_parallel_width()
    );
    #[cfg(feature = "parallel")]
    println!("Rayon workers {}", rayon::current_num_threads());
    println!(
        "host load: {}",
        String::from_utf8(std::process::Command::new("uptime").output()?.stdout)?.trim()
    );
    for set in [ParameterSet::MlDsa44, ParameterSet::MlDsa87] {
        let (pk, sk) = scheme::keygen_internal(set, &[41; 32]);
        let key = BoundedVerifyingKey::new(set, &pk)?;
        let shared = Arc::new(key_public(key.verifying_key()));
        let prover = ProverKey::new(Arc::clone(&shared));
        for count in [8192, 16385] {
            let messages: Vec<_> = (0..count as u32).map(u32::to_le_bytes).collect();
            let inputs: Vec<_> = messages
                .iter()
                .map(|m| (key.verifying_key().tr(), m.as_slice(), b"".as_slice()))
                .collect();
            let mut output = vec![[0; 64]; inputs.len()];
            let (mut batch, mut scalar) = (vec![], vec![]);
            public::message_representatives_into(&inputs, &mut output)?;
            for ((tr, m, ctx), out) in inputs.iter().zip(&output) {
                assert_eq!(*out, public::mu_from_tr(tr, m, ctx)?);
            }
            for pass in 0..31 {
                for batched in [pass % 2 == 0, pass % 2 != 0] {
                    let start = Instant::now();
                    if batched {
                        public::message_representatives_into(&inputs, &mut output)?;
                        batch.push(start.elapsed().as_secs_f64() * 1e3);
                    } else {
                        for ((tr, m, ctx), out) in inputs.iter().zip(&mut output) {
                            *out = public::mu_from_tr(tr, m, ctx)?;
                        }
                        scalar.push(start.elapsed().as_secs_f64() * 1e3);
                    }
                    std::hint::black_box(&output);
                }
            }
            println!(
                "{} {count} rows: batch mu {:.3} ms; scalar cached-tr mu {:.3} ms (minima)",
                set.name(),
                minimum(&batch),
                minimum(&scalar)
            );
        }
        if std::env::args().any(|a| a == "--mu-only") {
            continue;
        }
        let records = (0..1024u32)
            .map(|i| {
                let m = i.to_le_bytes();
                let sig = scheme::sign(set, &sk, &m, b"", &[0; 32])?;
                key.prepare(&m, &sig)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let rows = records
            .iter()
            .map(|r| row_from_prepared(&prover, r))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for _ in 0..5 {
            let start = Instant::now();
            for ((row, _), record) in rows.iter().zip(&records) {
                std::hint::black_box(row_witness(&prover, row, record)?);
            }
            println!("{} witness: {:?}", set.name(), start.elapsed());
            let start = Instant::now();
            for record in &records {
                std::hint::black_box(row_from_prepared(&prover, record)?);
            }
            println!("{} prepared: {:?}", set.name(), start.elapsed());
        }
    }
    Ok(())
}

fn rss_kib() -> Result<u64> {
    let output = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()?;
    Ok(String::from_utf8(output.stdout)?.trim().parse()?)
}

fn memory() -> Result<()> {
    let set = ParameterSet::MlDsa87;
    let (pk, sk) = scheme::keygen_internal(set, &[41; 32]);
    let key = BoundedVerifyingKey::new(set, &pk)?;
    let records = (0..1024u32)
        .map(|i| {
            let message = i.to_le_bytes();
            let sig = scheme::sign(set, &sk, &message, b"", &[0; 32])?;
            key.prepare(&message, &sig)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let before = rss_kib()?;
    let shared = Arc::new(key_public(key.verifying_key()));
    let prover = ProverKey::new(Arc::clone(&shared));
    let rows = records
        .iter()
        .map(|r| row_from_prepared(&prover, r))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let constructed = rss_kib()?;
    for (public, witness) in &rows {
        check_row(&prover, public, witness, 7)?;
    }
    let checked = rss_kib()?;
    assert!(Arc::ptr_eq(&rows[0].0.key, &rows[1].0.key));
    let count = f64::from(u32::try_from(rows.len())?);
    // Residency may fall under memory pressure; it is not retained allocation.
    // RSS is an advisory measurement; rounding its KiB delta to f64 is fine.
    #[allow(clippy::cast_precision_loss)]
    let delta = |rss: u64| (i128::from(rss) - i128::from(before)) as f64 / count;
    println!(
        "Advisory RSS change: construction {:.2} KiB/row; after check_row {:.2} KiB/row",
        delta(constructed),
        delta(checked)
    );
    let (public, w) = &rows[0];
    let coefficients = [
        &public.w1_prime,
        &w.z,
        &w.w_approx,
        &w.hints,
        &w.r0,
        &w.r1,
        &w.e,
        &w.s,
        &w.u,
    ];
    let bytes = size_of_val(public)
        + size_of_val(w)
        + coefficients
            .iter()
            .map(|v| v.capacity() * size_of::<[i32; dovetail_mldsa::params::RING_DEGREE]>())
            .sum::<usize>()
        + w.v.capacity() * size_of::<[i64; dovetail_mldsa::params::RING_DEGREE]>();
    println!("Per-row owned tables and struct bytes, excluding amortized shared key: {bytes}");
    let key_bytes = size_of_val(shared.as_ref())
        + 2 * size_of::<usize>()
        + size_of_val(shared.a())
        + shared
            .a()
            .iter()
            .map(|r| r.capacity() * size_of::<[i32; dovetail_mldsa::params::RING_DEGREE]>())
            .sum::<usize>()
        + shared.t1_shifted().capacity() * size_of::<[i32; dovetail_mldsa::params::RING_DEGREE]>();
    let constructed_bytes = bytes * rows.len() + key_bytes + image_bytes::<u32, RING_DEGREE>(set);
    let checked_bytes = constructed_bytes + image_bytes::<u64, { 2 * RING_DEGREE }>(set);
    println!(
        "Retained Rust allocations including amortized key, excluding allocator overhead: {:.2} / {:.2} KiB per row before / after check_row",
        f64::from(u32::try_from(constructed_bytes)?) / (count * 1024.0),
        f64::from(u32::try_from(checked_bytes)?) / (count * 1024.0),
    );

    std::hint::black_box(&rows);
    Ok(())
}

// Cache vectors collect exact-size iterators. Account for their allocations
// without exposing private NTT images through the library API.
fn image_bytes<T, const N: usize>(set: ParameterSet) -> usize {
    let p = set.params();
    p.k() * size_of::<Vec<[T; N]>>() + (p.k() * p.l() + p.k()) * size_of::<[T; N]>()
}
