//! Time the `BitTest` engine on a random source whose top half is zero, the
//! shape of Dovetail's prime-pass hash source.
//!
//! Model the 512-slice layout with up to nine startup bits. The 256-slice
//! layout uses eight. The verifier timing covers only the seeded, tiled
//! projection weight. The engine runs alone with synthetic challenges.
//!
//! Usage: `engine_bench` `LOG_N` [REPEATS] [full]
#![deny(clippy::undocumented_unsafe_blocks)]

use dovetail_bit_test::engine::{self, Parameters, Prover};
use dovetail_bit_test::field::{E, F};
use dovetail_bit_test::packed_bits::PackedBits;
use jolt_field::Ring as _;
use std::time::Instant;

#[allow(clippy::cast_precision_loss)] // Both counts are powers of two and fit exactly in f64.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let log_n: usize = args[1].parse().unwrap();
    let repeats: usize = args.get(2).map_or(3, |s| s.parse().unwrap());
    let zero_top = args.get(3).is_none_or(|s| s != "full");
    let n = 1usize << log_n;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut words: Vec<u64> = (0..n / 64)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        })
        .collect();
    if zero_top {
        let half = words.len() / 2;
        words[half..].fill(0);
    }
    let bits = PackedBits::from_words(words, n).unwrap();
    let parameters = Parameters::new(log_n).unwrap();
    let startup = 9usize.min(parameters.above_first_core()).min(log_n - 6);
    let lambda: Vec<E> = (0..engine::OUTPUTS)
        .map(|i| E::new(F::from_u64(3 + i as u64), F::from_u64(7 + i as u64)))
        .collect();
    for repeat in 0..repeats {
        let seed = [repeat as u8; 32];
        let t = Instant::now();
        let projection = engine::sample(&parameters, seed).unwrap();
        let sample = t.elapsed();
        let t = Instant::now();
        let forward = engine::forward(&projection, &bits).unwrap();
        let fwd = t.elapsed();
        engine::check_outputs(&parameters, &forward.outputs).unwrap();
        let t = Instant::now();
        let mut prover = Prover::new(&bits, &projection, &forward, &lambda, startup).unwrap();
        let setup = t.elapsed();
        let t = Instant::now();
        let mut point = Vec::new();
        for round in 0..log_n {
            let (c0, c2) = prover.coefficients().unwrap();
            let r = E::new(F::from_u64(11 + round as u64), c0.c0() + c2.c1());
            prover.bind(r).unwrap();
            point.push(r);
        }
        let rounds = t.elapsed();
        let _v = prover.terminal().unwrap();
        let t = Instant::now();
        std::hint::black_box(
            engine::projection_weight_seeded(&parameters, seed, &point, &lambda).unwrap(),
        );
        let verify = t.elapsed();
        let total = sample + fwd + setup + rounds;
        println!(
            "{{\"log_n\":{log_n},\"zero_top\":{zero_top},\"threads\":{},\"sample_ms\":{:.2},\"forward_ms\":{:.2},\"hamming_ms\":{:.2},\"rounds_ms\":{:.2},\"total_ms\":{:.2},\"ns_per_bit\":{:.3},\"ns_per_payload_bit\":{:.3},\"verifier_weight_ms\":{:.3}}}",
            rayon::current_num_threads(),
            sample.as_secs_f64() * 1e3,
            fwd.as_secs_f64() * 1e3,
            setup.as_secs_f64() * 1e3,
            rounds.as_secs_f64() * 1e3,
            total.as_secs_f64() * 1e3,
            total.as_secs_f64() * 1e9 / n as f64,
            total.as_secs_f64() * 1e9 / (if zero_top { n / 2 } else { n }) as f64,
            verify.as_secs_f64() * 1e3,
        );
    }
}
