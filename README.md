# Dovetail

Dovetail aggregates ML-DSA-44, ML-DSA-65 or ML-DSA-87
([FIPS 204](https://doi.org/10.6028/NIST.FIPS.204)) signatures into one
succinct lattice-based proof. It is built on the
[Akita](https://eprint.iacr.org/2026/1983) polynomial commitment scheme.

Each signature in a batch keeps its own public key and message. One proof covers
one parameter set; ML-DSA-44, ML-DSA-65 and ML-DSA-87 signatures cannot be
mixed. Unlike schemes that publish per-signature challenge hashes or salts, a
Dovetail aggregate publishes no per-signature data: its size grows only
logarithmically with the batch size.

The paper, [*Dovetail: Efficient Aggregation of ML-DSA Signatures*](dovetail.pdf),
describes the protocol, proves its security and reports the measurements below.

> **Status:** Unaudited research release (`DOVETAIL-PROOF-V1`). Proof
> interchange requires the same pinned revision and profile.

## What a proof shows

An accepting proof shows that, for every ordered record `(public_key, message)`
in the statement, a signature exists that:

- passes FIPS 204 ML-DSA verification in pure mode with the empty context on
  byte-string messages, covering both the SHAKE256 hashing (`SampleInBall` and
  the final challenge hash) and the modular arithmetic, `UseHint` rounding,
  response norm bound and hint-weight bound;
- satisfies the capped sampling limits for public-key matrix expansion and
  sparse-challenge sampling
  ([`specs/mldsa-cli.md#signed-input`](specs/mldsa-cli.md#signed-input)).

The verifier receives only the ordered list of public keys and messages and the
single proof. Signatures are never sent to the verifier. Witness omission does
not establish zero knowledge; zero knowledge is not claimed.

Dovetail supports pure ML-DSA with the empty context on byte-string messages.
Pre-hash mode (`HashML-DSA`) and non-empty contexts are unsupported. The full
statement and protocol specification are in
[`specs/linear-weights.md`](specs/linear-weights.md).

## Build and test

Dovetail requires Rust 1.99.1, selected automatically by
[rust-toolchain.toml](rust-toolchain.toml). On Linux x86-64 install a C
toolchain and linker (for example, `build-essential` on Ubuntu). On Apple
silicon install the Xcode Command Line Tools.

```sh
cargo test --workspace --locked --lib --bins --tests --profile ci
```

[CONTRIBUTING.md](CONTRIBUTING.md) lists the full workspace, CLI and protocol
checks. Dovetail pins [Akita](https://github.com/LayerZero-Labs/akita) at
[`e70338cd`](https://github.com/LayerZero-Labs/akita/commit/e70338cdad5a6e664aa6af0f4f8e2fabc2f79d0f)
in [Cargo.toml](Cargo.toml), enabling `dev-protocol` for terminal-block
recomputation.

## Quick start

Build the CLI and the
[test input generator](crates/dovetail-cli/examples/generate_signed_input.rs)
from the repository root. Both support ML-DSA-44, ML-DSA-65 and ML-DSA-87 in a
single build. The generator uses publicly known signing seeds; use its keys
only for tests and benchmarks.

```sh
cargo build --release --locked -p dovetail-cli --bin dovetail
cargo build --release --locked -p dovetail-cli --example generate_signed_input
./target/release/dovetail --help
```

Generate 256 ML-DSA-44 signatures, prove the batch and verify the proof:

```sh
./target/release/examples/generate_signed_input 44 256 signed.bin &&
  ./target/release/dovetail prove --input signed.bin --records 256 --out bundle &&
  ./target/release/dovetail verify --proof bundle/proof.bin --public bundle/public.bin --records 256
```

Expect exit code `0` and `"implemented_checks_passed": true` in the verifier's
[JSON receipt](specs/mldsa-cli.md#verifier-receipt). For ML-DSA-65 or
ML-DSA-87, pass `65` or `87` as the generator's first argument and pass
`--parameter-set 65` or `--parameter-set 87` before `prove`, `verify` or
`expand-keys`.

## Usage

The `dovetail` facade exposes one module per parameter set:
`dovetail::mldsa44`, `dovetail::mldsa65` and `dovetail::mldsa87`. Values built
for one parameter set do not type-check against another.

```rust
# #[cfg(feature = "prover")]
# fn main() {
use dovetail::mldsa44::{
    prove, verify_with_setup, PublicRecord, Statement, VerifierSetup,
};

/// Each record is (public_key, signature, message) for a signature that
/// verifies under FIPS 204 pure ML-DSA-44 with an empty context.
fn aggregate(
    records: &[(Vec<u8>, Vec<u8>, Vec<u8>)],
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut public_records = Vec::with_capacity(records.len());
    let mut signatures = Vec::with_capacity(records.len());
    for (public_key, signature, message) in records {
        public_records.push(PublicRecord::new(public_key, message)?);
        signatures.push(signature.as_slice());
    }
    let statement = Statement::new(public_records)?;
    let proof = prove(&statement, &signatures)?;

    // VerifierSetup depends only on the parameter set and record count;
    // build once and reuse across batches of the same size.
    let setup = VerifierSetup::new(records.len())?;
    verify_with_setup(&setup, &statement, &proof)?;
    Ok(proof)
}
# }
# #[cfg(not(feature = "prover"))]
# fn main() {}
```

The `dovetail` facade defaults to verification alone. Enable `prover` to
generate proofs, `parallel-verifier` for multithreaded verification, or
`parallel` for both proving and multithreaded verification. The CLI defaults to
`parallel`. Direct callers can also use `dovetail-prover` and
`dovetail-verifier` independently; see
[Rust entry points](ARCHITECTURE.md#entry-points).

**Worker stacks.** Parallel commands use one Rayon worker per available CPU
(up to 1,024 workers), with at least 8 MiB of stack per worker.
[Cargo configuration](.cargo/config.toml) sets `RUST_MIN_STACK=8388608` for
workspace tests. Downstream applications calling into Rayon pools should set
`RUST_MIN_STACK=8388608` or configure `.stack_size(8 << 20)` on their
`ThreadPoolBuilder`.

### Verifier-only builds

For verification only, depend on `dovetail` with default features (no `prover`)
or on `dovetail-verifier` directly. Both exclude proving, witness construction
and the Akita prover backend; add `parallel-verifier` for multithreaded
verification. For a verifier-only CLI binary:

```sh
cargo build --release --locked -p dovetail-cli --bin dovetail --no-default-features --target-dir target-verifier
./target-verifier/release/dovetail --help
```

## Batch sizes

All three parameter sets support every power-of-two batch size from **256
through 65,536** records (27 configurations in total). The CLI produces one
proof for the entire batch without padding; intermediate batch sizes can be
padded up to the next power of two by repeating a valid record.

For comparison, a single FIPS 204 signature is **2,420 bytes** for ML-DSA-44,
**3,309 bytes** for ML-DSA-65 and **4,627 bytes** for ML-DSA-87. Across all
27 configurations, a Dovetail proof stays between **106 KB and 117 KB**,
reaching **1.77 to 1.79 bytes per signature** at 65,536 records (up to
**2,591x** compression for ML-DSA-87).

## Benchmarks

### Run a benchmark

With the binaries built above, Git and Python 3.11 or newer, run a 256-record
smoke trial and summarize the saved receipt:

```sh
python3 bench/run.py smoke --set 44 --generator target/release/examples/generate_signed_input \
  --cli default=target/release/dovetail --out target/smoke-44
python3 bench/run.py summary target/smoke-44 --csv
```

See the [benchmark guide](bench/README.md) for scaling runs, cross-set
comparisons, native verification and stage traces.

### Results

Measured on this release's code on an Apple M5 Max (18 CPU cores, 128 GiB,
macOS 26.6, 14-inch MacBook Pro in High Power mode) with Rust 1.99.1, under
distinct public keys in pure mode with an empty context. Each timing is the
median of 24 cold runs launched back to back; proving uses 18 threads and
verification uses 1 thread. Native verification runs `mldsa-native` 2.1.0
([`c9999d77`](https://github.com/pq-code-package/mldsa-native/tree/c9999d77599a9f0f0281ad745ad59a83f177b22c))
on one thread over the same signatures. Proof size excludes the verifier-supplied
public statement and shared public setup. Peak memory is peak prover RSS.

ML-DSA-44 (raw signature: 2,420 B):

| Signatures | Proof (B) | B/sig. | Prove, 18 threads | Verify, 1 thread | Native, 1 thread | Peak memory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 106,269 | 415.11 | 0.165 s | 0.0236 s | 0.0026 s | 0.31 GiB |
| 512 | 107,840 | 210.62 | 0.205 s | 0.0191 s | 0.0053 s | 0.39 GiB |
| 1,024 | 108,085 | 105.55 | 0.214 s | 0.0247 s | 0.0106 s | 0.36 GiB |
| 2,048 | 109,297 | 53.37 | 0.262 s | 0.0347 s | 0.0213 s | 0.56 GiB |
| 4,096 | 110,402 | 26.95 | 0.358 s | 0.0616 s | 0.0428 s | 0.96 GiB |
| 8,192 | 111,629 | 13.63 | 0.507 s | 0.0849 s | 0.0917 s | 1.40 GiB |
| 16,384 | 112,763 | 6.88 | 0.778 s | 0.1522 s | 0.1802 s | 2.26 GiB |
| 32,768 | 113,566 | 3.47 | 1.354 s | 0.2848 s | 0.3513 s | 4.37 GiB |
| 65,536 | 115,754 | 1.77 | 2.714 s | 0.5353 s | 0.7232 s | 8.24 GiB |

ML-DSA-65 (raw signature: 3,309 B):

| Signatures | Proof (B) | B/sig. | Prove, 18 threads | Verify, 1 thread | Native, 1 thread | Peak memory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 107,461 | 419.77 | 0.213 s | 0.0356 s | 0.0047 s | 0.35 GiB |
| 512 | 109,035 | 212.96 | 0.266 s | 0.0293 s | 0.0098 s | 0.40 GiB |
| 1,024 | 109,261 | 106.70 | 0.252 s | 0.0367 s | 0.0195 s | 0.37 GiB |
| 2,048 | 110,552 | 53.98 | 0.336 s | 0.0559 s | 0.0391 s | 0.66 GiB |
| 4,096 | 111,580 | 27.24 | 0.437 s | 0.0992 s | 0.0812 s | 1.13 GiB |
| 8,192 | 112,563 | 13.74 | 0.646 s | 0.1395 s | 0.1561 s | 1.75 GiB |
| 16,384 | 113,552 | 6.93 | 1.032 s | 0.2532 s | 0.2978 s | 2.88 GiB |
| 32,768 | 114,558 | 3.50 | 1.856 s | 0.4586 s | 0.5753 s | 5.45 GiB |
| 65,536 | 116,508 | 1.78 | 4.622 s | 0.8537 s | 1.1494 s | 10.46 GiB |

ML-DSA-87 (raw signature: 4,627 B):

| Signatures | Proof (B) | B/sig. | Prove, 18 threads | Verify, 1 thread | Native, 1 thread | Peak memory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 108,176 | 422.56 | 0.206 s | 0.0418 s | 0.0073 s | 0.42 GiB |
| 512 | 109,724 | 214.30 | 0.264 s | 0.0353 s | 0.0145 s | 0.46 GiB |
| 1,024 | 109,586 | 107.02 | 0.265 s | 0.0460 s | 0.0291 s | 0.48 GiB |
| 2,048 | 111,177 | 54.29 | 0.356 s | 0.0743 s | 0.0583 s | 0.85 GiB |
| 4,096 | 111,933 | 27.33 | 0.486 s | 0.1305 s | 0.1187 s | 1.53 GiB |
| 8,192 | 113,178 | 13.82 | 0.726 s | 0.2084 s | 0.2330 s | 2.10 GiB |
| 16,384 | 113,895 | 6.95 | 1.237 s | 0.3780 s | 0.4652 s | 2.76 GiB |
| 32,768 | 116,102 | 3.54 | 2.216 s | 0.7232 s | 0.9304 s | 6.00 GiB |
| 65,536 | 117,021 | 1.79 | 5.758 s | 1.3743 s | 1.8608 s | 11.66 GiB |

On an idle laptop (median of 11 fresh runs, each after a 30-second pause),
proving 32,768 signatures takes 1.203 s for ML-DSA-44 (~27,000 signatures/s),
1.662 s for ML-DSA-65 and 2.125 s for ML-DSA-87; proving 65,536 signatures
takes 2.251 s (~29,000 signatures/s), 4.058 s and 5.269 s. Across all three
parameter sets, single-thread aggregate verification is faster than native
verification from 8,192 signatures onward. At 32,768 ML-DSA-44 signatures,
single-thread proving takes 11.31 s (33.2x native verification on one thread,
falling to 22x with Armv8 SHA-3 instructions disabled on both sides), and
18-thread verification runs in 22.8 ms (12.5x faster than single-thread
verification).

On a dedicated AMD EPYC 9355P server (16 cores / 32 hardware threads for
proving, 1 thread for verification, 32,768 ML-DSA-44 signatures under distinct
keys), Dovetail produces a 113,566 B aggregate in 1.489 s cold (1.457 s warm)
and verifies in 0.328 s (vs. 0.462 s native) using 3.17 GiB peak RSS, compared
with 1,611,787 B (14x larger), 2.172 s cold (1.850 s warm), 0.692 s verify and
15.62 GiB RSS (~5x higher peak memory) for Zhang and Zhang's AVX-512 IFMA
implementation ([ePrint 2026/2936](https://eprint.iacr.org/2026/2936)); full
details appear in Section 6 of [dovetail.pdf](dovetail.pdf).

## Security

See [SECURITY.md](SECURITY.md) for the security policy and vulnerability
reporting.

The [paper](dovetail.pdf) proves knowledge soundness and chosen-key aggregate
unforgeability for all three parameter sets (ML-DSA-44, ML-DSA-65 and
ML-DSA-87) across all 27 batch sizes in the classical random-oracle model under
Module-SIS and collision resistance of the SHA-3 family.

The protocol, codecs and verifier checks are specified in `specs/`:

- [`linear-weights.md`](specs/linear-weights.md): proof format, transcript,
  protocol checks, verifier check inventory and proof correspondence;
- [`mldsa-digit-range.md`](specs/mldsa-digit-range.md): non-canonical bit
  weights, native module weights and `UseHint` boundary cases;
- [`mldsa-cli.md`](specs/mldsa-cli.md): CLI commands, signed inputs, key
  expansion and JSON receipts.

## Workspace

| Crate | Responsibility |
| --- | --- |
| `crates/dovetail` | Public Rust facade (`dovetail::mldsa44`, `mldsa65`, `mldsa87`) |
| `crates/dovetail-cli` | CLI binary, signed inputs, optional key files, bundles and receipts |
| `crates/dovetail-prover` | Record preparation, stored keys, witness construction, proving and encoding |
| `crates/dovetail-verifier` | Statement and proof checks, setup, transcript replay and opening verification |
| `crates/dovetail-protocol` | Shared stage outputs, linear claims and transcript operations |
| `crates/dovetail-mldsa` | FIPS 204 verification, bounded witness export and optional signing |
| `crates/dovetail-mldsa-arith` | Extension-field arithmetic, per-key evaluation and quotient reductions |
| `crates/dovetail-tables` | Batch layouts, key preprocessing, relation bounds, sampler schedule and tables |
| `crates/dovetail-hash` | SHAKE relation and binary evaluation claims |
| `crates/dovetail-keccak` | Runtime dispatch for batched Keccak permutations |
| `crates/dovetail-keccak-gkr` | Twelve-round Keccak GKR reduction to evaluation claims |
| `crates/dovetail-bit-test` | FastBool Booleanity checks and packed ternary projections |
| `crates/dovetail-types` | Parameter sets, bit-table layouts, codecs, session binding and transcript labels |
| `crates/dovetail-proof` | Fields, transcript, errors, parallel helpers and opening verification |
| `crates/dovetail-proof-prover` | Packed commitments and Akita opening proofs for all three sets |
| `crates/dovetail-commitment` | Commitment presets, installed catalogs and setup admission |
| `crates/dovetail-catalog` | Offline schedule planning and catalog generation |

## Documentation

Start with the [specification index](specs/README.md) and
[architecture guide](ARCHITECTURE.md). The [paper](dovetail.pdf) gives the full
protocol, security proofs and evaluation. See also the
[CLI guide](crates/dovetail-cli/README.md),
[benchmark guide](bench/README.md) and
[third-party notices](THIRD-PARTY-NOTICES.md).

## Related work

- National Institute of Standards and Technology, *FIPS 204: Module-Lattice-Based
  Digital Signature Standard*, [doi:10.6028/NIST.FIPS.204](https://doi.org/10.6028/NIST.FIPS.204).
- Centelles, Dao, Badakhshan, and Thaler, *Aerie: Efficient Aggregation of
  Falcon Signatures*, [ePrint 2026/2501](https://eprint.iacr.org/2026/2501).
- Dao, Bodaghi, Khajehpour, Vitto, Badakhshan, Georghiades, Liu, Zhang, and
  Thaler, *Akita: A High-Performance Lattice-Based Polynomial Commitment
  Scheme*, [ePrint 2026/1983](https://eprint.iacr.org/2026/1983).
- [LayerZero-Labs/akita](https://github.com/LayerZero-Labs/akita), the pinned
  lattice multilinear PCS dependency.
- Zhang and Zhang, *Aggregating ML-DSA Signatures Without Recursion: A
  Cross-Field Argument for the Commitment Hash*,
  [ePrint 2026/2936](https://eprint.iacr.org/2026/2936).
- Alloul, *Archive Certificates for ML-DSA-87 Authorizations from an Exact
  Bounded Relation*, [ePrint 2026/2739](https://eprint.iacr.org/2026/2739).
- Dao, *FastBool: Efficient Booleanity Checking via Structured Modular
  Projections*, [ePrint 2026/3264](https://eprint.iacr.org/2026/3264).
- Setty and Thaler, *Twist and Shout: Faster Memory Checking Arguments via
  One-Hot Addressing and Increments*,
  [ePrint 2025/105](https://eprint.iacr.org/2025/105).
- Bloemen, Garreta, Kostrzewa, Londhe, Soukhanov, and Wu, *BitZ: proofs and
  commitments in arbitrary rings through binary fields*,
  [ePrint 2026/2141](https://eprint.iacr.org/2026/2141).
- Sharp and Grubbs, *Faster and Smaller Anonymous Credentials from Standardized
  Signatures*, [ePrint 2026/2615](https://eprint.iacr.org/2026/2615).
- Soukhanov, [Hashcaster](https://github.com/morgana-proofs/hashcaster) and
  [Hashcaster 2](https://github.com/levs57/hashcaster2).

## Acknowledgements

Dovetail is built on [Akita](https://github.com/LayerZero-Labs/akita),
developed at LayerZero Labs, and uses field and transcript crates from
[Jolt](https://github.com/a16z/jolt). Part of Quang Dao's work on Dovetail was
done at LayerZero Labs, which also provided equipment and funded AI model
subscriptions and API usage. Part of Alberto Centelles's work on Dovetail was
done at a16z crypto research, which also funded AI model usage.

We thank the Akita maintainers, Omid Bodaghi, Amirhossein Khajehpour, Taghi
Badakhshan and Giuseppe Vitto, for ongoing discussions and for designing,
implementing and reviewing the Akita capabilities Dovetail relies on.

## License

Dovetail is dual-licensed under the [MIT License](LICENSE-MIT) and the
[Apache License 2.0](LICENSE-APACHE), at your option. Unless stated otherwise,
contributions intentionally submitted for inclusion are dual-licensed on the
same terms. The paper [`dovetail.pdf`](dovetail.pdf) is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
