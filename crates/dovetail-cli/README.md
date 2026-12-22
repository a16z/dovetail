# ML-DSA aggregate command line

Use `dovetail` to prove a batch of ML-DSA signatures and verify the proof
against a public statement. This is a research implementation. The paper's
theorem covers ML-DSA-44 only. See the [Dovetail proof correspondence](../../specs/linear-weights.md#7-dovetail-proof-correspondence)
for the assumptions and the separate argument for ML-DSA-65 and ML-DSA-87.

## Run the CLI

Follow the [quick start](../../README.md#quick-start) to generate 256 test
records, prove them and verify the result. Every binary supports all three
sets. Put `--parameter-set 44|65|87` before the command (default `44`).
The default build enables `parallel`, which includes `prover` and `parallel-verifier`.
By default, parallel commands use the available CPU count, up to 1,024 workers.
Use `--threads N` to choose a worker count. Serial commands use one worker.

- [Choose a build and parameter set](../../specs/mldsa-cli.md)
- [Read a proof bundle](../../specs/mldsa-cli.md#prove-and-verify) or [reuse public key expansions](../../specs/mldsa-cli.md#expand-keys)
- [Interpret receipts and exit codes](../../specs/mldsa-cli.md#reports-and-exit-codes)
- [Measure a run](../../bench/README.md) or [run command tests](../../CONTRIBUTING.md#command-tests)

## Prove 65,536 records

All three sets accept powers of two from 256 through 65,536. Use the same
count for the generator, `prove` and `verify`. For example, after the
[quick start build](../../README.md#quick-start), run these commands from
the repository root with unused input and bundle paths. The generator uses
public test keys.

```sh
target/release/examples/generate_signed_input 87 65536 signed-87.bin &&
  target/release/dovetail --parameter-set 87 prove \
    --input signed-87.bin --records 65536 --out bundle-87 &&
  target/release/dovetail --parameter-set 87 verify \
    --proof bundle-87/proof.bin --public bundle-87/public.bin --records 65536
```

Check that `bundle-87/result.json` reports `"records":65536` and
`"proof_count":1`. The verifier checks that single proof against the full
ordered statement. Expect `"implemented_checks_passed":true` on success.

## Trace a proof

From the repository root, use the quick start's `signed.bin` and choose
unused paths for the trace and bundle.

```sh
cargo build --release --locked -p dovetail-cli --features trace
DOVETAIL_CHROME_TRACE=target/prove.json ./target/release/dovetail prove \
  --input signed.bin --records 256 --out traced-bundle
```

Open `target/prove.json` in a Chrome trace viewer. Under
`dovetail.prove.execute`, follow the numbered spans from
`dovetail.stage1_commit_g` through `dovetail.stage8_opening`.
Use the [channel order](../../ARCHITECTURE.md#channel-order) to locate the
corresponding code. To trace verification, set `DOVETAIL_CHROME_TRACE` to a
different new file when running `verify`.

## Linux diagnostics

On Linux, [the CLI](src/main.rs) includes `huge_pages` in the prover and
verifier receipts and reports diagnostics on stderr. Parse stdout for results.
The [allocator](src/huge_pages.rs) requests transparent huge pages for aligned
2 MiB regions within allocations of at least 256 MiB. The host must allow
`madvise` and `prctl` or return errors. A policy that kills the process can
prevent the CLI from reporting a result.

`advice_calls`, `advice_failures` and `bytes_advised` count requests and
failures. Accepted advice does not guarantee backing.
`anon_huge_pages_observed_at_points_kib` gives the largest successful process
reading in KiB or null if none succeeded. After accepted advice the prover
can sample at witness release and at final reporting. The verifier can
sample only at final reporting. These readings can miss the peak.

## Kernel overrides

Use these settings for tests and comparisons on the same machine. Each
dispatcher reads its variable once at first use and caches the choice for
the process. Start a new process for each comparison. The implementations
produce identical bytes.

| Variable | Runtime dispatcher | Accepted values |
|---|---|---|
| `DOVETAIL_KECCAK_GKR_KERNELS` | Keccak GKR layer and row kernels | `portable`, `pclmul`, `avx2`, `avx512` |
| `DOVETAIL_TRANSPOSE_KERNELS` | Keccak GKR witness transpose | `portable`, `avx2`, `avx512` |
| `DOVETAIL_MLDSA_NATIVE_KERNELS` | ML-DSA prover tables and wide round | `portable`, `avx2`, `avx512` |
| `DOVETAIL_MLDSA_PERKEY_KERNELS` | ML-DSA per-key verifier | `portable`, `avx2`, `avx512` |
| `DOVETAIL_PARITY_KERNELS` | Parity bridge row counts | `portable`, `popcnt`, `avx2`, `avx512` |
| `DOVETAIL_BIT_TEST_CONTRACT` | Bit-test table contraction | `portable`, `avx2`, `avx512` |
| `DOVETAIL_BIT_TEST_MATERIALIZE` | Bit-test table materialization | `portable`, `avx2`, `avx512` |
| `DOVETAIL_BIT_TEST_HAMMING` | Bit-test Hamming counts | `portable`, `avx2`, `avx512` |
| `DOVETAIL_MLDSA_NTT` | ML-DSA number-theoretic transform and sums of products | `portable`, `avx2`, `avx512` |
| `DOVETAIL_MLDSA_EXPAND_SIMD` | ML-DSA matrix expansion (rejection sampling) | `portable`, `avx2`, `avx512` |
| `DOVETAIL_KECCAK_BACKEND` | Batched Keccak with `dovetail-keccak/test-hooks` | `auto`, `platform`, `hybrid` (AArch64 with SHA3), `avx2`, `avx512` (x86-64) |

All variables except `DOVETAIL_KECCAK_BACKEND` apply only to x86-64 builds
that include the corresponding runtime dispatcher. Every x86-64 prover build
includes the Keccak GKR layer dispatcher. Unset variables and `auto` for
Keccak use CPU detection. An unknown name, a non-Unicode value or a
backend unavailable on this CPU also uses that default. In the dispatcher's
own unit tests (`cfg(test)`, including release tests), these bad overrides
panic so a comparison cannot silently exercise the wrong implementation.
Libraries built as dependencies, including for integration tests, use the
ordinary fallback.
