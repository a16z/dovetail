# Measure ML-DSA aggregation

Run the commands from the repository root on macOS or Linux. The runner
uses only the Python 3.11 or newer standard library. You can use a Git
checkout or an extracted Git archive. Select one parameter set per run with
`--set 44`, `--set 65` or `--set 87`. Each CLI must support both `prove` and
`verify`. Use a parallel prover build for more than one prover thread.

## Check 256 records

Build the CLI and generator once for all three sets. Build the CLI separately
so that the generator’s test-only signing features stay out of the timed binary.

```sh
cargo build --release --locked -p dovetail-cli --bin dovetail
cargo build --release --locked -p dovetail-cli --example generate_signed_input
GENERATOR=target/release/examples/generate_signed_input
CLI=target/release/dovetail
```

The generator uses public test keys. Each four-byte message is its zero-based
index in little-endian order. The 32-byte seed starts with `aerie-figures`
and the set byte (44, 65 or 87). Bytes 16–19 hold the index and bytes 20–23
hold the attempt number, both little-endian. All other bytes are zero. Signing
uses an empty context and 32 zero bytes of randomness. The generator increments
the attempt number only if a matrix or challenge exceeds its sampling budget.
It reports the replacement count and the SHA-256 digests of both files.

Build the optional [native comparator](native/README.md) and set
`NATIVE=target/native/native` for a full comparison.

Choose a new output directory. The runner keeps signed inputs and proof
bundles, so use test records and allow space for every repetition.

```sh
python3 bench/run.py smoke --set 44 --generator "$GENERATOR" \
  --cli default="$CLI" --out target/smoke-44
```

Expect one JSON summary row in an array and a `complete.json` file.
Add `--native "$NATIVE"` to exercise the comparator. Smoke defaults to
one repetition and one prover thread.

## Collect paper measurements

Give each profile a unique name.
The first CLI supplies the baseline for profile ratios. For example, set
`CLI_A` and `CLI_B` to the two builds you want to compare.

```sh
python3 bench/run.py scaling --set 44 --generator "$GENERATOR" \
  --native "$NATIVE" --cli a="$CLI_A" --cli b="$CLI_B" \
  --threads 8 --repeats 5 --out target/scaling-44
```

By default, `scaling` measures all nine powers of two from 256 through
65,536 records. Each profile produces one proof per size and repetition.
To measure only the largest batch, use a new output directory and run

```sh
python3 bench/run.py scaling --set 44 --generator "$GENERATOR" \
  --native "$NATIVE" --cli default="$CLI" --records 65536 \
  --threads 8 --out target/scaling-44-65536
```

For a comparison across sets, reuse the same executables, sizes, profile names,
thread count and repetitions. Write each run to a separate directory.

```sh
for set in 44 65 87; do
  python3 bench/run.py sets --set "$set" --generator "$GENERATOR" \
    --native "$NATIVE" --cli default="$CLI" --records 32768 \
    --threads 8 --out "target/sets-$set" || break
done
```

Both paper commands default to five repetitions. The `sets` default is
32,768 records, the primary comparison across parameter sets. To reproduce
the earlier comparison, pass `--records 1024`. For either command, use
`--records` to select one or more supported sizes, for example
`--records 512 2048 16384`. Each summary covers only the requested sizes and set.

- The runner calls `GENERATOR SET RECORDS OUTPUT` once per size. The generator
  writes a binary signed input and prints one JSON object with
  `parameter_set` (such as `ML-DSA-65`), `records`, `distinct_keys`,
  `signed_input_sha256`, `public_statement_sha256`, `replacements` (a count)
  and `recipe`. Check the recipe, key count and replacements before comparing runs.
- Supply a comparator that verifies every signature in order.
  `NATIVE SIGNED_INPUT` must print one JSON object with `records`,
  `parameter_set`, `verified` set to true and positive integer `verify_ns`.
  Each repetition shares one native measurement across all profiles.
- The runner passes `--parameter-set SET` before `prove` and `verify`, even
  when you select the CLI default of 44. Every profile proves the same
  file and verifies its own bundle in a fresh
  process with `--threads 1 --setup-timing counted`. The runner reverses profile
  order on alternate repetitions. It sets `RAYON_NUM_THREADS` to the requested
  prover count for proving and to one otherwise. It disables Chrome tracing.
- The runner requires `proof_count` to equal 1 and both CLI receipts to report
  the requested record count. It checks file lengths, hashes, statement
  identity, key counts, published receipts and the verifier's checks.
  The research CLI reports `production_admitted: false` even on success. See the
  [CLI receipt specification](../specs/mldsa-cli.md).

## Summarize a completed run offline

Copy `manifest.json`, `samples.jsonl`, `startup.json` and `complete.json`
together. Summary needs neither executables nor bundles.

```sh
python3 bench/run.py summary target/scaling-44
python3 bench/run.py summary target/scaling-44 --csv > target/scaling-44.csv
```

## Check provenance before comparing runs

Read `manifest.json` for the CPU model, host, threads, Akita pin and executable
digests. On macOS the runner asks `sysctl` for `machdep.cpu.brand_string`.
On Linux it reads `model name` from `/proc/cpuinfo`. If the model is unavailable,
the runner falls back to the processor or architecture name.

Check `cargo_lock_sha256`, `rust_toolchain_sha256` and `rust_channel` against
the workspace files. The `rustc` and `cargo` fields record local `rustc -Vv`
and `cargo -V` output when available. Save the build commands, features,
compiler flags and native comparator's `target/native/build.txt` separately.
The local tools and checkout cannot establish how someone built a supplied binary.

For a Git checkout, check `revision` and `dirty`. If the runner cannot identify
a local commit, both fields are null. In that case, compare `source_sha256`
across clean extractions. It covers relative paths and file contents for
the workspace manifests, lockfile, toolchain, Cargo config, crate trees,
runner and native build script and C source. Keep build outputs under
`target/` and results outside `crates/` to avoid changing the fingerprint.

## Interpret the measurements

Each JSONL line holds one profile sample, the generator receipt and the
shared native result when present. Process wall times in nanoseconds include
launch, I/O and exit. Generation and runner checks fall outside the samples.
The runner times `--parameter-set SET --help` once per CLI and saves the
startup estimate in `startup.json`. The runner never subtracts it.

For each `prove` process, the runner reads peak resident set size (RSS)
with `wait4` for that process ID. It records `prove.peak_rss_bytes` beside
the receipt. The manifest field `wait4_maxrss_unit` identifies the original
unit. macOS reports bytes and Linux reports KiB (1024 bytes).
RSS covers the whole prover process, including loading and bundle publication.
The runner launches the CLI directly and stops the wall timer at process exit,
before reading the captured output and checking the receipt.

Summary groups samples by profile and size. `peak_rss_gib` gives the median
of the available peaks in GiB (2³⁰ bytes). Compare `rss_samples` with `samples`
to check coverage. Older runs and hosts without RSS data yield zero RSS
samples and a null median (empty CSV cell). `proof_bytes_per_signature`
divides median proof bytes by the record count and excludes the public statement.
Keep historical paper figures separate from these measurements. Summary
uses only the samples in the selected directory.

Summary reports median times in seconds.
`prove_seconds` excludes loading and bundle publication.
`cold_complete_seconds` overlaps that interval. Avoid adding them.
`verify_seconds` includes opening setup and excludes file reads and public
decoding. Ratios divide medians. For example, `native_over_verify` divides
native verification time by aggregate verification time. Its wall variant
uses whole processes. `signatures_over_proof` compares raw signature bytes
with proof bytes, excluding the shared public statement.

A failed command or receipt stops collection. Summary checks the completion
file, file digests and exact sample sequence before printing any rows.
For an interrupted run, keep the directory for diagnosis and rerun with
a fresh `--out`.

## Measure prover and verifier stages

Use a separate build with tracing enabled. The benchmark runner clears
`DOVETAIL_CHROME_TRACE` to keep tracing overhead out of the headline timings.
The following commands use the signed input from the smoke run. Each
iteration creates a new bundle and verifies its proof on one thread.

```sh
cargo build --release --locked -p dovetail-cli --bin dovetail --features trace
traces=$(mktemp -d target/traces.XXXXXX)
for i in 1 2 3; do
  bundle="$traces/bundle-$i"
  DOVETAIL_CHROME_TRACE="$traces/prove-$i.json" \
    target/release/dovetail --parameter-set 44 prove \
    --input target/smoke-44/input-256.bin --records 256 --threads 6 \
    --out "$bundle" || exit 1
  DOVETAIL_CHROME_TRACE="$traces/verify-$i.json" \
    target/release/dovetail --parameter-set 44 verify \
    --public "$bundle/public.bin" --proof "$bundle/proof.bin" \
    --records 256 --threads 1 --setup-timing counted || exit 1
done
python3 bench/mldsa_chrome_spans.py "$traces"/prove-*.json
python3 bench/mldsa_chrome_spans.py --verify "$traces"/verify-*.json
```

For the paper breakdown, use the 32,768-record input from the scaling run,
change both record counts, set the prover thread count for the machine
and collect 24 pairs. Record the machine and binaries alongside each run.

The [trace reader](mldsa_chrome_spans.py) measures elapsed time
on the thread running the operation. It groups witness work with the first
commitment and combines stages 2 and 3 before taking medians. For verification,
the first row measures receipt of the first commitment. The fourth stage
includes both the sum-check replay and the deferred per-key check. Parallel
verification can overlap the key check with later stages, so use one
verifier thread for this breakdown.

Inspect missing boundaries, sample counts and unassigned seconds. Setup,
binding and work between named spans can fall outside the seven rows.
The `outside_stages` table identifies which spans account for that time.
Concurrent worker spans can overlap the caller and do not add to its time.
The median row times need not sum to the median total.

The prover reports the encoded bytes of each stage. The first row already
includes the envelope and body framing. The reader checks that the seven
counts sum to the complete proof length for each sample. Older traces may
have no byte counts.

Rebuild the CLI without `--features trace` before timing uninstrumented runs.


## Comparing the SME2 kernels on Apple silicon

On macOS, the prover uses SME2 outer products in three kernels: Hamming
distances, the bit-test projection and the parity bridge row counts. They
require BMOPA and a 64-byte streaming vector length. The prover falls back to
the ordinary implementation when the machine or the executing thread cannot
run a kernel.

By default, each kernel uses up to one worker per tile, strip or batch of its
input, within the current thread pool. To compare runs with the same pool
size, set `DOVETAIL_SME_WORKERS=0` to disable all three kernels or set a
positive integer to cap their workers. The value `all` restores the default.
Set the variable before launching each process. Compare the proof
digest and end-to-end time at 32,768 records.
