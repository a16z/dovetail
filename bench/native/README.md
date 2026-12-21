# Time single-threaded ML-DSA verification

Use this comparator to measure full native verification of one signed Dovetail batch.
It builds separately from Cargo and adds no dependencies to the shipping verifier.

## Build and run

Run these commands from the repository root with Git, a POSIX shell and a C11
compiler such as Clang. The first build fetches
[mldsa-native v2.1.0](https://github.com/pq-code-package/mldsa-native/tree/c9999d77599a9f0f0281ad745ad59a83f177b22c)
at commit `c9999d77599a9f0f0281ad745ad59a83f177b22c`.

```sh
sh bench/native/build.sh
figures=$(mktemp -d target/native/inputs.XXXXXX)
cargo build --release --locked -p dovetail-cli --example generate_signed_input
target/release/examples/generate_signed_input 44 256 "$figures/fig-44-256.bin"
target/native/native "$figures/fig-44-256.bin"
```

The build runs one compiler job at a time. It keeps the upstream checkout,
objects and executable under `target/native/`. Save `target/native/build.txt`
with the measurements for the compiler version, flags and backend selection.
Rebuild on each benchmark host. On Apple arm64, Apple Clang 21.0.0
(`clang-2100.3.34.2`) with `-O3 -mcpu=native` selected AArch64 NEON arithmetic
and Armv8.4-A SHA-3 assembly for Keccak x1 and x2.

## Interpret the result

Pass one seekable [CLI signed input](../../crates/dovetail-cli/src/input.rs).
The [statement](../../crates/dovetail/src/statement.rs) selects
ML-DSA-44, ML-DSA-65 or ML-DSA-87. All three sets accept powers of two
from 256 through 65,536 records. To time the same full batch as the
[65,536-record scaling run](../README.md#collect-paper-measurements), run

```sh
target/native/native target/scaling-44-65536/input-65536.bin
```

Expect `"records":65536` and `"verified":true` on success.
The comparator checks framing, record counts, message limits and exact file
length before timing. The paper also requires distinct public keys, so the
comparator rejects repeated keys even when the CLI accepts them.

One thread calls the upstream pure ML-DSA verifier once per record in input
order with an empty context. On success, stdout contains one JSON object.
For example, a run on the 44 fixture produced

```json
{"records":256,"parameter_set":"ML-DSA-44","verified":true,"verify_ns":3640000}
```

`verify_ns` measures elapsed nanoseconds for the entire loop using
`CLOCK_MONOTONIC`. It excludes file I/O, decoding the container, checking key
uniqueness and printing the result. Failure returns a nonzero status and
leaves stdout empty.

## Test all three sets

In the same shell, generate the two remaining batches and run the checks
with Python 3.11 or later.

```sh
for set in 65 87; do
  target/release/examples/generate_signed_input "$set" 256 "$figures/fig-$set-256.bin" || break
done
python3 bench/native/test.py "$figures"
```

Expect three successful batch results and `OK`. The tests also check malformed
frames, duplicate valid records and corrupted first, middle and last signatures.
They write temporary copies under `target/native/`.
