# Dovetail CLI reference

Build [`dovetail`](../README.md#quick-start) at the repository root.
Every build verifies Dovetail v1 proofs. The [manifest](../crates/dovetail-cli/Cargo.toml)
enables `parallel` by default. Choose one row for the CLI binary.

| Cargo options | Commands | Commands that accept multiple workers |
| --- | --- | --- |
| Default | All three | All three |
| `--no-default-features --features prover` | All three | None |
| `--no-default-features` | `verify` | None |
| `--no-default-features --features parallel-verifier` | `verify` | `verify` |

Both `prove` and `expand-keys` require `prover`. The `parallel` feature includes
`prover` and `parallel-verifier`. Every build supports all three parameter sets.
Place the expected set before the command. Use the same set for the input,
key expansion, proving and verification.

```text
dovetail [--parameter-set 44|65|87] prove|verify|expand-keys ...
```

| CLI option | Parameter set | Public key bytes | Signature bytes |
| --- | --- | ---: | ---: |
| `--parameter-set 44` (default) | ML-DSA-44 | 1,312 | 2,420 |
| `--parameter-set 65` | ML-DSA-65 | 1,952 | 3,309 |
| `--parameter-set 87` | ML-DSA-87 | 2,592 | 4,627 |

For all three parameter sets, `--records` accepts nine
[record counts](../crates/dovetail-commitment/src/mldsa/aggregate/sizes.rs).
Choose `256`, `512`, `1024`, `2048`, `4096`, `8192`, `16384`, `32768` or `65536`.
The CLI checks the count against the input and never pads a batch.

The `trace` feature enables [Chrome tracing](../crates/dovetail-cli/README.md#trace-a-proof).
It leaves the command set unchanged.

With the corresponding parallel feature, each command defaults to the
available CPU count, up to 1,024 workers. Use `--threads N` to select 1 through
1,024 workers. Serial commands use one worker and accept only `--threads 1`.
The [parser](../crates/dovetail-cli/src/args.rs) rejects duplicate and
unknown options. Run `./target/release/dovetail --help` for the grammar.

## Prove and verify

Start with a [signed input](#signed-input) containing 256 ML-DSA-65 records.
With the [quick start](../README.md#quick-start) generator, run
`./target/release/examples/generate_signed_input 65 256 signed-65.bin`.
On Linux or macOS, choose a new directory under an existing parent that you
control. On macOS use a volume that supports full flush and exclusive rename,
such as APFS.

```sh
./target/release/dovetail --parameter-set 65 prove --input signed-65.bin --records 256 --out bundle &&
  ./target/release/dovetail --parameter-set 65 verify --proof bundle/proof.bin --public bundle/public.bin --records 256
```

The prover checks the signatures and publishes three files together.

| File | Contents |
| --- | --- |
| `proof.bin` | One proof, at most 64 MiB plus 96 bytes |
| `public.bin` | Canonical public statement without signatures |
| `result.json` | Same prover receipt as stdout |

The [publisher](../crates/dovetail-cli/src/bundle.rs) refuses an existing
destination. Ignore any `.dovetail-incomplete-*` staging directory after
a failure. A stdout failure can leave a complete bundle in place. Check the
destination before retrying. Only `verify` checks the proof. Compare the
ordered keys and messages with the batch you intended to verify.

The [envelope](linear-weights.md#0-envelope-statement-digest-and-session)
has a 96-byte prefix. The prover, CLI verifier and library decoder all limit
the complete file to $2^{26}+96$ bytes. The body limit includes both length
fields and the `PROOF-V1` tag.

## Expand keys

To reuse public key expansions, supply exactly one of `--input signed-65.bin`
and `--public bundle/public.bin`. The latter requires binary input.
Choose a new key file and a new proof directory. Keep the key file unchanged
until proving finishes. On Unix the prover maps the file into memory.

```sh
./target/release/dovetail --parameter-set 65 expand-keys --input signed-65.bin --out keys.bin &&
  ./target/release/dovetail --parameter-set 65 prove --input signed-65.bin --records 256 --key-file keys.bin --out second-bundle
```

The [key file](../crates/dovetail-cli/src/key_file.rs) holds one entry
per distinct key in order of first occurrence. Key expansion reads the
statement without checking signatures. The receipt gives
`parameter_set`, `rayon_threads`, `distinct_keys`, `entries`, `entry_bytes`,
`file_bytes` and `seconds`. The entry count equals the distinct key count.

The [32-byte header](../crates/dovetail-tables/src/public/stored.rs)
contains `DOVETAIL`, `LE32(1)`, `LE32(entry_bytes)`, `LE64(entries)` and
eight zero bytes. Each entry occupies 21,872 bytes for ML-DSA-44, 38,910
for ML-DSA-65 or 68,248 for ML-DSA-87. The reader requires exactly
`entries × entry_bytes` bytes after the header.

The prover checks that the entry at the expected position contains the
statement's public key and that the stored key hash matches `SHAKE256(pk, 64)`.
If either check fails, the prover expands the key itself. A malformed file
can fail before proving. With `--key-file`, the prover reports the number
of fallback expansions in `key_file_expansions`. The verifier never reads the file.

## Signed input

[`SignedInput::encode`](../crates/dovetail-cli/src/input.rs) writes these
fields in order. All integers are unsigned and little-endian.

1. The 16 bytes `DOVETAIL-SIGNED\0`, including one NUL, then `LE16(1)` and `LE16(0)`.
2. The 64-bit byte length of the binary public statement, then the statement.
3. The 32-bit signature count, equal to the statement count, then one fixed-width signature per record in order.

The file ends after the last signature. Use pure ML-DSA with empty context.
The file contains no signing key.

The [bounded verifier](../crates/dovetail-mldsa/src/bounded.rs) allows
five SHAKE128 blocks per matrix entry and one additional block for at
most one entry per key. SampleInBall uses eight sign bytes followed by
at most 128 draw bytes for ML-DSA-44 or 264 for ML-DSA-65 and ML-DSA-87.
A valid FIPS 204 signature can exceed these limits. The generator retries
with another test key when it encounters either limit.

## Public statement

Binary is the default. The first 16 bytes are `DOVETAIL-PUBLIC\0`.
The [statement codec](../crates/dovetail-types/src/statement.rs)
writes the 28-byte header and ordered records in
[section 0](linear-weights.md#0-envelope-statement-digest-and-session).
Each record contains the raw key, a 32-bit little-endian message length and
the message. Empty messages and repeated records are valid. Messages may
occupy at most 1 MiB each and 16 MiB in total. Both binary readers require
exact end of file.

To verify against JSON, encode the same ordered records in `public.json`.
Select JSON explicitly.

```sh
./target/release/dovetail verify --proof bundle/proof.bin --public public.json --public-encoding json --records 256
```

The following schema example abbreviates the key and shows one entry.
Replace `...` with the full key and supply all 256 entries before use.

```json
{
  "schema": "dovetail-public-v1",
  "parameter_set": "ML-DSA-44",
  "mode": "pure",
  "context_hex": "",
  "records": 256,
  "entries": [
    {"public_key_hex": "...", "message_hex": ""}
  ]
}
```

Supply exactly the declared number of entries. Encode each byte as two
lowercase hex digits. The [JSON reader](../crates/dovetail-cli/src/public.rs)
rejects duplicate, missing and unknown fields, noninteger counts and trailing
non-whitespace data. It limits the raw file to twice the maximum key and
message payload plus 128 bytes per possible entry and 4096 bytes for syntax.
The prover's `public_sha256` hashes the binary statement. For the proof's
[statement digest](linear-weights.md#public-statement-and-digest), the prover
replaces each public key in that encoding with `SHAKE256(pk, 64)`, then applies
ParallelHash256 with 8 KiB blocks and a set-specific customization string.

## Reports and exit codes

On success each command writes one JSON receipt to stdout. All three
parameter sets use the same fields. Both [prove](../crates/dovetail-cli/src/prove.rs)
and [verify](../crates/dovetail-cli/src/verify.rs) report `parameter_set`,
`records`, `rayon_threads`, `proof_bytes`, `format` (`DOVETAIL-PROOF-V1`),
`research_notice` and `production_admitted: false`. Linux adds
[`huge_pages`](../crates/dovetail-cli/README.md#linux-diagnostics).

### Prover receipt

The prover reports `proof_count: 1`, `distinct_keys` and SHA-256 digests of
the signed input, binary statement and proof in `input_sha256`, `public_sha256`
and `proof_sha256`. Use the [benchmark runner](../bench/README.md) to compare
process wall time with the intervals below.

| Field | What the prover measures |
| --- | --- |
| `setup_seconds` | Worker pool creation |
| `loading_seconds` | Reading the signed input |
| `prove_seconds` (`prove_timer_id: cold-proof-v1`) | From after loading through optional key file access, decoding, signature checks, proving and serialization |
| `cold_complete_seconds` (`timer_id: cold-complete-v1`) | From the same start until immediately after the proof timer stops |

Both proof timers exclude receipt hashes and bundle publication.
The verifier omits `distinct_keys` and the file digests.

### Verifier receipt

Check for exit code 0, `implemented_checks_passed: true`,
`inner_eof_checked: true`, `outer_eof_checked: true` and `unchecked: []`.
The empty list records the verifier's coverage assessment.
The verifier cannot certify the [research assumptions](linear-weights.md#7-dovetail-proof-correspondence).
Every successful verification reports `production_admitted: false`.

By default, `--setup-timing counted` includes opening setup in
`verify_seconds` after file reads and public decoding. With
`--setup-timing apart`, the verifier prepares setup before decoding the
proof envelope. It replaces `verify_seconds` with `setup_seconds`,
`verify_seconds_setup_kept`, their sum `setup_then_verify_seconds` and
`setup_bytes_held`. Use `counted` for cold verification. The separate
timings exclude overlap between setup and verification.

### Failures

If the signed input or public statement identifies a different parameter
set, the CLI reports `UnsupportedProfile` with `ParameterSetMismatch` and
the expected set in `error_chain`. This applies to the default ML-DSA-44
selection too. Malformed input can fail before the set is known.

Failures report `error` and sometimes `error_chain` on stderr. The proof
commands also print their role and parameter set there. The verifier prints
`UNCHECKED: []` at startup, before checking the proof. Treat `error_chain` as
potentially sensitive. Library messages can include paths or input values.

| Exit | Meaning |
| ---: | --- |
| 0 | Command completed |
| 2 | Usage, missing feature, encoding or format identifier error |
| 3 | Unsupported profile or unavailable opening |
| 4 | Invalid input or proof |
| 5 | I/O, resource or report failure |

See the [command tests](../CONTRIBUTING.md#command-tests) and
[error mapping](../crates/dovetail-cli/src/error.rs).
