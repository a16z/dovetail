# Contributing

Use a focused pull request for fixes, small improvements, and documentation.
For protocol, transcript, serialization, public API, or crate-boundary changes,
describe the proposed design, invariants, and validation plan before implementation.
Keep the relevant [specifications](specs/README.md) consistent with the code.

## Command tests

Run commands at the repository root with [Rust 1.99.1](rust-toolchain.toml).
The [CLI reference](specs/mldsa-cli.md) describes the inputs and results.
Use the `ci` profile for optimized tests with assertions and overflow checks.

```sh
cargo test --locked --profile ci -p dovetail-cli --test cli --test public_transport --test verify_io
cargo test --locked --profile ci -p dovetail-cli --test signed_input --test prove --test prove_io_edges --test prove_failure_cause
cargo test --locked --profile ci -p dovetail-cli --no-default-features --test cli
```

To check statement binding and proof rejection without input files, run the
[aggregate round trip](crates/dovetail/src/protocol/tests/format_and_binding.rs).
The [lane tests](crates/dovetail-tables/tests/lane.rs) include row validation
and witness checks with `prover` enabled.

```sh
cargo test --locked --profile ci -p dovetail --features prover --lib protocol_honest_round_trip_and_cross_format_refusals
cargo test --locked --profile ci -p dovetail-tables --features prover --test lane
```

Enable `test-hooks` explicitly for cross-crate test helpers. The feature
does not enable proving. Use the `ci` profile for optimized tests with hooks.

```sh
cargo test --locked --profile ci -p dovetail --features prover,test-hooks --lib protocol_refusal_suite_with_honest_controls
cargo test --locked --profile ci -p dovetail-hash --features prover,test-hooks
```

The CLI uses one shared engine for all three sets. Run the statement tests
for all three sets with the following command.

```sh
cargo test --locked --profile ci -p dovetail --features parallel,test-hooks --lib statement::tests::
```

The round-trip and refusal commands above run the matching test for all three
sets. To run one protocol suite, filter by its module path. For example, run
the ML-DSA-65 suite with

```sh
cargo test --locked --profile ci -p dovetail --features parallel,test-hooks --lib protocol::tests::mldsa65::
```

The tables, commitment, proof and hash tests cover all three sets without a
set selector.

The [prove tests](crates/dovetail-cli/tests/prove.rs) also cover
`expand-keys` and `--key-file`. The [quick start](README.md#quick-start)
exercises a complete ML-DSA-44 proof. Run the
[CLI argument checks](crates/dovetail-cli/tests/wide_usage.rs) and
[proof round trips](crates/dovetail/tests/wide_protocol.rs) for both wider sets.

```sh
cargo test --locked --profile ci -p dovetail-cli --test wide_usage
cargo test --locked --profile ci -p dovetail --features prover --test wide_protocol
```

To select one set in `wide_protocol`, append `mldsa65::protocol::` or
`mldsa87::protocol::` to the second command.

Use the `dovetail-cli` example `generate_signed_input SET RECORDS OUTPUT` for
[test inputs](README.md#quick-start). Both generators accept `44`, `65` or `87` for `SET`.

To check an installed catalog, run the [offline generator](crates/dovetail-catalog/src/main.rs)
with `SET RECORDS`. Choose a power of two from 256 through 65,536 records.

```sh
cargo run --locked --release -p dovetail-catalog --bin generate_catalog -- 44 256
```

The tool compares the generated catalog and prefix registry with both installed
files. It reports a mismatch without overwriting either file.

See the [test map](ARCHITECTURE.md#test-map) for proof pins and input requirements.
Investigate any mismatch before changing a pin. Never regenerate a pinned
proof or fixture just to make a test pass.

## Workspace checks

```sh
cargo build --workspace --locked
cargo fmt --all -- --check
python3 scripts/check_rust_file_lines.py
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked --lib --bins --tests --profile ci
```

Use Python 3.11 or later for repository checks.
Keep tracked Rust files at 1,000 lines or fewer. When a larger file shrinks,
lower its count in `scripts/rust-file-lines-baseline.txt` to match `wc -l`.
Remove its entry when it reaches the limit or is deleted. Do not add entries
or increase counts. Use `scripts/check_rust_file_lines.py --base origin/main`
to compare a branch with the baseline on main.

See the [Rust workflow](.github/workflows/rust.yml) for platform jobs and
[AGENTS.md](AGENTS.md#native-fuzz-workspace-preflight) for native parsing tests.

## Code conventions

Comments state invariants and reasons, not history.
Test the current contract against independent ground truth or properties.
Never use a superseded implementation as an oracle.
Malformed verifier inputs are validated before arithmetic, indexing, or allocation
that could panic.
Unsafe code documents the feature, length, and alignment invariants that make it
valid.

## Editing the protocol session domain

Change the session domain for all three sets when any literal, framing
rule or statement parser rule in [section 0](specs/linear-weights.md#0-envelope-statement-digest-and-session)
changes, even if a sample input still encodes to the same bytes.
Keep the session digest test and the parser and framing rules in
[binding_tests.rs](crates/dovetail/src/protocol/binding_tests.rs)
consistent with the specification. Review changes outside the test samples too.

Update [`proof_domain`](crates/dovetail-types/src/wire.rs)
before changing the pins in
`session_domain_is_pinned_with_what_the_transcript_no_longer_absorbs`.
Check all three literals in
[`transcript_and_digest_domains_are_distinct_and_prefix_free`](crates/dovetail/src/lib.rs).
The verifier cannot enforce this procedure.

## Pull requests

Explain the problem, resulting behavior, and validation. Preserve explicit
protocol and coverage limitations.

PR titles follow `<type>[optional scope][optional !]: <description>`, for example
`fix(wire): reject a truncated transport frame`. The
[title workflow](.github/workflows/pr-title.yml) accepts `feat`, `fix`, `chore`,
`docs`, `refactor`, `perf`, `test`, `build`, `ci`, `style`, `revert`, `spec`, `specs`,
`bench`, `schedules`, and `deps`; titles beginning with `Revert ` are exempt.

Keep the transcript and wire format unchanged during API-only refactors.
