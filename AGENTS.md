# Dovetail workspace

Use the [crate map](ARCHITECTURE.md#workspace-ownership) to locate the code
for a change. Check the [CLI reference](specs/mldsa-cli.md) and
[protocol specifications](specs/README.md) against the implementation.

## Review rules

- Follow [CONTRIBUTING.md](CONTRIBUTING.md) for pull request titles, design review and session domain changes.
- Validate verifier inputs before arithmetic, indexing or allocation that could panic. The verifier must never panic on any input.
- Explain invariants and reasons in comments. Document the CPU features, lengths and alignment that unsafe code requires.
- Test against independent ground truth or properties. Never use a superseded implementation as an oracle or regenerate a pinned proof or fixture to pass a check.
- Preserve transcript and wire bytes in API-only refactors. Keep research and coverage limitations explicit.

## Preflight

Run the [workspace checks](CONTRIBUTING.md#workspace-checks) from the repository
root. Use the [command tests](CONTRIBUTING.md#command-tests) for focused changes.
See the [Rust workflow](.github/workflows/rust.yml) for platform and CPU requirements.

## Native fuzz workspace preflight
Start at the repository root on x86-64 Linux with `cargo-fuzz` and the nightly toolchain pinned in the [fuzz workflow](.github/workflows/fuzz-crates.yml) installed. Both targets use the committed seeds. The fuzz run must leave the workspace lockfile unchanged.

```sh
(
  set -eu
  nightly=$(awk '$1 == "toolchain:" {print $2}' .github/workflows/fuzz-crates.yml)
  cd crates/dovetail-mldsa
  cargo "+$nightly" metadata --locked --format-version 1 --manifest-path fuzz/Cargo.toml > /dev/null
  lock=$(git hash-object fuzz/Cargo.lock)
  cargo "+$nightly" fuzz list
  for target in pubkey_parse signature_parse; do
    mkdir -p "fuzz/corpus/$target"
    cargo "+$nightly" fuzz run --target x86_64-unknown-linux-gnu "$target" \
      "fuzz/corpus/$target" "fuzz/seeds/$target" -- -max_len=131072 -max_total_time=60
  done
  test "$lock" = "$(git hash-object fuzz/Cargo.lock)"
)
```
