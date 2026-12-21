#!/usr/bin/env bash
set -euo pipefail

# Cargo gives encoded flags precedence over space-separated flags.
if [[ -n ${CARGO_ENCODED_RUSTFLAGS+x} ]]; then
  if [[ -n $CARGO_ENCODED_RUSTFLAGS ]]; then CARGO_ENCODED_RUSTFLAGS+=$'\x1f'; fi
  export CARGO_ENCODED_RUSTFLAGS+="-Dwarnings"
else
  export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-Dwarnings"
fi

# The build driver and the feature graph check use these same two CLI roles.
mldsa_verifier_features=parallel-verifier
mldsa_cli_roles() {
  "$@" prover parallel
  "$@" verifier "$mldsa_verifier_features"
}

usage() {
  cat <<'EOF'
Usage: mldsa_set_builds.sh [PACKAGE ...]

Build the all-set CLI once per role using the offline Cargo cache.
Name dovetail-prover or dovetail-verifier to test both serial and parallel builds. Name dovetail for all three sets,
serial and parallel proving, parallel verification,
the false-claim seam and wide proofs. Name dovetail-cli for command tests.
Name dovetail-mldsa for signing tests and dovetail-mldsa-arith for prover kernels.
Run ignored suites separately with their required inputs.
EOF
}

run_row() {
  local kind=$1 rc=0
  shift
  if [[ $1 == cargo && $2 == test ]]; then
    # libtest exits successfully for a cfg-disabled target. Some packages
    # have empty targets, but each requested test row must run a test.
    "$@" | awk '
      { print }
      /^test result: ok[.] [1-9][0-9]* passed;/ { ran = 1 }
      END {
        if (!ran) {
          print "error: no passing tests in this row" > "/dev/stderr"
          exit 1
        }
      }
    ' || rc=$?
  else
    "$@" || rc=$?
  fi
  printf 'KIND=%s RC=%s\n' "$kind" "$rc"
  if ((rc != 0)); then
    failed=1
  fi
}

build_cli() {
  run_row "$1" cargo build --locked -p dovetail-cli --offline --release \
    --no-default-features --features "$2"
}

test_cli() {
  run_row "test-$1" cargo test --locked -p dovetail-cli --offline --release \
    --no-default-features --features "$2" --test wide_usage
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
  case "${1:-}" in
    -h|--help) usage; exit 0 ;;
  esac
  for package in "$@"; do
    if [[ $package == -* ]]; then usage >&2; exit 2; fi
  done
  failed=0
  mldsa_cli_roles build_cli
  for package in "$@"; do
    profile=release
    # The GKR test challenger requires debug assertions.
    if [[ $package == dovetail-hash ]]; then profile=ci; fi
    args=(--locked -p "$package" --offline)
    if [[ $package == dovetail ]]; then
      for role in prover parallel; do
        run_row "test-hooks-$role" cargo test "${args[@]}" --profile ci \
          --features "test-hooks,$role" --lib -- --test-threads=1
      done
    elif [[ $package == dovetail-proof ]]; then
      run_row test-proof-hooks cargo test "${args[@]}" --profile ci \
        --features prover,test-hooks --lib
    elif [[ $package == dovetail-proof-prover ]]; then
      run_row test-opening-hooks cargo test "${args[@]}" --profile ci \
        --features test-hooks --lib
    fi
    args+=(--profile "$profile")
    run_row "test-$package" cargo test "${args[@]}"
    args+=(--no-default-features)
    case "$package" in
      dovetail-cli|dovetail|dovetail-proof)
        run_row "$package-no-defaults" cargo test "${args[@]}" --lib
        roles=(parallel-verifier prover parallel)
        for role in "${roles[@]}"; do
          run_row "$package-$role" cargo test "${args[@]}" --lib --features "$role"
        done
        if [[ $package == dovetail-cli ]]; then
          # Only verify accepts multiple workers in this build.
          run_row test-mixed-parsers cargo test "${args[@]}" --features prover,parallel-verifier \
            --test cli --test prove -- verifier_threads_ prove_parser_ expand_keys_parser_
          run_row test-usage cargo test "${args[@]}" --test wide_usage
          mldsa_cli_roles test_cli
        elif [[ $package == dovetail ]]; then
          run_row test-wide-proof cargo test "${args[@]}" --features prover,parallel --test wide_protocol
        fi
        ;;
      dovetail-verifier)
        run_row "$package-parallel" cargo test "${args[@]}" --lib --features parallel-verifier
        ;;
      dovetail-proof-prover|dovetail-prover)
        run_row "$package-serial" cargo test "${args[@]}" --lib
        run_row "$package-parallel" cargo test "${args[@]}" --lib --features parallel
        ;;
      dovetail-hash)
        run_row test-hash-hooks cargo test "${args[@]}" --features prover,test-hooks
        ;;
      dovetail-mldsa)
        run_row "$package-signing" cargo test "${args[@]}" --all-features
        ;;
      dovetail-mldsa-arith|dovetail-tables)
        run_row "$package-prover" cargo test "${args[@]}" --features prover
        ;;
      dovetail-commitment)
        run_row test-opening-layouts cargo test "${args[@]}" --lib
        ;;
    esac
  done
  exit "$failed"
fi
