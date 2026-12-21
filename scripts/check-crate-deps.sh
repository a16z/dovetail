#!/usr/bin/env bash
# Inspect each root separately. Selecting several roots together unifies their
# features and can make verifier dependencies look like prover dependencies.
set -euo pipefail
# shellcheck source=scripts/check_verifier_deps.sh
source "$(dirname "${BASH_SOURCE[0]}")/check_verifier_deps.sh"

check_layer() {
  local package=$1 mode=$2 graph
  local args=(tree --locked --offline -p "$package" -e 'normal,build' --color never)
  local forbidden=(akita-planner dovetail-catalog)
  local verifier_only=true
  case "$mode" in
    default) ;;
    all-features) args+=(--all-features) ;;
    scalar) args+=(--no-default-features) ;;
    parallel-verifier) args+=(--no-default-features --features parallel-verifier) ;;
  esac

  case "$package" in
    dovetail-types|dovetail-protocol)
      forbidden+=(dovetail-prover dovetail-verifier) ;;
    dovetail-commitment)
      forbidden+=(akita-verifier dovetail-proof dovetail-keccak-gkr) ;;
    dovetail-proof)
      # Reduction proving enables akita-transcript/prover, including entropy
      # and spongefish/yolocrypto, but never the commitment backend.
      if [[ $mode == all-features ]]; then verifier_only=false; fi ;;
    dovetail-proof-prover) verifier_only=false ;;
  esac
  case "$package" in
    dovetail-commitment|dovetail-proof|dovetail-proof-prover)
      forbidden+=(dovetail-types dovetail-protocol dovetail-tables dovetail-hash dovetail-bit-test dovetail-mldsa) ;;
  esac
  if [[ $package != dovetail-cli ]]; then forbidden+=(dovetail-cli); fi
  if [[ $package != dovetail ]]; then forbidden+=(dovetail); fi
  if [[ $package != dovetail-proof-prover ]]; then
    forbidden+=(akita-prover akita-pcs akita-cpu-backend akita-setup dovetail-proof-prover)
  fi
  if [[ $verifier_only == true ]]; then forbidden+=(getrandom chacha20 rand_chacha); fi

  graph=$(cargo "${args[@]}" --prefix none --format '{p}|{f}') || {
    echo "error: cargo tree failed for $package ($mode)" >&2
    return 1
  }
  # Production rows share the verifier and prover test-feature exclusions.
  # Check only the remaining layer restrictions in awk.
  local restricted=""
  if [[ $mode == all-features || $verifier_only == false ]]; then
    restricted=$layer_forbidden_features
    if [[ $verifier_only == true ]]; then restricted+="|$verifier_forbidden_features"; fi
  fi
  if [[ $mode != all-features ]]; then
    local policy=verifier
    if [[ $verifier_only == false ]]; then policy=prover; fi
    check_features "$package" "$policy" "$graph" || {
      local status=$?
      echo "Inspect $mode with: cargo ${args[*]} --format '{p}|{f}'" >&2
      return "$status"
    }
  fi
  # Match package and feature tokens, never substrings in source paths.
  # Cargo may append a deduplication marker to a repeated feature list.
  if ! awk -v root="$package" -v mode="$mode" -v banned="${forbidden[*]}" \
    -v restricted="$restricted" '
    function fail(reason) {
      print "error: " root " (" mode "): " reason
      exit 1
    }
    BEGIN {
      n = split(banned, names, " ")
      for (i = 1; i <= n; i++) deny[names[i]] = 1
    }
    NR == 1 && !NF { fail("empty dependency graph") }
    NR == 1 && $1 != root { fail("unexpected graph root " $1) }
    $1 in deny { fail("forbidden dependency " $1) }
    {
      pkg = $1
      if (!sub(/^.*[|]/, "")) fail("missing cargo tree feature field")
      if (!restricted) next
      sub(/ \(\*\)$/, "")
      n = split($0, features, ",")
      for (i = 1; i <= n; i++) {
        f = features[i]
        if (f ~ ("^(" restricted ")$"))
          fail("forbidden feature " pkg "/" f)
      }
    }
  ' <<<"$graph" >&2; then
    echo "Inspect with: cargo ${args[*]} --format '{p}|{f}'" >&2
    return 1
  fi
}

check_package() {
  case "$1" in
    dovetail-prover|dovetail-verifier) check_role_graphs "$1" ;;
    dovetail-types|dovetail-protocol|dovetail-commitment|dovetail-proof|dovetail-proof-prover)
      check_layer "$1" default
      check_layer "$1" all-features ;;
    # The aggregate defaults to verification. The CLI defaults to proving.
    dovetail)
      check_layer "$1" default
      check_layer "$1" scalar ;;
    dovetail-cli) check_layer "$1" scalar ;;
    *) echo "error: no dependency policy for $1" >&2; return 2 ;;
  esac
  case "$1" in
    dovetail|dovetail-cli|dovetail-proof) check_layer "$1" parallel-verifier ;;
  esac
  echo "ok $1 dependency isolation"
}

if (( $# == 0 )) || [[ $# == 1 && ${1:-} == --all ]]; then
  set -- dovetail-types dovetail-protocol dovetail-commitment dovetail-proof dovetail-proof-prover dovetail-prover dovetail-verifier dovetail dovetail-cli
fi
for root in "$@"; do check_package "$root"; done
