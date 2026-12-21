#!/usr/bin/env bash
# Audit normal/build edges and the verifier role's dev edges. Exclude producer crates
# and features from verifiers. Serial aggregate proving uses Rayon only through hash/GKR.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# The standalone consumer changes directory after sourcing this script.
verifier_workspace_root="$PWD"

check_graph() {
  local package="$1"
  local features="$2"
  local mode="$3"
  # `with-defaults` keeps the default features under a mode other than
  # `default`, for a package whose default build is not a serial verifier.
  local defaults="${4:-}"
  local edges="${5:-normal,build}"
  local graph
  local zeroize_allowed=false
  local args=(--locked -p "$package" -e "$edges" --color never
    --prefix none)
  if [[ $mode == all-features ]]; then
    args+=(--all-features)
  elif [ "$mode" != default ] && [ "$defaults" != with-defaults ]; then
    args+=(--no-default-features)
  fi
  case "$package" in
    dovetail-prover|dovetail-verifier) args+=(--offline) ;;
  esac
  if [ -n "$features" ]; then
    args+=(--features "$features")
  fi
  # The standalone consumer has two direct dependencies. Check the CLI
  # subtree independently with its worker-pool policy, keeping the rest serial.
  if [ "$package" = dovetail-mldsa-verifier-consumer ]; then
    # Cargo uses the consumer's selected features for a non-member -p root.
    check_graph dovetail-cli "" verifier with-defaults || return 1
    args+=(--prune dovetail-cli)
  fi
  if ! graph="$(cargo tree "${args[@]}" --format '{p}|{f}')"; then
    echo "error: cargo tree failed for $package $mode" >&2
    return 1
  fi
  if [ "$package" = dovetail-cli ] && [ "$defaults" = with-defaults ] && [ "$mode" = verifier ]; then
    [[ $graph == "dovetail-cli "*"($verifier_workspace_root/crates/dovetail-cli)|"$'\n'* ]] || {
      echo "error: expected the workspace CLI with no consumer features" >&2
      return 1
    }
  fi
  case "$package" in
    dovetail-prover|dovetail-verifier)
      if [[ -z $graph ]] || ! awk '!/[|]/ { exit 1 }' <<<"$graph"; then
        echo "error: missing cargo tree feature field for $package $mode" >&2
        return 1
      fi ;;
  esac
  check_features "$package" "$mode" "$graph" || return $?
  if [ "$package" = dovetail-cli ] && [ "$mode" = verifier ] &&
    [[ ,$features, != *,parallel-verifier,* ]]; then
    # Even the single-worker CLI uses Rayon for its dedicated stack.
    # No dependency may start using its own pool in this configuration.
    local crate parent
    for crate in rayon rayon-core; do
      parent=dovetail-cli
      if [ "$crate" = rayon-core ]; then parent=rayon; fi
      if ! cargo tree "${args[@]}" -i "$crate" --depth 1 --format '{p}' |
        awk -v root="$crate" -v parent="$parent" '
          NR == 1 { if ($1 != root) exit 1; next }
          $1 != parent { exit 1 }
          END { if (NR < 2) exit 1 }
        '; then
        echo "error: expected $crate only via $parent" >&2
        return 1
      fi
    done
  fi
  graph="$(cut -d '|' -f1 <<<"$graph")"
  if public_verifier_mode "$package" "$mode" && grep -q '^zeroize ' <<<"$graph"; then
    # spongefish 0.8.0 (Akita transcript v8) depends on zeroize unconditionally.
    # Admit zeroize only when spongefish is its sole direct dependent; any other
    # origin, such as ML-DSA signing, stays forbidden by check_crates.
    local dependents
    if ! dependents="$(cargo tree "${args[@]}" --format '{p}' -i zeroize --depth 1)"; then
      echo "error: cargo tree -i zeroize failed for $package $mode" >&2
      return 1
    fi
    if zeroize_only_via_spongefish "$dependents"; then
      zeroize_allowed=true
    fi
  fi
  check_crates "$package" "$mode" "$graph" "$zeroize_allowed" "$edges" || return 1
  if [ "$package" = dovetail ] && [ "$mode" = prover ]; then
    # Remove the known multithreaded hash/GKR subtrees, then reject any other
    # Rayon path (including a new path through the arithmetic prover).
    if ! graph="$(cargo tree "${args[@]}" --no-dedupe \
      --prune dovetail-hash --prune dovetail-keccak-gkr |
      awk 'NR == 1 || !seen[$0]++')"; then
      echo "error: $package graph without hash failed" >&2
      return 1
    fi
    check_crates "$package" prover-without-hash "$graph"
  fi
}

# Keep production and test feature resolution separate. A verifier test
# dependency must never enable proving, signing or test hooks.
check_role_graphs() {
  local mode
  for mode in default all-features; do
    check_graph "$1" "" "$mode" || return $?
    if [[ $1 == dovetail-verifier ]]; then
      check_graph "$1" "" "$mode" "" normal,build,dev || {
        local status=$?
        echo "error: $1 $mode failed with dev dependencies included" >&2
        return "$status"
      }
    fi
  done
}

# The layer matrix also applies these exclusions to all-features rows,
# where test features are intentional.
layer_forbidden_features='commitment-prover|signing|catalog-gen'
verifier_forbidden_features='prover|prover-grinding|prover-entropy|lift-counts|yolocrypto'

# Load the consumer policy once, before a standalone consumer changes directory.
test_forbidden_features=$(python3 -B -c '
from scripts.check_mldsa_consumer_graph import TEST_FEATURES
print("|".join(sorted(TEST_FEATURES)))
')

check_features() {
  local package=$1 mode=$2 graph=$3 status
  local forbidden="$test_forbidden_features|false-claim-test-seam"
  # The consumer also excludes test-support on Akita crates and the standalone prover.
  local test_support='^(akita-[^ |]+|dovetail-prover)( .*)?[|]([^,|]*,)*test-support(,[^|]*)?([[:space:]]+\(\*\))?$'
  case "$package:$mode" in
    dovetail-prover:all-features) forbidden=$layer_forbidden_features; test_support='' ;;
    dovetail-prover:default) forbidden+="|$layer_forbidden_features" ;;
    dovetail-verifier:*|*:default|*:scalar|*:parallel|*:verifier)
      forbidden+="|$verifier_forbidden_features|$layer_forbidden_features" ;;
    *:arithmetic|*:arithmetic-parallel) forbidden+='|commitment-prover|signing|catalog-gen' ;;
  esac
  local pattern="[|,]($forbidden)(,|[[:space:]]|$)"
  if [[ -n $test_support ]]; then pattern+="|$test_support"; fi
  if grep -E "$pattern" <<<"$graph" >&2; then
    echo "error: forbidden feature in $package $mode" >&2
    return 1
  else
    status=$?
    if (( status != 1 )); then
      echo "error: grep failed checking features in $package $mode (status $status)" >&2
      return "$status"
    fi
  fi
}

public_verifier_mode() {
  case "$1" in
    dovetail-verifier|dovetail-verifier-consumer) return 0 ;;
    dovetail-cli|dovetail|dovetail-mldsa-verifier-consumer) ;;
    *) return 1 ;;
  esac
  [ "$2" = default ] || [ "$2" = scalar ] || [ "$2" = verifier ]
}

# Input: `cargo tree -i zeroize --depth 1 --prefix none --format '{p}'` output.
# Keep the selected root/features/manifest and edge selection from args.
# Reject same-name/version path or git replacements, not just other versions.
# Multiple zeroize identities make Cargo's -i selection ambiguous and fail closed.
zeroize_only_via_spongefish() {
  local line seen=false
  while read -r line; do
    case "$line" in
      ''|'zeroize '*) ;;
      'spongefish v0.8.0'|'spongefish v0.8.0 (*)') seen=true ;;
      *) return 1 ;;
    esac
  done <<<"$1"
  [ "$seen" = true ]
}

role_allows_dependency() {
  case "$2" in
    dovetail|dovetail-cli|dovetail-catalog|akita-planner) return 1 ;;
    dovetail-prover|dovetail-verifier) [[ $1 == "$2" ]] ;;
    getrandom|chacha20|rand_chacha) [[ $1 == dovetail-prover ]] ;;
  esac
}

check_crates() {
  local package="$1"
  local mode="$2"
  local graph="$3"
  # Waives only the zeroize name restriction below; path checks still apply.
  local zeroize_allowed="${4:-false}"
  local edge_label="${5:-normal,build}"
  edge_label=${edge_label//,/\/}
  local root crate rest is_root=true
  if [ -z "$graph" ]; then
    echo "error: empty dependency graph for $package $mode" >&2
    return 1
  fi
  read -r root rest <<<"$graph"
  if [ "$root" != "$package" ]; then
    echo "error: expected graph root $package, got $root ($mode)" >&2
    return 1
  fi
  while read -r crate rest; do
    check_research_and_paths "$package" "$mode" "$crate" "$rest" "$is_root" || return 1
    is_root=false
    case "$package" in
      dovetail-cli)
        if [[ $crate == dovetail ]]; then
          echo "error: unexpected facade dependency in $package $mode" >&2
          return 1
        fi ;;
      dovetail-prover|dovetail-verifier)
        if ! role_allows_dependency "$package" "$crate"; then
          echo "error: forbidden dependency in $package $mode: $crate" >&2
          return 1
        fi ;;
    esac
    case "$crate" in
      dovetail-mldsa44|dovetail-mldsa65|dovetail-mldsa87|\
      dovetail-retained-allocator|tikv-jemallocator|tikv-jemalloc-sys|dovetail-bench|dovetail-invariants|dovetail-profiling|sysinfo|criterion|dhat|fn-dsa|fn-dsa-*)
        echo "error: forbidden crate in $package $mode $edge_label graph: $crate" >&2
        return 1
        ;;
      rayon|rayon-core)
        case "$mode" in
          parallel|arithmetic-parallel|prover-parallel|all-features) continue ;;
          default) [[ $package == dovetail-prover ]] && continue ;;
          verifier)
            [[ $package == dovetail-cli || $package == dovetail ]] && continue ;;
          prover)
            # Aggregate proving also checks the graph with hash/GKR pruned.
            [[ $package == dovetail-hash || $package == dovetail ]] && continue ;;
        esac
        echo "error: forbidden crate in $package $mode $edge_label graph: $crate" >&2
        return 1
        ;;
    esac
    if [[ $package == dovetail-prover ]]; then continue; fi
    case "$mode" in
      prover|prover-parallel|prover-without-hash) continue ;;
    esac
    case "$crate" in
      dovetail-pcs-backend|*-witness|akita-pcs|akita-cpu-backend|akita-setup|akita-planner|ntt|ntt-*|*-ntt|*-ntt-*|prover|prover-*|*-prover|*-prover-*) ;;
      tracing|tracing-core|tracing-attributes) [[ $package != dovetail-keccak-gkr ]] && continue ;;
      zeroize)
        if public_verifier_mode "$package" "$mode"; then
          [[ $zeroize_allowed == true ]] && continue
        else
          continue
        fi
        ;;
      *) continue ;;
    esac
    echo "error: forbidden crate in $package $mode $edge_label graph: $crate" >&2
    return 1
  done <<<"$graph"
  if [[ $edge_label == normal/build/dev ]]; then mode+=" (including dev)"; fi
  echo "ok $package $mode"
}

# Every mode, verifier and prover: no research, frozen, Flock, GF(2^128)
# research field or LaBinius crate, and no path dependency outside the
# workspace's crates directory. Only the first graph entry is the checked
# root, whose own path is unrestricted; its crate-name policies still apply.
check_research_and_paths() {
  local package="$1"
  local mode="$2"
  local crate="$3"
  local rest="$4"
  local is_root="${5:-false}"
  case "$crate" in
    *research*|*frozen*|flock|flock-*|*-flock|*-flock-*|*gf128*|*labinius*|*binius*)
      echo "error: forbidden crate in $package $mode normal/build graph: $crate" >&2
      return 1
      ;;
  esac
  if [ "$is_root" = true ]; then
    return 0
  fi
  case "$rest" in
    *"(/"*)
      case "$rest" in
        *"($verifier_workspace_root/crates/"*) ;;
        *)
          echo "error: path dependency outside the workspace in $package $mode: $crate $rest" >&2
          return 1
          ;;
      esac
      ;;
  esac
}

# Regression for the graph policy itself: lane_feature_graphs_reject_forbidden_dependencies.
self_test() {
  local root="dovetail-tables v1.0.0 ($PWD/crates/dovetail-tables)"
  local producer="akita-prover v0.1.0 (https://example.invalid/akita?rev=1#1)"
  expect() {
    local want="$1" mode="$2" graph="$3" package="${4:-dovetail-tables}" got=reject
    if check_crates "$package" "$mode" "$graph" "${5:-false}" >/dev/null 2>&1; then
      got=accept
    fi
    if [ "$got" != "$want" ]; then
      echo "error: graph policy self-test: $mode expected $want: ${graph//$'\n'/ | }" >&2
      return 1
    fi
  }
  # A verifier can acquire witness code through a feature on an existing crate.
  local mode feature
  for mode in default scalar parallel verifier; do
    check_features dovetail-tables "$mode" "$root|parallel-verifier"
    for feature in prover prover-grinding prover-entropy lift-counts yolocrypto \
      commitment-prover signing catalog-gen test-hooks test-layout test-utils logging-transcript false-claim-test-seam; do
      if check_features dovetail-tables "$mode" "$root|default,$feature (*)" 2>/dev/null; then
        echo "error: $mode accepted $feature" >&2
        return 1
      fi
    done
  done
  check_features dovetail-tables arithmetic "$root|prover"
  for mode in arithmetic arithmetic-parallel; do
    expect reject "$mode" "$root"$'\n'"$producer"
    for feature in commitment-prover signing test-utils; do
      if check_features dovetail-tables "$mode" "$root|$feature" 2>/dev/null; then
        echo "error: $mode accepted $feature" >&2
        return 1
      fi
    done
  done
  expect accept prover "$root"$'\n'"$producer"
  expect accept prover-parallel "$root"$'\n'"$producer"$'\n'"rayon v1.10.0"
  expect reject prover "$root"$'\n'"rayon v1.10.0"
  expect reject prover "$root"$'\n'"rayon-core v1.12.1"
  local hash_root="dovetail-hash v1.0.0 ($PWD/crates/dovetail-hash)"
  expect accept prover "$hash_root"$'\n'"$producer"$'\n'"rayon v1.10.0" dovetail-hash
  expect reject prover "$root"$'\n'"$producer"$'\n'"rayon v1.10.0" dovetail-tables
  expect reject default "$root"$'\n'"rayon v1.10.0"
  expect reject default "$root"$'\n'"private-witness v1.0.0"
  local aggregate_root="dovetail v1.0.0 ($PWD/crates/dovetail)"
  expect accept prover "$aggregate_root"$'\n'"rayon v1.10.0" dovetail
  expect reject default "$aggregate_root"$'\n'"rayon v1.10.0" dovetail
  expect reject default "$aggregate_root"$'\n'"$producer" dovetail
  expect accept prover-without-hash "$aggregate_root"$'\n'"$producer" dovetail
  expect reject prover-without-hash "$aggregate_root"$'\n'"rayon v1.10.0" dovetail
  expect reject prover-without-hash "$aggregate_root"$'\n'"rayon-core v1.12.1" dovetail
  local allocator
  for allocator in dovetail-retained-allocator tikv-jemallocator tikv-jemalloc-sys; do
    for mode in default scalar parallel prover prover-parallel prover-without-hash; do
      expect reject "$mode" "$aggregate_root"$'\n'"$allocator v0.6.1" dovetail
      expect reject "$mode" "$root"$'\n'"$allocator v0.6.1" dovetail-tables
    done
  done
  # The hash exemption is for its prover graph only: its verifier modes reject Rayon.
  expect accept default "$hash_root" dovetail-hash
  expect reject default "$hash_root"$'\n'"rayon v1.10.0" dovetail-hash
  expect reject scalar "$hash_root"$'\n'"rayon v1.10.0" dovetail-hash
  expect reject default "$root"$'\n'"$producer"
  expect reject scalar "$root"$'\n'"private-witness v1.0.0 ($PWD/crates/private-witness)"
  local forbidden
  for forbidden in dovetail-mldsa44 dovetail-mldsa65 dovetail-mldsa87 \
    dovetail-bench dovetail-profiling criterion dhat sysinfo fn-dsa-sign \
    dovetail-frozen flock-core native-gf128 labinius-core lattice-research; do
    expect reject scalar "$root"$'\n'"$forbidden v0.1.0"
    expect reject prover "$root"$'\n'"$forbidden v0.1.0"
    expect reject prover-parallel "$root"$'\n'"$forbidden v0.1.0"
  done
  expect reject prover "$root"$'\n'"jolt-field v0.1.0 (/elsewhere/jolt/crates/jolt-field)"
  expect reject prover "dovetail-proof v1.0.0"$'\n'"$producer"
  echo "ok lane_feature_graphs_reject_forbidden_dependencies"
  # Verifier modes apply the same research and outside-path exclusions.
  local workspace_dep="dovetail-proof v1.0.0 ($PWD/crates/dovetail-proof)"
  for mode in default scalar parallel; do
    expect accept "$mode" "$root"$'\n'"$workspace_dep"
    for forbidden in dovetail-frozen flock-core native-gf128 labinius-core lattice-research; do
      expect reject "$mode" "$root"$'\n'"$forbidden v0.1.0"
    done
    expect reject "$mode" "$root"$'\n'"jolt-field v0.1.0 (/elsewhere/jolt/crates/jolt-field)"
  done
  echo "ok verifier_graphs_reject_research_crates_and_outside_paths"
  local consumer="dovetail-mldsa-verifier-consumer v0.0.0 ($verifier_workspace_root/target/mldsa-verifier-consumer)"
  for mode in default scalar parallel prover prover-parallel; do
    expect accept "$mode" "$consumer"$'\n'"$workspace_dep" dovetail-mldsa-verifier-consumer
    expect reject "$mode" "$consumer"$'\n'"jolt-field v0.1.0 (/elsewhere/jolt/crates/jolt-field)" dovetail-mldsa-verifier-consumer
    # A matching package name later in the graph is still a dependency.
    expect reject "$mode" "$consumer"$'\n'"$consumer" dovetail-mldsa-verifier-consumer
    expect reject "$mode" "lattice-research v0.1.0 (/elsewhere/research)" lattice-research
    expect reject "$mode" "dovetail-bench v0.1.0 (/elsewhere/bench)" dovetail-bench
  done
  # Reproduce the consumer's changed working directory without needing a build.
  (
    cd "$verifier_workspace_root/scripts"
    expect accept scalar "$consumer"$'\n'"$workspace_dep" dovetail-mldsa-verifier-consumer
    expect reject scalar "$consumer"$'\n'"outside v0.1.0 ($PWD/crates/outside)" dovetail-mldsa-verifier-consumer
  )
  echo "ok consumer_root_preserves_dependency_path_policy"
  local public_package public_root
  for public_package in dovetail-cli dovetail dovetail-mldsa-verifier-consumer; do
    public_root="$public_package v1.0.0 ($PWD/crates/$public_package)"
    for mode in default scalar; do
      expect accept "$mode" "$public_root"$'\n'"$workspace_dep" "$public_package"
      for forbidden in dovetail-pcs-backend \
        private-witness akita-cpu-backend akita-setup akita-planner \
        zeroize rayon rayon-core dovetail-retained-allocator; do
        expect reject "$mode" "$public_root"$'\n'"$forbidden v1.0.0" "$public_package"
      done
    done
  done
  echo "ok public_cli_graphs_reject_proving_and_fixture_dependencies"
  local native_dep="dovetail-mldsa v1.0.0 ($PWD/crates/dovetail-mldsa)"
  zeroize_only_via_spongefish $'zeroize v1.9.1\nspongefish v0.8.0' || {
    echo "error: graph policy self-test: zeroize via spongefish must be admitted" >&2
    return 1
  }
  for origin in "$native_dep" 'sponge-cursor v0.1.0' 'digest v0.11.3' \
    'spongefish v0.7.4' 'spongefish v0.8.0 (/external/spongefish)' \
    'spongefish v0.8.0 (https://example.invalid/spongefish#1)'; do
    if zeroize_only_via_spongefish $'zeroize v1.9.1\nspongefish v0.8.0\n'"$origin"; then
      echo "error: graph policy self-test: zeroize via $origin must be rejected" >&2
      return 1
    fi
  done
  if zeroize_only_via_spongefish 'zeroize v1.9.1'; then
    echo "error: graph policy self-test: zeroize without dependents must be rejected" >&2
    return 1
  fi
  if public_verifier_mode dovetail-cli prover ||
    ! public_verifier_mode dovetail-cli scalar ||
    ! public_verifier_mode dovetail-cli verifier; then
    echo "error: graph policy self-test: public verifier mode selection" >&2
    return 1
  fi
  local cli_root="dovetail-cli v1.0.0 ($PWD/crates/dovetail-cli)"
  for mode in verifier prover prover-parallel; do
    expect reject "$mode" "$cli_root"$'\n'"$aggregate_root" dovetail-cli
    expect accept "$mode" "$cli_root"$'\n'"$workspace_dep" dovetail-cli
  done
  # The allowance waives the crate name only; outside paths stay forbidden.
  expect accept default "$cli_root"$'\n'"zeroize v1.9.1" dovetail-cli true
  expect reject default "$cli_root"$'\n'"zeroize v1.9.1" dovetail-cli false
  expect reject default "$cli_root"$'\n'"zeroize v1.9.1 (/external/zeroize)" \
    dovetail-cli true
  echo "ok public_verifier_zeroize_admitted_only_via_spongefish"
  # Check allowed producer modes alongside their verifier and pruned controls.
  local rayon_dep
  for rayon_dep in 'rayon v1.10.0' 'rayon-core v1.12.1'; do
    expect accept prover "$aggregate_root"$'\n'"$rayon_dep" dovetail
    expect accept prover-parallel "$aggregate_root"$'\n'"$rayon_dep" dovetail
    expect reject default "$aggregate_root"$'\n'"$rayon_dep" dovetail
    expect reject scalar "$aggregate_root"$'\n'"$rayon_dep" dovetail
    expect accept prover-without-hash "$aggregate_root"$'\n'"$producer" dovetail
    expect reject prover-without-hash \
      "$aggregate_root"$'\n'"$producer"$'\n'"$rayon_dep" dovetail
  done
  echo "ok aggregate_feature_graphs_preserve_hash_prover_exception"
  # The verifier mode admits the worker pool for the command line and the
  # aggregate, and refuses there what the serial verifier modes refuse: the
  # library's CPU backend and prover among them.
  local linked
  for public_package in dovetail-cli dovetail; do
    public_root="$public_package v1.0.0 ($PWD/crates/$public_package)"
    expect accept verifier "$public_root"$'\n'"$workspace_dep" "$public_package"
    for linked in 'rayon v1.10.0' 'rayon-core v1.12.1'; do
      expect accept verifier "$public_root"$'\n'"$linked" "$public_package"
    done
    for linked in 'akita-cpu-backend v0.1.0' "$producer"; do
      expect reject verifier "$public_root"$'\n'"$linked" "$public_package"
    done
    for forbidden in dovetail-pcs-backend \
      private-witness dovetail-prover akita-pcs akita-setup akita-planner \
      zeroize fn-dsa-sign sysinfo criterion dhat dovetail-profiling \
      dovetail-retained-allocator tikv-jemallocator lattice-research flock-core; do
      expect reject verifier "$public_root"$'\n'"$forbidden v1.0.0" "$public_package"
    done
    expect accept verifier "$public_root"$'\n'"zeroize v1.9.1" "$public_package" true
    expect reject verifier \
      "$public_root"$'\n'"rayon v1.10.0 (/elsewhere/rayon)" "$public_package"
  done
  # The worker pool is admitted for no other package, and the backend and the
  # prover for none.
  for linked in 'rayon v1.10.0' 'rayon-core v1.12.1' \
    'akita-cpu-backend v0.1.0' "$producer"; do
    expect reject verifier "$root"$'\n'"$linked"
    expect reject verifier "$consumer"$'\n'"$linked" dovetail-mldsa-verifier-consumer
    expect reject scalar "$cli_root"$'\n'"$linked" dovetail-cli
    expect reject default "$cli_root"$'\n'"$linked" dovetail-cli
  done
  echo "ok verifier_build_admits_only_its_named_crates"
}

# All features include test hooks, so check crate isolation independently of
# the production feature policy.
check_proof_all_features() {
  local graph
  graph="$(cargo tree --locked -p dovetail-proof --all-features -e normal,build \
    --color never --prefix none --format '{p}')" || return 1
  check_crates dovetail-proof arithmetic-parallel "$graph"
}

check_serial_graphs() {
  check_graph dovetail-proof-prover "" prover
  check_graph dovetail "" scalar
  check_graph dovetail-tables "" scalar
  check_graph dovetail-tables prover arithmetic
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  graph_status=0
  # Keep checking independent roots after a failed row.
  run_check() {
    set +e
    (set -e; "$@")
    local row_status=$?
    set -e
    if ((row_status)); then graph_status=1; fi
  }
  run_check self_test
  run_check check_serial_graphs
  run_check check_role_graphs dovetail-prover
  run_check check_role_graphs dovetail-verifier
  run_check check_graph dovetail-verifier parallel-verifier parallel
  for package in dovetail-commitment dovetail-proof dovetail dovetail-tables dovetail-hash; do
    run_check check_graph "$package" "" default
  done
  run_check check_graph dovetail-cli "" prover-parallel with-defaults
  run_check check_graph dovetail-cli "" verifier
  # The CLI always uses a worker stack, including for serial proving.
  run_check check_graph dovetail-cli prover prover-parallel
  run_check check_graph dovetail-cli prover,parallel-verifier prover-parallel
  for package in dovetail dovetail-cli; do
    run_check check_graph "$package" parallel-verifier verifier
    run_check check_graph "$package" parallel prover-parallel
  done
  run_check check_graph dovetail prover prover
  run_check check_graph dovetail-tables parallel-verifier parallel
  run_check check_graph dovetail-tables parallel arithmetic-parallel
  for package in dovetail-commitment dovetail-proof dovetail-keccak-gkr dovetail-hash; do
    run_check check_graph "$package" "" scalar
  done
  run_check check_graph dovetail-mldsa "" scalar
  run_check check_graph dovetail-mldsa-arith "" scalar
  run_check check_graph dovetail-mldsa-arith prover arithmetic
  run_check check_graph dovetail-proof prover arithmetic
  run_check check_graph dovetail-proof parallel arithmetic-parallel
  run_check check_graph dovetail-proof-prover parallel prover-parallel
  run_check check_proof_all_features
  run_check check_graph dovetail-hash prover prover
  for package in dovetail-hash dovetail-mldsa dovetail-proof; do
    run_check check_graph "$package" parallel-verifier parallel
  done
  exit "$graph_status"
fi
