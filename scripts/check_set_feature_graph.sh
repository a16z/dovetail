#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/mldsa_set_builds.sh

check_graph() {
  local label=$1 graph
  shift
  graph=$(cargo tree -e features --locked --offline --color never --prefix none --format '{p}|{f}' "$@") || {
    echo "error: cargo tree failed for $label" >&2
    return 2
  }
  if [[ -z $graph ]]; then
    echo "error: empty feature graph for $label" >&2
    return 2
  fi
  # Cargo shows incoming feature edges as quoted names and each package's
  # unified features (including a root's own defaults) as comma-separated {f}.
  local forbidden='(mldsa44|mldsa65|mldsa87|set-forms|test-hooks|logging-transcript|false-claim-test-seam)'
  if grep -E " feature \"$forbidden\"|[|,]$forbidden(,|[[:space:]]|$)" <<<"$graph" >&2; then
    echo "error: unexpected feature in $label" >&2
    return 1
  elif (($? != 1)); then
    return 2
  fi
  if [[ $label == workspace-default ]]; then
    if ! grep -Eq '^dovetail v[^|]+[|]' <<<"$graph"; then
      echo "error: missing dovetail in $label" >&2
      return 1
    fi
  else
    # Check unified features on package rows, not quoted incoming edges.
    awk -v role="$label" '
      /^(dovetail(-cli|-types|-verifier|-prover|-proof-prover)?|akita-cpu-backend) v[^|]+[|]/ {
        split($0, fields, /[|]/)
        sub(/ .*/, "", fields[2])
        seen[$1] = 1
        enabled[$1] = "," fields[2] ","
      }
      function fail(name) {
        print "error: unexpected or missing " name " in " role > "/dev/stderr"
        exit 1
      }
      END {
        proving = (role != "verifier" && role != "serial-verifier")
        parallel = (role != "serial-verifier" && role != "serial-prover")
        if (seen["dovetail"]) fail("dovetail")
        if ((enabled["dovetail-cli"] ~ /,prover,/) != proving) fail("CLI prover feature")
        # A mixed build shares parallel CPU kernels with a serial prover.
        full = (role == "prover" || role == "cli-default")
        cpu = (proving && parallel)
        split("dovetail-prover dovetail-proof-prover", provers)
        for (i in provers) {
          name = provers[i]
          if ((seen[name] == 1) != proving) fail(name)
          if ((enabled[name] ~ /,parallel,/) != full) fail(name "/parallel")
          if ((enabled[name] ~ /,parallel-cpu,/) != cpu) fail(name "/parallel-cpu")
        }
        if ((seen["akita-cpu-backend"] == 1) != proving) fail("akita-cpu-backend")
        if ((enabled["akita-cpu-backend"] ~ /,parallel,/) != cpu) fail("akita-cpu-backend/parallel")
        split("dovetail-cli dovetail-types dovetail-verifier", owners)
        for (i in owners)
          if (!seen[owners[i]] || (enabled[owners[i]] ~ /,parallel-verifier,/) != parallel)
            fail(owners[i])
      }
    ' <<<"$graph" || return 1
  fi
  if grep -E '^dovetail-mldsa(44|65|87) ' <<<"$graph" >&2; then
    echo "error: retired package in $label" >&2
    return 1
  elif (($? != 1)); then
    return 2
  fi
}

check_cli_role() {
  check_graph "$1" -p dovetail-cli --no-default-features --features "$2"
}

# Inactive declarations do not appear in cargo tree.
python3 -B - <<'PY'
from pathlib import Path
import tomllib

for member in tomllib.loads(Path("Cargo.toml").read_text())["workspace"]["members"]:
    path = Path(member) / "Cargo.toml"
    features = tomllib.loads(path.read_text()).get("features", {})
    for feature in ("mldsa44", "mldsa65", "mldsa87", "set-forms"):
        if feature in features:
            raise SystemExit(f"unexpected {path}:{feature}")
PY
check_graph workspace-default --workspace
check_graph cli-default -p dovetail-cli
mldsa_cli_roles check_cli_role
check_graph serial-verifier -p dovetail-cli --no-default-features
check_cli_role serial-prover prover
check_cli_role mixed-prover prover,parallel-verifier
echo 'ok set feature graph'
