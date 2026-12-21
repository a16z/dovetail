#!/usr/bin/env bash
# Serial roots use the same normal/build policy as the full matrix.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/check_verifier_deps.sh"
check_serial_graphs
