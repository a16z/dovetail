#!/usr/bin/env bash
# Audit the standalone consumers and the unified CLI verifier.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo/scripts/check_verifier_deps.sh"

if [ "$#" -gt 1 ]; then
  echo "usage: $0 [mldsa]" >&2
  exit 2
fi
case "${1:-mldsa}" in
  mldsa) ;;
  *) echo "usage: $0 [mldsa]" >&2; exit 2 ;;
esac

name=mldsa-verifier-consumer
baseline="$repo/Cargo.lock"
native_source=$(awk -F '"' '/^name = / { verifier = ($2 == "akita-verifier") }
  verifier && /^source = / { print $2 }' "$baseline")
if [[ -z $native_source || $native_source == *$'\n'* ]]; then
  echo "error: expected one locked akita-verifier source" >&2
  exit 1
fi
package="dovetail-$name"
consumer="$repo/target/$name"
mkdir -p "$consumer/src"
cat > "$consumer/Cargo.toml" <<EOF
[package]
name = "$package"
version = "0.0.0"
edition = "2021"

[workspace]

[dependencies]
dovetail = { path = "$repo/crates/dovetail", default-features = false }
dovetail-cli = { path = "$repo/crates/dovetail-cli", default-features = false }
EOF
cat > "$consumer/src/main.rs" <<'EOF'
fn check_catalog<P: dovetail::params::ParamSet>() {
    for &count in P::installed_record_counts() {
        assert!(P::admits_records(count));
    }
}

fn main() {
    use dovetail::params::{MlDsa44, MlDsa65, MlDsa87};
    check_catalog::<MlDsa44>();
    check_catalog::<MlDsa65>();
    check_catalog::<MlDsa87>();
    macro_rules! check_set {
        ($set:ident) => {
            let _ = dovetail::$set::Statement::decode;
            let _ = dovetail_cli::$set::public::decode_public;
            let _ = dovetail_cli::$set::verify::VerifyArgs::new;
        };
    }
    check_set!(mldsa44);
    check_set!(mldsa65);
    check_set!(mldsa87);
}
EOF

check_consumer_graph() {
  cp "$baseline" Cargo.lock
  # Adapt only the standalone root, preserving all library identities.
  cargo tree --offline --no-default-features -e normal,build --color never \
    --prefix none --format '{p}|{f}' > consumer.tree
  awk -v consumer_name="$1" '
    BEGIN { RS = ""; FS = "\n" }
    /^\[\[package\]\]/ {
      identity = ""
      for (i = 1; i <= NF; i++) {
        if ($i ~ /^(name|version|source|checksum) = /) identity = identity $i "\n"
      }
      if (FILENAME == ARGV[1]) {
        locked[identity] = 1
      } else if ($2 != "name = \"" consumer_name "\"" && !(identity in locked)) {
        print "error: consumer package differs from workspace lock:\n" identity > "/dev/stderr"
        failed = 1
      }
    }
    END { exit failed }
  ' "$baseline" Cargo.lock
  # Report policy failures before spending time compiling the consumer.
  check_graph "$1" "" scalar
}

(
  cd "$consumer"
  export CARGO_TARGET_DIR="$consumer/target"
  check_consumer_graph "$package"
  cargo metadata --locked --format-version 1 > consumer.json
  python3 -I "$repo/scripts/check_mldsa_consumer_graph.py" consumer.tree consumer.json "$native_source"
  cargo build --locked --no-default-features

  # Resolve separately so the facade cannot supply features to the direct
  # consumer. Keep the same target directory to reuse matching artifacts.
  mkdir -p direct/src
  cd direct
  package=dovetail-verifier-consumer
  cat > Cargo.toml <<EOF
[package]
name = "$package"
version = "0.0.0"
edition = "2021"

[workspace]

[features]
parallel-verifier = ["dovetail-verifier/parallel-verifier"]

[dependencies]
dovetail-verifier = { path = "$repo/crates/dovetail-verifier", default-features = false }
dovetail-types = { path = "$repo/crates/dovetail-types", default-features = false }
EOF
  cat > src/main.rs <<'EOF'
use dovetail_types::{Error, MlDsa44, MlDsa65, MlDsa87, StatementFor, StatementViewFor};

fn main() {
    macro_rules! check_verifier {
        ($set:ident, $marker:ty) => {{
            use dovetail_verifier::$set::{self, Refusal, VerificationReport, VerifierSetup};
            assert_eq!(VerifierSetup::new(0).err(), Some(Error::RecordCount));
            let setup = VerifierSetup::new(256).unwrap();
            assert_eq!(setup.records(), 256);
            let _: &[u8; 32] = setup.manifest_digest();
            let _ = setup.held_matrix_bytes();
            assert_eq!(setup.profile_for(256).unwrap().records(), 256);
            assert_eq!(setup.profile_for(1024).err(), Some(Error::ManifestUnavailable));

            // Typecheck both statement APIs without generating a proof.
            let _ = |statement: &StatementFor<$marker>, proof: &[u8]| {
                let _: Result<VerificationReport, Error> = $set::verify(statement, proof);
                let _: Result<VerificationReport, Error> =
                    $set::verify_with_setup(&setup, statement, proof);
                let view = StatementViewFor::from(statement);
                let _: Result<VerificationReport, Refusal> = $set::verify_admitting(view, proof);
                let _: Result<VerificationReport, Refusal> =
                    $set::verify_admitting_with_setup(&setup, view, proof);
            };
        }};
    }
    check_verifier!(mldsa44, MlDsa44);
    check_verifier!(mldsa65, MlDsa65);
    check_verifier!(mldsa87, MlDsa87);
}
EOF
  check_consumer_graph "$package"
  cargo metadata --offline --locked --format-version 1 > consumer.json
  python3 -I "$repo/scripts/check_mldsa_consumer_graph.py" consumer.tree consumer.json \
    "$native_source" --direct-features ""
  check_graph "$package" parallel-verifier parallel
  cargo tree --offline --locked --no-default-features --features parallel-verifier \
    -e normal,build --color never --prefix none --format '{p}|{f}' > parallel.tree
  python3 -I "$repo/scripts/check_mldsa_consumer_graph.py" parallel.tree consumer.json \
    "$native_source" --direct-features parallel-verifier
  cargo run --offline --locked --no-default-features
  cargo run --offline --locked --no-default-features --features parallel-verifier
)

# Offline workspace metadata also needs manifests outside the standalone closure.
cargo fetch --locked --manifest-path "$repo/Cargo.toml"

source "$repo/scripts/mldsa_set_builds.sh"
package=dovetail-cli
for features in "" "$mldsa_verifier_features"; do
  prefix="$consumer/cli-${features:-serial}"
  args=(--offline --locked --no-default-features)
  if [[ -n $features ]]; then args+=(--features "$features"); fi
  CARGO_NET_OFFLINE=true check_graph "$package" "$features" verifier
  cargo tree "${args[@]}" -p "$package" -e normal,build --color never \
    --prefix none --format '{p}|{f}' > "$prefix.tree"
  cargo metadata "${args[@]}" --manifest-path "crates/$package/Cargo.toml" \
    --format-version 1 > "$prefix.json"
  python3 -I "$repo/scripts/check_mldsa_consumer_graph.py" "$prefix.tree" "$prefix.json" \
    "$native_source" --cli-features "$features"
done
