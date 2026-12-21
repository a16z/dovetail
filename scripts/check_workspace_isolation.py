#!/usr/bin/env python3
"""Check workspace ownership and the fixed transcript boundary without Cargo."""
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[1]
ADMISSION = Path("crates/dovetail-commitment/src/mldsa/admission.rs")
# Shared crates may depend only on one another within the workspace.
# PCS configuration fixes the transcript for every opening layout.
SHARED_BACKENDS = {("dovetail-commitment", "dependencies", "akita-types"): {"transcript-keccak"}}
SHARED = {
    "dovetail-commitment",
    "dovetail-proof",
    "dovetail-keccak",
    "dovetail-keccak-gkr",
    "dovetail-bit-test",
}
BACKENDS = {"transcript-blake2b", "transcript-keccak"}
EXPECTED_BACKEND = "transcript-keccak"
RETIRED_PACKAGES = {"dovetail-mldsa44", "dovetail-mldsa65", "dovetail-mldsa87"}
PROTOCOL_FEATURES = {"trace", "test-hooks", "prover", "parallel-verifier", "parallel"}


def read(path):
    return tomllib.loads(path.read_text())


def dependency_tables(manifest):
    for table in ("dependencies", "dev-dependencies", "build-dependencies"):
        yield table, manifest.get(table, {})
    for target, tables in manifest.get("target", {}).items():
        for table in ("dependencies", "dev-dependencies", "build-dependencies"):
            yield f"target.{target}.{table}", tables.get(table, {})


def effective_dependency(name, dep, inherited):
    if not isinstance(dep, dict):
        return {}
    base = inherited[name] if dep.get("workspace") else {}
    if not isinstance(base, dict):
        base = {}
    return {
        **base,
        **dep,
        "features": set(base.get("features", [])) | set(dep.get("features", [])),
    }


def check_catalog_isolation(root_dir, manifests, inherited):
    """Follow all local feature and target combinations, including optional edges."""
    commitment = root_dir / "crates/dovetail-commitment"
    tool = root_dir / "crates/dovetail-catalog"
    assert tool in manifests and commitment in manifests, "missing catalog or commitment package"
    assert manifests[tool]["package"]["name"] == "dovetail-catalog", tool
    assert manifests[commitment]["package"]["name"] == "dovetail-commitment", commitment
    for name, required in (("akita-planner", {"binary", "catalog-gen"}),
                           ("akita-pcs", {EXPECTED_BACKEND})):
        dep = manifests[tool]["dependencies"].get(name, {})
        assert dep.get("workspace") and not dep.get("optional") and required <= set(
            effective_dependency(name, dep, inherited).get("features", ())
        ), ("catalog tool dependency", name)
    pending = [commitment]
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        manifest = manifests[path]
        for feature, enables in manifest.get("features", {}).items():
            assert feature != "catalog-gen" and not any(
                item.endswith("/catalog-gen") for item in enables
            ), ("catalog feature", path, feature)
        for table, dependencies in dependency_tables(manifest):
            # Dev edges of dependencies do not propagate to the consumer.
            if path != commitment and table.endswith("dev-dependencies"):
                continue
            for name, dep in dependencies.items():
                effective = effective_dependency(name, dep, inherited)
                package = effective.get("package", name)
                assert package not in {"akita-planner", "akita-pcs", "dovetail-catalog"}, (
                    "catalog dependency", path, table, package
                )
                assert "catalog-gen" not in effective.get("features", ()), (
                    "catalog feature", path, table, package
                )
                if "path" in effective:
                    base = root_dir if dep.get("workspace") else path
                    target = (base / effective["path"]).resolve()
                    assert target in manifests and target != tool, ("catalog dependency", target)
                    pending.append(target)


def check_workspace(root_dir=ROOT):
    root_dir = Path(root_dir).resolve()
    root = read(root_dir / "Cargo.toml")
    owner = root["workspace"]
    inherited = owner["dependencies"]
    # Every root Git dependency must pin an explicit revision even if no
    # workspace member currently inherits it.
    for name, dep in inherited.items():
        if isinstance(dep, dict) and "git" in dep:
            assert isinstance(dep.get("rev"), str) and dep["rev"], (
                "missing git rev",
                name,
            )
    manifests = {
        p.parent.resolve(): read(p)
        for p in root_dir.glob("crates/*/Cargo.toml")
    }
    aggregate = root_dir / "crates/dovetail"
    assert not any(aggregate.glob("*/Cargo.toml")), "unexpected nested dovetail package"
    members = set()
    for member in owner["members"]:
        path = (root_dir / member).resolve()
        assert path not in members, f"Duplicate member: {path}"
        members.add(path)
    assert members == set(manifests), "Missing or unexpected workspace member"
    check_catalog_isolation(root_dir, manifests, inherited)
    # Include inactive and dev edges. A dev cycle would still couple native
    # tests to the protocol and can produce duplicate Rust type identities.
    native = root_dir / "crates/dovetail-mldsa"
    arithmetic = root_dir / "crates/dovetail-mldsa-arith"
    edge = manifests[arithmetic]["dependencies"]["dovetail-mldsa"]
    assert edge.get("workspace") and not edge.get("optional"), "native arithmetic dependency"
    assert effective_dependency("dovetail-mldsa", edge, inherited).get("default-features") is False
    for enables in manifests[arithmetic]["features"].values():
        assert not any(item.endswith(("/signing", "/test-utils")) for item in enables), (
            "arithmetic feature", enables
        )
    selected_edges = {}
    for path, manifest in manifests.items():
        workspace = manifest["package"].get("workspace")
        assert workspace and (path / workspace).resolve() == root_dir, path
        assert manifest["package"]["name"] not in RETIRED_PACKAGES, path
        # The opening prover follows the shared dependency rules. Shared
        # crates cannot depend on it, even through an optional edge.
        shared = manifest["package"]["name"] in SHARED | {"dovetail-proof-prover"}
        for key, value in manifest["package"].items():
            if isinstance(value, dict) and value.get("workspace"):
                assert key in owner["package"], (path, "package", key)
        if manifest.get("lints", {}).get("workspace"):
            assert "lints" in owner, (path, "lints")
        for table, dependencies in dependency_tables(manifest):
            for name, dep in dependencies.items():
                effective = effective_dependency(name, dep, inherited)
                selected = effective.get("features", set()) & BACKENDS
                normal = table == "dependencies" or table.endswith(".dependencies")
                if shared and normal:
                    if selected:
                        selected_edges[manifest["package"]["name"], table, name] = selected
                else:
                    assert selected <= {EXPECTED_BACKEND}, (path, table, name, selected)
                if name.startswith(("akita-", "jolt-")):
                    assert effective.get("default-features") is False, (path, table, name)
                if "git" in effective and name in inherited:
                    common = inherited[name]
                    assert (effective["git"], effective["rev"]) == (common["git"], common["rev"]), name
                # Resolve aliases even on inactive target and dev edges.
                package = effective.get("package", name)
                if path == native:
                    assert package != "dovetail-mldsa-arith", ("reverse arithmetic edge", table)
                if path == arithmetic and not table.endswith("dev-dependencies"):
                    assert not effective.get("features", set()) & {"signing", "test-utils"}, (
                        "arithmetic dependency features", table, name
                    )
                if package == "akita-planner":
                    assert manifest["package"]["name"] == "dovetail-catalog", (
                        "catalog planner owner", path, table
                    )
                assert package not in RETIRED_PACKAGES, (path, table, package)
                if "path" in effective:
                    base = root_dir if isinstance(dep, dict) and dep.get("workspace") else path
                    dependency = (base / effective["path"]).resolve()
                    assert dependency in manifests, (path, table, dependency)
                    dependency_name = manifests[dependency]["package"]["name"]
                    if shared and normal:
                        assert dependency_name in SHARED, (path, table, dependency)
    assert selected_edges == SHARED_BACKENDS, ("shared transcript edges", selected_edges)
    for name in ("akita-config", "akita-transcript", "akita-verifier", "jolt-transcript"):
        assert not set(inherited[name].get("features", [])) & BACKENDS, (root_dir, name)
        assert inherited[name]["default-features"] is False
    protocol = manifests[aggregate]
    assert protocol["package"]["name"] == "dovetail", aggregate
    features = protocol.get("features", {})
    assert features.keys() == PROTOCOL_FEATURES, ("dovetail features", sorted(features))
    transcript = protocol.get("dependencies", {}).get("akita-transcript", {})
    assert (transcript.get("workspace") and not transcript.get("optional")
            and EXPECTED_BACKEND in transcript.get("features", [])), "dovetail akita-transcript"
    lock = read(root_dir / "Cargo.lock")
    akita = [p for p in lock["package"] if p["name"] == "akita-types"]
    assert len(akita) == 1 and akita[0]["source"].endswith("#" + inherited["akita-types"]["rev"])
    for name, dep in inherited.items():
        if name.startswith("akita-"):
            assert dep["rev"] == inherited["akita-types"]["rev"], name
    # Check the compiled default independently of the builder's declaration.
    default_pin = re.findall(
        r'^pub const LINKED_BACKEND_REVISION: Option<&str> =\s*'
        r'match option_env!\("MLDSA_LINKED_BACKEND_REVISION"\)\s*\{\s*'
        r'Some\(revision\) => Some\(revision\),\s*'
        r'None => Some\("([0-9a-f]{40})"\),\s*\};$',
        (root_dir / ADMISSION).read_text(),
        re.MULTILINE,
    )
    assert default_pin == [inherited["akita-types"]["rev"]], ("linked revision", default_pin)
    return len(manifests)


def main():
    count = check_workspace(ROOT)
    print(f"{count} members belong to the root workspace; shared transcript edges match the fixed configuration; direct backend requests agree with the root workspace")


if __name__ == "__main__":
    main()
