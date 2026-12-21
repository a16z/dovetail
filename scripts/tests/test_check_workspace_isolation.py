"""Regression tests for scripts/check_workspace_isolation.py."""
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import check_workspace_isolation as isolation


def copy_workspace_inputs(target: Path) -> None:
    shutil.copy2(REPO / "Cargo.toml", target / "Cargo.toml")
    shutil.copy2(REPO / "Cargo.lock", target / "Cargo.lock")
    for source in [REPO / isolation.ADMISSION, *REPO.glob("crates/*/Cargo.toml")]:
        dest = target / source.relative_to(REPO)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)


class WorkspaceIsolationTests(unittest.TestCase):
    def test_workspace_checks_the_default_regardless_of_build_declaration(self):
        workspace = isolation.read(REPO / "Cargo.toml")["workspace"]
        pin = workspace["dependencies"]["akita-types"]["rev"]
        for declared in (None, pin, "0" * 40):
            env = {} if declared is None else {"MLDSA_LINKED_BACKEND_REVISION": declared}
            with self.subTest(declared=declared), mock.patch.dict("os.environ", env, clear=True):
                self.assertEqual(isolation.check_workspace(REPO), len(workspace["members"]))

    def test_linked_revision_must_be_the_literal_workspace_pin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copy_workspace_inputs(root)
            source = root / isolation.ADMISSION
            original = source.read_text()
            workspace = isolation.read(root / "Cargo.toml")["workspace"]
            pin = workspace["dependencies"]["akita-types"]["rev"]
            wrong = "0" * 40
            for value in (f'Some("{wrong}")', "None", "Some(BACKEND_REVISION)"):
                with self.subTest(value=value):
                    source.write_text(original.replace(f'Some("{pin}")', value))
                    with self.assertRaisesRegex(AssertionError, "linked revision"):
                        isolation.check_workspace(root)

    def test_native_cannot_import_arithmetic_even_for_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copy_workspace_inputs(root)
            manifest = root / "crates/dovetail-mldsa/Cargo.toml"
            edge = 'alias = { package = "dovetail-mldsa-arith", path = "../dovetail-mldsa-arith" }'
            manifest.write_text(manifest.read_text().replace("[dev-dependencies]", f"[dev-dependencies]\n{edge}"))
            with self.assertRaisesRegex(AssertionError, "reverse arithmetic edge"):
                isolation.check_workspace(root)

    def test_arithmetic_cannot_request_signing_or_test_helpers_in_normal_builds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copy_workspace_inputs(root)
            manifest = root / "crates/dovetail-mldsa-arith/Cargo.toml"
            original = manifest.read_text()
            for feature in ("signing", "test-utils"):
                for changed in (
                    original.replace("dovetail-mldsa.workspace = true",
                                     f'dovetail-mldsa = {{ workspace = true, features = ["{feature}"] }}'),
                    original.replace('default = []', f'default = ["dovetail-mldsa/{feature}"]'),
                ):
                    manifest.write_text(changed)
                    with self.subTest(feature=feature), self.assertRaisesRegex(AssertionError, "arithmetic"):
                        isolation.check_workspace(root)

    def test_shared_proof_cannot_select_opening_prover(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copy_workspace_inputs(root)
            manifest = root / "crates/dovetail-proof/Cargo.toml"
            edge = "dovetail-proof-prover = { workspace = true, optional = true }"
            manifest.write_text(manifest.read_text().replace("[dependencies]", f"[dependencies]\n{edge}"))
            with self.assertRaisesRegex(AssertionError, "dovetail-proof-prover"):
                isolation.check_workspace(root)

    def test_shared_crate_rejects_aliased_opening_prover(self):
        for inherited in (False, True):
            with self.subTest(inherited=inherited), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                copy_workspace_inputs(root)
                member = root / "crates/dovetail-bit-test"
                manifest = member / "Cargo.toml"
                package = 'package = "dovetail-proof-prover"'
                if inherited:
                    workspace = root / "Cargo.toml"
                    alias = f'opening = {{ {package}, path = "crates/dovetail-proof-prover" }}'
                    workspace.write_text(workspace.read_text().replace(
                        "[workspace.dependencies]", f"[workspace.dependencies]\n{alias}"
                    ))
                    edge = "opening = { workspace = true, optional = true }"
                else:
                    edge = f'opening = {{ {package}, path = "../dovetail-proof-prover", optional = true }}'
                manifest.write_text(manifest.read_text().replace("[dependencies]", f"[dependencies]\n{edge}"))
                with self.assertRaises(AssertionError) as ctx:
                    isolation.check_workspace(root)
                self.assertEqual(ctx.exception.args[0], (
                    member, "dependencies", root / "crates/dovetail-proof-prover"
                ))

    def test_shared_transcript_selection_is_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copy_workspace_inputs(root)
            manifest = root / "crates/dovetail-commitment/Cargo.toml"
            original = manifest.read_text()
            for changed in (
                original.replace(', "transcript-keccak"', ''),
                original.replace('akita-error = { workspace = true }',
                                 'akita-error = { workspace = true, features = ["transcript-keccak"] }'),
            ):
                manifest.write_text(changed)
                with self.assertRaisesRegex(AssertionError, "shared transcript edges"):
                    isolation.check_workspace(root)

    def test_aggregate_owns_transcript_and_public_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copy_workspace_inputs(root)
            manifest = root / "crates/dovetail/Cargo.toml"
            original = manifest.read_text()
            for token, replacement in (
                ('name = "dovetail"', 'name = "other"'),
                ('"transcript-keccak"', '"missing"'),
                ('akita-transcript = {', 'akita-transcript = { optional = true,'),
                ('trace =', 'extra = []\ntrace ='),
                *((f"{feature} =", "missing =") for feature in isolation.PROTOCOL_FEATURES),
            ):
                with self.subTest(token=token, replacement=replacement):
                    changed = original.replace(token, replacement, 1)
                    self.assertNotEqual(original, changed)
                    manifest.write_text(changed)
                    with self.assertRaisesRegex(AssertionError, "dovetail"):
                        isolation.check_workspace(root)

    def test_nested_package_cannot_escape_workspace_inventory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copy_workspace_inputs(root)
            nested = root / "crates/dovetail/other/Cargo.toml"
            nested.parent.mkdir()
            nested.write_text('[package]\nname = "other"\n')
            with self.assertRaisesRegex(AssertionError, "nested dovetail package"):
                isolation.check_workspace(root)

    def test_aggregate_path_dependencies_must_be_members_even_when_renamed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copy_workspace_inputs(root)
            manifest = root / "crates/dovetail/Cargo.toml"
            entry = 'alias = { package = "other", path = "../outside" }'
            manifest.write_text(manifest.read_text().replace("[dependencies]", f"[dependencies]\n{entry}"))
            with self.assertRaisesRegex(AssertionError, "outside"):
                isolation.check_workspace(root)

    def test_aggregate_rejects_retired_packages_even_when_renamed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copy_workspace_inputs(root)
            manifest_path = root / "crates/dovetail/Cargo.toml"
            original = manifest_path.read_text()
            for tag in ("44", "65", "87"):
                name = f"dovetail-mldsa{tag}"
                for table, entry in (
                    ("dependencies", f'{name} = {{ path = "mldsa{tag}" }}'),
                    ("dev-dependencies", f'alias = {{ package = "{name}", version = "1" }}'),
                    ("target.'cfg(unix)'.build-dependencies",
                     f'alias = {{ package = "{name}", path = "mldsa{tag}" }}'),
                ):
                    with self.subTest(tag=tag, table=table):
                        header = f"[{table}]"
                        manifest = original if header in original else original + f"\n{header}\n"
                        manifest_path.write_text(manifest.replace(header, f"{header}\n{entry}"))
                        with self.assertRaisesRegex(AssertionError, name):
                            isolation.check_workspace(root)

    def test_locked_revision_must_match_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copy_workspace_inputs(root)
            lock = root / "Cargo.lock"
            packages = isolation.read(lock)["package"]
            source = next(p["source"] for p in packages if p["name"] == "akita-types")
            wrong = source.split("#")[0] + "#" + "0" * 40
            lock.write_text(lock.read_text().replace(source, wrong))
            with self.assertRaises(AssertionError):
                isolation.check_workspace(root)

    def test_unused_root_git_entry_missing_rev_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            copy_workspace_inputs(root)
            self.assertEqual(isolation.check_workspace(root), len(list(root.glob("crates/*/Cargo.toml"))))

            cargo_toml = root / "Cargo.toml"
            original = cargo_toml.read_text()
            # Remove `rev = "..."` from the `akita-types` root Git entry.
            mutated, count = re.subn(
                r'(akita-types\s*=\s*\{\s*git\s*=\s*"[^"]+",\s*)rev\s*=\s*"[^"]+",\s*',
                r"\1",
                original,
                count=1,
            )
            self.assertEqual(count, 1)
            cargo_toml.write_text(mutated)
            with self.assertRaises(AssertionError) as ctx:
                isolation.check_workspace(root)
            self.assertIn("akita-types", str(ctx.exception))

            # A brand-new unused root Git entry without rev must also fail.
            cargo_toml.write_text(
                original + '\nunused-git-crate = { git = "https://example.invalid/repo" }\n'
            )
            with self.assertRaises(AssertionError) as ctx:
                isolation.check_workspace(root)
            self.assertIn("unused-git-crate", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
