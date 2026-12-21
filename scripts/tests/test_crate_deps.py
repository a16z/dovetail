"""Check the production dependency matrix without running Cargo or a build."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CHECK = ROOT / "scripts/check-crate-deps.sh"


class CrateDepsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.calls = self.directory / "calls"
        cargo = self.directory / "cargo"
        cargo.write_text("""#!/bin/sh
echo "$*" >> "$CALLS"
while [ "$1" != -p ]; do shift || exit 2; done
root=$2
case " $* " in
  *" --all-features "*) mode=all-features ;;
  *" --features parallel-verifier "*) mode=parallel-verifier ;;
  *" --no-default-features "*) mode=scalar ;;
  *) mode=default ;;
esac
case " $* " in
  *" -i zeroize "*) echo 'zeroize v1.9.1'; echo "$ORIGINS"; exit 0 ;;
esac
if [ "$mode" = "$MODE" ]; then
  [ "$FAIL" = empty ] && exit 0
  [ "$FAIL" = cargo ] && exit 101
  [ "$FAIL" = root ] && root=other
fi
echo "$root v1.0.0 (/path/akita-pcs)|"
case "$root" in
  dovetail-prover|dovetail-verifier) echo 'akita-verifier v1|signing-helper,noyolocrypto' ;;
  *) echo 'akita-prover-helper v1.0.0|signing-helper,noyolocrypto' ;;
esac
case " $* " in
  *" -e normal,build,dev "*) [ "$mode" = "$MODE" ] && [ -n "$DEV_ROW" ] && echo "$DEV_ROW" ;;
esac
if [ "$mode" = "$MODE" ]; then echo "$ROW"; fi
""")
        cargo.chmod(0o755)

    def check(self, *packages, mode="", row="", dev_row="", fail="", origins=""):
        env = dict(os.environ, PATH=f"{self.directory}:{os.environ['PATH']}",
                   CALLS=str(self.calls), MODE=mode, ROW=row, DEV_ROW=dev_row, FAIL=fail,
                   ORIGINS=origins)
        return subprocess.run([CHECK, *packages], env=env, text=True, capture_output=True)

    def test_matrix(self):
        result = self.check("--all")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls.read_text()
        self.calls.write_text("")
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls.read_text(), calls)
        rows = []
        dev_rows = []
        for line in calls.splitlines():
            args = line.split()
            self.assertEqual(args[0], "tree")
            self.assertIn("--locked", args)
            self.assertIn("--offline", args)
            edges = args[args.index("-e") + 1]
            self.assertIn(edges, ("normal,build", "normal,build,dev"))
            self.assertEqual(args.count("-p"), 1)
            self.assertIn("{p}|{f}", args)
            mode = "default"
            if "--all-features" in args:
                mode = "all-features"
            elif "--no-default-features" in args:
                mode = "parallel-verifier" if "--features" in args else "scalar"
            target = dev_rows if edges == "normal,build,dev" else rows
            target.append((args[args.index("-p") + 1], mode))
        self.assertCountEqual(dev_rows, [("dovetail-verifier", "default"),
                                         ("dovetail-verifier", "all-features")])
        expected = [(f"dovetail-{name}", mode)
                    for name in ("types", "protocol", "commitment", "proof", "proof-prover",
                                 "prover", "verifier")
                    for mode in ("default", "all-features")]
        expected += [("dovetail", "default"), ("dovetail-proof", "parallel-verifier")]
        expected += [(root, mode) for root in ("dovetail", "dovetail-cli")
                     for mode in ("scalar", "parallel-verifier")]
        self.assertCountEqual(rows, expected)

    def test_forbidden_dependencies(self):
        for root, dep in (("protocol", "dovetail"), ("protocol", "dovetail-proof-prover"),
                          ("types", "akita-prover"), ("proof", "akita-pcs"),
                          ("commitment", "akita-cpu-backend"), ("proof", "akita-planner"),
                          ("types", "dovetail-proof-prover"), ("proof", "dovetail-types"),
                          ("commitment", "dovetail-proof"), ("proof-prover", "dovetail")):
            with self.subTest(root=root, dep=dep):
                result = self.check(f"dovetail-{root}", mode="all-features", row=f"{dep} v1|")
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"dovetail-{root} (all-features)", result.stderr)
                self.assertIn(dep, result.stderr)
                self.assertIn("cargo tree", result.stderr)

    def test_role_boundaries(self):
        for root, forbidden in (
            ("dovetail-types", ("dovetail-prover", "dovetail-verifier")),
            ("dovetail-protocol", ("dovetail-prover", "dovetail-verifier")),
            ("dovetail-prover", ("dovetail-verifier", "dovetail", "dovetail-cli")),
            ("dovetail-verifier", ("dovetail-prover", "dovetail", "dovetail-cli")),
        ):
            for mode in ("default", "all-features"):
                for dep in forbidden:
                    with self.subTest(root=root, mode=mode, dep=dep):
                        result = self.check(root, mode=mode, row=f"{dep} v1|")
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertIn(dep, result.stderr)
                        self.assertIn(mode, result.stderr)

    def test_prover_backend_and_entropy(self):
        graph = """dovetail-proof-prover v1|parallel
akita-prover v1|
akita-pcs v1|
akita-cpu-backend v1|
akita-setup v1|
akita-transcript v1|prover,prover-entropy
spongefish v1|keccak,yolocrypto
getrandom v1|
chacha20 v1|
rand_chacha v1|"""
        for mode in ("default", "all-features"):
            result = self.check("dovetail-prover", mode=mode, row=graph)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = self.check("dovetail-prover", mode=mode, row="dovetail-mldsa v1|signing")
            self.assertEqual(result.returncode, 1, result.stderr)

    def test_verifier_dev_isolation(self):
        rows = [f"{dep} v1|" for dep in (
            "dovetail-prover", "dovetail", "dovetail-cli", "dovetail-proof-prover",
            "akita-prover", "akita-pcs", "akita-cpu-backend", "akita-setup",
            "akita-planner", "dovetail-pcs-backend", "private-witness",
            "getrandom", "chacha20", "rand_chacha", "fn-dsa-sign",
        )]
        rows += [f"akita-transcript v1|default,{feature} (*)" for feature in (
            "prover", "prover-grinding", "prover-entropy", "commitment-prover",
            "lift-counts", "test-hooks",
        )]
        rows += ["spongefish v0.8.0|keccak,yolocrypto (*)", "dovetail-mldsa v1|signing"]
        for mode in ("default", "all-features"):
            for row in rows:
                with self.subTest(mode=mode, row=row):
                    result = self.check("dovetail-verifier", mode=mode, dev_row=row)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(mode, result.stderr)
                    self.assertIn("forbidden", result.stderr)

    def test_verifier_dev_test_features(self):
        rows = (
            "akita-types v1|test-support",
            "akita-types v1|default,test-support (*)",
            "dovetail-proof v1|default,work-census-test-support (*)",
            "dovetail-proof v1|default,rejection-test-support,trace",
            "dovetail-proof v1|false-claim-test-support",
            "dovetail-proof v1|false-claim-seam",
            "dovetail-commitment v1|opening-test-support",
            "dovetail-hash v1|backend-override",
            "akita-transcript v1|false-claim-test-seam",
        )
        for mode in ("default", "all-features"):
            for row in rows:
                with self.subTest(mode=mode, row=row):
                    result = self.check("dovetail-verifier", mode=mode, dev_row=row)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(row, result.stderr)
                    self.assertIn(f"forbidden feature in dovetail-verifier {mode}", result.stderr)
                    self.assertIn("with dev dependencies included", result.stderr)
            safe = ("akita-types v1|test-support-helper,no-test-support (*)\n"
                    "other v1|test-support")
            result = self.check("dovetail-verifier", mode=mode, dev_row=safe)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_verifier_dev_zeroize_origin(self):
        for mode in ("default", "all-features"):
            for origins, expected in (("spongefish v0.8.0", 0),
                                      ("spongefish v0.8.0\ndovetail-mldsa v1", 1)):
                with self.subTest(mode=mode, origins=origins):
                    self.calls.write_text("")
                    result = self.check("dovetail-verifier", mode=mode,
                                        dev_row="zeroize v1.9.1|", origins=origins)
                    self.assertEqual(result.returncode, expected, result.stderr)
                    inverse, = (line for line in self.calls.read_text().splitlines()
                                if "-i zeroize" in line)
                    self.assertIn("-i zeroize --depth 1", inverse)
                    self.assertIn("-e normal,build,dev", inverse)
                    self.assertEqual("--all-features" in inverse, mode == "all-features")

    def test_roles_fail_closed(self):
        for root in ("dovetail-prover", "dovetail-verifier"):
            for fail in ("cargo", "empty", "root", "malformed"):
                with self.subTest(root=root, fail=fail):
                    result = self.check(root, mode="all-features", fail=fail,
                                        row="dependency v1" if fail == "malformed" else "")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(root, result.stderr)

    def test_safe_features_and_entropy(self):
        for root, mode, row in (
            ("dovetail", "default", "getrandom v1|"),
            ("dovetail-cli", "scalar", "dovetail-mldsa v1|signing"),
            ("dovetail-proof", "parallel-verifier", "spongefish v1|keccak,yolocrypto (*)"),
            ("dovetail-types", "all-features", "akita-transcript v1|prover-entropy"),
            ("dovetail-commitment", "all-features", "chacha20 v1|"),
            ("dovetail-proof", "all-features", "dovetail-mldsa v1|"),
        ):
            with self.subTest(row=row):
                result = self.check(root, mode=mode, row=row)
                self.assertEqual(result.returncode, 1)
                self.assertIn(root, result.stderr)
                self.assertIn(mode, result.stderr)

    def test_signing_rejected_even_for_reduction_prover(self):
        result = self.check("dovetail-proof", mode="all-features",
                            row="akita-transcript v1|default,signing (*)")
        self.assertEqual(result.returncode, 1)
        self.assertIn("dovetail-proof (all-features)", result.stderr)
        self.assertIn("forbidden feature akita-transcript/signing", result.stderr)

    def test_feature_check_propagates_grep_error(self):
        grep = self.directory / "grep"
        grep.write_text("#!/bin/sh\nexit 2\n")
        grep.chmod(0o755)
        result = self.check("dovetail", mode="default", row="dovetail-mldsa v1|prover")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("grep failed", result.stderr)
        self.assertIn("dovetail", result.stderr)

    def test_layout_only_in_all_features(self):
        row = "dovetail-types v1|default,test-layout (*)"
        for root in ("dovetail-types", "dovetail"):
            with self.subTest(root=root):
                result = self.check(root, mode="default", row=row)
                self.assertEqual(result.returncode, 1)
                self.assertIn("forbidden feature", result.stderr)
                self.assertIn("test-layout", result.stderr)
        result = self.check("dovetail-types", mode="all-features", row=row)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_lift_counts_requires_prover(self):
        row = "dovetail-keccak-gkr v1|default,lift-counts (*)"
        for mode in ("default", "all-features"):
            with self.subTest(mode=mode):
                result = self.check("dovetail-types", mode=mode, row=row)
                self.assertEqual(result.returncode, 1)
                self.assertIn("forbidden feature", result.stderr)
                self.assertIn("lift-counts", result.stderr)
                result = self.check("dovetail-proof-prover", mode=mode, row=row)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_reduction_prover_exception(self):
        row = "getrandom v1|\nspongefish v1|keccak,yolocrypto\nakita-transcript v1|prover"
        result = self.check("dovetail-proof", mode="all-features", row=row)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_fail_closed_on_first_bad_tree(self):
        for failure in ("cargo", "empty", "root"):
            self.calls.write_text("")
            result = self.check(mode="default", fail=failure)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("dovetail-types", result.stderr)
            self.assertEqual(len(self.calls.read_text().splitlines()), 1)

    def test_ci_reuses_consumer_cache(self):
        workflow = (ROOT / ".github/workflows/rust.yml").read_text()
        job = workflow.split("  serial-build:\n", 1)[1].split("\n  test-build:", 1)[0]
        self.assertEqual(workflow.count("run: scripts/check-crate-deps.sh --all"), 1)
        self.assertLess(job.index("run: scripts/check_verifier_consumer.sh"),
                        job.index("run: scripts/check-crate-deps.sh --all"))
