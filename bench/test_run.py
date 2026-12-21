"""Exercise the process boundary with isolated unit-test receipts."""
from contextlib import redirect_stdout, redirect_stderr
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import run


class RunnerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve() / "run"
        self.calls = []
        self.code = "44"
        self.n = 256
        self.changes = {}
        self.args = ["smoke", "--set", "44", "--generator", sys.executable,
                     "--cli", "a=" + sys.executable, "--threads", "2", "--out", str(self.out)]

    def command(self, args):
        stdout = io.StringIO()
        with patch.object(sys, "argv", ["run.py", *args]), redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            run.main()
        return stdout.getvalue()

    def child(self, *args, threads=1, startup=False, measure_rss=False):
        self.calls.append(args)
        if args[1] == "--parameter-set":
            self.assertEqual(args[2], self.code)
            command = args[3]
        elif len(args) == 2:
            self.assertEqual(args[1], self.out / f"input-{self.n}.bin")
            command = "native"
        else:
            self.assertEqual(args[1:3], (self.code, self.n))
            self.assertEqual(len(args), 4)
            command = "generator"
        self.assertEqual(measure_rss, command == "prove")
        self.assertEqual(startup, command == "--help")
        name = "ML-DSA-" + self.code
        n = self.n
        common = dict(records=n, parameter_set=name, rayon_threads=threads,
                      format="DOVETAIL-PROOF-V1", production_admitted=False,
                      research_notice=f"Dovetail {name} research implementation.")
        if startup:
            receipt = None
        elif command == "generator":
            key, sig = {"44": (1312, 2420), "65": (1952, 3309), "87": (2592, 4627)}[self.code]
            public = b"DOVETAIL-PUBLIC\0\x01\0\x01\0" + bytes([int(self.code), 0, 0, 0])
            public += struct.pack("<I", n) + b"".join(struct.pack("<I", i) + bytes(key) for i in range(n))
            args[3].write_bytes(b"DOVETAIL-SIGNED\0" + struct.pack("<IQ", 1, len(public))
                                + public + struct.pack("<I", n) + bytes(sig * n))
            self.public = public
            receipt = dict(parameter_set=name, records=n, distinct_keys=n, replacements=0,
                           signed_input_sha256=run.digest(args[3]), recipe="test",
                           public_statement_sha256=hashlib.sha256(public).hexdigest())
        elif command == "native":
            receipt = dict(parameter_set=name, records=n, verified=True, verify_ns=5000000)
        elif command == "prove":
            self.assertEqual(threads, 2)
            bundle = args[-1]
            bundle.mkdir()
            (bundle / "proof.bin").write_bytes(b"unit")
            (bundle / "public.bin").write_bytes(self.public)
            receipt = dict(common, proof_bytes=4, proof_count=1, distinct_keys=n,
                           input_sha256=run.digest(args[5]), public_sha256=run.digest(bundle / "public.bin"),
                           proof_sha256=run.digest(bundle / "proof.bin"), timer_id="cold-complete-v1",
                           prove_timer_id="cold-proof-v1", loading_seconds=0.01, setup_seconds=0.01,
                           prove_seconds=1 + int(bundle.name.split("-")[1]), cold_complete_seconds=5)
            receipt.update(self.changes.get("prove", {}))
            (bundle / "result.json").write_text(json.dumps(receipt))
        else:
            self.assertEqual(command, "verify")
            self.assertEqual(args[-4:], ("--threads", 1, "--setup-timing", "counted"))
            self.assertEqual(threads, 1)
            receipt = dict(common, proof_bytes=4, unchecked=[], implemented_checks_passed=True,
                           inner_eof_checked=True, outer_eof_checked=True, verify_seconds=0.001)
            receipt.update(self.changes.get("verify", {}))
        sample = dict(status=0, receipt=receipt, wall_ns=6000000000)
        if measure_rss:
            sample["peak_rss_bytes"] = (1 + int(bundle.name.split("-")[1])) * 2**30
        return sample

    def collect(self, extra=()):
        versions = {"git": "test", "rustc": "rustc test", "cargo": "cargo test"}
        with patch.object(run, "invoke", self.child), patch.object(
                run, "probe", side_effect=lambda cmd, *args: versions.get(cmd)):
            return json.loads(self.command([*self.args, *extra]))

    def test_smoke_and_disjoint_output(self):
        row, = self.collect()
        self.assertNotIn("native_seconds", row)
        self.assertEqual(row["signature_bytes"], 256 * 2420)
        self.assertEqual(len(self.calls), 4)
        with self.assertRaises(SystemExit):
            self.collect()
        self.assertEqual(run.summarize(self.out), [row])

    def test_prover_process(self):
        script = """import os, sys, json
sys.stderr.write('x' * 200000)
print(json.dumps({'pid': os.getpid()}))
"""
        argv = [sys.executable, "-c", script]
        with patch.object(run.os, "wait4", wraps=run.os.wait4) as wait:
            sample = run.invoke(*argv, measure_rss=True)
            wait.assert_called_once_with(sample["receipt"]["pid"], 0)
        self.assertEqual(sample["argv"], argv)
        self.assertEqual(sample["stderr"], "x" * 200000)
        self.assertGreater(sample["wall_ns"], 0)
        self.assertGreater(sample["peak_rss_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "exited 3: failed"):
            run.invoke(sys.executable, "-c", "import sys; print('failed', file=sys.stderr); sys.exit(3)",
                       measure_rss=True)

    def test_rss_units_and_cpu(self):
        with patch.object(sys, "platform", "linux"):
            self.assertEqual(run.rss_bytes(123), 123 * 1024)
        with patch.object(sys, "platform", "darwin"):
            self.assertEqual(run.rss_bytes(123), 123)
            self.assertIsNone(run.rss_bytes(0))
            with patch.object(run, "probe", return_value="Apple M4 Pro") as probe:
                self.assertEqual(run.cpu_model(), "Apple M4 Pro")
                probe.assert_called_once_with("sysctl", "-n", "machdep.cpu.brand_string")
        with patch.object(sys, "platform", "unknown"):
            self.assertIsNone(run.rss_bytes(123))

    def test_record_sme_worker_override(self):
        with patch.dict(run.os.environ, {"DOVETAIL_SME_WORKERS": "0"}):
            self.collect()
        plan = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(plan["sme_workers"], "0")

    def test_archive_identity_and_toolchain(self):
        root = self.out.parent
        for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
            (root / name).write_bytes((run.ROOT / name).read_bytes())
        src = root / "crates/example/src/lib.rs"
        src.parent.mkdir(parents=True)
        src.write_text("one")
        with patch.object(run, "ROOT", root):
            self.collect()
            plan = json.loads((self.out / "manifest.json").read_text())
            self.assertIsNone(plan["dirty"])
            self.assertIsNone(plan["revision"])
            self.assertEqual(plan["cargo_lock_sha256"], run.digest(root / "Cargo.lock"))
            self.assertEqual(plan["rust_toolchain_sha256"], run.digest(root / "rust-toolchain.toml"))
            self.assertEqual(plan["rustc"], "rustc test")
            self.assertEqual(plan["cargo"], "cargo test")
            self.assertEqual(plan["source_sha256"], run.source_identity()["source_sha256"])
            src.write_text("two")
            self.assertNotEqual(plan["source_sha256"], run.source_identity()["source_sha256"])

    def test_legacy_and_partial_rss(self):
        self.collect(["--repeats", "2"])
        raw = self.out / "samples.jsonl"
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        for i, expected in enumerate([2, None]):
            del rows[i]["prove"]["peak_rss_bytes"]
            raw.write_text("".join(run.encode(row) + "\n" for row in rows))
            (self.out / "complete.json").write_text(run.encode(run.seal(self.out)))
            row, = run.summarize(self.out)
            self.assertEqual(row["peak_rss_gib"], expected)
            self.assertEqual(row["rss_samples"], 1 - i)
            self.assertEqual(row["proof_bytes_per_signature"], 4 / 256)
            self.assertEqual(row["prove_seconds"], 1.5)

    def test_signed_and_public_header_bytes(self):
        path = self.out.parent / "signed.bin"
        receipt = self.child("generator", self.code, self.n, path)["receipt"]
        original = path.read_bytes()
        run.check_input(path, receipt, self.code, self.n)
        for start, error in [(0, "signed input header"), (28, "public statement identity")]:
            for offset in range(start, start + 20):
                with self.subTest(offset=offset):
                    changed = bytearray(original)
                    changed[offset] ^= 1
                    path.write_bytes(changed)
                    with self.assertRaisesRegex(ValueError, error):
                        run.check_input(path, receipt, self.code, self.n)

    def test_shared_input_wide_set_and_offline_csv(self):
        self.code = self.args[2] = "65"
        self.args[0] = "sets"
        rows = self.collect(["--records", "256", "--repeats", "2", "--native", sys.executable,
                             "--cli", "b=" + sys.executable])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["prove_seconds"], 1.5)
        self.assertEqual(rows[0]["peak_rss_gib"], 1.5)
        self.assertEqual(rows[1]["native_over_verify"], 5)
        self.assertEqual(rows[1]["baseline_over_prove"], 1)
        self.assertEqual(sum(call[1:3] == ("65", 256) for call in self.calls), 1)
        self.assertEqual(sum(isinstance(call[1], Path) for call in self.calls), 2)
        proofs = [call for call in self.calls if call[1:4] == ("--parameter-set", "65", "prove")]
        self.assertEqual({call[5] for call in proofs}, {self.out / "input-256.bin"})
        self.assertEqual([call[-1].name for call in proofs], ["256-0-a", "256-0-b", "256-1-b", "256-1-a"])
        with patch.object(run.subprocess, "run", side_effect=AssertionError):
            csv_text = self.command(["summary", str(self.out), "--csv"])
        self.assertEqual([r["profile"] for r in csv.DictReader(io.StringIO(csv_text))], ["a", "b"])

    def test_87_receipts(self):
        self.code = self.args[2] = "87"
        row, = self.collect()
        self.assertEqual(row["parameter_set"], "ML-DSA-87")
        self.assertEqual(row["signature_bytes"], 256 * 4627)
        self.assertEqual(row["distinct_keys"], 256)

    def test_summary_requires_identity_and_key_count_even_for_44(self):
        self.collect()
        raw = self.out / "samples.jsonl"
        original = raw.read_text()
        for command, key in [("prove", "distinct_keys"), ("prove", "parameter_set"),
                             ("verify", "parameter_set"), ("verify", "rayon_threads")]:
            with self.subTest(command=command, key=key):
                row = json.loads(original)
                del row[command]["receipt"][key]
                raw.write_text(run.encode(row) + "\n")
                (self.out / "complete.json").write_text(run.encode(run.seal(self.out)))
                with self.assertRaisesRegex(ValueError, key):
                    run.summarize(self.out)

    def test_reject_partial_and_duplicate_samples(self):
        self.collect(["--repeats", "2"])
        raw = self.out / "samples.jsonl"
        first = raw.read_text().splitlines(keepends=True)[0]
        raw.write_text(first)
        with self.assertRaisesRegex(ValueError, "changed"):
            run.summarize(self.out)
        for text in (first, first * 2):
            raw.write_text(text)
            (self.out / "complete.json").write_text(run.encode(run.seal(self.out)))
            with self.assertRaises(ValueError):
                run.summarize(self.out)

    def test_failed_receipts_never_complete(self):
        for command, key, value in [
            ("prove", "parameter_set", "ML-DSA-65"), ("prove", "distinct_keys", 255),
            ("prove", "format", "wrong"), ("prove", "production_admitted", True),
            ("prove", "research_notice", ""),
            ("verify", "research_notice", "Dovetail ML-DSA-44 research implementation. Other"),
            ("verify", "rayon_threads", 2), ("verify", "format", "wrong"),
            ("verify", "inner_eof_checked", False), ("verify", "setup_timing", "apart"),
            ("prove", "proof_count", 2), ("prove", "records", 128),
            ("prove", "proof_sha256", "wrong"), ("prove", "proof_bytes", 5),
            ("prove", "rayon_threads", 1), ("prove", "input_sha256", "wrong"),
            ("verify", "implemented_checks_passed", 1), ("verify", "unchecked", ["x"]),
            ("verify", "production_admitted", True), ("verify", "parameter_set", "ML-DSA-87"),
            ("verify", "outer_eof_checked", False), ("verify", "verify_seconds", 0),
        ]:
            with self.subTest(command=command, key=key):
                self.out = self.out.parent / f"{command}-{key}"
                self.args[-1] = str(self.out)
                self.changes = {command: {key: value}}
                with self.assertRaises(SystemExit):
                    self.collect()
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    run.summarize(self.out)

    def test_paper_counts_and_defaults(self):
        counts = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
        for suite, default in [("scaling", counts), ("sets", [32768])]:
            args = [suite, *self.args[1:-1], str(self.out / suite), "--native", sys.executable]
            with patch.object(run, "measure") as measure, patch.object(run, "seal", return_value={}), \
                    patch.object(run, "summarize", return_value=[]), patch.object(run, "probe", return_value=None):
                self.command(args)
                self.assertEqual(measure.call_args.args[1]["sizes"], default)
            with patch.object(run, "run") as execute, patch.object(run, "summarize", return_value=[]):
                for code in ("44", "65", "87"):
                    self.command([suite, "--set", code, *args[3:], "--records", *map(str, counts)])
                    self.assertEqual(execute.call_args.args[0].records, counts)
                for count in counts:
                    for neighbor in (count - 1, count + 1):
                        with self.assertRaises(SystemExit):
                            self.command([*args, "--records", str(neighbor)])
                with self.assertRaises(SystemExit):
                    self.command([*args, "--records", "131072"])
                self.assertEqual(execute.call_count, 3)

    def test_paper_needs_native(self):
        for suite in ["scaling", "sets"]:
            with self.assertRaises(SystemExit):
                self.command([suite, *self.args[1:]])
        self.assertFalse(self.out.exists())
        g = dict(parameter_set="ML-DSA-44", records=256)
        with self.assertRaises(ValueError):
            run.check_native(dict(receipt=dict(g, verified=False, verify_ns=1)), g)

    def test_process_and_json_failures(self):
        with self.assertRaisesRegex(ValueError, "exited 3"):
            run.invoke(sys.executable, "-c", "raise SystemExit(3)")
        for text in ['{"ok":true,"ok":false}', '{}\n{}', '{"n":NaN}', '[]']:
            with self.assertRaises(ValueError):
                run.parse(text)
