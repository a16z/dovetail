"""Synthetic accounting controls, not timing or proof measurements."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PATH = Path(__file__).resolve().parent / "mldsa_chrome_spans.py"
SPEC = importlib.util.spec_from_file_location("mldsa_chrome_spans", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def event(phase, time, name, thread=1):
    return {"ph": phase, "ts": time, "name": name, "pid": 1, "tid": thread}


class ExclusiveSpans(unittest.TestCase):
    def test_nested_phases_and_workers_are_not_added_twice(self):
        trace = [
            event("B", 0, MODULE.ROOT),
            event("B", 1, "ordinary"),
            event("B", 2, "tile"),
            event("B", 2, "concurrent", thread=2),
            event("E", 5, "concurrent", thread=2),
            event("E", 3, "tile"),
            event("E", 6, "ordinary"),
            event("B", 6, "binary"),
            event("E", 9, "binary"),
            event("E", 10, MODULE.ROOT),
        ]
        reports = MODULE.summarize({"traceEvents": trace})
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["prove_seconds"], 10 / 1_000_000)
        self.assertEqual(reports[0]["exclusive_seconds"], {
            MODULE.ROOT: 2 / 1_000_000,
            "ordinary": 4 / 1_000_000,
            "tile": 1 / 1_000_000,
            "binary": 3 / 1_000_000,
        })

    def test_sequential_proofs_remain_separate(self):
        trace = [event("B", 0, MODULE.ROOT), event("E", 1, MODULE.ROOT),
                 event("B", 4, MODULE.ROOT), event("E", 7, MODULE.ROOT)]
        self.assertEqual([r["prove_seconds"] for r in MODULE.summarize(trace)],
                         [1 / 1_000_000, 3 / 1_000_000])

    def test_missing_truncated_and_malformed_traces_fail(self):
        for trace in [[], [event("B", 0, MODULE.ROOT)],
                      [event("E", 1, MODULE.ROOT)],
                      [event("B", 0, MODULE.ROOT), event("E", 1, "wrong")],
                      [event("X", 0, MODULE.ROOT)],
                      [event("B", float("nan"), MODULE.ROOT)]]:
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                MODULE.summarize(trace)


class PaperDiagnostics(unittest.TestCase):
    def test_verify_cli_disjoint_intervals_and_workers(self):
        root = "dovetail.verify"
        module = "dovetail.stage4_module_congruence"
        keys = "dovetail.stage4_key_pass"
        receive = "dovetail.stage1_receive_g"
        trace = [
            event("B", 0, root), event("B", 0, receive), event("E", 1, receive),
            event("B", 1, module), event("E", 3, module),
            event("B", 3, keys, thread=2), event("E", 6, keys, thread=2),
            event("B", 6, keys), event("E", 10, keys), event("E", 10, root),
        ]

        def run(*paths):
            return json.loads(subprocess.check_output([sys.executable, PATH, "--verify", *paths]))

        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.json", Path(directory) / "b.json"
            a.write_text(json.dumps(trace))
            b.write_text(json.dumps([event("B", 0, root), event("E", 2, root)]))
            report, = run(a)["verifications"]
            result = run(a, b)

        self.assertEqual(report["stage_seconds"], {
            "witness_and_commit_g": 1e-6, "module_congruence_and_commit_v": 6e-6,
        })
        self.assertEqual(report["unassigned_seconds"], 3e-6)
        self.assertEqual(report["exclusive_seconds"][keys], 4e-6)
        self.assertEqual(len(report["missing_boundaries"]), 7)
        self.assertEqual(result["median_verify_seconds"], 6e-6)
        self.assertIn(keys, result["missing_boundaries_by_sample"][1])
        self.assertEqual(result["stages"]["module_congruence_and_commit_v"],
                         {"median_seconds": 6e-6, "samples": 1})

    def test_proof_bytes_include_framing_and_allow_old_samples(self):
        begin, end = event("B", 0, MODULE.ROOT), event("E", 2, MODULE.ROOT)
        counts = dict.fromkeys(MODULE.STAGES, "2")
        counts.update(framing=1, total="14")
        instant = dict(event("i", 1, "dovetail.proof_bytes"), args=counts)
        trace = [begin, instant, end]
        self.assertEqual(MODULE.summarize(trace)[0]["proof_bytes"]["total"], 14)
        other = [begin, dict(instant, ph="I", args=dict(counts, sampler=6, total=18)), end]
        result = MODULE.summarize_samples([trace, other, [begin, end]])
        self.assertEqual(result["proof_bytes"]["sampler"], {"median_bytes": 4, "samples": 2})
        counts["total"] = 15
        with self.assertRaisesRegex(ValueError, "total"):
            MODULE.summarize(trace)


class SampleMedians(unittest.TestCase):
    def test_group_before_median_and_measure_residual_directly(self):
        def sample(witness, commit, gkr, lift, gap):
            trace = [event("B", 0, MODULE.ROOT)]
            time = 0
            for name, seconds in [
                ("dovetail.witness.records", 1),
                ("dovetail.witness", witness),
                ("dovetail.stage1_commit_g", commit),
                ("dovetail.stage2_keccak_gkr", gkr),
                ("dovetail.stage2_binary_batch", 2),
                ("dovetail.stage3_lift", lift),
                ("dovetail.stage4_module_congruence", 3),
                ("dovetail.stage4_commit_v", 4),
                ("dovetail.stage5_usehint", 5),
                ("dovetail.stage6_sampler", 6),
                ("dovetail.stage7_bit_test", 7),
                ("dovetail.stage8_opening", 8),
                ("dovetail.stage8_opening.unknown", gap),
            ]:
                trace.append(event("B", time, name))
                time += seconds * 1_000_000
                trace.append(event("E", time, name))
            return trace + [event("E", time, MODULE.ROOT)]

        result = MODULE.summarize_samples([
            sample(1, 9, 8, 1, 1),
            sample(9, 1, 1, 8, 2),
            sample(1, 1, 1, 1, 3),
        ])
        self.assertEqual(result["missing_boundaries_by_sample"], [[], [], []])
        self.assertEqual({k: v["median_seconds"] for k, v in result["stages"].items()}, {
            "witness_and_commit_g": 11, "keccak_and_lift": 11,
            "module_congruence_and_commit_v": 7, "arithmetic": 5,
            "sampler": 6, "bit_test": 7, "akita_opening": 8,
        })
        self.assertEqual(result["median_prove_seconds"], 56)
        self.assertEqual(result["median_unassigned_seconds"], 2)

    def test_nested_repeated_and_worker_spans(self):
        name = "dovetail.stage6_sampler"
        trace = [
            event("B", 0, MODULE.ROOT), event("B", 1, name),
            event("B", 2, "child"), event("E", 5, "child"), event("E", 6, name),
            event("B", 0, name, thread=2), event("E", 10, name, thread=2),
            event("B", 7, name), event("E", 9, name), event("E", 10, MODULE.ROOT),
        ]
        other = [event("B", 0, MODULE.ROOT), event("E", 5, MODULE.ROOT)]
        result = MODULE.summarize_samples([trace, other])
        self.assertEqual(result["stages"], {
            "sampler": {"median_seconds": 7e-6, "samples": 1},
        })
        self.assertIn(name, result["missing_boundaries_by_sample"][1])
        self.assertEqual(result["exclusive_spans"][name]["median_seconds"], 4e-6)
        self.assertAlmostEqual(result["median_unassigned_seconds"], 4e-6)
        self.assertEqual(set(result["outside_stages"]), {MODULE.ROOT})
        outside = result["outside_stages"][MODULE.ROOT]
        self.assertEqual(outside["samples"], 2)
        self.assertAlmostEqual(outside["median_seconds"], 4e-6)

    def test_one_proof_per_sample(self):
        trace = [event("B", 0, MODULE.ROOT), event("E", 1, MODULE.ROOT),
                 event("B", 2, MODULE.ROOT), event("E", 3, MODULE.ROOT)]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            MODULE.summarize_samples([trace])

    def test_cli_preserves_single_file_and_accepts_multiple_paths(self):
        def run(*paths):
            return json.loads(subprocess.check_output([sys.executable, PATH, *paths]))

        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.json", Path(directory) / "b.json"
            trace = [event("B", 0, MODULE.ROOT), event("E", 2, MODULE.ROOT)]
            a.write_text(json.dumps(trace))
            self.assertEqual(run(a), {"format": "mldsa-chrome-self-time-v1",
                                      "proofs": MODULE.summarize(trace)})
            trace[-1]["ts"] = 6
            b.write_text(json.dumps({"traceEvents": trace}))
            self.assertEqual(run(a, b)["median_prove_seconds"], 4e-6)


if __name__ == "__main__":
    unittest.main()
