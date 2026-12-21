"""Regression tests for scripts/check_publication.py."""
from pathlib import Path
import sys
import unittest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import check_publication as pub


class PublicationCheckTests(unittest.TestCase):
    def test_live_tree_passes(self):
        violations, scanned, _skipped, allowed = pub.scan_tree(REPO)
        self.assertEqual(violations, [])
        self.assertGreater(scanned, 0)
        self.assertEqual(allowed, len(pub.PLAIN_PROCESS_WORDS) + len(pub.LANE_PROCESS_WORDS) + 1)

    def test_keccak_domain_only_allowed_in_its_test(self):
        path = "crates/dovetail-keccak/src/tests.rs"
        domain = 'b"dovetail/test/' + 'root/v1"'
        self.assertEqual(pub.scan_lines(path, domain), ([], 1))
        for file, text in (("other.rs", domain), (path, domain + " /" + "root/private")):
            violations, _ = pub.scan_lines(file, text)
            self.assertEqual([v[2] for v in violations], ["local-path-root"])

    def test_retired_pin_pattern_matches_full_prefix(self):
        retired_prefix = "15a99ab" + "d862b"
        violations, _ = pub.scan_lines("notes.txt", f"pin={retired_prefix}\n")
        self.assertEqual([v[2] for v in violations], ["old-private-pin"])

    def test_general_numbered_akita_reference_and_old_metadata_key(self):
        for sample in (
            "see akita" + "#123 for details",
            "AKITA" + "#9999",
            "x_akita" + "#123",
            "akita" + "#123_suffix",
            "key = akita_pull_" + "requests",
        ):
            with self.subTest(sample=sample):
                violations, _ = pub.scan_lines("doc.md", sample + "\n")
                self.assertEqual([v[2] for v in violations], ["private-pr-akita"])

    def test_historical_research_aliases_caught_without_flagging_protocol_steps(self):
        for bad in (
            "inputs: " + "H6" + "-COMMIT",
            "190442 B is the historical " + "h6" + " frame",
            "baseline " + "h6" + "-20260101",
            "tag " + "aerie-plus" + "-head-h6",
            "branch " + "research-head-" + "h7",
        ):
            with self.subTest(bad=bad):
                violations, _ = pub.scan_lines("receipt.json", bad + "\n")
                self.assertIn("historical-research-alias", [v[2] for v in violations])

        for benign in (
            "Protocol step H6 binds the Keccak chain.",
            "Step H7 verifies the sampler boundary.",
            "No new 32K data export; 190442 B is the historical research baseline frame",
        ):
            with self.subTest(benign=benign):
                violations, _ = pub.scan_lines("specs/mldsa-production-order.md", benign + "\n")
                self.assertEqual(violations, [])

    def test_hyphenated_process_words_caught_while_verifier_consumer_allowed(self):
        for bad in (
            "run on a " + "rent" + "ed-box host",
            "using " + "v" + "ast-instance-1",
            "reviewed by " + "a" + "stra-unit",
            "lane " + "mldsa-" + "verifier",
        ):
            with self.subTest(bad=bad):
                violations, _ = pub.scan_lines("notes.md", bad + "\n")
                self.assertEqual([v[2] for v in violations], ["process-words"])

        # Legitimate crate/consumer identifier must not be flagged.
        violations, _ = pub.scan_lines(
            "scripts/check_verifier_consumer.sh",
            "target=mldsa-verifier-consumer\n",
        )
        self.assertEqual(violations, [])

    def test_allowlist_is_narrowed_to_exact_literals(self):
        word = pub.PLAIN_PROCESS_WORDS[0]
        line = f'    "{word}",'
        self.assertEqual(pub.scan_lines("scripts/check_publication.py", line), ([], 1))
        for path, text in (("src/lib.rs", line), ("scripts/check_publication.py", line + " " + word)):
            violations, _ = pub.scan_lines(path, text)
            self.assertEqual([v[2] for v in violations], ["process-words"])

        # Non-allowlisted rules or prose in scripts/check_publication.py must fail.
        for bad_line, expected_rule in (
            ('path = "/' + 'Users/dev/repo"\n', "local-path-users"),
            ("# prose mention of " + "p" + "ika" + " here\n", "process-words"),
        ):
            with self.subTest(bad_line=bad_line):
                violations, _ = pub.scan_lines("scripts/check_publication.py", bad_line)
                self.assertEqual([v[2] for v in violations], [expected_rule])


if __name__ == "__main__":
    unittest.main()
