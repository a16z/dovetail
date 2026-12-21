"""Regression tests for scripts/check_rust_file_lines.py."""
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "check_rust_file_lines.py"
checker = runpy.run_path(str(SCRIPT))


class RustFileLineTests(unittest.TestCase):
    def test_live_tree(self):
        subprocess.run([str(SCRIPT)], check=True)

    def test_cap_and_ratchet(self):
        path = "file with spaces.rs"
        cases = [
            (1000, {}, None),
            (1001, {}, "exceeds"),
            (1002, {path: 1002}, None),
            (1003, {path: 1002}, "grew from 1002 to 1003"),
            (1001, {path: 1002}, "lower the baseline from 1002 to 1001"),
            (1000, {path: 1002}, "remove the entry"),
            (0, {path: 1002}, "remove the entry"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "untracked.rs").write_bytes(b"\n" * 1600)
            for lines, baseline, expected in cases:
                with self.subTest(lines=lines, baseline=baseline):
                    (root / path).write_bytes(b"\r\n" * lines + b"// no newline")
                    errors = list(checker["check_files"](root, [path], baseline))
                    if expected is None:
                        self.assertEqual(errors, [])
                    else:
                        self.assertEqual(len(errors), 1)
                        self.assertIn(path, errors[0])
                        self.assertIn(expected, errors[0])

    def test_deleted_file(self):
        errors = list(checker["check_files"](Path("."), [], {"gone.rs": 1001}))
        self.assertIn("gone.rs: no longer tracked", errors[0])

    def test_baseline_may_only_decrease(self):
        previous = {"large.rs": 1700, "gone.rs": 1600}
        check = checker["check_baseline"]
        self.assertEqual(list(check({"large.rs": 1600}, previous)), [])
        errors = list(check({"large.rs": 1701, "new.rs": 1700}, previous))
        self.assertIn("cannot raise", errors[0])
        self.assertIn("new baseline", errors[1])

    def test_growing_file_and_baseline_together_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / checker["BASELINE"]
            baseline.parent.mkdir()
            baseline.write_text("big file.rs 1002\n")
            (root / "big file.rs").write_bytes(b"\n" * 1002)
            replies = [b"big file.rs\0", baseline.name.encode(), b"big file.rs 1001\n"]
            with patch("subprocess.check_output", side_effect=replies) as git:
                errors = list(checker["check_tree"](root, "main"))
                git.assert_called_with(["git", "show", "main:" + checker["BASELINE"]], cwd=root)
            self.assertEqual(errors, ["big file.rs: cannot raise the baseline from 1001 to 1002"])

    def test_baseline_format(self):
        parse = checker["parse_baseline"]
        self.assertEqual(parse("a b.rs 1001\n"), {"a b.rs": 1001})
        for bad in ("a.rs 1000", "a.rs NaN", "a.txt 1001", "a.rs 1001\na.rs 1002",
                    "b.rs 1001\na.rs 1002"):
            with self.subTest(row=bad), self.assertRaises(ValueError):
                parse(bad)


if __name__ == "__main__":
    unittest.main()
