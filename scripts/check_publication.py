#!/usr/bin/env python3
"""Scan repository text files for local paths, private repos, and process words.

Standard library only. Scans `git ls-files` when the repository has tracked
files; falls back to walking the repository tree (excluding `.git/` and build
directories) before the first commit.
"""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "target", "target-verifier", "__pycache__", ".pytest_cache"}

PLAIN_PROCESS_WORDS = [
    "pika",
    "astra",
    "fable",
    "vast",
    "vastai",
    "claude",
    "gemini",
    "anthropic",
    "subagent",
    "orchestrator",
    "rented",
    "rentals",
]

LANE_PROCESS_WORDS = [
    "mldsa-prototype",
    "mldsa-protocol",
    "mldsa-verifier",
]

# (rule_name, compiled_regex)
# Private repository and pin literals are joined from parts so this script does
# not itself match plain grep scans for retired names or pins, and the pin split
# avoids creating accidental spelling-checker tokens.
RULES = [
    ("local-path-users", re.compile("/" + "Users/")),
    ("local-path-private-tmp", re.compile("/private" + "/tmp")),
    ("local-path-root", re.compile("/" + "root/")),
    ("local-path-home", re.compile("/" + "home/")),
    ("private-repo-aerie", re.compile("aerie" + "-private", re.IGNORECASE)),
    ("private-repo-akita", re.compile("akita" + "-private", re.IGNORECASE)),
    ("private-repo-paper", re.compile("aerie" + "-paper", re.IGNORECASE)),
    ("old-repo-upstream", re.compile("a16z" + "/aerie", re.IGNORECASE)),
    ("old-private-pin", re.compile("15a99ab" + "d862b", re.IGNORECASE)),
    (
        "historical-research-alias",
        re.compile(
            "|".join(
                [
                    "aerie-plus" + "-head-h6",
                    r"\bh6" + r"-commit\b",
                    r"\bhistorical\s+h[67]\b",
                    r"\bh[67]\s+frame\b",
                    r"\bh[67]-\d{8}\b",
                    r"\bresearch-head-h[67]\b",
                ]
            ),
            re.IGNORECASE,
        ),
    ),
    ("private-branch-codex", re.compile("codex" + "/", re.IGNORECASE)),
    (
        "private-pr-akita",
        re.compile(r"akita#\d+|" + "akita_pull_" + "requests", re.IGNORECASE),
    ),
    (
        "process-words",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:"
            + "|".join(PLAIN_PROCESS_WORDS)
            + r")(?![A-Za-z0-9_])|(?<![A-Za-z0-9_-])(?:"
            + "|".join(LANE_PROCESS_WORDS)
            + r")(?![A-Za-z0-9_-])|"
            + "aerie"
            + "-wt-",
            re.IGNORECASE,
        ),
    ),
]

# Narrow explicit allowlist of (relative_posix_path, rule_name) -> list of
# (exact_literal_fragment, one_line_reason). A line is allowed only when
# stripping the listed literal fragment(s) removes every match of that rule on
# the line.
ALLOWLIST = {
    ("crates/dovetail-keccak/src/tests.rs", "local-path-root"): [
        ('b"dovetail/test/' + 'root/v1"', "Keccak test domain separator."),
    ],
    (
        "scripts/check_publication.py",
        "process-words",
    ): [
        (f'"{word}",', "Exact process-word literal inside the scanner rule table.")
        for word in PLAIN_PROCESS_WORDS + LANE_PROCESS_WORDS
    ],
}


def is_allowed_line(rel_path, rule_name, pattern, line):
    entries = ALLOWLIST.get((rel_path, rule_name))
    if not entries:
        return False
    stripped = line
    matched_entry = False
    for fragment, _reason in entries:
        if fragment in stripped:
            stripped = stripped.replace(fragment, "")
            matched_entry = True
    return matched_entry and pattern.search(stripped) is None


def scan_lines(rel_path, text):
    """Return (violations, allowed_hits) for one decoded text file."""
    violations = []
    allowed_hits = 0
    for line_no, line in enumerate(text.splitlines(), start=1):
        for rule_name, pattern in RULES:
            if pattern.search(line):
                if is_allowed_line(rel_path, rule_name, pattern, line):
                    allowed_hits += 1
                else:
                    violations.append((rel_path, line_no, rule_name, line.strip()))
    return violations, allowed_hits


def tracked_or_tree_files(root=ROOT):
    root = Path(root)
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return sorted(
                root / name
                for name in proc.stdout.decode("utf-8").split("\0")
                if name and (root / name).is_file()
            )
    except OSError:
        pass
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        files.append(path)
    return files


def scan_tree(root=ROOT):
    root = Path(root)
    files = tracked_or_tree_files(root)
    scanned = 0
    skipped_binary = 0
    allowed_hits = 0
    violations = []

    for path in files:
        raw = path.read_bytes()
        if b"\x00" in raw:
            skipped_binary += 1
            continue
        scanned += 1
        rel = path.relative_to(root).as_posix()
        text = raw.decode("utf-8", errors="replace")
        file_violations, file_allowed = scan_lines(rel, text)
        violations.extend(file_violations)
        allowed_hits += file_allowed

    return violations, scanned, skipped_binary, allowed_hits


def main():
    violations, scanned, skipped_binary, allowed_hits = scan_tree(ROOT)

    if violations:
        for rel, line_no, rule_name, snippet in violations:
            print(f"FAIL [{rule_name}] {rel}:{line_no}: {snippet}")
        print(
            f"Publication check FAILED: {len(violations)} disallowed hit(s) "
            f"across {scanned} text files ({skipped_binary} binary skipped, "
            f"{allowed_hits} allowlisted hits)."
        )
        return 1

    print(
        f"Publication check PASSED: 0 disallowed hits across {scanned} text files "
        f"({skipped_binary} binary skipped, {allowed_hits} allowlisted hits)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
