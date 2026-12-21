#!/usr/bin/env -S python3 -I
"""Check tracked Rust files against a shrinking list of size exceptions."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "scripts/rust-file-lines-baseline.txt"
LIMIT = 1000


def parse_baseline(text):
    counts = {}
    for number, row in enumerate(text.splitlines(), 1):
        path, _, size = row.rpartition(" ")
        if not path.endswith(".rs") or not size.isdecimal() or int(size) <= LIMIT:
            raise ValueError(f"{BASELINE}:{number}: expected a .rs path and count above {LIMIT}")
        if path in counts:
            raise ValueError(f"{BASELINE}:{number}: duplicate path {path}")
        counts[path] = int(size)
    if list(counts) != sorted(counts):
        raise ValueError(f"{BASELINE}: sort entries by path")
    return counts


def check_files(root, paths, baseline):
    for path in paths:
        # Count newline bytes like wc -l, including in files with CRLF endings.
        actual = (root / path).read_bytes().count(b"\n")
        if path not in baseline:
            if actual > LIMIT:
                yield f"{path}: file exceeds the {LIMIT}-line limit ({actual} lines)"
        elif actual <= LIMIT:
            yield f"{path}: {actual} lines, remove the entry from {BASELINE}"
        elif actual < baseline[path]:
            yield f"{path}: lower the baseline from {baseline[path]} to {actual} in {BASELINE}"
        elif actual > baseline[path]:
            yield f"{path}: grew from {baseline[path]} to {actual} lines, split the file"
    for path in sorted(baseline.keys() - paths):
        yield f"{path}: no longer tracked, remove the entry from {BASELINE}"


def check_baseline(current, previous):
    for path, count in current.items():
        if path not in previous:
            yield f"{path}: new baseline entries are forbidden"
        elif count > previous[path]:
            yield f"{path}: cannot raise the baseline from {previous[path]} to {count}"


def check_tree(root, base):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    baseline = parse_baseline((root / BASELINE).read_text(encoding="utf-8"))
    paths = git("ls-files", "-z", "--", "*.rs").split(b"\0")
    tracked = {os.fsdecode(p) for p in paths if p}
    yield from check_files(root, sorted(tracked), baseline)
    # The commit introducing the baseline has no earlier counts to compare.
    if git("ls-tree", "--name-only", base, "--", BASELINE):
        previous = parse_baseline(git("show", f"{base}:{BASELINE}").decode())
        yield from check_baseline(baseline, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD", help="commit to compare baseline against")
    args = parser.parse_args()
    try:
        errors = list(check_tree(ROOT, args.base))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Rust file size check failed: {error}")
    if errors:
        sys.exit("\n".join(errors))
    print(f"Rust files match the {LIMIT}-line limit and {BASELINE}.")


if __name__ == "__main__":
    main()
