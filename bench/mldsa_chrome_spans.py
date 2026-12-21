#!/usr/bin/env python3
"""Partition each prove or verify span into exclusive time on its executing thread.

Consumes the threaded B/E format emitted by the CLI's tracing-chrome layer.
Worker activity is concurrent detail, never added to the root wall total.
One path reports exclusive seconds for each proof. Pass multiple paths (one
independent proof per file) for medians. Stage totals cover only the named
caller intervals below, including their descendants. Concurrent setup,
residue sums and G/V assembly have no separate wall-time attribution. Outside
these intervals, decoding, binding, waits and serialization are among the
unassigned costs. Full stage attribution needs enclosing caller spans around
the joins and intervening work. The prove root excludes CLI dispatch overhead.
Use --verify for single-thread verifier traces. Prover reports include proof
byte counts when recorded. Framing is included in witness_and_commit_g.

Medians use observed samples only. Check sample counts and missing boundaries
before comparing rows. The median of a partition need not sum to the median
root time.
This diagnostic is independent of the production cost-category receipt schema.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

ROOT = "dovetail.prove"


# Only these exact caller spans establish stage boundaries.
STAGES = {
    "witness_and_commit_g": ("dovetail.witness.records", "dovetail.witness",
                             "dovetail.stage1_commit_g"),
    "keccak_and_lift": ("dovetail.stage2_keccak_gkr", "dovetail.stage2_binary_batch",
                        "dovetail.stage3_lift"),
    "module_congruence_and_commit_v": ("dovetail.stage4_module_congruence",
                                       "dovetail.stage4_commit_v"),
    "arithmetic": ("dovetail.stage5_usehint",),
    "sampler": ("dovetail.stage6_sampler",),
    "bit_test": ("dovetail.stage7_bit_test",),
    "akita_opening": ("dovetail.stage8_opening",),
}
VERIFY_STAGES = {
    **STAGES,
    "witness_and_commit_g": ("dovetail.stage1_receive_g",),
    "module_congruence_and_commit_v": ("dovetail.stage4_module_congruence",
                                       "dovetail.stage4_key_pass"),
}


def _proof_bytes(args):
    try:
        counts = {key: int(args[key]) for key in (*STAGES, "framing", "total")}
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid dovetail.proof_bytes counts") from error
    # Framing is already charged to the first stage.
    if sum(counts[key] for key in STAGES) != counts["total"]:
        raise ValueError("proof stage bytes do not sum to total")
    return counts


def summarize(trace, verify=False):
    return _reports(trace, breakdown=verify, verify=verify)


def _reports(trace, breakdown, verify):
    operation = "verify" if verify else "prove"
    root = "dovetail.verify" if verify else ROOT
    stages = VERIFY_STAGES if verify else STAGES
    boundaries = {name for names in stages.values() for name in names}
    events = trace.get("traceEvents") if isinstance(trace, dict) else trace
    if not isinstance(events, list):
        raise ValueError("expected a Chrome event array")
    threads = defaultdict(list)
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("expected an event object")
        phase = event.get("ph")
        if phase in ("B", "E") or (not verify and phase in ("i", "I")
                                   and event.get("name") == "dovetail.proof_bytes"):
            timestamp = event.get("ts")
            if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                    or not math.isfinite(timestamp)):
                raise ValueError("invalid span timestamp")
            threads[(event.get("pid"), event.get("tid"))].append(event)
        elif event.get("name") == root:
            raise ValueError(f"{operation} span requires threaded B/E events")

    reports = []
    for (pid, tid), events in threads.items():
        stack = []
        active = None
        previous = None
        for event in sorted(events, key=lambda event: event["ts"]):
            timestamp = event["ts"]
            if active is not None:
                # Each interval between stack changes is charged exactly once.
                elapsed = timestamp - previous
                active["times"][stack[-1]] += elapsed
                if breakdown:
                    # Charge descendants to the outermost measured interval.
                    owner = next((span for span in stack[active["depth"]:]
                                  if span in boundaries), None)
                    if owner is None:
                        active["outside"][stack[-1]] += elapsed
                    else:
                        active["intervals"][owner] += elapsed
            name = event.get("name")
            if event["ph"] in ("i", "I"):
                if active is not None:
                    active["proof_bytes"] = _proof_bytes(event.get("args"))
            elif event["ph"] == "B":
                if not isinstance(name, str) or not name:
                    raise ValueError("span begin has no name")
                if name == root:
                    if active is not None:
                        raise ValueError(f"nested {operation} spans")
                    active = {"start": timestamp, "times": defaultdict(float)}
                    if breakdown:
                        active.update(depth=len(stack), intervals=defaultdict(float),
                                      outside=defaultdict(float))
                stack.append(name)
            else:
                if not stack or (name is not None and name != stack[-1]):
                    raise ValueError("unbalanced span end")
                ended = stack.pop()
                if ended == root:
                    duration = timestamp - active["start"]
                    total = sum(active["times"].values())
                    if not math.isclose(duration, total, rel_tol=1e-9, abs_tol=1e-6):
                        raise ValueError(f"exclusive spans do not partition {operation}")
                    reports.append({
                        "pid": pid,
                        "tid": tid,
                        "start_microseconds": active["start"],
                        f"{operation}_seconds": duration / 1_000_000,
                        "exclusive_seconds": {
                            name: elapsed / 1_000_000
                            for name, elapsed in sorted(active["times"].items())
                        },
                    })
                    if "proof_bytes" in active:
                        reports[-1]["proof_bytes"] = active["proof_bytes"]
                    if breakdown:
                        intervals = active["intervals"]
                        reports[-1]["stage_seconds"] = {
                            stage: sum(intervals.get(name, 0) for name in names) / 1_000_000
                            for stage, names in stages.items()
                            if any(name in intervals for name in names)
                        }
                        outside = active["outside"]
                        reports[-1]["unassigned_seconds"] = sum(outside.values()) / 1_000_000
                        reports[-1]["outside_stages"] = {
                            key: elapsed / 1_000_000 for key, elapsed in outside.items()
                        }
                        reports[-1]["missing_boundaries"] = sorted(boundaries.difference(intervals))
                    active = None
            previous = timestamp
        if stack:
            raise ValueError("incomplete trace: unclosed spans")
    if not reports:
        raise ValueError(f"no complete {root} span")
    return sorted(reports, key=lambda report: report["start_microseconds"])


def summarize_samples(traces, verify=False):
    operation = "verify" if verify else "prove"
    samples = []
    for index, trace in enumerate(traces, 1):
        reports = _reports(trace, breakdown=True, verify=verify)
        if len(reports) != 1:
            raise ValueError(f"sample {index}: expected exactly one dovetail.{operation} span")
        samples.append(reports[0])
    if not samples:
        raise ValueError("expected at least one trace")

    def medians(field, unit="seconds"):
        values = defaultdict(list)
        for sample in samples:
            for name, value in sample.get(field, {}).items():
                values[name].append(value)
        return {name: {f"median_{unit}": median(data), "samples": len(data)}
                for name, data in values.items()}

    result = {
        "format": "mldsa-chrome-breakdown-v1",
        "samples": len(samples),
        f"median_{operation}_seconds": median(s[f"{operation}_seconds"] for s in samples),
        "stages": medians("stage_seconds"),
        "median_unassigned_seconds": median(s["unassigned_seconds"] for s in samples),
        "missing_boundaries_by_sample": [s["missing_boundaries"] for s in samples],
        "exclusive_spans": medians("exclusive_seconds"),
        "outside_stages": medians("outside_stages"),
    }
    counts = medians("proof_bytes", "bytes")
    if counts:
        result["proof_bytes"] = counts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+")
    parser.add_argument("--verify", action="store_true", help="report dovetail.verify stages")
    args = parser.parse_args()
    try:
        traces = (json.loads(path.read_text()) for path in args.trace)
        if len(args.trace) == 1:
            result = {"format": "mldsa-chrome-self-time-v1",
                      "verifications" if args.verify else "proofs": summarize(next(traces), args.verify)}
        else:
            result = summarize_samples(traces, args.verify)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
