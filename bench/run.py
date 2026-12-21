#!/usr/bin/env python3
"""Measure fresh ML-DSA processes and summarize completed runs offline."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
from statistics import median
import struct
import subprocess
import sys
import tempfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = {"44": (1312, 2420), "65": (1952, 3309), "87": (2592, 4627)}
SIZES = tuple(1 << power for power in range(8, 17))
PRIMARY_RECORDS = 32768
FORMAT = "DOVETAIL-PROOF-V1"
RSS_UNITS = {"darwin": "bytes", "linux": "KiB"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expect(obj, **fields):
    for key, value in fields.items():
        require(type(obj.get(key)) is type(value) and obj[key] == value,
                f"expected {key}={value!r}, got {obj.get(key)!r}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True)


def parse(data):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON field")
        return obj

    obj = json.loads(data, object_pairs_hook=unique)
    require(isinstance(obj, dict), "expected a JSON object")
    encode(obj)  # Reject nonfinite values even in optional diagnostics.
    return obj


def rss_bytes(maxrss):
    # wait4 reports bytes on macOS and KiB on Linux.
    unit = RSS_UNITS.get(sys.platform)
    if not unit or maxrss <= 0:
        return None
    return maxrss * 1024 if unit == "KiB" else maxrss


def wait_for_prover(argv, env):
    # Files cannot fill a pipe while wait4 waits for this specific child.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        start = time.perf_counter_ns()
        with subprocess.Popen(argv, env=env, stdout=stdout, stderr=stderr) as child:
            _, status, usage = os.wait4(child.pid, 0)
            elapsed = time.perf_counter_ns() - start
            # wait4 already reaped the child. Preserve signal exits for Popen.
            child.returncode = os.waitstatus_to_exitcode(status)
        stdout.seek(0)
        stderr.seek(0)
        result = subprocess.CompletedProcess(argv, child.returncode, stdout.read(), stderr.read())
        return result, elapsed, rss_bytes(usage.ru_maxrss)


def invoke(*args, threads=1, startup=False, measure_rss=False):
    argv = list(map(str, args))
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    env.pop("DOVETAIL_CHROME_TRACE", None)
    peak = None
    if measure_rss and sys.platform in RSS_UNITS and hasattr(os, "wait4"):
        result, elapsed, peak = wait_for_prover(argv, env)
    else:
        start = time.perf_counter_ns()
        result = subprocess.run(argv, env=env, capture_output=True)
        elapsed = time.perf_counter_ns() - start
    stderr = result.stderr.decode(errors="replace")
    require(result.returncode == 0, f"{argv} exited {result.returncode}: {stderr}")
    if not startup:
        require(len(result.stdout.splitlines()) == 1, f"{argv}: expected one JSON line")
    receipt = None if startup else parse(result.stdout)
    sample = dict(argv=argv, wall_ns=elapsed, status=result.returncode,
                  stderr=stderr, receipt=receipt)
    if measure_rss:
        sample["peak_rss_bytes"] = peak
    return sample


def check_input(path, receipt, code, n):
    key_bytes, sig_bytes = WIDTHS[code]
    with path.open("rb") as stream:
        magic, version, reserved, size = struct.unpack("<16sHHQ", stream.read(28))
        require(magic == b"DOVETAIL-SIGNED\0" and (version, reserved) == (1, 0),
                "signed input header")
        require(path.stat().st_size == 32 + size + n * sig_bytes, "signed input bytes")
        public = stream.read(size)
        require(stream.read(4) == struct.pack("<I", n), "signature count")
    header = struct.pack("<16sHHB3xI", b"DOVETAIL-PUBLIC\0", 1, 1, int(code), n)
    require(public.startswith(header), "public statement identity")
    keys = set()
    offset = len(header)
    for _ in range(n):
        keys.add(public[offset:offset + key_bytes])
        offset += key_bytes
        offset += 4 + struct.unpack_from("<I", public, offset)[0]
    require(offset == size, "public statement bytes")
    require(len(keys) == n, "duplicate benchmark keys")
    expect(receipt, parameter_set=f"ML-DSA-{code}", records=n, distinct_keys=len(keys),
           signed_input_sha256=digest(path),
           public_statement_sha256=hashlib.sha256(public).hexdigest())
    count = receipt["replacements"]
    require(type(count) is int and count >= 0 and receipt["recipe"], "generator recipe")
    for key, actual in (("signed_input_bytes", path.stat().st_size), ("public_statement_bytes", size)):
        if key in receipt:
            expect(receipt, **{key: actual})
    return dict(receipt=receipt, signed_bytes=path.stat().st_size, public_bytes=size)


def check_native(native, source):
    report = native["receipt"]
    expect(report, parameter_set=source["parameter_set"], records=source["records"],
           verified=True)
    require(type(report["verify_ns"]) is int and report["verify_ns"] > 0, "verify_ns")
    if "signed_input_sha256" in report:
        expect(report, signed_input_sha256=source["signed_input_sha256"])


def check_receipt(report, source, threads):
    name = source["parameter_set"]
    expect(report, parameter_set=name, records=source["records"], format=FORMAT,
           production_admitted=False, rayon_threads=threads)
    notice = report.get("research_notice")
    require(isinstance(notice, str) and notice.startswith(f"Dovetail {name} ")
            and "research implementation" in notice.lower(), f"wrong research notice for {name}")


def check_prove(p, source, threads):
    check_receipt(p, source, threads)
    expect(p, proof_count=1, distinct_keys=source["distinct_keys"],
           timer_id="cold-complete-v1", prove_timer_id="cold-proof-v1",
           input_sha256=source["signed_input_sha256"], public_sha256=source["public_statement_sha256"])
    for key in ("prove_seconds", "cold_complete_seconds", "loading_seconds", "setup_seconds"):
        require(type(p[key]) in (float, int) and math.isfinite(p[key]) and p[key] >= 0, key)
    require(0 < p["prove_seconds"] <= p["cold_complete_seconds"], "proof interval")


def check_bundle(bundle, p, source):
    proof, public = bundle / "proof.bin", bundle / "public.bin"
    require(encode(parse((bundle / "result.json").read_bytes())) == encode(p),
            "result.json differs from stdout")
    require(proof.stat().st_size > 0 and public.stat().st_size == source["public_bytes"],
            "empty proof or wrong public length")
    expect(p, public_sha256=digest(public), proof_sha256=digest(proof), proof_bytes=proof.stat().st_size)


def check_verify(v, p, source):
    check_receipt(v, source, 1)
    expect(v, research_notice=p["research_notice"], proof_bytes=p["proof_bytes"], unchecked=[],
           implemented_checks_passed=True, inner_eof_checked=True, outer_eof_checked=True)
    seconds = v["verify_seconds"]
    require(type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0
            and v.get("setup_timing", "counted") == "counted"
            and "verify_seconds_setup_kept" not in v, "counted verification interval")


def order(plan, repeat):
    profiles = plan["profiles"]
    return reversed(profiles) if repeat % 2 else iter(profiles)


def samples(plan):
    for n in plan["sizes"]:
        for repeat in range(plan["repeats"]):
            for label in order(plan, repeat):
                yield n, repeat, label


def round_trip(cli, threads, signed, source, bundle):
    n = source["receipt"]["records"]
    prove = invoke(*cli, "prove", "--input", signed, "--records", n,
                   "--threads", threads, "--out", bundle, threads=threads, measure_rss=True)
    p = prove["receipt"]
    check_prove(p, source["receipt"], threads)
    check_bundle(bundle, p, source)
    verify = invoke(*cli, "verify", "--proof", bundle / "proof.bin",
                    "--public", bundle / "public.bin", "--records", n,
                    "--threads", 1, "--setup-timing", "counted")
    check_verify(verify["receipt"], p, source["receipt"])
    expect(source["receipt"], signed_input_sha256=digest(signed))
    expect(p, proof_sha256=digest(bundle / "proof.bin"),
           public_sha256=digest(bundle / "public.bin"))
    return prove, verify


def measure(out, plan, raw):
    code = plan["set"]
    commands = {label: (path, "--parameter-set", code)
                for label, path in plan["profiles"].items()}
    startup = {label: invoke(*cli, "--help", startup=True) for label, cli in commands.items()}
    (out / "startup.json").write_text(encode(startup))
    for n in plan["sizes"]:
        signed = out / f"input-{n}.bin"
        generated = invoke(plan["generator"], code, n, signed)["receipt"]
        source = check_input(signed, generated, code, n)
        for repeat in range(plan["repeats"]):
            native = None
            if plan["native"]:
                native = invoke(plan["native"], signed)
                check_native(native, generated)
                expect(generated, signed_input_sha256=digest(signed))
            for label in order(plan, repeat):
                bundle = out / f"{n}-{repeat}-{label}"
                prove, verify = round_trip(commands[label], plan["threads"], signed, source, bundle)
                row = dict(records=n, repeat=repeat, profile=label, source=source,
                           native=native, prove=prove, verify=verify)
                print(encode(row), file=raw, flush=True)


FILES = ("manifest.json", "startup.json", "samples.jsonl")


def seal(out):
    return {name: digest(out / name) for name in FILES}


def probe(*command):
    try:
        return subprocess.check_output(command, cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
                                       env=dict(os.environ, RUSTUP_AUTO_INSTALL="0")).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def cpu_model():
    fallback = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        return probe("sysctl", "-n", "machdep.cpu.brand_string") or fallback
    try:
        with Path("/proc/cpuinfo").open() as info:
            return next((line.partition(":")[2].strip() for line in info
                         if line.startswith("model name")), fallback)
    except OSError:
        return fallback


def source_identity():
    # An archive may be unpacked inside an unrelated Git checkout.
    if (ROOT / ".git").exists():
        revision = probe("git", "rev-parse", "HEAD")
        if revision:
            status = probe("git", "--no-optional-locks", "status", "--porcelain")
            return dict(revision=revision, dirty=None if status is None else bool(status))

    paths = [ROOT / name for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml",
                                      ".cargo/config.toml", "bench/run.py",
                                      "bench/native/build.sh", "bench/native/native.c")]
    for directory, dirs, files in os.walk(ROOT / "crates"):
        dirs[:] = [d for d in dirs if d not in ("target", "__pycache__", "corpus", "artifacts")]
        paths.extend(Path(directory) / f for f in files
                     if f != ".DS_Store" and not f.endswith((".pyc", ".profraw", ".data")))
    sources = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths if p.is_file()}
    return dict(revision=None, dirty=None, source_sha256=hashlib.sha256(encode(sources).encode()).hexdigest())


def run(args):
    profiles = {}
    for item in args.cli:
        label, sep, path = item.partition("=")
        require(sep and re.fullmatch(r"[a-zA-Z0-9_-]+", label) and label not in profiles,
                "use unique --cli NAME=PATH")
        profiles[label] = str(Path(path).resolve())
    smoke = args.suite == "smoke"
    sizes = args.records or dict(smoke=[256], scaling=list(SIZES), sets=[PRIMARY_RECORDS])[args.suite]
    require(len(set(sizes)) == len(sizes) and (not smoke or sizes == [256]), "invalid sizes")
    repeats = args.repeats if args.repeats is not None else (1 if smoke else 5)
    require(repeats > 0 and args.threads > 0, "positive repeats and threads required")
    generator = str(args.generator.resolve())
    native = str(args.native.resolve()) if args.native else None
    paths = [generator, *profiles.values()] + ([native] if native else [])
    for path in paths:
        require(Path(path).is_file() and os.access(path, os.X_OK), f"not executable: {path}")
    binaries = {path: digest(Path(path)) for path in paths}
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text())
    toolchain = ROOT / "rust-toolchain.toml"
    plan = dict(**source_identity(), cargo_lock_sha256=digest(ROOT / "Cargo.lock"),
                rust_toolchain_sha256=digest(toolchain),
                rust_channel=tomllib.loads(toolchain.read_text())["toolchain"]["channel"],
                rustc=probe("rustc", "-Vv"), cargo=probe("cargo", "-V"),
                wait4_maxrss_unit=RSS_UNITS.get(sys.platform) if hasattr(os, "wait4") else None,
                suite=args.suite, set=args.set, sizes=sizes, repeats=repeats,
                threads=args.threads, verifier_threads=1, profiles=profiles,
                sme_workers=os.environ.get("DOVETAIL_SME_WORKERS"),
                generator=generator, native=native, sha256=binaries,
                akita_pin=cargo["workspace"]["dependencies"]["akita-algebra"]["rev"],
                runner_sha256=digest(Path(__file__)), host=platform.node(),
                system=platform.platform(), cpu=cpu_model(), cpus=os.cpu_count(),
                python=platform.python_version(), started_utc=time.strftime("%FT%TZ", time.gmtime()))
    out = args.out.resolve()
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(plan, indent=2))
    with (out / "samples.jsonl").open("x") as raw:
        measure(out, plan, raw)
    require(all(digest(Path(path)) == sha for path, sha in binaries.items()), "binary changed")
    (out / "complete.json").write_text(encode(seal(out)))


def summarize(out):
    require((out / "complete.json").is_file(), "incomplete run")
    require(parse((out / "complete.json").read_bytes()) == seal(out), "run files changed")
    plan = parse((out / "manifest.json").read_bytes())
    groups = {}
    inputs = {}
    peaks = {}
    with (out / "samples.jsonl").open() as raw:
        for line, (n, repeat, label) in zip(raw, samples(plan), strict=True):
            row = parse(line)
            expect(row, records=n, repeat=repeat, profile=label)
            source = inputs.setdefault(n, row["source"])
            require(source == row["source"], "different inputs for the same size")
            expect(source["receipt"], records=n, parameter_set=f"ML-DSA-{plan['set']}")
            prove, verify = row["prove"], row["verify"]
            expect(prove, status=0)
            expect(verify, status=0)
            p, v = prove["receipt"], verify["receipt"]
            check_prove(p, source["receipt"], plan["threads"])
            check_verify(v, p, source["receipt"])
            metrics = dict(prove_wall_seconds=prove["wall_ns"] / 1e9,
                           verify_wall_seconds=verify["wall_ns"] / 1e9,
                           verify_seconds=v["verify_seconds"], proof_bytes=p["proof_bytes"])
            for key in ("prove_seconds", "loading_seconds", "setup_seconds", "cold_complete_seconds"):
                metrics[key] = p[key]
            if plan["native"]:
                native = row["native"]
                expect(native, status=0)
                check_native(native, source["receipt"])
                metrics.update(native_seconds=native["receipt"]["verify_ns"] / 1e9,
                               native_wall_seconds=native["wall_ns"] / 1e9)
            peak = prove.get("peak_rss_bytes")
            if peak is not None:
                require(type(peak) is int and peak > 0, "peak_rss_bytes")
                peaks.setdefault((n, label), []).append(peak)
            groups.setdefault((n, label), []).append(metrics)
    result = []
    baseline = next(iter(plan["profiles"]))
    for (n, label), rows in groups.items():
        med = {k: median(r[k] for r in rows) for k in rows[0]}
        rss = peaks.get((n, label), [])
        sig_bytes = n * WIDTHS[plan["set"]][1]
        g = inputs[n]["receipt"]
        entry = dict(suite=plan["suite"], parameter_set=f"ML-DSA-{plan['set']}",
                     records=n, profile=label, samples=len(rows), threads=plan["threads"],
                     distinct_keys=g["distinct_keys"], replacements=g["replacements"],
                     input_sha256=g["signed_input_sha256"], public_bytes=inputs[n]["public_bytes"],
                     peak_rss_gib=median(rss) / 2**30 if rss else None, rss_samples=len(rss),
                     proof_bytes_per_signature=med["proof_bytes"] / n,
                     **med, signature_bytes=sig_bytes, signatures_over_proof=sig_bytes / med["proof_bytes"])
        if len(plan["profiles"]) > 1:
            base = groups[n, baseline]
            entry.update(baseline=baseline,
                         baseline_over_prove=median(r["prove_seconds"] for r in base) / med["prove_seconds"],
                         baseline_over_verify=median(r["verify_seconds"] for r in base) / med["verify_seconds"])
        if plan["native"]:
            entry.update(native_over_verify=med["native_seconds"] / med["verify_seconds"],
                         native_over_verify_wall=med["native_wall_seconds"] / med["verify_wall_seconds"])
        result.append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="suite", required=True)
    for suite in ("smoke", "scaling", "sets"):
        cmd = commands.add_parser(suite)
        cmd.add_argument("--set", choices=WIDTHS, required=True)
        cmd.add_argument("--cli", action="append", required=True, metavar="NAME=PATH")
        cmd.add_argument("--generator", required=True, type=Path)
        cmd.add_argument("--native", type=Path, required=suite != "smoke")
        cmd.add_argument("--threads", type=int, default=1)
        cmd.add_argument("--records", type=int, choices=SIZES, nargs="+")
        cmd.add_argument("--repeats", type=int)
        cmd.add_argument("--out", required=True, type=Path)
    summary = commands.add_parser("summary")
    summary.add_argument("out", type=Path)
    summary.add_argument("--csv", action="store_true")
    args = parser.parse_args()
    try:
        if args.suite != "summary":
            run(args)
        rows = summarize(args.out)
        if getattr(args, "csv", False):
            writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        else:
            print(json.dumps(rows, indent=2))
    except (OSError, ValueError, KeyError, TypeError, struct.error, subprocess.CalledProcessError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
