"""The workspace gate reports docs-only changes and fails closed for code changes."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import textwrap
import tomllib
import unittest


REPO = Path(__file__).resolve().parents[2]
WORKFLOW = (REPO / ".github/workflows/rust.yml").read_text()
CHECKS = (
    "fmt",
    "taplo",
    "typos",
    "machete",
    "clippy",
    "doc",
    "serial-build",
    "test-build",
    "test",
    "test-heavy",
    "test-direct",
    "test-mldsa-components",
    "serial-refusals-build",
    "serial-refusals",
    "test-mldsa-lane",
    "keccak-simd",
    "aarch64",
    "macos",
)


def job(name, workflow=WORKFLOW):
    return re.split(r"\n  (?=\S)", workflow.split(f"\n  {name}:\n", 1)[1], maxsplit=1)[0]


def run_body(section):
    return textwrap.dedent(section.split("        run: |\n", 1)[1])


class RustWorkflowTests(unittest.TestCase):
    def test_merge_group_triggers_and_required_check_names(self):
        security = (REPO / ".github/workflows/security.yml").read_text()
        for filename, workflow in (("rust.yml", WORKFLOW), ("security.yml", security)):
            with self.subTest(workflow=filename):
                self.assertRegex(workflow, r"(?m)^on:\n(?:  .*\n)*  merge_group:\n    types: \[checks_requested\]$")
        self.assertIn("    name: Test workspace", job("test-workspace").splitlines())
        self.assertIn("    name: Cargo deny", job("cargo-deny", security).splitlines())
        self.assertIn("    name: Cargo audit", job("cargo-audit", security).splitlines())

    def test_every_check_depends_on_path_detection_and_the_gate_waits_for_it(self):
        gate = job("test-workspace")
        needs = re.search(r"needs: \[(.*?)\]", gate).group(1).split(", ")
        self.assertEqual(set(needs), {"changes", *CHECKS})
        for name in CHECKS:
            section = job("keccak-simd-tests" if name == "keccak-simd" else name)
            self.assertRegex(section, r"needs: (changes|\[changes(, [\w-]+)*\])\n")
            self.assertIn("if: needs.changes.outputs.required == 'true'", section)
            self.assertIn(f"needs.{name}.result", gate)
        self.assertIn("if: always()", gate)
        self.assertNotIn("event_name", gate)

    def test_only_pushes_filter_docs_before_cancelling_the_previous_run(self):
        push, rest = WORKFLOW.split("  pull_request:", 1)
        self.assertIn('    paths-ignore: ["*.md", "specs/**/*.md"]', push)
        self.assertNotIn("paths-ignore:", rest)
        self.assertIn("group: ${{ github.workflow }}-${{ github.event_name }}-${{ github.ref }}", rest)
        self.assertIn("cancel-in-progress: ${{ github.event_name == 'pull_request' || github.event_name == 'push' }}", rest)

    def test_docs_only_and_source_paths(self):
        shell = run_body(job("changes"))
        fake_git = '''\
            git() {
              printf '%s\\n' "$*" >> "$GIT_CALLS"
              if [ "$1" = cat-file ]; then
                test "$BASE_VALID" = true
              else
                test "$DIFF_VALID" = true || return 1
                printf '%s' "$CHANGED_PATHS"
              fi
            }
            '''
        cases = [
            ("README.md\nspecs/mldsa-cli.md\nspecs/notes/plan.md\n", "base", "true", "true", False),
            ("README.md\ncrates/dovetail-cli/src/main.rs\n", "base", "true", "true", True),
            ("docs/README.md\n", "base", "true", "true", True),
            ("Cargo.lock\n", "base", "true", "true", True),
            ("specs/scripts/mldsa_msis_audit.py\n", "base", "true", "true", True),
            ("specs/evidence.json\n", "base", "true", "true", True),
            (".github/workflows/rust.yml\n", "base", "true", "true", True),
            ("README.md\n", "", "true", "true", True),
            ("README.md\n", "base", "false", "true", True),
            ("README.md\n", "base", "true", "false", True),
        ]
        full_run_cases = [
            ("Cargo.lock\n", "", "true", "true", True),
            ("Cargo.lock\n", "base", "true", "true", True),
            ("README.md\nspecs/mldsa-cli.md\n", "base", "true", "true", True),
        ]
        events = ("push", "merge_group", "schedule", "workflow_dispatch")
        for event in ("pull_request", *events):
            event_cases = cases if event == "pull_request" else full_run_cases
            for paths, baseline, valid, diff_valid, required in event_cases:
                with self.subTest(event=event, paths=paths, valid=valid, baseline=baseline):
                    with tempfile.TemporaryDirectory() as directory:
                        output = Path(directory) / "outputs"
                        calls = Path(directory) / "calls"
                        env = dict(os.environ, EVENT_NAME=event, BASE_SHA=baseline, HEAD_SHA="head",
                                   BASE_VALID=valid, DIFF_VALID=diff_valid, CHANGED_PATHS=paths,
                                   GIT_CALLS=str(calls), GITHUB_OUTPUT=str(output), RUNNER_TEMP=directory)
                        result = subprocess.run(["bash", "-c", textwrap.dedent(fake_git) + shell],
                                                env=env, capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(output.read_text().strip(),
                                         f"required={str(required).lower()}")
                        if event != "pull_request":
                            self.assertFalse(calls.exists())
                        elif baseline and valid == "true":
                            self.assertIn("base...head", calls.read_text())

    def test_gate_rejects_failed_detection_and_skipped_or_failed_code_checks(self):
        shell = run_body(job("test-workspace"))
        cases = [
            ("success", "false", "skipped", 0),
            ("success", "true", "success", 0),
            ("success", "true", "skipped", 1),
            ("failure", "false", "skipped", 1),
            ("success", "", "success", 1),
        ]
        for name in CHECKS:
            for value in ("failure", "cancelled"):
                cases.extend(("success", required, {name: value}, 1)
                             for required in ("true", "false"))
        cases.extend(("success", "true", {name: "skipped"}, 1) for name in CHECKS)
        for changes, required, results, expected in cases:
            statuses = dict.fromkeys(CHECKS, results if isinstance(results, str) else "success")
            if isinstance(results, dict):
                statuses.update(results)
            rendered = re.sub(r"\$\{\{ needs\.([\w-]+)\.result \}\}",
                              lambda match: statuses[match.group(1)], shell)
            env = dict(os.environ, CHANGES=changes, REQUIRED=required)
            with self.subTest(changes=changes, required=required, results=results):
                result = subprocess.run(["bash", "-c", rendered], env=env,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_keccak_gate_requires_every_matrix_lane(self):
        gate = job("keccak-simd")
        needs = re.search(r"needs: \[(.*?)\]", gate).group(1).split(", ")
        self.assertEqual(set(needs), {"changes", "keccak-simd-tests"})
        self.assertIn("if: always()", gate)
        self.assertIn("CHANGES: ${{ needs.changes.result }}", gate)
        self.assertIn("REQUIRED: ${{ needs.changes.outputs.required }}", gate)
        self.assertIn("LANES: ${{ needs.keccak-simd-tests.result }}", gate)
        shell = run_body(gate)
        cases = [
            ("success", "true", "success", 0),
            ("success", "true", "skipped", 1),
            ("success", "false", "skipped", 0),
            ("success", "false", "success", 1),
            ("success", "", "success", 1),
            ("failure", "false", "skipped", 1),
            ("cancelled", "false", "skipped", 1),
        ]
        cases.extend(("success", required, lanes, 1)
                     for required in ("true", "false")
                     for lanes in ("failure", "cancelled"))
        for changes, required, lanes, expected in cases:
            env = dict(os.environ, CHANGES=changes, REQUIRED=required, LANES=lanes)
            with self.subTest(changes=changes, required=required, lanes=lanes):
                result = subprocess.run(["bash", "-c", shell], env=env,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_default_suites_cover_workspace_once_and_restore_shared_features(self):
        members = tomllib.loads((REPO / "Cargo.toml").read_text())["workspace"]["members"]
        manifests = [tomllib.loads((REPO / path / "Cargo.toml").read_text()) for path in members]
        features = {m["package"]["name"]: m.get("features", {}) for m in manifests}
        build = job("test-build")
        direct = job("test-direct")
        self.assertIn("cargo nextest archive --manifest-path Cargo.toml --locked --lib --bins --tests", build)
        self.assertIn("--locked --lib --bins --tests ${{ matrix.packages }}", direct)
        self.assertIn("--profile ci --cargo-profile ci --no-tests=fail", direct)
        self.assertIn("needs: changes", direct)
        self.assertIn("fail-fast: false", direct)
        groups = dict(re.findall(r"- group: ([\w-]+)\n +packages: (.*(?:\n {14}.*)*)", direct))
        self.assertEqual(groups.pop("no-default-features"), "--workspace --no-default-features")
        groups["aggregate"] = build.split("cargo nextest archive", 1)[1].split("--cargo-profile ci", 1)[0]
        expected = {
            "aggregate": {
                "dovetail/parallel", "dovetail/test-hooks", "dovetail-keccak-gkr/test-hooks", "akita-pcs/transcript-keccak",
            },
            "remaining": {
                "dovetail-bit-test/parallel", "dovetail-types/parallel-verifier",
                "dovetail-verifier/parallel-verifier", "dovetail-prover/parallel",
                "dovetail-tables/parallel", "dovetail-proof-prover/parallel", "dovetail-proof-prover/test-hooks",
                "dovetail-proof/test-hooks", "dovetail-tables/test-hooks",
                "dovetail-hash/prover", "dovetail-hash/parallel-verifier", "dovetail-hash/test-hooks",
            },
        }
        self.assertEqual(groups.keys(), expected.keys())
        covered = []
        for group, selection in groups.items():
            args = selection.split()
            packages = [args[i + 1] for i, token in enumerate(args) if token == "-p"]
            excluded = {args[i + 1] for i, token in enumerate(args) if token == "--exclude"}
            if group == "remaining":
                self.assertIn("--workspace", args)
                self.assertFalse(packages)
                self.assertLessEqual(excluded, features.keys())
                self.assertCountEqual(excluded, ["dovetail", "dovetail-cli"])
                covered.extend(features.keys() - excluded)
            else:
                self.assertNotIn("--workspace", args)
                self.assertFalse(excluded)
                self.assertCountEqual(packages, ["dovetail", "dovetail-cli"])
                covered.extend(packages)
            enabled = {feature for i, token in enumerate(args) if token == "--features"
                       for feature in args[i + 1].split(",")}
            self.assertEqual(enabled, expected[group])
            for item in enabled:
                package, feature = item.split("/")
                if package == "dovetail" or package.startswith("dovetail-"):
                    self.assertIn(feature, features[package])
        self.assertCountEqual(covered, list(features))
        for name in ("test", "test-heavy"):
            self.assertIn("needs: [changes, test-build]", job(name))
            self.assertIn('name: tests-aggregate', job(name))
            self.assertIn('--extract-to "$GITHUB_WORKSPACE" --extract-overwrite', job(name))
            self.assertIn("--no-tests=fail", job(name))

    def test_serial_job_runs_isolated_proof_and_verifier_tests_once(self):
        direct = job("test-direct")
        serial = job("serial-build")
        proof_name = "Test proof utilities without prover features"
        hooks_name = "Run verifier tests that need cross-crate test hooks"
        for name in (proof_name, hooks_name):
            self.assertNotIn(name, direct)
            self.assertEqual(serial.count(name), 1)
        proof = serial.split(proof_name, 1)[1].split("      - name:", 1)[0]
        self.assertNotIn("if:", proof)
        self.assertIn("        run: cargo test --profile ci --locked --no-default-features -p dovetail-proof",
                      proof.splitlines())
        verifier = serial.split(hooks_name, 1)[1].split("      - name:", 1)[0]
        self.assertNotIn("if:", verifier)
        command = "cargo test --profile ci --locked --no-default-features --lib"
        self.assertEqual(run_body(verifier).strip().splitlines(), [
            f"{command} -p dovetail-hash -p dovetail-proof --features test-hooks",
            f"{command} -p dovetail --features test-hooks",
        ])

    def test_cli_enables_engine_features(self):
        features = {
            package: tomllib.loads((REPO / "crates" / package / "Cargo.toml").read_text())["features"]
            for package in ("dovetail-tables", "dovetail", "dovetail-cli")
        }
        for package in features:
            self.assertIn("prover", features[package]["parallel"])
        self.assertIn("parallel", features["dovetail-cli"]["default"])
        self.assertIn("dep:dovetail-proof-prover", features["dovetail"]["prover"])
        self.assertIn("dovetail-proof-prover?/parallel-cpu", features["dovetail"]["parallel-verifier"])
        self.assertIn("dovetail-proof-prover?/parallel", features["dovetail"]["parallel"])
        for feature in ("trace", "test-hooks"):
            self.assertIn(f"dovetail-proof-prover?/{feature}", features["dovetail"][feature])
        self.assertIn("parallel-verifier", features["dovetail"]["parallel"])
        self.assertIn("trace", features["dovetail"])
        cli = features["dovetail-cli"]
        self.assertIn("dovetail-verifier/trace", cli["trace"])
        self.assertIn("dovetail-prover?/trace", cli["trace"])
        self.assertIn("dep:dovetail-prover", cli["prover"])
        self.assertIn("parallel-verifier", cli["parallel"])
        self.assertIn("dovetail-prover?/parallel", cli["parallel"])
        for package in ("dovetail-cli", "dovetail"):
            self.assertIn("dovetail-verifier/parallel-verifier", features[package]["parallel-verifier"])
        dependencies = tomllib.loads((REPO / "crates/dovetail-cli/Cargo.toml").read_text())["dependencies"]
        self.assertNotIn("dovetail", dependencies)
        self.assertTrue(dependencies["dovetail-prover"]["optional"])
        for package in ("dovetail-verifier", "dovetail-types"):
            self.assertFalse(dependencies[package].get("optional", False))

    def check_junit_selection(self, shell, env, names):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "target/nextest/ci/junit.xml"
            report.parent.mkdir(parents=True)
            rows = [f'<testcase name="{name}"/>' for name in names]
            cases = [rows]
            for i, name in enumerate(names):
                rest = rows[:i] + rows[i + 1:]
                cases.extend([rest, rest + [f'<testcase name="{name}"><skipped/></testcase>'], rows + [rows[i]]])
            for results in cases:
                with self.subTest(env=env, results=results):
                    report.write_text(f"<testsuite>{''.join(results)}</testsuite>")
                    result = subprocess.run(["bash", "-c", shell], env=dict(os.environ, **env),
                                            cwd=directory, capture_output=True)
                    self.assertEqual(result.returncode, int(results != rows), result.stderr)

    def test_aggregate_partitions_all_sets_after_exclusions(self):
        aggregate = job("test")
        matrix = aggregate.split("      matrix:\n", 1)[1].split("    env:", 1)[0]
        self.assertEqual(matrix.split(), "engine: [44, 65, 87] part: [slow, remaining]".split())
        self.assertIn("ENGINE: ${{ matrix.engine }}", aggregate)
        self.assertIn("PART: ${{ matrix.part }}", aggregate)
        self.assertIn("name: ci-test-timing-mldsa-aggregate-${{ strategy.job-index }}", aggregate)
        self.assertNotIn("--partition", aggregate)
        slow = " ".join(re.search(r"SLOW_TESTS: >-((?:\n        .+)+)", aggregate).group(1).split())
        step = aggregate.split("cargo nextest (workspace, default features)", 1)[1].split("      - name:", 1)[0]
        shell = run_body(step).split("status=$?", 1)[0]
        capture = 'cargo() { [[ ${@: -2:1} == -E ]] && printf "%s" "${@: -1}"; }\n'
        check = run_body(aggregate.split("Require each aggregate selection exactly once", 1)[1]
                         .split("      - name:", 1)[0])
        for tag in ("44", "65", "87"):
            prefix = f"protocol::tests::mldsa{tag}::"
            slow_names = [
                prefix + "round_trips::protocol_refusal_suite_with_honest_controls",
                prefix + "linear_weights::protocol_linear_weights_refusal_and_mutation_table",
            ]
            remaining = [
                prefix + "stage_checks::protocol_body_length_bounds_refused_through_verify",
                prefix + ("single_block::verifier_fused_dot_pass_matches_key_sums" if tag == "44" else
                          "two_blocks::protocol_second_squeeze_block_sampler_faults_refused"),
            ]
            slow_filter = slow.replace("${{ matrix.engine }}", tag)
            self.assertCountEqual(slow_filter.split(" | "), [f"test(={name})" for name in slow_names])
            group = "not test(/^protocol::tests::mldsa(65|87)::/)" if tag == "44" else f"test(/^{prefix}/)"
            for part, negate in (("slow", ""), ("remaining", "not ")):
                env = dict(ENGINE=tag, PART=part, SLOW_TESTS=slow_filter)
                with tempfile.TemporaryDirectory() as directory:
                    result = subprocess.run(
                        ["bash", "-c", capture + shell], capture_output=True, text=True, check=True,
                        env=dict(os.environ, **env, HEAVY_TESTS="heavy", COMPONENT_TESTS="component",
                                 RUNNER_TEMP=directory),
                    )
                self.assertEqual(result.stdout, f"({group} & {negate}({slow_filter})) & not (heavy | component)")
                self.check_junit_selection(check, env, slow_names if part == "slow" else remaining)

    def test_refusal_filters_select_active_rust_tests(self):
        root = REPO / "crates/dovetail/src/protocol"
        modules = (root / "tests.rs").read_text()
        for tag, extra in ((44, "single_block"), (65, "two_blocks"), (87, "two_blocks")):
            self.assertIn(f"protocol_suite!(mldsa{tag}, MlDsa{tag}, {extra})", modules)
        rounds = root / "tests/round_trips.rs"
        source = rounds.read_text()
        active = re.findall(r"(?m)^\s*#\[test\]\s+fn (protocol_refusal_suite\w*_at_\d+)\(", source)
        self.assertEqual(len(active), 3)
        self.assertIn("run_refusal_suite(256)", source)
        self.assertRegex(WORKFLOW, r"(?m)^  schedule:\n    - cron: ")
        heavy = job("test-heavy")
        self.assertIn("size: [1024, 4096]", heavy)
        self.assertIn("engine: ${{ fromJSON(github.event_name == 'pull_request' && '[44]' || '[44,65,87]') }}",
                      heavy)
        self.assertIn("FILTER: ${{ format(matrix.filter, matrix.engine) }}", heavy)
        self.assertIn('-E "package(=dovetail) & ($FILTER)"', heavy)
        self.assertIn("if: github.event_name != 'pull_request'", heavy)
        excluded = job("test").split("HEAVY_TESTS: >-", 1)[1].split("    steps:", 1)[0]
        template = " ".join(excluded.split())
        prefix = "protocol::tests::mldsa${{ matrix.engine }}::round_trips::"
        self.assertCountEqual(template.split(" | "), [
            f"test(={prefix}{name})" for name in active
        ])
        self.assertIn("timeout-minutes: 25", job("test"))
        components = job("test-mldsa-components")
        self.assertIn("github.event_name == 'pull_request' && 25 || 45", components)
        for name in ("serial-refusals-build", "serial-refusals"):
            self.assertIn("github.event_name == 'pull_request' && 25 || 45", job(name))
        small = re.findall(r'"\$prefix::([\w:]+)"', job("serial-refusals"))
        small.extend([
            "single_block::verifier_fused_dot_pass_matches_key_sums",
            "two_blocks::protocol_second_squeeze_block_sampler_faults_refused",
            "stage_checks::protocol_body_length_bounds_refused_through_verify",
            "linear_weights::protocol_linear_weights_refusal_and_mutation_table",
        ])
        for path in small:
            module, name = path.split("::")
            file = root / f"tests/{module}.rs"
            self.assertRegex(file.read_text(), rf"(?m)^\s*#\[test\]\s+(?:#\[allow\([^]]*\)\]\s+)?fn {name}\(\)")

    def test_serial_build_publishes_only_one_matching_libtest(self):
        build = job("serial-refusals-build")
        self.assertIn("needs: changes", build)
        self.assertIn("actions/upload-artifact@", build)
        self.assertIn("name: serial-libtest\n          path: ${{ runner.temp }}/serial-libtest", build)
        self.assertIn("if-no-files-found: error", build)
        shell = run_body(build.split("      - uses: actions/upload-artifact@", 1)[0])
        fake_cargo = """
        cargo() {
          echo "$*" >> "$RUNNER_TEMP/calls"
          echo "$MESSAGES"
          return "$STATUS"
        }
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "test executable"
            binary.write_bytes(b"libtest")
            artifact = root / "serial-libtest"
            row = dict(reason="compiler-artifact", executable=str(binary), profile={"test": True},
                       target={"name": "dovetail", "kind": ["lib"]})
            noise = [dict(row, executable=None), dict(row, profile={"test": False}),
                     dict(row, target={"name": "dovetail", "kind": ["bin"]}),
                     dict(row, target={"name": "other", "kind": ["lib"]})]
            for count, status in ((0, 0), (2, 0), (1, 1), (1, 0)):
                with self.subTest(count=count, status=status):
                    messages = "\n".join(map(json.dumps, noise + [row] * count))
                    env = dict(os.environ, RUNNER_TEMP=directory, MESSAGES=messages, STATUS=str(status))
                    result = subprocess.run(["bash", "-c", fake_cargo + shell], env=env,
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode == 0, count == 1 and not status, result.stderr)
                    if result.returncode:
                        self.assertFalse(artifact.exists())
                    else:
                        self.assertEqual(artifact.read_bytes(), binary.read_bytes())
            self.assertEqual((root / "calls").read_text().splitlines(), [
                "test --locked --profile ci -p dovetail --lib --no-default-features "
                "--features prover,test-hooks --no-run --message-format=json-render-diagnostics"
            ] * 4)

    def test_serial_refusals_require_each_engine_and_setup(self):
        components = job("test-mldsa-components")
        self.assertIn("needs: changes", components)
        self.assertCountEqual(re.findall(r"- lane: (.*)", components), ["hash", "wide"])
        step = job("serial-refusals")
        self.assertIn("needs: [changes, serial-refusals-build]", step)
        self.assertIn("name: Test ML-DSA components (refusals-${{ matrix.engine }})", step)
        self.assertIn("fail-fast: false", step)
        self.assertIn("engine: [44, 65, 87]", step)
        self.assertIn("actions/checkout@", step)
        self.assertIn("actions/download-artifact@", step)
        self.assertIn("name: serial-libtest\n          path: ${{ runner.temp }}\n", step)
        self.assertNotIn("cargo test", step)
        self.assertIn("working-directory: crates/dovetail", step)
        stack = tomllib.loads((REPO / ".cargo/config.toml").read_text())["env"]["RUST_MIN_STACK"]
        self.assertIn(f'RUST_MIN_STACK: "{stack}"', step)
        self.assertIn('test "${#tests[@]}" -eq 7', step)
        self.assertIn("ENGINE: ${{ matrix.engine }}", step)
        suffixes = [
            "format_and_binding::protocol_honest_round_trip_and_cross_format_refusals",
            "format_and_binding::protocol_statement_binding_refusals",
            "round_trips::kept_setup_forced_root_refusals",
            "round_trips::relabelled_session_is_refused_with_fresh_and_kept_setup",
            "round_trips::protocol_refusal_suite_with_honest_controls",
            "round_trips::protocol_refusal_suite_with_kept_setup",
            "round_trips::a_proof_false_only_at_the_opening_is_refused_there_on_every_setup_path",
        ]
        for tag in ("44", "65", "87"):
            names = [f"protocol::tests::mldsa{tag}::{suffix}" for suffix in suffixes]
            self.check_serial_selection(run_body(step), names, tag)

    def test_serial_cli_pins_are_hook_free_and_run_once(self):
        components = job("test-mldsa-components")
        self.assertEqual(WORKFLOW.count("Check serial CLI proof pins"), 1)
        step = components.split("Check serial CLI proof pins", 1)[1].split("      - name:", 1)[0]
        self.assertIn("if: matrix.lane == 'wide'", step)
        names = [f"mldsa{tag}::commands::prove::proof_vectors::distinct_keys_256" for tag in (44, 65, 87)]
        self.check_serial_selection(run_body(step), names, "")

    def check_serial_selection(self, shell, names, engine):
        # A successful libtest process can still omit any or all requested rows.
        fake_test = """
          echo "$*" >> "$RUNNER_TEMP/calls"
          for name in "$@"; do
            if [[ $name == *::* && $name != "$MISSING" && $MISSING != all ]]; then
              echo "test $name ... ok"
              if [[ $MISSING == duplicate ]]; then echo "test $name ... ok"; fi
            fi
          done
          if [[ $MISSING == failed ]]; then exit 1; fi
        """
        expected = f"--exact {' '.join(names)} --test-threads=1 --color never"
        with tempfile.TemporaryDirectory() as directory:
            calls = Path(directory) / "calls"
            if engine:
                binary = Path(directory) / "serial-libtest"
                binary.write_text("#!/bin/bash\n" + fake_test)
            else:
                shell = "cargo() {\n" + fake_test + "}\n" + shell
                expected = ("test --locked --profile ci -p dovetail-cli --lib --no-default-features "
                            "--features prover -- " + expected)
            for missing in ("", "all", *names, "duplicate", "failed"):
                with self.subTest(engine=engine, missing=missing):
                    calls.write_text("")
                    env = dict(os.environ, RUNNER_TEMP=directory, ENGINE=engine, MISSING=missing)
                    result = subprocess.run(["bash", "-c", shell], env=env,
                                            cwd=REPO / "crates/dovetail" if engine else REPO,
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, int(bool(missing)), result.stderr)
                    self.assertEqual(calls.read_text().splitlines(), [expected])

    def test_catalog_inputs_and_both_required_suites(self):
        workflow = (REPO / ".github/workflows/catalog-drift.yml").read_text()
        detect = run_body(job("changes", workflow))
        verify = run_body(job("mldsa-commitment", workflow))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "outputs"
            env = dict(os.environ, RUNNER_TEMP=directory, GITHUB_OUTPUT=str(output),
                       EVENT_NAME="pull_request", BASE_SHA="base", HEAD_SHA="head")
            for crate in ("dovetail", "dovetail-cli", "dovetail-commitment", "dovetail-catalog"):
                output.write_text("")
                shell = 'git() { echo "crates/$CRATE/src/lib.rs"; }\n' + detect
                subprocess.run(["bash", "-c", shell], env=dict(env, CRATE=crate), check=True)
                self.assertEqual(output.read_text(), "mldsa_required=true\n")
            names = [f"mldsa::mldsa{tag}::protocol::root_bounds::protocol_dovetail_root_bounds"
                     for tag in (44, 65, 87)]
            names += [f"mldsa{tag}::catalog::tests::{test}" for tag in (44, 65, 87)
                      for test in ("regenerate_installed_catalogs", "installed_geometry_matches_selected_roster")]
            for missing in ("", *names):
                lines = [f"test {n} ... ok" for n in names if n != missing]
                shell = """
                cargo() {
                  case "$*" in
                    *"-p dovetail-commitment --lib -- --color never --include-ignored protocol::manifest_tests protocol::root_bounds")
                      echo "$RESULTS" | grep '^test mldsa::' ;;
                    *"-p dovetail-catalog --bin generate_catalog -- --color never --include-ignored")
                      echo "$RESULTS" | grep '^test mldsa[0-9]' ;;
                    *) return 1 ;;
                  esac
                }
                """ + verify
                result = subprocess.run(["bash", "-c", shell], capture_output=True,
                                        env=dict(env, RESULTS="\n".join(lines)))
                self.assertEqual(result.returncode, int(bool(missing)), result.stderr)

    def test_heavy_filter_requires_every_result_once(self):
        section = job("test-heavy")
        shell = run_body(section.split("Require every selected refusal suite", 1)[1])
        matrix = section.split("        include:", 1)[1].split("    env:", 1)[0]
        rows = re.findall(r"- size: (\d+)\n +filter: (?:>-\s+)?(test\(.*(?:\n +\| test\(.*)*)", matrix)
        self.assertCountEqual([size for size, _ in rows], ["1024", "4096"])
        excluded = job("test").split("HEAVY_TESTS: >-", 1)[1].split("    steps:", 1)[0]
        for tag in ("44", "65", "87"):
            expected = " ".join(excluded.replace("${{ matrix.engine }}", tag).split()).split(" | ")
            for size, template in rows:
                selection = " ".join(template.format(tag).split())
                suites = [test for test in expected if test.endswith(f"_{size})")]
                self.assertCountEqual(selection.split(" | "), suites)
                self.assertEqual(len(suites), 2 if size == "1024" else 1)
                names = [test.removeprefix("test(=").removesuffix(")") for test in suites]
                self.check_junit_selection(shell, {"FILTER": selection}, names)

    def test_library_cli_and_binary_names(self):
        for package in ("dovetail", "dovetail-cli"):
            root = REPO / "crates" / package
            manifest = tomllib.loads((root / "Cargo.toml").read_text())
            self.assertEqual(manifest["package"]["name"], package)
            self.assertTrue((root / "src/lib.rs").is_file())
            if package == "dovetail-cli":
                binaries = {item["name"]: item["path"] for item in manifest["bin"]}
                self.assertEqual(binaries["dovetail"], "src/main.rs")
                self.assertIn('env!("CARGO_BIN_EXE_dovetail")', (root / "tests/wide_usage.rs").read_text())

    def test_wide_sets_use_real_proofs_and_cli(self):
        section = job("test-mldsa-components")
        self.assertEqual(section.count("- lane: wide"), 1)
        self.assertIn("-p dovetail -p dovetail-cli --features dovetail/parallel --test wide_protocol --test wide_usage", section)
        self.assertIn("cargo test --locked --profile ci -p dovetail-cli --lib --", section)
        for binary in ("wide_protocol", "wide_usage"):
            self.assertIn(f"binary(={binary})", job("test"))
        for crate, target, support, test in (
            ("dovetail", "wide_protocol", "wide", "real_signatures_round_trip"),
            ("dovetail-cli", "wide_usage", "dispatch", "prove_rejects_foreign_signed_frame_before_key_file"),
        ):
            root = REPO / f"crates/{crate}/tests"
            entry = (root / f"{target}.rs").read_text()
            for tag in (65, 87):
                self.assertIn(f"mldsa{tag}", entry)
            source = (root / f"support/{support}.rs").read_text()
            self.assertRegex(source, rf"#\[test\]\s+fn {test}\(\)")
            self.assertIn(f"::{test} ... ok", section)
        aggregate = REPO / "crates/dovetail"
        self.assertIn("const RECORDS: u32 = 256;", (aggregate / "tests/support/wide.rs").read_text())
        self.assertIn("mldsa${set}::commands::prove::proof_vectors::distinct_keys_256", section)
        # Exclude only the binaries and CLI pins run by the component job.
        filters = job("test").split("COMPONENT_TESTS: >-", 1)[1].split("HEAVY_TESTS:", 1)[0]
        self.assertEqual(filters.count("test(::commands::prove::proof_vectors::distinct_keys_256)"), 1)
        self.assertCountEqual(" ".join(filters.split()).split(" | "), [
            "binary(=wide_protocol)", "binary(=wide_usage)",
            "test(::commands::prove::proof_vectors::distinct_keys_256)",
        ])

    def test_wide_results_cannot_mask_another_set(self):
        section = job("test-mldsa-components").split("Test wide public proofs", 1)[1]
        shell = run_body(section.split("      - name:", 1)[0])
        # Simulate successful Cargo runs with one test filtered out.
        fake_cargo = """
        report() {
          if [[ "$1" != "$MISSING" ]]; then echo "test $1 ... ok"; fi
          if [[ "$1" == "$DUPLICATE" ]]; then echo "test $1 ... ok"; fi
        }
        cargo() {
          case "$*" in
            *"--test wide_protocol"*)
              for tag in 65 87; do
                report "mldsa${tag}::protocol::real_signatures_round_trip"
                report "mldsa${tag}::dispatch::prove_rejects_foreign_signed_frame_before_key_file"
              done ;;
            *proof_vectors*)
              for tag in 44 65 87; do
                report "mldsa${tag}::commands::prove::proof_vectors::distinct_keys_256"
              done ;;
            *) return 1 ;;
          esac
        }
        """
        expected = [f"mldsa{tag}::commands::prove::proof_vectors::distinct_keys_256" for tag in (44, 65, 87)]
        for tag in (65, 87):
            expected.extend([
                f"mldsa{tag}::protocol::real_signatures_round_trip",
                f"mldsa{tag}::dispatch::prove_rejects_foreign_signed_frame_before_key_file",
            ])
        with tempfile.TemporaryDirectory() as directory:
            cases = [("", "")] + [(name, "") for name in expected] + [("", name) for name in expected]
            for missing, duplicate in cases:
                with self.subTest(missing=missing, duplicate=duplicate):
                    env = dict(os.environ, RUNNER_TEMP=directory, MISSING=missing, DUPLICATE=duplicate)
                    result = subprocess.run(["bash", "-c", fake_cargo + shell], env=env,
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, int(bool(missing or duplicate)), result.stderr)

    def test_isolated_verifier_requires_a_passing_unit_test(self):
        section = job("serial-build").split("Test dovetail-verifier in isolation", 1)[1]
        shell = run_body(section.split("      - name:", 1)[0])
        fake_cargo = """
        cargo() {
          echo "$*" >> "$RUNNER_TEMP/calls"
          echo "$RESULTS"
          return "$STATUS"
        }
        """
        passed = "test tests::retained_profile_is_bound_to_its_installed_count ... ok"
        for output, status in [(passed, 0), ("running 0 tests", 0), (passed, 101)]:
            with self.subTest(output=output, status=status), tempfile.TemporaryDirectory() as directory:
                env = dict(os.environ, RUNNER_TEMP=directory, RESULTS=output, STATUS=str(status))
                result = subprocess.run(["bash", "-c", fake_cargo + shell], env=env,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, output == passed and status == 0, result.stderr)
                self.assertEqual((Path(directory) / "calls").read_text().splitlines(),
                                 ["test --locked --profile ci -p dovetail-verifier -- --color never"])

    def test_verifier_lints_and_backend_coverage(self):
        for check in ("serial_deps", "verifier_deps", "verifier_consumer", "set_feature_graph"):
            self.assertIn(f"run: scripts/check_{check}.sh", job("serial-build"))
        self.assertIn("packages: --workspace --no-default-features", job("test-direct"))
        for package in ("statement", "witness"):
            self.assertNotIn(f"dovetail-{package}", WORKFLOW)
        self.assertNotIn("pcs-prover", WORKFLOW)
        for section in (job("keccak-simd-tests"), job("aarch64")):
            self.assertIn("cargo test --release --locked -p dovetail-tables --no-default-features", section)
        self.assertIn("cargo clippy --workspace --all-targets --locked -- -D warnings", job("clippy"))
        self.assertIn("cargo clippy --workspace --all-targets --locked --no-default-features -- -D warnings",
                      job("clippy"))
        self.assertIn("cargo clippy -p dovetail-tables --all-targets --locked --no-default-features",
                      job("clippy"))
        self.assertIn("make -C crates/dovetail-hash test", job("test-mldsa-components"))
        for line in WORKFLOW.replace("\\\n", " ").splitlines():
            if re.match(r"\s+(?:run: )?cargo clippy ", line):
                self.assertTrue(line.endswith("-- -D warnings"), line)
        x86 = job("keccak-simd-tests")
        for backend in ("platform", "avx2", "avx512"):
            self.assertIn(f"lane: keccak, backend: {backend}", x86)
        self.assertIn("grep -Fx 'test tests::selected_width_matches_backend_name ... ok'", x86)
        self.assertIn("cargo test --release --locked -p dovetail-mldsa --all-features", x86)
        self.assertIn("lane: gkr, backend: auto", x86)
        self.assertIn("lane: baseline-mldsa, backend: auto", x86)
        self.assertIn("lane: baseline, backend: auto", x86)
        self.assertIn("set: [components, kernels]", job("aarch64"))
        self.assertIn("if: matrix.set == 'components'", job("aarch64"))
        self.assertIn("grep -qw pmull /proc/cpuinfo", job("aarch64"))
        self.assertIn("fn selected_width_matches_backend_name()", (REPO / "crates/dovetail-keccak/src/tests.rs").read_text())
        self.assertIn("DOVETAIL_KECCAK_BACKEND=hybrid", job("aarch64"))
        self.assertIn("fn batch_mu_matches_scalar_corpus()", (REPO / "crates/dovetail-mldsa/tests/batch_hash.rs").read_text())
        for section in (x86, job("aarch64")):
            self.assertIn("dovetail-keccak/test-hooks --test batch_hash", section)

    def test_conditioned_refill_uses_the_keccak_export_on_sha3(self):
        arm = job("aarch64").split("if grep -qw sha3 /proc/cpuinfo; then", 1)[1].split("else", 1)[0]
        self.assertLess(arm.index("export DOVETAIL_FUSED_REFILL_EXPORT="),
                        arm.index("cargo test --release --locked -p dovetail-keccak "))
        self.assertIn('test -s "$DOVETAIL_FUSED_REFILL_EXPORT"', arm)
        self.assertIn("refill=perkey::tests::wiring::scripted::conditioned_fifth_state_drives_production_refill", arm)
        self.assertIn("-p dovetail-mldsa-arith --features prover --lib", arm)
        self.assertIn('--ignored --exact "$refill"', arm)
        self.assertIn('grep -Fx "test $refill ... ok"', arm)

    def test_per_key_dispatch_partition(self):
        x86 = job("keccak-simd-tests")
        after_runner = x86.split("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER=", 1)[1]
        per_key, rest = after_runner.split("      - name: Test ML-DSA per-key kernels", 1)[1].split(
            "      - name: Test remaining ML-DSA arithmetic units", 1
        )
        self.assertIn("if: matrix.lane == 'gkr' || matrix.backend == 'avx512'", per_key)
        arithmetic = ("DOVETAIL_REQUIRE_X86_LEVELS=1 cargo test --release --locked "
                      "-p dovetail-mldsa-arith --all-features --lib")
        self.assertIn(arithmetic, per_key)
        self.assertIn('filters=(--exact "$portable")', per_key)
        self.assertIn('filters=(perkey::tests:: --skip "$portable")', per_key)
        self.assertIn('grep -Fx "test $expected ... ok"', per_key)
        remaining = rest.split("      - name:", 1)[0]
        self.assertEqual(x86.count("backend: avx512"), 1)
        self.assertEqual(x86.count("-p dovetail-mldsa-arith --all-features --lib"), 2)
        self.assertIn("if: matrix.backend == 'avx512'\n"
                      f"        run: |\n          {arithmetic} -- --skip perkey::tests::\n", remaining)

    def test_dispatch_keeps_native_keccak_and_partitions_mldsa_targets(self):
        x86 = job("keccak-simd-tests")
        native, emulated = x86.split("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER=", 1)
        self.assertIn("if: matrix.lane == 'baseline'\n"
                      "        run: cargo test --release --locked -p dovetail-keccak\n", native)
        self.assertIn("if: matrix.backend != 'platform'", native)
        for flag in ("avx512dq", "avx512vl", "avx512vbmi", "avx512_vbmi2"):
            self.assertIn(f"grep -qw {flag} /proc/cpuinfo", native)
        units, suites = emulated.split("      - name: Test ML-DSA verification,", 1)
        command = "cargo test --release --locked -p dovetail-mldsa --all-features"
        self.assertIn("if: matrix.lane == 'baseline'\n"
                      f"        run: DOVETAIL_REQUIRE_X86_LEVELS=1 {command} --lib\n", units)
        suites = suites.split("      - name: Test Keccak and ML-DSA binding", 1)[0]
        self.assertEqual(suites.count("if: matrix.lane == 'baseline-mldsa'"), 2)
        self.assertEqual(suites.count('CARGO_PROFILE_RELEASE_LTO: "off"'), 2)
        self.assertEqual([line.strip() for line in suites.splitlines() if line.strip().startswith(command)],
                         [f"{command} --test '*'", f"{command} --doc"])
        self.assertIn("cargo build --release --locked -p dovetail-mldsa-arith --all-features --examples", suites)
        self.assertIn("cargo test --release --locked -p dovetail-mldsa-arith --all-features --doc", suites)

    def test_runtime_selected_kernels_require_every_level(self):
        x86 = job("keccak-simd-tests")
        self.assertIn("lane: kernels, backend: auto", x86)
        after_runner = x86.split("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER=", 1)[1]
        step = after_runner.split("      - name: Test runtime-selected x86 kernels", 1)[1].split("\n      - ", 1)[0]
        self.assertIn("if: matrix.lane == 'kernels'", step)
        # Fixed target features would compile the runtime dispatchers out.
        self.assertNotIn("RUSTFLAGS", step)
        shell = run_body(step)
        self.assertLess(shell.index("export DOVETAIL_REQUIRE_X86_LEVELS=1"), shell.index("cargo test"))
        for package in ("bit-test", "proof-prover", "keccak-gkr"):
            self.assertIn(f"-p dovetail-{package} ", shell)

    def test_macos_requires_sme2_only_where_the_runner_has_it(self):
        macos = job("macos")
        self.assertIn("runs-on: macos-latest", macos)
        packages = "-p dovetail-bit-test -p dovetail-keccak-gkr -p dovetail-proof-prover"
        self.assertIn(f"cargo clippy --locked {packages} --all-targets --all-features -- -D warnings", macos)
        step = macos.split("      - name: Require an arm64 runner and report SME2\n", 1)[1]
        shell = run_body(step.split("\n      - ", 1)[0])
        fakes = """
        uname() { echo "$ARCH"; }
        sysctl() {
          case "$2" in
            hw.optional.arm.FEAT_SME2) if [ -z "$SME2" ]; then return 1; fi; echo "$SME2" ;;
            *) echo cpu ;;
          esac
        }
        """
        for arch, sme2, status, required in [
            ("arm64", "1", 0, True), ("arm64", "0", 0, False), ("arm64", "", 0, False), ("x86_64", "1", 1, False),
        ]:
            with self.subTest(arch=arch, sme2=sme2), tempfile.TemporaryDirectory() as directory:
                github_env = Path(directory) / "env"
                github_env.touch()
                env = dict(os.environ, ARCH=arch, SME2=sme2, GITHUB_ENV=str(github_env))
                result = subprocess.run(["bash", "-c", fakes + shell], env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual("DOVETAIL_REQUIRE_SME2=1" in github_env.read_text(), required)

    def test_dispatch_filters_require_each_relocated_suite(self):
        root = REPO / "crates/dovetail-tables/tests"
        entry = (root / "lane.rs").read_text()
        modules = ["frozen_vectors", "witness_rows", "windows", "fixture"]
        for module in modules:
            self.assertIn(f'#[cfg(feature = "prover")]\nmod {module};', entry)
            self.assertRegex((root / f"{module}.rs").read_text(), r"(?m)^#\[test\]\nfn ")
        section = job("keccak-simd-tests").split("      - name: Test ML-DSA verification,", 1)[1]
        shell = run_body(section.split("      - name:", 1)[0])
        self.assertIn("-p dovetail-tables --features prover,parallel --lib --test lane", shell)
        # Simulate libtest succeeding with zero matches for just one filter.
        # The other five successful modules must not mask it.
        modules = ["relation", "witness", *modules]
        fake_cargo = """
        cargo() {
          for token in "$@"; do
            case "$token" in
              *::) if [[ "$token" != "$MISSING::" ]]; then echo "test ${token}example ... ok"; fi ;;
            esac
          done
        }
        """
        with tempfile.TemporaryDirectory() as directory:
            for missing in ["", *modules]:
                with self.subTest(missing=missing):
                    env = dict(os.environ, RUNNER_TEMP=directory, MISSING=missing)
                    result = subprocess.run(["bash", "-c", fake_cargo + shell], env=env,
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, int(bool(missing)), result.stderr)

    def test_arm_parallel_claim_tables_run_beside_serial_lane(self):
        arm = job("aarch64")
        step = arm.split("      - name: Test parallel NEON claim tables\n", 1)[1].split("\n      - ", 1)[0]
        self.assertIn("if: matrix.set == 'components'", step)
        shell = run_body(step)
        self.assertIn('cargo test --profile ci --locked -p dovetail-bit-test --features parallel --lib "$prefix"', shell)
        self.assertIn("prefix=simd_contract::tests::shared_group_tables_", shell)
        for case in ("match_portable_across_panels_and_octet_tails", "cross_bridge_batches_and_respect_memory_cap"):
            self.assertIn(f'grep -Fx "test ${{prefix}}{case} ... ok"', shell)

    def test_all_set_lanes_use_one_build(self):
        self.assertNotRegex(WORKFLOW, r"dovetail(?:-[a-z-]+)?/mldsa(?:44|65|87|\$)")
        self.assertNotRegex(WORKFLOW, r"dovetail-mldsa(?:44|65|87|\$)")
        self.assertNotIn("selected_set_is_mldsa", WORKFLOW)
        lane_features = {
            "dovetail-tables/test-hooks",
            "dovetail-tables/trace",
            "dovetail-tables/parallel",
        }
        utils_features = {
            "dovetail-proof/trace",
            "dovetail-proof/test-hooks",
            "dovetail-proof-prover/test-hooks",
            "dovetail-proof-prover/parallel",
            "dovetail-proof-prover/trace",
            "dovetail-proof/parallel",
        }
        lane_env = re.search(r"^  LANE_FEATURES: (.+)$", WORKFLOW, re.M).group(1)
        self.assertEqual(set(lane_env.split(",")), lane_features | utils_features)
        # Selecting the lane with its dev dependencies supplies both native features.
        lane = tomllib.loads((REPO / "crates/dovetail-tables/Cargo.toml").read_text())
        self.assertIn("dovetail-mldsa-arith/prover", lane["features"]["prover"])
        self.assertIn("dovetail-mldsa/parallel", lane["features"]["parallel"])
        self.assertIn("signing", lane["dev-dependencies"]["dovetail-mldsa"]["features"])
        cases = [
            (
                "clippy",
                "Lint ML-DSA components",
                "clippy",
                ["dovetail-tables", "dovetail-proof", "dovetail-proof-prover", "dovetail-protocol",
                 "dovetail-prover", "dovetail-verifier", "dovetail", "dovetail-cli"],
                lane_features | utils_features | {
                    "dovetail-cli/trace",
                    "dovetail/trace",
                    "dovetail/parallel",
                    "dovetail/test-hooks",
                },
            ),
            (
                "test-mldsa-lane",
                "Test ML-DSA lane and proof utilities",
                "test",
                ["dovetail-tables", "dovetail-proof", "dovetail-proof-prover"],
                lane_features | utils_features,
            ),
            (
                "aarch64",
                "Test ML-DSA verification, lane fixtures and signing",
                "test",
                ["dovetail-tables", "dovetail-proof", "dovetail-proof-prover"],
                lane_features | utils_features,
            ),
        ]
        fake_cargo = textwrap.dedent(
            """\
            cargo() {
              printf '%s\\n' "$*" >> "$CARGO_CALLS"
            }
            """
        )
        for job_name, step_name, subcommand, packages, base_features in cases:
            with self.subTest(job=job_name):
                section = job(job_name)
                step_marker = f"      - name: {step_name}\n"
                self.assertIn(step_marker, section)
                step_tail = section.split(step_marker, 1)[1]
                next_step = re.split(r"\n      - ", step_tail, maxsplit=1)[0]
                shell = run_body(next_step)
                syntax = subprocess.run(["bash", "-n"], input=shell, capture_output=True, text=True)
                self.assertEqual(syntax.returncode, 0, syntax.stderr)
                with tempfile.TemporaryDirectory() as directory:
                    calls_file = Path(directory) / "calls"
                    env = dict(os.environ, CARGO_CALLS=str(calls_file), LANE_FEATURES=lane_env)
                    result = subprocess.run(["bash", "-c", fake_cargo + shell], env=env,
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    calls = calls_file.read_text().splitlines()
                self.assertEqual(len(calls), 1)
                tokens = calls[0].split()
                self.assertEqual(tokens[0], subcommand)
                self.assertNotIn("--all-features", tokens)
                self.assertIn("--locked", tokens)
                selected = [tokens[i + 1] for i, tok in enumerate(tokens[:-1]) if tok == "-p"]
                native = [
                    "dovetail-mldsa", "dovetail-mldsa-arith", "dovetail-prover", "dovetail-bit-test",
                ] if job_name == "aarch64" else []
                self.assertEqual(selected, packages + native)
                self.assertEqual(set(tokens[tokens.index("--features") + 1].split(",")), base_features)


if __name__ == "__main__":
    unittest.main()
