"""Exercise the graph check with workspace manifests and offline Cargo tree output."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1]
CHECK = 'check_set_feature_graph.sh'
CLEAN = 'other v1.0.0 (/path/mldsa65)|default,set-forms-helper'
CLEAN += '\ndovetail v1.0.0|parallel\ndovetail-mldsa v1.0.0|'
OWNERS = ('dovetail-cli', 'dovetail', 'dovetail-hash', 'dovetail-types', 'dovetail-verifier',
          'dovetail-tables', 'dovetail-commitment')


class SetFeatureGraphTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        scripts = self.root / 'scripts'
        scripts.mkdir()
        for name in (CHECK, 'mldsa_set_builds.sh'):
            shutil.copy2(SCRIPTS / name, scripts / name)
        members = ', '.join(f'"crates/{name}"' for name in (*OWNERS, 'other'))
        (self.root / 'Cargo.toml').write_text(f'[workspace]\nmembers = [{members}]\n')
        for member in OWNERS:
            manifest = self.root / 'crates' / member / 'Cargo.toml'
            manifest.parent.mkdir(parents=True)
            manifest.write_text('[features]\n')
        self.other = self.root / 'crates/other/Cargo.toml'
        self.other.parent.mkdir()
        self.other.write_text('[features]\nmldsa650 = []\n')
        cargo = self.root / 'cargo'
        cargo.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> calls\n'
                         'printf "%s\\n" "$RUSTFLAGS" "$CARGO_ENCODED_RUSTFLAGS" >> flags\n'
                         'case "$*" in\n'
                         '  "test "*) echo "test result: ok. ${PASSED:-1} passed; 0 failed"; exit 0 ;;\n'
                         'esac\n'
                         r'''
case "$*" in
  *--workspace*) echo "$GRAPH" ;;
  *)
    echo "$GRAPH" | grep -v "^dovetail v"
    verify=parallel-verifier
    prove=prover
    worker=parallel
    case "$*" in
      *"--features prover,parallel-verifier") worker= ;;
      *"--features parallel-verifier") worker=; prove= ;;
      *"--features prover") worker=; verify= ;;
      *"--features parallel") ;;
      *--no-default-features) worker=; prove=; verify= ;;
    esac
    echo "dovetail-cli v1.0.0|$prove,$verify"
    echo "dovetail-types v1.0.0|$verify"
    echo "dovetail-verifier v1.0.0|$verify"
    if [ -n "$prove" ]; then
      cpu=parallel-cpu
      backend=parallel
      if [ -z "$verify" ]; then cpu=; backend=; fi
      for owner in dovetail-prover dovetail-proof-prover akita-cpu-backend; do
        if [ "$owner" = akita-cpu-backend ]; then flags=$backend
        else flags=${worker:+$worker,}$cpu
        fi
        if [ -z "$worker" ] && [ "$owner" = "$FAULT_OWNER" ] && [ "$verify" = "$FAULT_VERIFY" ]; then
          flags=$FAULT_FLAGS
        fi
        echo "$owner v1.0.0|$flags"
      done
    fi
    echo "$EXTRA_CLI"
    ;;
esac
exit "$TREE_RC"
''')
        cargo.chmod(0o755)

    def check(self, graph=CLEAN, rc=0, **controls):
        env = os.environ.copy()
        env.pop('CARGO_ENCODED_RUSTFLAGS', None)
        env.update({
            'PATH': f'{self.root}:{os.environ["PATH"]}', 'RUSTFLAGS': '-Copt-level=2',
            'GRAPH': graph, 'TREE_RC': str(rc),
            **controls,
        })
        return subprocess.run(
            [self.root / 'scripts' / CHECK], capture_output=True, text=True,
            env=env, check=False)

    def test_default_and_cli_role_combinations(self):
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ['ok set feature graph'])
        calls = (self.root / 'calls').read_text().splitlines()
        self.assertEqual(len(calls), 7)
        self.assertEqual((self.root / 'flags').read_text(), '-Copt-level=2 -Dwarnings\n\n' * 7)
        self.assertIn('--workspace', calls[0])
        self.assertNotIn('--exclude', calls[0])
        self.assertIn('-p dovetail-cli', calls[1])
        self.assertNotIn('--features', calls[1])
        for call in calls:
            self.assertIn('tree -e features', call)
            self.assertIn('--locked', call)
            self.assertIn('--offline', call)
        self.assertEqual({call.split('--features ')[1] for call in calls[2:4]}, {
            'parallel', 'parallel-verifier',
        })
        self.assertNotIn('--features', calls[4])
        self.assertTrue(calls[5].endswith('--features prover'))
        self.assertTrue(calls[6].endswith('--features prover,parallel-verifier'))
        for call in calls[2:]:
            self.assertIn('-p dovetail-cli --no-default-features', call)

    def test_cli_rejects_facade_and_wrong_role_features(self):
        for extra in ('dovetail v1.0.0|', 'dovetail-verifier v1.0.0|',
                      'dovetail-types v1.0.0|', 'dovetail-prover v1.0.0|'):
            result = self.check(EXTRA_CLI=extra)
            self.assertNotEqual(result.returncode, 0, extra)
            self.assertIn('cli-default', result.stderr)

    def test_mixed_and_serial_provers_require_opposite_cpu_flags(self):
        for owner, flag in (('dovetail-prover', 'parallel-cpu'),
                            ('dovetail-proof-prover', 'parallel-cpu'),
                            ('akita-cpu-backend', 'parallel')):
            for role, verify, wrong in (('mixed-prover', 'parallel-verifier', ''),
                                        ('serial-prover', '', flag)):
                with self.subTest(owner=owner, role=role):
                    result = self.check(FAULT_OWNER=owner, FAULT_VERIFY=verify, FAULT_FLAGS=wrong)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f'{owner}/{flag} in {role}', result.stderr)

    def test_verifier_has_isolated_parallel_row(self):
        calls = self.run_driver('dovetail-verifier')
        rows = [call for call in calls if '-p dovetail-verifier ' in call]
        self.assertEqual(len(rows), 2)
        self.assertNotIn('--features', rows[0])
        self.assertTrue(rows[1].endswith('--no-default-features --lib --features parallel-verifier'))

    def test_encoded_flags_preserve_argument_boundaries(self):
        encoded = '-C\x1flink-arg=path with spaces'
        result = self.check(CARGO_ENCODED_RUSTFLAGS=encoded)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / 'flags').read_text(),
                         f'-Copt-level=2\n{encoded}\x1f-Dwarnings\n' * 7)

    def run_driver(self, *args):
        env = dict(os.environ, PATH=f'{self.root}:{os.environ["PATH"]}',
                   TREE_RC='0')
        result = subprocess.run(
            [self.root / 'scripts/mldsa_set_builds.sh', *args],
            env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return (self.root / 'calls').read_text().splitlines()

    def test_zero_test_rows_fail_the_driver(self):
        env = dict(os.environ, PATH=f'{self.root}:{os.environ["PATH"]}',
                   TREE_RC='0', PASSED='0')
        result = subprocess.run([self.root / 'scripts/mldsa_set_builds.sh', 'dovetail-cli'],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn('no passing tests', result.stderr)
        self.assertIn('KIND=test-verifier RC=1', result.stdout)

    def test_current_cli_roles_build_once(self):
        calls = self.run_driver('dovetail-cli')
        mixed = [line for line in calls if '--features prover,parallel-verifier' in line]
        self.assertEqual(mixed, [
            'test --locked -p dovetail-cli --offline --profile release --no-default-features '
            '--features prover,parallel-verifier --test cli --test prove -- '
            'verifier_threads_ prove_parser_ expand_keys_parser_'
        ])
        builds = [line for line in calls if line.startswith('build ')]
        self.assertCountEqual([line.split('--features ')[1] for line in builds],
                              ['parallel-verifier', 'parallel'])
        for line in builds:
            self.assertIn('--no-default-features', line)
            self.assertIn('--locked', line)
            self.assertIn('--offline', line)
        usage = [line for line in calls if '--test wide_usage' in line]
        self.assertCountEqual([line.split('--features ')[1].split()[0]
                               if '--features ' in line else '' for line in usage],
                              ['', 'parallel', 'parallel-verifier'])

    def test_native_signing_and_arithmetic_prover_rows(self):
        calls = self.run_driver('dovetail-mldsa', 'dovetail-mldsa-arith')
        for package, extra in [('dovetail-mldsa', '--all-features'),
                               ('dovetail-mldsa-arith', '--features prover')]:
            base = f'test --locked -p {package} --offline --profile release'
            self.assertEqual([line for line in calls if line.startswith(base)],
                             [base, f'{base} --no-default-features {extra}'])

    def test_hash_hooks_require_explicit_opt_in(self):
        calls = self.run_driver('dovetail-hash', 'dovetail-tables')
        for package, profile in (('dovetail-hash', 'ci'), ('dovetail-tables', 'release')):
            tests = [line for line in calls if line.startswith(f'test --locked -p {package} ')]
            self.assertEqual(len(tests), 2)
            if package == 'dovetail-hash':
                self.assertNotIn('--features', tests[0])
                self.assertTrue(tests[1].endswith('--features prover,test-hooks'))
            if package == 'dovetail-tables':
                self.assertNotIn('--features prover', tests[0])
                self.assertTrue(tests[1].endswith('--no-default-features --features prover'))
                self.assertNotIn('--lib', tests[1])
            for line in tests:
                self.assertIn(f'--profile {profile}', line)

    def test_aggregate_library_seam_and_wide_selections(self):
        calls = self.run_driver('dovetail')
        tests = [line for line in calls if line.startswith('test ')]
        self.assertEqual(len(tests), 8)
        for line in tests:
            args = line.split()
            self.assertCountEqual([args[i+1] for i, arg in enumerate(args) if arg == '-p'],
                                  ['dovetail'])
            self.assertIn('--offline', args)
        serial, seam, default, *roles, wide = tests
        self.assertTrue(serial.endswith('--profile ci --features test-hooks,prover '
                                        '--lib -- --test-threads=1'))
        self.assertNotIn('--no-default-features', seam)
        self.assertTrue(seam.endswith('--profile ci --features test-hooks,parallel '
                                      '--lib -- --test-threads=1'))
        self.assertNotIn('--no-default-features', default)
        self.assertNotIn('--features', default)
        self.assertCountEqual([line.split('--no-default-features ')[1] for line in roles],
                              ['--lib', '--lib --features parallel-verifier',
                               '--lib --features prover', '--lib --features parallel'])
        self.assertTrue(wide.endswith('--no-default-features --features prover,parallel --test wide_protocol'))

    def test_opening_prover_has_separate_serial_parallel_and_hook_rows(self):
        calls = self.run_driver('dovetail-proof', 'dovetail-proof-prover', 'dovetail-cli', 'dovetail')
        for line in calls:
            self.assertNotIn('commitment-prover', line)
        opening = [line for line in calls if '-p dovetail-proof-prover ' in line and '--lib' in line]
        self.assertEqual(opening.pop(0), 'test --locked -p dovetail-proof-prover --offline '
                                         '--profile ci --features test-hooks --lib')
        self.assertCountEqual([line.split('--no-default-features ')[1] for line in opening],
                              ['--lib', '--lib --features parallel'])
        tests = [line for line in calls if '-p dovetail-proof ' in line and '--lib' in line]
        self.assertEqual(tests.pop(0), 'test --locked -p dovetail-proof --offline '
                                       '--profile ci --features prover,test-hooks --lib')
        roles = ('prover', 'parallel-verifier', 'parallel')
        self.assertCountEqual([line.split('--lib')[-1] for line in tests],
                              [''] + [' --features ' + role for role in roles])

    def test_forbidden_edges_and_unified_features(self):
        for feature in ('mldsa44', 'mldsa65', 'mldsa87', 'set-forms',
                        'test-hooks', 'logging-transcript', 'false-claim-test-seam'):
            for line in (f'other feature "{feature}" (*)', f'other v1|{feature}',
                         f'other v1|default,{feature},trace'):
                with self.subTest(line=line):
                    result = self.check(CLEAN + '\n' + line)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(line, result.stderr)

    def test_undeclared_owner_cannot_declare_a_selector(self):
        self.other.write_text("[features]\n'mldsa87' = []\n")
        result = self.check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('crates/other/Cargo.toml:mldsa87', result.stderr)

    def test_aggregate_must_be_active(self):
        result = self.check(CLEAN.replace('dovetail v', 'other v'))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('missing dovetail in workspace-default', result.stderr)

    def test_retired_packages_cannot_be_dependencies(self):
        for package in ('dovetail-mldsa44', 'dovetail-mldsa65', 'dovetail-mldsa87'):
            with self.subTest(package=package):
                result = self.check(CLEAN + f'\n{package} v1.0.0|parallel (*)')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(package, result.stderr)

    def test_empty_or_failed_tree_is_rejected(self):
        self.assertNotEqual(self.check('').returncode, 0)
        self.assertNotEqual(self.check(rc=42).returncode, 0)


if __name__ == '__main__':
    unittest.main()
