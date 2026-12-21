"""Dependency inventory is not evidence that an optional package is compiled."""

import importlib.util
from pathlib import Path
import subprocess
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'check_mldsa_consumer_graph.py'
SPEC = importlib.util.spec_from_file_location('consumer_graph', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
SOURCE = 'git+https://example.invalid/native?rev=abc#abc'
TREE = ('dovetail-mldsa-verifier-consumer v0.0.0 (/consumer)|\n'
        'dovetail v1.0.0 (/aggregate)|\n'
        'dovetail-cli v1.0.0 (/cli)|\n'
        'dovetail-types v1.0.0|\n'
        'dovetail-verifier v1.0.0|\n'
        'dovetail-proof v1.0.0|\n'
        'dovetail-bit-test v1.0.0|\n'
        'dovetail-tables v1.0.0|\n'
        'dovetail-commitment v1.0.0|\n'
        'dovetail-hash v1.0.0|\n'
        'dovetail-mldsa-arith v1.0.0|\n'
        'dovetail-mldsa v1.0.0|\n'
        'keccak v0.2.2|parallel\n'
        'akita-verifier v0.1.0 (https://example.invalid/native#abc)|dev-protocol\n')


class ConsumerGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        roles = subprocess.check_output([
            'bash', '-c', 'source "$1"; mldsa_cli_roles echo', 'bash',
            SCRIPT.with_name('mldsa_set_builds.sh'),
        ], text=True)
        cls.role = dict(line.split() for line in roles.splitlines())['verifier']
        enabled = ','.join(sorted(cls.role.split(',')))
        cls.owner_features = {
            'dovetail-cli': enabled,
            'dovetail-verifier': enabled,
            'dovetail-types': enabled,
            'dovetail-proof': enabled,
            'dovetail-bit-test': 'parallel',
            'dovetail-mldsa': 'parallel-verifier',
            'dovetail-mldsa-arith': '',
            'dovetail-hash': 'parallel-verifier',
            'dovetail-tables': 'parallel-verifier',
            'dovetail-commitment': 'parallel',
        }

    def cli_graphs(self):
        rows = []
        for name, base in self.owner_features.items():
            rows.append(f'{name} v1.0.0|{base}')
        yield ('\n'.join(rows) + '\n'
               'keccak v0.2.2|parallel\n'
               'akita-verifier v0.1.0|parallel\n'), self.role

    def graphs(self):
        yield TREE, None
        yield TREE.split('(/aggregate)|\n', 1)[1], ''
        yield from self.cli_graphs()

    def metadata(self):
        return {'packages': [
            {'name': 'akita-verifier', 'source': SOURCE},
            {'name': 'akita-pcs', 'source': SOURCE},
        ]}

    def test_prover_test_support_is_excluded_from_production(self):
        package = 'dovetail-prover v1.0.0 (/src/crates/dovetail-prover)'
        for row, mode, expected in [
            (package + '|parallel,test-support', 'default', 1),
            (package + '|test-support', 'all-features', 0),
            (package + '|parallel', 'default', 0),
            ('dovetail-prover-helper|test-support', 'default', 0),
            (package + '|test-support,trace (*)', 'default', 1),
            ('dovetail-prover v1.0.0 (/a|test-support work)|parallel', 'default', 0),
            ('dovetail-prover v1.0.0 (/a|b)|test-support', 'default', 1),
        ]:
            result = subprocess.run([
                'bash', '-c', 'source "$1"; check_features dovetail-prover "$2" "$3"',
                'bash', SCRIPT.with_name('check_verifier_deps.sh'), mode, row,
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, expected, result.stderr)
            if expected:
                self.assertIn(row, result.stderr)

    def test_inactive_optional_inventory_is_not_a_compiled_dependency(self):
        for tree, role in self.graphs():
            with self.subTest(role=role):
                self.assertTrue(MODULE.audit(tree, self.metadata(), SOURCE, role)['verifier_only'])

    def reject_dependency(self, line, reason):
        for tree, role in self.graphs():
            with self.subTest(role=role, line=line), self.assertRaisesRegex(AssertionError, reason):
                MODULE.audit(tree + line, self.metadata(), SOURCE, role)

    def test_retired_packages_are_rejected(self):
        for name in ('dovetail-mldsa44', 'dovetail-mldsa65', 'dovetail-mldsa87'):
            self.reject_dependency(f'{name} v1.0.0|', name)

    def test_active_prover_is_rejected(self):
        self.reject_dependency('akita-pcs v0.1.0|research-multi-group', 'akita-pcs')
        self.reject_dependency('dovetail-proof v1.0.0|commitment-prover', 'commitment-prover')

        for name in ('akita-prover', 'akita-setup', 'akita-planner', 'akita-cpu-backend', 'dovetail-proof-prover', 'dovetail-prover'):
            self.reject_dependency(f'{name} v0.1.0|', name)

    def test_lane_is_required_and_verifier_only(self):
        for tree, role in self.graphs():
            row = next(line for line in tree.splitlines() if line.startswith('dovetail-tables '))
            for replacement in ('', row + ('' if row.endswith('|') else ',') + 'prover'):
                with self.subTest(role=role, replacement=replacement), self.assertRaisesRegex(
                        AssertionError, 'dovetail-tables'):
                    MODULE.audit(tree.replace(row, replacement), self.metadata(), SOURCE, role)

    def test_native_and_arithmetic_packages_are_required(self):
        for tree, role in self.graphs():
            for package in ('dovetail-mldsa', 'dovetail-mldsa-arith'):
                rows = [line for line in tree.splitlines() if not line.startswith(package + ' ')]
                with self.subTest(role=role, package=package), self.assertRaisesRegex(AssertionError, package):
                    MODULE.audit('\n'.join(rows), self.metadata(), SOURCE, role)

    def test_retired_set_forms_feature_is_rejected(self):
        for tree, role in self.cli_graphs():
            for name in ('dovetail-tables', 'dovetail-verifier', 'dovetail-types'):
                row = next(line for line in tree.splitlines() if line.startswith(name + ' '))
                wrong = row + ',set-forms'
                with self.subTest(role=role, name=name), self.assertRaisesRegex(AssertionError, name):
                    MODULE.audit(tree.replace(row, wrong), self.metadata(), SOURCE, role)

    def test_prover_features_are_rejected(self):
        for feature in ('prover', 'prover-grinding', 'prover-entropy', 'lift-counts',
                        'commitment-prover', 'signing', 'catalog-gen'):
            self.reject_dependency(f'akita-transcript v0.1.0|{feature}', feature)
            self.reject_dependency(f'dovetail-commitment v1.0.0|{feature} (*)', feature)

    def test_parallel_is_limited_to_verifier_dependencies(self):
        self.reject_dependency('dovetail-tables v1.0.0|parallel', 'parallel')
        for name in ('dovetail-commitment', 'dovetail-bit-test'):
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, 'parallel'):
                MODULE.audit(TREE + f'{name} v1.0.0|parallel', self.metadata(), SOURCE)
        for tree, role in self.cli_graphs():
            with self.subTest(role=role), self.assertRaisesRegex(AssertionError, 'parallel'):
                MODULE.audit(tree + 'other v1.0.0|parallel', self.metadata(), SOURCE, role)

    def test_test_features_are_rejected_on_each_provider(self):
        providers = {
            'dovetail': ('rejection-test-support', 'false-claim-seam',
                                      'false-claim-test-support'),
            'dovetail-proof': ('rejection-test-support', 'logging-transcript',
                                  'false-claim-test-support', 'work-census-test-support'),
            'dovetail-commitment': ('opening-test-support',),
            'dovetail-tables': ('rejection-test-support',),
            'dovetail-hash': ('rejection-test-support', 'test-utils'),
            'dovetail-mldsa': ('test-utils',),
            'dovetail-keccak-gkr': ('test-utils',),
            'dovetail-types': ('test-layout',),
            'akita-transcript': ('logging-transcript',),
            'akita-pcs': ('false-claim-test-seam',),
            'akita-types': ('test-support',),
        }
        for name in ('dovetail', 'dovetail-cli', 'dovetail-mldsa', 'dovetail-mldsa-arith',
                     'dovetail-proof', 'dovetail-tables', 'dovetail-commitment', 'dovetail-hash',
                     'dovetail-keccak-gkr', 'dovetail-keccak'):
            self.reject_dependency(f'{name} v1.0.0|default,test-hooks (*)', 'test-hooks')
        for name, features in providers.items():
            for feature in features:
                line = f'{name} v1.0.0|default,{feature},trace (*)'
                self.reject_dependency(line, feature)

    def test_consumer_must_be_the_first_package(self):
        for tree, role in self.graphs():
            root, dependencies = tree.split('\n', 1)
            for invalid in (dependencies, dependencies + root):
                with self.subTest(role=role), self.assertRaisesRegex(AssertionError, 'consumer root'):
                    MODULE.audit(invalid, self.metadata(), SOURCE, role)

    def test_cli_root_features_must_match_the_role(self):
        for tree, role in self.cli_graphs():
            for features in ('', role + ',default', role + ',mldsa65', role + ',mldsa87'):
                invalid = f'dovetail-cli v1.0.0|{features}\n' + tree.split('\n', 1)[1]
                with self.subTest(role=role, features=features):
                    with self.assertRaisesRegex(AssertionError, 'CLI features'):
                        MODULE.audit(invalid, self.metadata(), SOURCE, role)

    def test_cli_requires_every_parallel_kernel(self):
        for tree, role in self.cli_graphs():
            for name, feature in self.owner_features.items():
                if not feature or name == 'dovetail-cli':
                    continue
                invalid = tree.replace(f'{name} v1.0.0|{feature}', f'{name} v1.0.0|')
                with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                    MODULE.audit(invalid, self.metadata(), SOURCE, role)

    def test_cli_has_no_facade(self):
        for tree, role in self.graphs():
            if role is not None:
                with self.subTest(role=role), self.assertRaisesRegex(AssertionError, 'dovetail'):
                    MODULE.audit(tree + 'dovetail v1.0.0|', self.metadata(), SOURCE, role)

    def test_direct_consumer_runs_once_per_verifier_mode(self):
        script = SCRIPT.with_name('check_verifier_consumer.sh').read_text()
        direct = script.split('  cd direct\n', 1)[1].split('\n)\n', 1)[0]
        runs = [line.split() for line in direct.splitlines() if line.strip().startswith('cargo run ')]
        serial = ['cargo', 'run', '--offline', '--locked', '--no-default-features']
        self.assertCountEqual(runs, [serial, serial + ['--features', 'parallel-verifier']])

    def test_direct_verifier_consumer_is_isolated_in_both_modes(self):
        for tree, role in self.graphs():
            if role is None:
                continue
            direct = tree.replace('dovetail-cli', 'dovetail-verifier-consumer')
            self.assertTrue(MODULE.audit(direct, self.metadata(), SOURCE, direct_features=role))
            for package in ('dovetail', 'dovetail-cli', 'dovetail-prover', 'getrandom',
                            'chacha20', 'rand_chacha'):
                with self.subTest(role=role, package=package), self.assertRaisesRegex(AssertionError, package):
                    MODULE.audit(direct + f'{package} v1.0.0|', self.metadata(), SOURCE, direct_features=role)

    def test_standalone_requires_cli(self):
        with self.assertRaisesRegex(AssertionError, 'missing verifier dependencies: .*dovetail-cli'):
            MODULE.audit(TREE.replace('dovetail-cli', 'other'), self.metadata(), SOURCE)

    def test_role_and_shared_dependencies_required(self):
        for tree, role in self.graphs():
            for name in self.owner_features:
                row = next(line for line in tree.splitlines() if line.startswith(name + ' '))
                for replacement in ('', row + ',mldsa44', row + ',mldsa65', row + ',mldsa87'):
                    with self.subTest(role=role, owner=name, replacement=replacement):
                        with self.assertRaisesRegex(AssertionError, name):
                            MODULE.audit(tree.replace(row, replacement), self.metadata(), SOURCE, role)

    def test_standalone_rejects_parallel_verifier(self):
        with self.assertRaisesRegex(AssertionError, 'parallel-verifier'):
            MODULE.audit(TREE.replace('(/aggregate)|', '(/aggregate)|parallel-verifier'),
                         self.metadata(), SOURCE)

    def test_selector_requests_are_rejected(self):
        tree, role = next(self.cli_graphs())
        for suffix in (',mldsa65', ',mldsa87', ',mldsa65,mldsa87'):
            with self.assertRaisesRegex(AssertionError, 'invalid CLI features'):
                MODULE.audit(tree, self.metadata(), SOURCE, role + suffix)

    def test_aggregate_is_required(self):
        with self.assertRaisesRegex(AssertionError, "missing verifier dependencies: .*'dovetail'"):
            MODULE.audit(TREE.replace('dovetail ', 'dovetail-cli '),
                         self.metadata(), SOURCE)

    def test_wrong_native_revision_and_empty_graph_are_rejected(self):
        with self.assertRaises(AssertionError):
            MODULE.audit(TREE, self.metadata(), SOURCE + 'wrong')
        with self.assertRaises(AssertionError):
            MODULE.audit('', self.metadata(), SOURCE)


if __name__ == '__main__':
    unittest.main()
