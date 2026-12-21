#!/usr/bin/env python3
"""Audit cargo tree's active normal/build graph and its native source identities."""

import argparse
import json
from pathlib import Path


FORBIDDEN = {
    'akita-pcs', 'akita-prover', 'akita-cpu-backend', 'dovetail-pcs-backend',
    'akita-setup', 'akita-planner', 'dovetail-proof-prover', 'dovetail-prover',
    'dovetail-mldsa44', 'dovetail-mldsa65', 'dovetail-mldsa87',
}
PROVER_FEATURES = {
    'prover', 'prover-grinding', 'prover-entropy', 'lift-counts', 'commitment-prover', 'signing', 'catalog-gen',
}
TEST_FEATURES = {
    'test-hooks', 'test-layout', 'backend-override',
    'rejection-test-support', 'false-claim-seam', 'false-claim-test-support',
    'logging-transcript', 'test-utils',
    'work-census-test-support', 'opening-test-support',
}
REQUIRED = {
    'dovetail-mldsa', 'dovetail-mldsa-arith',
    'dovetail-verifier', 'dovetail-types', 'dovetail-proof', 'dovetail-bit-test',
    'dovetail-hash', 'dovetail-tables', 'dovetail-commitment', 'akita-verifier',
}
RETIRED = {'mldsa44', 'mldsa65', 'mldsa87', 'set-forms'}
PARALLEL_VERIFIER = {
    'dovetail-types', 'dovetail-verifier', 'dovetail-mldsa',
    'dovetail-hash', 'dovetail-tables', 'dovetail-proof',
}
# The verifier and proof utilities forward the verifier pool through PCS
# configuration, BitTest and the pinned Akita verifier's parallel kernels.
VERIFIER_PARALLEL = {
    'dovetail-commitment', 'dovetail-bit-test',
    'akita-verifier', 'akita-algebra', 'akita-challenges', 'akita-params',
    'akita-sumcheck', 'akita-types', 'jolt-algebra', 'jolt-field', 'jolt-poly',
    'keccak',  # SIMD permutations in both graphs, independent of Rayon.
}


def audit(tree, metadata, native_source, cli_features=None, direct_features=None):
    # Metadata can retain an optional edge mentioned by a weak dep?/feature.
    # Its resolve.nodes closure alone is not the selected compilation graph.
    # Input must be cargo tree -e normal,build --prefix none --format '{p}|{f}'.
    assert cli_features is None or direct_features is None, 'select one consumer'
    required = REQUIRED.copy()
    forbidden = FORBIDDEN.copy()
    parallel = False
    if cli_features is not None:
        root = 'dovetail-cli'
        assert cli_features in ('', 'parallel-verifier'), 'invalid CLI features'
        parallel = bool(cli_features)
        forbidden.add('dovetail')
    elif direct_features is not None:
        root = 'dovetail-verifier-consumer'
        assert direct_features in ('', 'parallel-verifier'), 'invalid direct features'
        parallel = bool(direct_features)
        forbidden.update({'dovetail', 'dovetail-cli', 'getrandom', 'chacha20', 'rand_chacha'})
    else:
        # This separate fixture exercises both public libraries together.
        root = 'dovetail-mldsa-verifier-consumer'
        required.update({'dovetail', 'dovetail-cli'})
    names = set()
    for line in tree.splitlines():
        if not line.strip():
            continue
        package, separator, features = line.removesuffix(' (*)').partition('|')
        assert separator, 'tree must include package and feature fields'
        name, version, *_ = package.split()
        assert version.startswith('v'), f'malformed package: {package}'
        enabled = set(features.strip().split(','))
        if not names:
            assert name == root, f'wrong consumer root: expected {root}, got {name}'
            if cli_features is not None:
                assert features == cli_features, (
                    f'{name}: expected CLI features {cli_features}, got {features}')
            if direct_features is not None:
                assert features == direct_features, 'unexpected direct consumer features'
        names.add(name)
        assert not enabled.intersection(PROVER_FEATURES), line
        assert not enabled.intersection(TEST_FEATURES), line
        if 'parallel' in enabled:
            assert name in VERIFIER_PARALLEL and (parallel or name == 'keccak'), line
        assert not enabled.intersection(RETIRED), line
        if not parallel:
            assert 'parallel-verifier' not in enabled, line
        elif name in PARALLEL_VERIFIER:
            assert 'parallel-verifier' in enabled, line
        elif name in {'dovetail-commitment', 'dovetail-bit-test', 'akita-verifier'}:
            assert 'parallel' in enabled, line
        if name.startswith('akita-') or name == 'dovetail-prover':
            assert not enabled.intersection({
                'logging-transcript', 'false-claim-test-seam', 'test-support',
            }), line
    missing = required - names
    assert not missing, f'missing verifier dependencies: {sorted(missing)}'
    assert not names.intersection(forbidden), sorted(names.intersection(forbidden))
    native = {name for name in names if name.startswith('akita-')}
    assert native, 'no native verification dependencies in the selected graph'
    packages = metadata['packages']
    for name in native:
        sources = {package['source'] for package in packages if package['name'] == name}
        assert sources == {native_source}, (name, sources)
    return {'verifier_only': True, 'native_packages': len(native)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tree', type=Path)
    parser.add_argument('metadata', type=Path)
    parser.add_argument('native_source')
    role = parser.add_mutually_exclusive_group()
    role.add_argument('--direct-features', help='exact direct verifier consumer features')
    role.add_argument('--cli-features', help='exact CLI features for the verifier role')
    args = parser.parse_args()
    print(json.dumps(audit(args.tree.read_text(), json.loads(args.metadata.read_text()),
                           args.native_source, args.cli_features, args.direct_features)))


if __name__ == '__main__':
    main()
