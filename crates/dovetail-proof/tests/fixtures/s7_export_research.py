#!/usr/bin/env python3
"""Export exact research closure kernels without writing to the reference tree.

Usage: s7_export_research.py RESEARCH_ROOT BUILD_DIRECTORY OUTPUT_DIRECTORY
The build directory must be inside this worktree (e.g. target/s7-reference).
The executable compiles byte-identical source slices from both reference files;
only external driver/serialization traits are shimmed, as recorded in receipt.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib


def sha(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(root):
    return {str(p.relative_to(root)): sha(p.read_bytes())
            for p in sorted(root.rglob('*')) if p.is_file()}


def main():
    source, build, out = [Path(p).resolve() for p in sys.argv[1:]]
    build.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    field = source / 'jolt/crates/jolt-field'
    paths = ['aerie-frozen/crates/proof-core/src/cross_closure.rs',
             'crates/mldsa-lane/src/claim_closure.rs']
    originals = {p: (source / p).read_bytes() for p in paths}
    field_before = snapshot(field)
    copied = build / 'jolt-field'
    shutil.copytree(field, copied, dirs_exist_ok=True)
    deps = tomllib.loads((source / 'jolt/Cargo.toml').read_text())['workspace']['dependencies']
    manifest = '[package]\nname="jolt-field"\nversion="0.1.0"\nedition="2021"\n[features]\ndefault=["solinas"]\nsolinas=[]\nasm=[]\n[dependencies]\n'
    for key in ['num-traits', 'serde', 'rand_core', 'thiserror']:
        value = deps[key]
        value = {'version': value} if isinstance(value, str) else dict(value)
        if key == 'serde':
            value['features'] = ['derive']
        manifest += key + '=' + json.dumps(value).replace(': ', '=') + '\n'
    manifest += '[build-dependencies]\ncc="1.2"\n'
    (copied / 'Cargo.toml').write_text(manifest)
    (build / 'Cargo.toml').write_text('[package]\nname="s7-reference-kernels"\nversion="0.1.0"\nedition="2021"\n[workspace]\n[features]\nparallel=[]\n[dependencies]\njolt-field={path="jolt-field",default-features=false,features=["solinas"]}\ntracing="0.1"\n')
    slices = []

    def extract(path, start, end):
        data = originals[path].decode()
        a = data.index(start)
        b = data.index(end, a)
        part = data[a:b]
        slices.append({'source': path, 'first_line': data[:a].count('\n') + 1,
                       'last_line': data[:b].count('\n'), 'sha256': sha(part.encode())})
        return part

    frozen, lane = paths
    prelude = '''#![allow(dead_code)]
use jolt_field::{CanonicalEncoding, Ext2, ExtField, Field, Fold, One, Prime64Offset59 as F, Ring, Unreduced, Zero};
type E = Ext2<F>;
// Only the external sumcheck container/traits and serialization marker are shims.
trait ClosureExtField<F: Field + CanonicalEncoding>: ExtField<F> + Field + Send + Sync {}
impl<F: Field + CanonicalEncoding, E: ExtField<F> + Field + Send + Sync> ClosureExtField<F> for E {}
struct UniPoly<E> { coeffs: Vec<E> }
impl<E> UniPoly<E> { fn from_coeffs(coeffs: Vec<E>) -> Self { Self { coeffs } } }
trait SumcheckInstanceProver<E> {
 fn num_rounds(&self) -> usize;
 fn degree_bound(&self) -> usize;
 fn input_claim(&self) -> E;
 fn compute_round_univariate(&mut self, round: usize, previous_claim: E) -> UniPoly<E>;
 fn ingest_challenge(&mut self, round: usize, challenge: E);
}
'''
    code = prelude
    code += extract(frozen, 'fn mul_pow_2<', '/// Ordinary MLE opening')
    code += extract(frozen, "enum OracleState<'a", "/// One group's prover instance:")
    code += extract(frozen, 'fn fold_in_place<', 'impl<F, E> SumcheckInstanceProver<E> for GroupClosureProver')
    code += extract(frozen, '#[derive(Clone, Debug, PartialEq, Eq)]\npub struct FusedClaim', '/// Prove the fused multi-lane closure')
    code += extract(frozen, 'pub(crate) fn fused_tensor_weights<', "/// One group's verifier instance for the fused closure")
    code += '\nmod lane { use super::{E, Field, One, Ring, Zero}; type TensorWeights = super::TensorWeights<E>;\n'
    code += extract(lane, 'fn tensor_weights(', '/// Split-tensor weight storage')
    code += extract(lane, 'fn product_evaluations(', '/// Test-only:')
    code += '''
pub fn values(table: &[super::F], point: &[E], prefix: usize) -> E {
 use super::ExtField;
 table.iter().zip(tensor_weights(point, prefix).unwrap()).map(|(&v,w)| E::lift_base(v)*w).sum()
}
pub fn grid(polynomials: &[Vec<E>], weights: &[TensorWeights]) -> [E;3] { product_evaluations(polynomials, weights) }
}
'''
    exporter = Path(__file__).with_name('s7_reference_main.rs').read_bytes()
    code += exporter.decode()
    (build / 'src').mkdir(exist_ok=True)
    (build / 'src/main.rs').write_text(code)
    env = dict(os.environ, CARGO_TARGET_DIR=str(build / 'target'))
    subprocess.run(['cargo', 'run', '--release', '--manifest-path', str(build / 'Cargo.toml'), '--', str(out / 's7-closure.fixture')], env=env, check=True)
    assert field_before == snapshot(field), 'field reference changed'
    assert originals == {p: (source / p).read_bytes() for p in paths}, 'closure reference changed'
    provenance = json.loads((source / 'source-manifest.json').read_text())
    frame = (out / 's7-closure.fixture').read_bytes()
    receipt = {
        'receipt_version': 1, 'fixture_version': 1,
        'fixture_bytes': len(frame), 'fixture_sha256': sha(frame),
        'research_tree_id': provenance['research']['revision'],
        'research_frozen_revision': provenance['aerie']['revision'],
        'research_jolt_revision': provenance['jolt']['revision'],
        'evidence_files': {p: sha(b) for p, b in originals.items()},
        'field_source_sha256': sha(json.dumps(field_before, sort_keys=True).encode()),
        'compiled_source_slices': slices,
        'compiled_source_sha256': sha(code.encode()),
        'harness_overlay_sha256': sha(json.dumps({
            'src/main.rs': sha(code.encode()),
            'Cargo.toml': sha((build / 'Cargo.toml').read_bytes()),
            'jolt-field/Cargo.toml': sha((copied / 'Cargo.toml').read_bytes()),
        }, sort_keys=True).encode()),
        'exporter_sha256': sha(exporter), 'runner_sha256': sha(Path(__file__).read_bytes()),
        'source_unchanged_after_run': True,
        'format': 'S0 framing: 8-byte magic, u64 version/length/group count; bounded nested counts, canonical little-endian limbs, exact EOF',
        'scope': 'Executed unchanged lane tensor_weights and historical product_evaluations, and unchanged frozen FusedGroupProver construction, coefficient generation, round ingestion, short-group embedding and terminal extraction; no reference transcript or PCS executed.',
        'overlay': 'Copied complete unchanged research Jolt arithmetic source; isolated dependency manifest removes optional PCS, parallel and BN254 edges. External sumcheck trait and UniPoly container are structural shims, serialization marker removed. Fixed gamma/beta/round tape replaces the external transcript driver. Source slices themselves unchanged, including cfg branches (serial selected). Lane historical cfg(test) attribute is outside selected function slice. The lane historical product kernel aliases its TensorWeights name to the frozen TensorWeights implementation, so this comparison independently checks the lane arithmetic loop but shares frozen weight storage and folding; the lane tensor_weights function is separately executed for every input claim value.',
        'inputs': 'Three groups dimensions 1/3/2, slots 3/2/2, claims 3/3/1; repeated point, mixed monomial/Lagrange, boolean coordinates, zero gamma, unused slots; see exporter.',
        'comparisons': ['lane tensor-weighted claim values', 'lane historical grid equals frozen local round polynomial at 0/1/2', 'all frozen per-group embedded round coefficients', 'all fused round coefficients after group batching', 'all per-group per-slot terminal values'],
        'rustc': subprocess.check_output(['rustc', '--version'], text=True).strip(),
    }
    (out / 's7-closure.receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
