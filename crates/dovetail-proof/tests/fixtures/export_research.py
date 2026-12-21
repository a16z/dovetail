#!/usr/bin/env python3
"""One-time isolated research arithmetic exporter; not run by repository tests.

Usage: export_research.py RESEARCH_ROOT OUTPUT_DIRECTORY

Copies the research Jolt field source and builds only that backend. The research
lane's BaseField/OpeningField are aliases of these exact types. The copied
manifest removes optional Akita bootstrap edges; arithmetic source is unchanged.
Like the S0 runner, source hashes, a bounded versioned frame and a receipt are
kept alongside the exported vectors. Nothing is written to RESEARCH_ROOT.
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


def canonical(data):
    return (json.dumps(data, sort_keys=True, separators=(',', ':')) + '\n').encode()


def snapshot(root):
    return {str(p.relative_to(root)): sha(p.read_bytes()) for p in sorted(root.rglob('*')) if p.is_file()}


def main():
    source, out = map(lambda x: Path(x).resolve(), sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    field = source / 'jolt/crates/jolt-field'
    before = snapshot(field)
    materialized = snapshot(source)
    copied = out / 'jolt-field'
    shutil.copytree(field, copied, dirs_exist_ok=True)
    # Keep the complete arithmetic crate unchanged. Only replace its inherited
    # workspace manifest so this bounded export does not build the PCS graph.
    workspace = tomllib.loads((source / 'jolt/Cargo.toml').read_text())
    deps = workspace['workspace']['dependencies']
    dependencies = {}
    for key in ['num-traits', 'serde', 'rand_core', 'thiserror']:
        value = deps[key]
        if isinstance(value, str):
            value = {'version': value}
        dependencies[key] = value
    dependencies['serde']['features'] = ['derive']
    manifest = '[package]\nname="jolt-field"\nversion="0.1.0"\nedition="2021"\n[features]\ndefault=["solinas"]\nsolinas=[]\nasm=[]\n[dependencies]\n'
    for key, value in dependencies.items():
        manifest += key + '=' + json.dumps(value).replace(': ', '=') + '\n'
    manifest += '[build-dependencies]\ncc="1.2"\n'
    (copied / 'Cargo.toml').write_text(manifest)
    # Preserve arithmetic operations exactly; references come from the pinned
    # research backend, independently compiled from the production Jolt pin.
    (out / 'Cargo.toml').write_text('[package]\nname="s1-research-arithmetic"\nversion="0.1.0"\nedition="2021"\n[workspace]\n[dependencies]\njolt-field={path="jolt-field",default-features=false,features=["solinas"]}\n')
    (out / 'src').mkdir(exist_ok=True)
    exporter = Path(__file__).with_name('research_exporter.rs').read_bytes()
    (out / 'src/main.rs').write_bytes(exporter)
    env = dict(os.environ, CARGO_TARGET_DIR=str(out / 'target'), CARGO_HOME=str(out / 'cargo-home'), TMPDIR=str(out / 'tmp'))
    (out / 'tmp').mkdir(exist_ok=True)
    subprocess.run(['cargo', 'run', '--release', '--manifest-path', out / 'Cargo.toml', '--', out / 'research-arithmetic.fixture'], env=env, check=True)
    assert before == snapshot(field), 'source changed during export'
    provenance = json.loads((source / 'source-manifest.json').read_text())
    frame = (out / 'research-arithmetic.fixture').read_bytes()
    original = {}
    for key, prefix in [('research', ''), ('aerie', 'aerie-frozen/'), ('akita', 'akita/'), ('jolt', 'jolt/')]:
        original.update({prefix + p: digest for p, digest in provenance[key]['files'].items()})
    overlay = {p: {'base': original.get(p), 'materialized': materialized.get(p)}
               for p in sorted(original.keys() | materialized.keys())
               if original.get(p) != materialized.get(p) and p != 'source-manifest.json'}
    evidence = {p: sha((source / p).read_bytes()) for p in ['crates/mldsa-lane/src/lib.rs', 'crates/mldsa-lane/src/backend.rs', 'crates/mldsa-lane/src/sumcheck.rs', 'jolt/crates/jolt-field/src/solinas/word.rs', 'jolt/crates/jolt-field/src/solinas/ext.rs']}
    receipt = {
        'receipt_version': 1, 'fixture_version': 1, 'fixture_bytes': len(frame),
        'fixture_sha256': sha(frame), 'research_tree_tag': 'research-snapshot-b3c5c1dd',
        'research_tree_id': provenance['research']['revision'],
        'research_jolt_revision': provenance['jolt']['revision'],
        'materialized_tree_sha256': sha(canonical(materialized)),
        'research_overlay_sha256': sha(canonical(overlay)),
        'research_overlay_file_count': len(overlay),
        'source_files_sha256': sha(canonical(before)), 'evidence_files': evidence,
        'exporter_sha256': sha(exporter), 'runner_sha256': sha(Path(__file__).read_bytes()),
        'source_unchanged_after_run': True,
        'operations': ['base add/subtract/multiply/inverse', 'Ext2 add/subtract/multiply/inverse', 'Ext2 affine line'],
        'inputs': 'fixed canonical boundaries, mixed limbs, and zero/one; see exporter',
        'format': 'S0 framing pattern: eight-byte magic, u64 version, total byte length, fixed record count; canonical little-endian limbs; exact EOF',
        'scope': 'Research lane stock BaseField/OpeningField aliases, compiled from its unchanged Jolt backend; no PCS, relation, or transcript executed.',
        'manifest_overlay': 'Isolated backend dependency manifest; remove optional Akita/bootstrap, BN254 and parallel edges; unchanged arithmetic source.',
        'rustc': subprocess.check_output(['rustc', '--version'], text=True).strip(),
    }
    (out / 'research-arithmetic.receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
