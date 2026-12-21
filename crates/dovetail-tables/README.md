# ML-DSA lane tables

The lane crate defines public key preprocessing, table layouts, and arithmetic
bounds for ML-DSA-44, ML-DSA-65, and ML-DSA-87. The [`dovetail` facade](../dovetail/src/api.rs)
exposes the [statement types](../dovetail-types/src/statement.rs) and
coordinates the [prover and verifier stages](../dovetail/src/protocol).

All three sets are available together. `LaneProfile::new(set, batch_size)`
checks the record count and binds the parameter set before
table allocation. `parallel-verifier` enables parallel public preprocessing.
Enable `prover` to construct private tables. The `parallel` feature includes
both `prover` and `parallel-verifier`.

The [`relation` module](src/relation.rs) defines the bounds, sampler schedule and circuit
descriptors. With `prover`, it also exposes public coefficient rows and their
validation. The [`witness` module](src/witness.rs) requires `prover` and constructs
signature tables and integer witnesses.

## Table layout

`BatchLayout` orders cells by coefficient, padded module index, then record,
with the coefficient in the low bits. The module dimension is the smallest
power of two at least as large as both ranks. Records are never padded.

`BatchBuilder` writes the response and shifted low part in 32-bit cells,
the sign, hint step, wrap, challenge and high part in signed bytes, and one
hint slack per record. `Batch::quotient_witness` borrows these columns.
`Batch::into_quotient_challenge` transfers the challenge allocation and
returns a job that releases the remaining tables.

`SamplerBuilder` checks each record against the native sampler trace.
`Batch::with_sampler` shares the two 16-bit sampler tables after checking
their profile, size and challenge cells. The challenge encoding is `c + 1`.

`RecordKeys` indexes distinct keys by exact bytes. The verifier decodes and
hashes each distinct key even when its evaluation weight is zero. During
[record preparation](../dovetail-prover/src/input.rs), the prover can reuse
repeated key expansions and read stored expansions via `StoredKeys`.

## Export and compare

Use this four-row ML-DSA-44 fixture to check table layout. For aggregate
proofs use the [CLI generator](../../README.md#quick-start).

From the repository root, choose an unused export path. The exporter
overwrites its output. To compare against a separate export, set `reference`
to its path.

```sh
cargo run --release --locked -p dovetail-tables --features prover --example fixture -- export target/mldsa-native.fixture
cargo run --release --locked -p dovetail-tables --features prover --example fixture -- compare target/mldsa-native.fixture "$reference"
```

The [example](examples/fixture.rs) decodes both files, compares every field
and prints `Exact agreement` on success. The [fixture tests](tests/fixture.rs)
also check the native export against the recorded SHA-256 digest.

The exporter generates four signatures under one key, with key seed `[41; 32]`,
messages `aerie/mldsa-lane/s0/row/{i}` for `i = 0..3`, empty contexts, and signing
randomness `[i; 32]`.

## Fixture version 1

The codec lives in [tests/support/mod.rs](tests/support/mod.rs), shared with the
example using a path module. This keeps fixture storage, deterministic challenges
and signing dependencies out of the production API and normal dependency graph.
It stores the existing witness type rather than defining another witness model.

All scalar words and vector lengths are unsigned 64-bit little-endian words.
Signed coefficient values and bounds use two's-complement 64-bit encoding.
Byte strings have a word length followed by bytes. Coefficient vectors have a
word length followed by signed words. The format has these fields, in order:

| Field | Encoding and constraints |
|---|---|
| Header | Eight bytes `MLDSAFX` followed by NUL; version 1; total byte length; parameter 44; draw cap 128; row count |
| Key | Length-prefixed 1,312-byte native key; four vectors of 1,024 centered A coefficients; one vector of 1,024 shifted t1 coefficients |
| Each row | Message (0–4,096 bytes), native signature (2,420 bytes), c (256 coefficients), w1_prime (1,024 coefficients), then nine witness columns |
| Each witness column | Inclusive lower and upper bounds, then 1,024 coefficients; bounds must equal the schema constants |
| Layout | Words 8, 2, log2(rows): coefficient bits, module bits, row bits, all least-significant-first |
| Tables | Nine vectors of rows × 1,024 coefficients in the order below |
| Points | Count (1–16), then dimension and canonical field words for each point |
| Claims | Count (9 × point count), then canonical field words in point-major, table-minor order |

Row counts are powers of two from 1 through 16. This small-instance test format
is independent of production batch admission. Total input is limited to 4 MiB
before parsing. There is no padding in the four-module ML-DSA-44 layout.

Witness column order is `z, w_approx, hints, v, r0, r1, e, s, u`.
Table order is `z, r0, r1, e, s, u, v_lo, v_hi, hints`.
Each table concatenates rows, then modules, then coefficients.
`v_lo = v rem_euclid 32768` and `v_hi = v div_euclid 32768`.
The source bounds are frozen in `BOUNDS`; relation checks additionally enforce
coefficient-specific windows and equations.

Evaluations are multilinear over p = 2^64 − 59, folding adjacent cells at each
least-significant-first point coordinate. Signed integers embed canonically
modulo p. The native export contains all-zero, all-one, alternating Boolean,
all-1/3, and deterministic xorshift non-Boolean points. The 1/3 point is singular
against the all-2 equality anchor: each factor `1 − 2 − 1/3 + 2·2·1/3` is zero.
The explicit point vectors, rather than a PRNG implementation, define comparison
inputs. There is no production challenge override.

## Research export provenance

The [receipt](tests/fixtures/research-44-four-rows.receipt.json) identifies
the external research revision, overlays, exporter and file digests.
The external harness took the keys, signatures, messages and points from
the native export. It recomputed the public tables and witnesses, then
evaluated the tables by summing Boolean-cube equality weights. The native
exporter folds adjacent cells. Both exports agreed on all 45 claims and
were byte-identical for these four rows. The tests compare the native export
with the recorded digest. They do not rerun the external harness.

The [layout tests](tests/s2_tables.rs) repeat those four rows to fill a
256-record batch and compare table cells, public coefficients and challenges.
The [sampler tests](src/challenge/derive/shared_research_tests.rs) check draws,
positions, signs and challenges against signed records. These checks cover components only.
