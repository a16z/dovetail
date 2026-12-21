# Binary hash relation

The aggregate fixes the commitment to G and the data determining every public
message representative before calling `prove_in_bound_session` or
`verify_in_bound_session`. Both use the caller's challenger for the chain and
dense reductions. They bind the ordered claims before returning them for
batching and the parity bridge. The aggregate checks Booleanity and filler
cells and authenticates the hash slices in the joint opening.

All three parameter sets are available together. Import `dovetail_hash::mldsa44`,
`dovetail_hash::mldsa65` or `dovetail_hash::mldsa87` and use that module's
`Profile`, `HashProof`, `claims` and entry points together. For example,
`use dovetail_hash::mldsa65 as hash;` selects `hash::verify` and
`hash::layout::SELECTED` for ML-DSA-65. The free layout maps and constants
such as `layout::BITS` retain their ML-DSA-44 meanings in every module.

## Features and checks

The default build verifies the binary SHAKE relation. Use `parallel-verifier`
for parallel public query accumulation. The prover uses Rayon whenever
`prover` is enabled. Tests that use the deterministic challenge tape also
require `test-hooks`.

From the repository root, run the [prover tests and strict Clippy](Makefile).
The tests run once with the default pool and once with one worker.

```sh
make -C crates/dovetail-hash test
```
