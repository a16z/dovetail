# dovetail-mldsa

Native FIPS 204 ML-DSA-44, ML-DSA-65 and ML-DSA-87 verification with
read-only arithmetic witness export for Dovetail. The bounded relation accepts
pure mode with empty context, five SHAKE128 blocks per matrix entry plus one
shared continuation, and 1/2/2 SHAKE256 blocks for challenge sampling.
`PreparedBatch::new(set, records)` enforces 1..=65536 records from one parameter
set; `BatchSize` supports streaming hosts.
Native acceptance and trace generation do not establish aggregate proof soundness.

For extension field operations, per-key evaluation and quotient weights, use
[`dovetail-mldsa-arith`](../dovetail-mldsa-arith/README.md). It borrows
the transformed key and uses the [shared primitives](src/primitives.rs)
for matrix expansion, public-key decoding, transforms and reductions.

Default builds are verification-only. The non-default `signing` feature provides
deterministic key generation and caller-randomized signing for tests and benchmarks.
It has no constant-time audit and is not a hardened production signer. Secret
outputs are zeroizing owners; callers must erase their input seeds and key buffers.
HashML-DSA, prehash signing and external-mu signing are unsupported.

`cargo test --release -p dovetail-mldsa --all-features` checks the retained
ACVP keyGen, pure/internal sigGen and sigVer cases against fixed NIST vectors.
See `tests/acvp/README.md` for provenance and supported selections.
