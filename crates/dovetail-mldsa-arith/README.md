# dovetail-mldsa-arith

The Dovetail verifier and prover share the following modules for all three
ML-DSA parameter sets. Import them from `dovetail_mldsa_arith`.
The aggregate API remains in `dovetail`.

| Module | Purpose |
| --- | --- |
| [`extension`](src/extension.rs) | Degree-six extension field operations and folds |
| [`perkey`](src/perkey.rs) | Streamed evaluation of distinct public keys |
| [`quotient_bridge`](src/quotient_bridge.rs) | Quotient bounds and conversion to column weights |
| [`quotient_native`](src/quotient_native.rs) | Packed keys, prepared weights and key sums |
| [`quotient_weights`](src/quotient_weights.rs) | Sampling and evaluation of quotient functionals |

Default builds include the verifier operations. Enable `prover` for the wide
round kernels. [`dovetail-mldsa`](../dovetail-mldsa/README.md) supplies
the FIPS 204 primitives. Arithmetic tests enable its `test-utils` feature.
Neither arithmetic configuration requests signing.

Run the arithmetic tests from the workspace root.

```sh
cargo test --release --locked -p dovetail-mldsa-arith
cargo test --release --locked -p dovetail-mldsa-arith --features prover
```
