# Dovetail specifications

Use the [quick start](../README.md#quick-start) to run a proof and the
[command tests](../CONTRIBUTING.md#command-tests) to check the CLI.

- [CLI reference](mldsa-cli.md) covers signed inputs, key expansion, proof bundles, [JSON receipts and exit codes](mldsa-cli.md#reports-and-exit-codes).
- [Proof format](linear-weights.md#0-envelope-statement-digest-and-session) specifies the header, statement digest, setup manifest and proof envelope.
- [Transcript](linear-weights.md#session-and-work-schedule) gives the session bytes, work schedule, [event labels](linear-weights.md#event-labels) and [order of draws](linear-weights.md#01-order-of-the-stages-on-the-native-channel).
- [Protocol checks](linear-weights.md#1-relation-and-algebra) cover the wide fold, reductions, bit test and opening.
- [Ranges and UseHint](mldsa-digit-range.md) covers bit weights, native module weights and hint boundary cases for each set.
- [Proof correspondence](linear-weights.md#7-dovetail-proof-correspondence) relates the implementation to the paper's ML-DSA-44 theorem and explains the separate argument for ML-DSA-65 and ML-DSA-87.
- [Architecture](../ARCHITECTURE.md) maps each stage to the prover and verifier. [Keccak SIMD](techniques/keccak-simd.md) describes runtime dispatch.

For measurements, start with the [smoke run](../README.md#run-a-benchmark)
and use the [benchmark guide](../bench/README.md) to compare sets or profiles.

## Paper and code notation

| Paper | Implementation |
| --- | --- |
| FastBool | [Bit test](../crates/dovetail-bit-test/src/lib.rs) and [batched sum-check](../crates/dovetail/src/protocol/bit_test_stage.rs) |
| $b$ | $\ell=\log_2 N$ in sections 1 through 5 |
| $E_q=\mathbb F_{q^6}$ | Native extension `Ext6`, written $E$ in the wide fold |
| $E=\mathbb F_{p^2}$ | `Ext2` in the linear, sampler and bit checks |
| $G$, $V$ | Early witness commitment and late quotient and residue commitment |

The paper's theorem covers ML-DSA-44 only. The arguments assume the paper's
oracle model and the hypotheses for the selected opening schedule. The
verifier checks the [implemented conditions](linear-weights.md#6-verifier-check-inventory)
and always reports `production_admitted: false`.
