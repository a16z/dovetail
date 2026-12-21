# Dovetail architecture

Dovetail proves a batch of pure ML-DSA verifications with empty context.
The verifier reads an ordered public statement and one protocol proof.
The [CLI](specs/mldsa-cli.md) reports whether the implemented checks passed.
The implementation is for research only.
[Section 7](specs/linear-weights.md#7-dovetail-proof-correspondence)
relates the ML-DSA-44 implementation to the paper and gives the separate
argument for ML-DSA-65 and ML-DSA-87.

## Workspace ownership

Start with the [CLI commands](crates/dovetail-cli/src/commands.rs) for files and
receipts. For proof generation and acceptance, follow the
[prover driver](crates/dovetail-prover/src/pipeline/driver.rs) and the
[verifier driver](crates/dovetail-verifier/src/driver.rs). The CLI and the
`dovetail` Rust facade call these drivers independently.

| Crate | Responsibility |
| --- | --- |
| [`dovetail-cli`](crates/dovetail-cli/src/lib.rs) | Commands, file input, optional prover key files, proof bundles and reports |
| [`dovetail`](crates/dovetail/src/api.rs) | Rust facade with per-set aliases, convenience functions and test instrumentation |
| [`dovetail-prover`](crates/dovetail-prover/src/lib.rs) | [Record preparation](crates/dovetail-prover/src/input.rs), [stored keys](crates/dovetail-prover/src/stored_keys.rs), witness construction, proving and proof encoding |
| [`dovetail-verifier`](crates/dovetail-verifier/src/lib.rs) | Statement and proof checks, fresh or retained setup, transcript replay, [public-key evaluation](crates/dovetail-verifier/src/native/schedule.rs) and opening verification |
| [`dovetail-protocol`](crates/dovetail-protocol/src/lib.rs) | Stage outputs, linear claims and transcript operations shared by the prover and verifier |
| [`dovetail-mldsa`](crates/dovetail-mldsa/src/lib.rs) | FIPS 204 verification, bounded witness export and optional signing |
| [`dovetail-mldsa-arith`](crates/dovetail-mldsa-arith/src/lib.rs) | Extension field operations, per-key evaluation and quotient arithmetic for the prover and verifier |
| [`dovetail-tables`](crates/dovetail-tables/src/lib.rs) | Batch layout, public key preprocessing, relation bounds, sampler schedule and private witness tables |
| [`dovetail-hash`](crates/dovetail-hash/src/lib.rs) | SHAKE relation and binary evaluation claims |
| [`dovetail-keccak`](crates/dovetail-keccak/src/lib.rs) | Runtime dispatch for batched Keccak permutations |
| [`dovetail-keccak-gkr`](crates/dovetail-keccak-gkr/src/lib.rs) | Keccak chain reduction to evaluation claims |
| [`dovetail-bit-test`](crates/dovetail-bit-test/src/lib.rs) | Booleanity checks and packed projections |
| [`dovetail-types`](crates/dovetail-types/src/lib.rs) | Parameter sets, bit-table layouts, claim geometry, statement and proof codecs, session binding and transcript labels |
| [`dovetail-proof`](crates/dovetail-proof/src/lib.rs) | Fields, transcript, shared aggregate errors, parallel helpers, reductions and opening verification |
| [`dovetail-proof-prover`](crates/dovetail-proof-prover/src/lib.rs) | Packed commitments and opening proofs for all three sets |
| [`dovetail-commitment`](crates/dovetail-commitment/src/lib.rs) | Commitment presets, installed catalogs and setup admission |
| [`dovetail-catalog`](crates/dovetail-catalog/src/main.rs) | Offline planning, catalog generation and byte comparisons against installed files |

## Entry points

Choose `dovetail::mldsa44`, `dovetail::mldsa65` or `dovetail::mldsa87` before
decoding a statement. For example, `use dovetail::mldsa65 as engine;` gives
you `engine::Statement`, `engine::VerifierSetup` and `engine::verify`.
You can use all three modules in one process.

Each [facade module](crates/dovetail/src/api.rs) binds the statement, setup,
prover and verifier to one [parameter marker](crates/dovetail-types/src/params.rs).
The compiler specializes the fixed-width kernels for that set.

### Direct Rust callers

Use `dovetail_types::StatementFor<P>` for an owned statement or
`StatementViewFor<'_, P>` for a borrowed view. Choose `MlDsa44`, `MlDsa65`
or `MlDsa87` for `P`.

- To prove, import `dovetail_prover::Prove` and the marker from `dovetail_types`.
  For example, `MlDsa65::prove_with_stored_keys(statement.into(), signatures, None)`
  takes one signature per record in order. The result contains the proof bytes
  and distinct key count.
- To verify, use the matching [verifier module](crates/dovetail-verifier/src/lib.rs),
  such as `dovetail_verifier::mldsa65`. Call `verify` for an owned statement or
  `verify_admitting` for a view and a separate `Refusal::Key` error. To reuse
  setup, call `VerifierSetup::new(records)` once and pass the setup to
  `verify_with_setup` or `verify_admitting_with_setup` for that set and count.

### Migrating pre-release Rust callers

Use the per-set modules for ordinary calls. For generic code, import the marker
and `ParamSet` from `dovetail::params`. Use `P::ROSTER` and `P::LAYOUT` for
dimensions and `StatementFor<P>` for an owned statement. The library no longer
re-exports internal stage modules or a build-selected layout.

The three modules share `profile::AggregateProfile`, `protocol::Refusal` and
`VerificationReport`. With `prover`, they also share `ProverOutput`.
If you implemented a local trait separately on each module’s result type,
keep one implementation. Statements and verifier setups remain distinct
types for each set. This change affects Rust imports and trait implementations.
The v1 statement and proof encodings are unchanged.

### Features

The [CLI](crates/dovetail-cli/Cargo.toml) defaults to `parallel`. The
[facade](crates/dovetail/Cargo.toml) defaults to verification alone. Both
depend directly on `dovetail-types` and `dovetail-verifier`.

- `prover` adds `dovetail-prover` and `dovetail-proof-prover`.
- `parallel-verifier` enables the [verifier's parallel kernels](crates/dovetail-verifier/Cargo.toml)
  without enabling proving. If the proving backend is present, it also enables
  `dovetail-proof-prover/parallel-cpu`.
- `parallel` enables both features and the [prover's parallel kernels](crates/dovetail-prover/Cargo.toml).

Direct callers select `dovetail-prover/parallel` and
`dovetail-verifier/parallel-verifier` independently. Both drivers use
[`dovetail-protocol`](crates/dovetail-protocol/src/lib.rs) for shared stage
operations. The `prover` feature of `dovetail-proof` enables reduction helpers
without the commitment backend.

### CLI dispatch

The [binary](crates/dovetail-cli/src/main.rs) parses commands with
[`args`](crates/dovetail-cli/src/args.rs) and selects the engine with
`--parameter-set` (default `44`). The CLI library shares `dovetail_cli::args`
across sets. Each set module, such as `dovetail_cli::mldsa65`, exposes
`public` and `verify`. With `prover` it also exposes `input`,
`key_file` and `prove` and uses `bundle` to publish files. The generator
and proof regression tests share [`figures.rs`](crates/dovetail-cli/src/figures.rs).
On Linux, [the CLI](crates/dovetail-cli/src/main.rs) adds huge page
diagnostics to proof receipts. The optional `trace` feature enables Chrome
traces for the [paper stage measurements](bench/README.md#measure-prover-and-verifier-stages).

The [aggregate statement](crates/dovetail-types/src/statement.rs)
holds ordered public keys and messages. The [input module](crates/dovetail-cli/src/input.rs)
encodes signed batches with `SignedInput`. The prover reads the signature
bytes through `BorrowedSignedInput`. During proving,
[record admission](crates/dovetail-prover/src/input.rs) uses the
[witness code](crates/dovetail-tables/src/witness.rs) to populate tables.
The [relation](crates/dovetail-tables/src/relation.rs) defines bounds and
descriptors for both roles. Its coefficient rows require `prover`.

| Command | Production call |
| --- | --- |
| [`expand-keys`](crates/dovetail-cli/src/key_file.rs) | `dovetail_prover::stored_keys::write_for` |
| [`prove`](crates/dovetail-cli/src/prove.rs) | `Prove::prove_with_stored_keys` on the selected marker |
| [`verify`](crates/dovetail-cli/src/verify.rs) | `verify_admitting` in the selected verifier module |
| `verify --setup-timing apart` | `VerifierSetup::new` before timing, then `verify_admitting_with_setup` |

The marker selects the dimensions of [`prove_batch_for`](crates/dovetail-prover/src/pipeline/driver.rs).
The [production stage calls](crates/dovetail-prover/src/pipeline/stages.rs)
use [`NoHooks`](crates/dovetail-prover/src/hooks.rs). The selected verifier
module calls [`verify_for`](crates/dovetail-verifier/src/driver.rs) with
fresh or retained setup.

### Before the first transcript message

1. After loading the profile for the selected set, the prover can prepare the commitment scheme alongside key admission and signature processing in `input::RecordRowsFor::write_slices` before committing the early witness table $G$.
2. The verifier starts at `wire::ProofEnvelope::decode_for`, checks supported sizes and loads the profile for the statement's record count.
3. The verifier admits keys with `RecordKeys::for_verifier` and computes message representatives from key hashes and messages.
   Both sides use the ordered key hashes, the public header and length-prefixed messages to compute the [ParallelHash256 statement digest](specs/linear-weights.md#public-statement-and-digest).
   The prover computes it alongside witness preparation. The verifier hashes the public keys itself and computes the digest alongside the message representatives.
   `StatementViewFor::digest` computes the same value for standalone callers.
4. The verifier checks the record count, 32-byte statement digest and setup manifest digest against the envelope before decoding the body and opening the channel.
5. Both sides open the channel on `binding::session_statement`, which encodes the set, format and transcript versions, record count, manifest digest, statement digest and length-prefixed work schedule. The session statement occupies 123 bytes, including the 38-byte schedule.

### Channel order

The [prover adapter](crates/dovetail-prover/src/opening.rs) calls
[`dovetail-proof-prover`](crates/dovetail-proof-prover/src/opening.rs) to commit
the packed bits and prove the joint opening. The
[verifier adapter](crates/dovetail-verifier/src/opening.rs) calls
[`dovetail-proof`](crates/dovetail-proof/src/opening.rs) to receive both
commitments and check the joint opening with fresh or retained setup.

| Stage | Prover | Verifier | Transcript order |
| --- | --- | --- | --- |
| 1. Early commitment | [`send_g`](crates/dovetail-prover/src/opening.rs) | [`receive_g`](crates/dovetail-verifier/src/opening.rs) | The first channel message commits to $G$. |
| 2 and 3. Hash | [`prove_hash_and_bridge_for`](crates/dovetail-prover/src/hash/prover.rs) | [`verify_hash_and_bridge_for`](crates/dovetail-verifier/src/hash/bridge.rs) | Keccak GKR and binary claim batching precede the single-point parity bridge that supplies the F8 target. |
| 4. Module congruence | [`prove_native_sumcheck_for`](crates/dovetail-prover/src/native/prover.rs) | [`verify_native_rounds_for`](crates/dovetail-verifier/src/native/rounds.rs) | After the parity bridge come the native draw, a wide round, quadratic rounds, terminal values and a pair draw that, together with the block and slot challenges, determines the column weights. |
| 4 (continued). Late commitment | [`compute_slices_for`](crates/dovetail-prover/src/arithmetic/witness.rs), [`commit_v`, `send_v`](crates/dovetail-prover/src/opening.rs), [`send_clear_for`](crates/dovetail-prover/src/native/prover.rs) | [`receive_v`](crates/dovetail-verifier/src/opening.rs), [`receive_clear_for`](crates/dovetail-verifier/src/native.rs) | The commitment to the quotient and residue slices $V$ precedes six clear quotients. |
| 5. First reduction and UseHint | [`prove_arithmetic_for`](crates/dovetail-prover/src/arithmetic/prover.rs) | [`verify_arithmetic_rounds_for`](crates/dovetail-verifier/src/arithmetic/replay.rs), [`finish_verify_arithmetic_for`](crates/dovetail-verifier/src/arithmetic/terminal.rs) | The reduction and challenge claims precede the UseHint point and combining scalars. |
| 6. SampleInBall memory | [`prove_sampler_after_arithmetic`](crates/dovetail-prover/src/sampler/prover.rs) | [`verify_sampler_for`](crates/dovetail-verifier/src/sampler/replay.rs), [`PendingSamplerCheck::finish`](crates/dovetail-verifier/src/sampler.rs) | The read check uses the arithmetic stage's challenge claim before the slot and product checks. |
| 7. Second reduction and bit test | [`prove_bit_test_for`](crates/dovetail-prover/src/bit_test/prover.rs) | [`verify_bit_test_for`](crates/dovetail-verifier/src/bit_test/replay.rs) | One sum-check combines the linear claims, six residue ties, filler checks and bit test projections into opening claims for $G$ and $V$. |
| 8. Batched opening | [`OpeningSet::open`](crates/dovetail-prover/src/opening.rs) | [`OpeningVerifier::fresh` or `retained`](crates/dovetail-verifier/src/opening.rs) | One Akita opening combines the negated bit evaluations of $G$ and $V$ with weights $1$ and $\zeta$ from a single draw. |
| Completion | [`ProofEnvelope::encode_for`](crates/dovetail-prover/src/pipeline/driver.rs) | [`channel.check_eof()`](crates/dovetail-verifier/src/driver.rs) | The prover packages the hash proof and native stream, and the verifier requires the stream to end exactly. |

### Work outside the channel

The native terminal equation also requires a pass over distinct public keys.
With several workers the verifier starts the pass after native replay.
With one worker it queues the pass after the sampler alongside the bit test
and opening. Without a pool it runs the pass after the bit test and opening.
The verifier returns a report only when both the key pass and the channel checks succeed.

## Wire, labels and pins

- [wire.rs](crates/dovetail-types/src/wire.rs) defines the outer magic `DOVETAIL-PROOF\0\0`, body magic `PROOF-V1` and per-set channel domains.
  The body stores the length-prefixed hash proof before the length-prefixed native stream, while the hash stage runs between the commitments to $G$ and $V$.
- The [aggregate codec](crates/dovetail-types/src/codec.rs) handles the shared header.
  The [hash codec](crates/dovetail-types/src/wire/hash.rs) handles the `HASH-V1\0` frame.
- [Session binding](crates/dovetail-types/src/binding.rs) and the
  [work schedule](crates/dovetail-proof/src/work.rs) determine the session bytes
  in [section 0](specs/linear-weights.md#0-envelope-statement-digest-and-session).
- [Protocol labels](crates/dovetail-types/src/labels.rs) distinguish the two commitments and the native reduction, arithmetic, sampler and bit test events by parameter set. Stage 7 adapts the FastBool bit test. Its v1 transcript labels start with `bit-test/`.
- [Shared layouts](crates/dovetail-types/src/bit_table) define the slice geometry and derive the roster for each set. [The linear claims](crates/dovetail-protocol/src/claims.rs) use the resulting indices.
- [ProofProfile::load](crates/dovetail-commitment/src/mldsa/protocol/profile.rs) checks the SHA-256 digests of the embedded catalogs and prefix registries.
  Each [parameter set](crates/dovetail-commitment/src/mldsa/catalogs) has a `pins.rs` file and one directory per power of two from 256 through 65,536.
- [Cargo.toml](Cargo.toml) pins Akita to `e70338cdad5a6e664aa6af0f4f8e2fabc2f79d0f`.
  [Setup admission](crates/dovetail-commitment/src/mldsa/admission.rs) uses that revision
  unless the build sets `MLDSA_LINKED_BACKEND_REVISION`. The loader rejects a
  mismatched revision. It cannot detect patched or vendored code that retains the pin.

## Benchmark inputs

The [runner](bench/run.py) uses the CLI's [signed input generator](crates/dovetail-cli/examples/generate_signed_input.rs)
and invokes `prove` and `verify` as separate processes. It checks
[receipts](specs/mldsa-cli.md#reports-and-exit-codes) and file digests.
The [native comparator](bench/native/README.md) reads the same signed input.
The [table fixtures](crates/dovetail-tables/README.md#export-and-compare)
use a separate format for component tests.

## Test map

See [command tests](CONTRIBUTING.md#command-tests) for runnable examples.

- The [standalone consumer check](scripts/check_verifier_consumer.sh) builds
  the facade and CLI together, then builds a separate consumer with only
  `dovetail-types` and `dovetail-verifier` as direct dependencies. For all three
  sets the direct consumer runs setup checks and type-checks the verification
  calls without generating a proof. The script checks the serial and parallel
  dependency graphs of the direct consumer and the verifier-only CLI.
- [Aggregate tests](crates/dovetail/src/protocol/tests.rs) cover round trips, statement binding, rejection order and reuse of verifier setup.
  With `prover`, these facade unit tests use [prover observers](crates/dovetail/src/protocol/prover/hooks.rs)
  and an [instrumented verifier](crates/dovetail/src/protocol/verifier/instrumented.rs).
  The three suites run in `dovetail::protocol::tests::mldsa44`,
  `dovetail::protocol::tests::mldsa65` and `dovetail::protocol::tests::mldsa87`.
  [Rust CI](.github/workflows/rust.yml) balances the aggregate tests across six jobs.
- [Wide-set tests](crates/dovetail/tests/wide_protocol.rs) exercise real signatures, damaged streams and foreign parameter sets through the public API.
- [Protocol proof pins](crates/dovetail-cli/src/prove.rs) exercise both production drivers and compare distinct-key proof lengths and SHA-256 digests for each set at all nine [installed sizes](specs/linear-weights.md#public-matrices).
  Filter on `mldsa65::commands::prove::proof_vectors` for ML-DSA-65 alone.
  The tests generate the same inputs as the benchmark runner. The 256-record case runs by default. Use `cargo test --profile ci -p dovetail-cli --lib proof_vectors -- --include-ignored --test-threads=1` to check every pinned proof.
- The ignored [wide CLI round trips](crates/dovetail-cli/tests/support/dispatch.rs) read `DOVETAIL_WIDE_DISTINCT_<records>_INPUT`.
  Filter on `mldsa65::` or `mldsa87::` to match the input. Set `DOVETAIL_WIDE_VERIFIER` to test a separate verifier binary.
- The [aggregate test](crates/dovetail/src/protocol/binding_tests.rs) pins the session domain. The [binding tests](crates/dovetail-types/src/binding.rs) check the work schedule encoding.
- The separate [dovetail-mldsa-fuzz workspace](crates/dovetail-mldsa/fuzz/Cargo.toml) defines `pubkey_parse` and `signature_parse` targets.
