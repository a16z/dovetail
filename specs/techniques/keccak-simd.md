# Runtime dispatch for Keccak

[`dovetail-keccak`](../../crates/dovetail-keccak/src/lib.rs) processes
independent Keccak-f[1600] states in parallel on one thread. The crate
selects a backend on first use and caches that choice for the process.
All backends produce the same SHAKE256 output.

## Runtime backend selection

| Target | Automatic choice | States per permutation |
| --- | --- | ---: |
| x86-64 with AVX-512F | AVX-512 | 8 |
| x86-64 with AVX2 and no AVX-512F | AVX2 | 4 |
| Apple AArch64 with SHA3 | Hybrid using two SHA3 vector states and one scalar state | 3 |
| Other targets | RustCrypto platform dispatch | Platform dependent |

The platform backend can use SIMD on x86-64 and SHA3 on AArch64.
The crate checks CPU support before calling a target-specific kernel.
The pinned stable Rust toolchain supports the required intrinsics.

## Build and test

Run the permutation tests from the workspace root.

```sh
cargo test --release --locked -p dovetail-keccak
```

## Pin a backend for testing

Enable `test-hooks` to select a backend with
`DOVETAIL_KECCAK_BACKEND`. Use a fresh process for each selection.
This command selects RustCrypto dispatch.

```sh
DOVETAIL_KECCAK_BACKEND=platform \
  cargo test --release --locked -p dovetail-keccak --features test-hooks
```

Use `auto` for automatic selection. The options `avx2` and `avx512`
require x86-64 with AVX2 and AVX-512F respectively. The `hybrid` option
requires AArch64 with SHA3. Unknown or unsupported values cause a panic
in this crate's unit tests. Other builds with the feature fall back to
automatic selection. Builds without the feature ignore the variable.

A pinned backend also applies to the batched hashing and matrix expansion
in `dovetail-mldsa`. The per-key verifier in `dovetail-mldsa-arith` ignores
the variable where it has its own Keccak kernels: on AArch64 with SHA3 and
on x86-64.

## Batching and threads

Each lane processes a separate SHAKE256 stream. The backend creates
no worker threads.

Messages may have different lengths. Contiguous and segmented inputs share one
cursor-driven absorb scheduler. Common full SHAKE256 blocks are permuted
together. Additional full blocks for a longer message use the backend's scalar
permutation before all lanes resume together for padding and squeezing.
