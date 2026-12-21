# Keccak GKR chain reduction over GF(2^128)

This crate reduces the Keccak-f[1600] permutations of an ML-DSA batch
to evaluation claims on tables the caller has committed. The caller supplies a
cryptographic challenger and a commitment scheme. A successful `verify_chain` returns obligations;
authenticate every returned claim before accepting.

The layer kernels and the verifier's layer equations are derived from leanVM's
`crates/keccak_gkr` and its verifier at
[`5bd58de3`](https://github.com/leanEthereum/leanVM/tree/5bd58de304ed6b4525a59ebdcee6a79f19d83dff),
with selected kernel changes through
[`dd51f0f5`](https://github.com/leanEthereum/leanVM/tree/dd51f0f5e29461b1ea43f79d8e4bb079265b5ddc).
The crate retains the sixteen-instance reverse multiplication-friendly
embedding and the backwards layers, over the GHASH polynomial-basis field with
a caller-owned challenger.

## The relation

Each record contains a challenge sponge followed by a sampler sponge. ML-DSA-44,
65 and 87 use 7, 7 and 9 challenge absorbs and 1, 2 and 2 sampler permutations,
respectively. A continuation squeeze starts with the full preceding output.
Every permutation occupies two 12-round pieces. The reduction checks all
pieces in twelve layers, with the active prefix padded to a power of two.

The verifier returns three kinds of claim (`ChainClaims`):

- `tops`: the committed lanes of the top state of every piece, as words, at
  one point of record, piece and lane. The prover sends the remaining active
  top lanes before drawing the piece and lane coordinates. Idle slots have
  zero tops and bottoms and use zero iota throughout the reduction.
- `boundaries`: one claim per sponge boundary on the block absorbed there, the
  last one together with the sampler input. All follow the last layer.
- `bottoms`: the initial block, then the challenge cuts and the sampler cuts.
  At an absorb boundary the previous output and the new block contribute to
  the same input. At a squeeze boundary the previous output is the entire input.

A cut state is read twice, as the top of one piece and the bottom of the next;
that double reading is what ties consecutive pieces. The reduction does not
constrain what a block holds: padding, message encoding and the zero capacity
are the caller's weights on the block claims.

## Use the reduction

1. Construct `ChainShape::new(log_records)` for ML-DSA-44, or use
   `ChainShape::with_params(log_records, params)` with one of
   `ChainParams::{ML_DSA_44, ML_DSA_65, ML_DSA_87}`. The supported range is
   64 to 65,536 records.
2. Call `ChainWitness::generate(shape, inputs)` with all permutation input
   states in record-major order. `table` and `top` give the lanes to commit.
3. Bind the commitment and the public statement to the challenger, then
   sample the instance point from it. A point supplied from outside must have
   been sampled uniformly after commitment and be bound explicitly.
4. Call `prove_chain` for the messages and the claims, and replay the messages
   with `verify_chain` on the same shape and point.
   `ChainShape::proof_len()` is the exact number of field elements.
5. Authenticate `tops`, every claim of `boundaries` and `bottoms` against the
   commitment, moving public parts of a block to the target side.

Both entry points bind the protocol domain and the shape before their first
message. Verification checks exhaustion of the message stream itself. The
`Challenger` contract requires uniform challenges conditioned on all prior
observations, with injective and domain-separated observation encodings. A
challenger may attach a work step to the classes of `Draw`; plain draws carry
none. The first lane coordinate of the start point has a class; the piece
coordinates and the other lane coordinates are plain.

## Failure boundaries

A product point in a proper subfield returns `ProveError::SubfieldChallenge`,
a completeness failure with probability at most `2^-64` per layer. The prover
does not resample. Zero coordinates are supported.

The crate states no soundness figure and supplies neither a commitment scheme
nor a zero-knowledge guarantee. The error of the reduction, the work schedule,
the error of the commitment and the authentication of every returned claim are
accounted for by the caller.

## Features and checks

The `prover` feature enables witness generation, Rayon and tracing; without it
the crate is the serial verifier. The `test-hooks` feature exposes the
deterministic `TestChallenger` and the reference chain for tests only.

```sh
cargo test --profile ci --locked -p dovetail-keccak-gkr --all-features
cargo test --release --locked -p dovetail-keccak-gkr --no-default-features
```
