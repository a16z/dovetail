# FIPS 204 ACVP Known-Answer Vectors (Commit-Pinned Subset)

The source files are the NIST `usnistgov/ACVP-Server` JSON vectors at
commit `c719d09ba78c58c8a2083f0967c23fafb2e088bc`.

- `https://raw.githubusercontent.com/usnistgov/ACVP-Server/c719d09ba78c58c8a2083f0967c23fafb2e088bc/gen-val/json-files/ML-DSA-sigVer-FIPS204/prompt.json`
  (3,233,913 bytes, sha256 `c079f98addbde09bb8a577fa37683fa592a32e82ea116f1de21c91eda8c8c9bb`)
- `https://raw.githubusercontent.com/usnistgov/ACVP-Server/c719d09ba78c58c8a2083f0967c23fafb2e088bc/gen-val/json-files/ML-DSA-sigVer-FIPS204/expectedResults.json`
  (13,956 bytes, sha256 `09404115e6ae01df4d7da39d26923f5e7d0f4f4aa8337968e06151ec322e4013`)
- `https://raw.githubusercontent.com/usnistgov/ACVP-Server/c719d09ba78c58c8a2083f0967c23fafb2e088bc/gen-val/json-files/ML-DSA-sigVer-FIPS204/internalProjection.json`
  (4,641,144 bytes, sha256 `4854f7925098fab1a5d934ad9d18c7173588257fded326749977630d5fe9173a`)
- `https://raw.githubusercontent.com/usnistgov/ACVP-Server/c719d09ba78c58c8a2083f0967c23fafb2e088bc/gen-val/json-files/ML-DSA-keyGen-FIPS204/prompt.json`
  (10,062 bytes, sha256 `e452891e6849605ece0dedaf0d4cd216cda283abd950d7503921e7b46a3f7953`)
- `https://raw.githubusercontent.com/usnistgov/ACVP-Server/c719d09ba78c58c8a2083f0967c23fafb2e088bc/gen-val/json-files/ML-DSA-keyGen-FIPS204/expectedResults.json`
  (873,632 bytes, sha256 `2de20e48f07d0e3895b84197917f564504670f17c368a36eae1eed4bc20dbf85`)
- `https://raw.githubusercontent.com/usnistgov/ACVP-Server/c719d09ba78c58c8a2083f0967c23fafb2e088bc/gen-val/json-files/ML-DSA-keyGen-FIPS204/internalProjection.json`
  (882,437 bytes, sha256 `d4f2771fcb883f8cb77503b6e10416b0e2d4f7c20f5cd4998fa387a3b8ac9c8c`)

## Rebuilding the binary fixtures

1. Check the six source files against the sizes and SHA-256 digests above.
   For each operation, check that all three files have the same groups and
   tests in the same order by `tgId` and `tcId`. Each test field in
   `prompt.json` and `expectedResults.json` must match the corresponding
   value in `internalProjection.json`.
2. Apply the selection rule below to `internalProjection.json`. Preserve
   group order and sort the selected cases within each group by `tcId`.
   Use `parameterSet` for the set ID and `testPassed` for the verdict.
3. Encode the records in the binary format below. Decode hex strings to
   bytes and encode `reason` as UTF-8. Use an empty byte slice for any
   absent `message`, `context`, `mu` or `reason`. Use `ACVPSVP1` for pure
   sigVer, `ACVPSVM1` for external-mu sigVer and `ACVPKGN1` for keyGen.
4. Check the case IDs, counts and file sizes below and compare each binary's
   SHA-256 digest with `SHA256SUMS.txt`.

## Selection rule

For rejecting sigVer cases, `hint_decode_class` runs FIPS 204 Algorithm 21
(`HintBitUnpack`) on the signature's trailing $\omega + k$ hint bytes and
returns the first failure in order: `invalid_length` (signature length does not
match the parameter set), `hint_counts` (cumulative end index decreases or
exceeds $\omega$), `hint_order` (hint indices within a polynomial are not
strictly increasing), `hint_padding` (non-zero byte in the unused tail before
the $k$ cumulative counters), or `well_formed`.

- `sigver_pure.bin` (227,349 bytes, 22 cases): pure external-interface groups
  `tgId = 1` (ML-DSA-44), `tgId = 3` (ML-DSA-65), `tgId = 5` (ML-DSA-87). In
  ascending `tcId` order per group: all 3 accepting cases, plus the first
  rejecting case for each distinct `(reason, hint_decode_class)` pair.
  - ML-DSA-44: tcId 1, 2, 3, 4, 5, 6, 7.
  - ML-DSA-65: tcId 31, 32, 33, 36, 37, 43, 44.
  - ML-DSA-87: tcId 61, 62, 63, 65, 66, 70, 73, 75.
- `sigver_extmu.bin` (103,581 bytes, 19 cases): internal external-mu groups
  `tgId = 7` (ML-DSA-44), `tgId = 9` (ML-DSA-65), `tgId = 11` (ML-DSA-87). In
  ascending `tcId` order per group: the first 2 accepting cases, plus the first
  rejecting case for each distinct `(reason, hint_decode_class)` pair.
  - ML-DSA-44: tcId 91, 94, 95, 96, 97, 98, 100.
  - ML-DSA-65: tcId 121, 122, 123, 125, 126, 127.
  - ML-DSA-87: tcId 151, 152, 154, 157, 158, 162.
- `keygen.bin` (52,521 bytes, 9 cases): `tgId = 1` (ML-DSA-44), `tgId = 2`
  (ML-DSA-65), `tgId = 3` (ML-DSA-87), first 3 of 25 cases per group in
  ascending `tcId` order (tcId 1, 2, 3; 26, 27, 28; 51, 52, 53).

In total, 41 of the 90 cases in the six selected sigVer groups (out of 180
cases across all 12 groups in `ML-DSA-sigVer-FIPS204`) and 9 of the 75 cases
in `ML-DSA-keyGen-FIPS204` (3 of 25 per parameter set) are embedded.

## Not covered by this fixture subset

- `BoundedVerifyingKey::prepare`: no accepting NIST sigVer case runs through
  `prepare` for any parameter set. `BoundedVerifyingKey::prepare` fixes the
  empty context (`ctx = b""`), whereas all 9 accepting cases in the upstream
  pure external-interface sigVer groups (`tgId = 1, 3, 5`) carry a non-empty
  context. In default builds, the suite calls `prepare` as a refusal control on
  those non-empty-context signatures (plus synthetic $t_1 = 0$ accepting
  controls in `src/fips204_kat_internals/rejections.rs`); under the optional
  `signing` feature, `src/fips204_kat_internals/rejections.rs` signs empty-context
  messages with all 9 official NIST `keygen.bin` keypairs (3 per parameter set),
  verifies accepting and rejecting rows through `BoundedVerifyingKey::prepare`,
  and wraps each accepted record in `PreparedBatch::new` (refusal rows for
  `PreparedBatch::new` live in `src/bounded.rs`). End-to-end NIST sigVer
  acceptance and refusal are
  tested through `scheme::verify`, `ExpandedVerifyingKey::verify`, and
  `ExpandedVerifyingKey::verify_with_mu`.
- `ML-DSA-sigGen-FIPS204`: no sigGen vectors are included here.
- Internal-interface sigVer without external $\mu$ (`tgId = 8, 10, 12`,
  `externalMu = false`): not included in this subset.
- `keygen_internal`: key generation against `keygen.bin` runs only when the
  optional `signing` feature is enabled. In a default (verification-only) build,
  the keyGen tests check public-key sizes, decoding, round-tripping, and $tr$,
  and call no key generation.
- Pre-hash (`HashML-DSA`, `tgId = 2, 4, 6`): not supported by this crate and
  left out of the embedded fixtures.
- Response norm bound and hint-count refusals: no raw case in `sigver_pure.bin`
  or `sigver_extmu.bin` (and none of the 180 cases in the pinned upstream
  `ML-DSA-sigVer-FIPS204` file) violates $\|z\|_\infty < \gamma_1 - \beta$ or
  triggers `Error::NonCanonical("hint counts")`. Targeted rejection rows for
  ML-DSA-44, ML-DSA-65, and ML-DSA-87 live in
  `src/fips204_kat_internals/rejections.rs`.
  - Rows derived from the accepting stored NIST sigVer cases: norm bound at
    $\pm(\gamma_1 - \beta)$ and $\pm(\gamma_1 - \beta - 1)$ at the first, one
    interior and the last coefficient of every polynomial of the response,
    exact $\omega$ and $\omega + 1$ hints, cumulative hint-count refusals,
    duplicate hint positions, context length $> 255$ (for one message and in
    a batch of message representatives), short and long key/signature
    lengths, wrong $\tilde{c}$ length, bad $w_1$ shape/range.
  - Rows derived from `keygen.bin`: `prover` stored-key acceptance and
    rejection rows, and `signing` secret-key length rejections.
  - Synthetic rows: the same norm-bound values at the same positions on
    $t_1 = 0$ keys in `rejections.rs`, quotient checks in
    [the arithmetic tests](../../../dovetail-mldsa-arith/src/quotient_weights/tests.rs), and
    `replay_challenge` capacity bounds on synthetic buffers in
    `src/bounded.rs`.
  - The squeeze block counts 1, 2, 2 of the challenge sampler (ML-DSA-44, 65,
    87) are pinned by literals in `rejections.rs`, in `src/bounded.rs` and in
    `crates/dovetail-tables/src/relation/sampler.rs`.
  - The context check of a batch is the one made when
    `message_representatives_into` (`src/hash.rs`) builds the frames, before
    any chunk; `batch_mu_validate_before_writing` of `tests/batch_hash.rs` and
    a small-batch row in `rejections.rs` hold it in every feature
    configuration, and under `parallel-verifier` two rows over several chunks
    hold that it comes before the first write.
  - The sign-byte check of `replay_challenge` (`src/bounded.rs`) is redundant
    with the draw check: a buffer shorter than 8 bytes gets the same public
    error with or without it. It is kept and carries a private name; the
    capacity test of `src/bounded.rs` pins which check refuses. No
    caller-visible row can isolate it.

## Binary format

Little-endian unsigned integers throughout.

- Header: 8-byte ASCII magic (`ACVPSVP1`, `ACVPSVM1`, or `ACVPKGN1`), then
  `count: u32`.
- SigVer record: `set_id: u8` (`0` = ML-DSA-44, `1` = ML-DSA-65, `2` = ML-DSA-87),
  `passes: u8` (`0` or `1`), `tg_id: u32`, `tc_id: u32`, followed by six
  `u32`-length-prefixed byte slices: `pk`, `message`, `context`, `mu`,
  `signature`, `reason` (UTF-8).
- KeyGen record: `set_id: u8`, `tg_id: u32`, `tc_id: u32`, followed by three
  `u32`-length-prefixed byte slices: `seed`, `pk`, `sk`.

`SHA256SUMS.txt` holds the SHA-256 digests verified by
`src/fips204_kat_internals.rs`. Passing these tests is not NIST validation or
certification.
