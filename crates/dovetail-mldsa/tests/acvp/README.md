# ML-DSA test vectors from NIST ACVP

All 93 cases in these three text files reproduce data published by the
National Institute of Standards and Technology (NIST). The revision below
reproduces every byte. The original download revision and the reason for
selecting these cases were not recorded.

The tests run all key generation cases with `--features signing`. For
signature generation they run the internal message and external pure
cases. They skip prehash and external-mu signing. Verification covers
internal messages, supplied mu and external pure mode for all three
parameter sets. Passing these tests does not imply NIST certification.

## Reproduce the files

Use the raw `internalProjection.json` files from
[ACVP-Server at `a7f283cdc`](https://github.com/usnistgov/ACVP-Server/tree/a7f283cdc87d2d6dd93c1bac59e5622c5f9f8324).
Check the SHA-256 of each file before parsing it.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [keyGen](https://github.com/usnistgov/ACVP-Server/blob/a7f283cdc87d2d6dd93c1bac59e5622c5f9f8324/gen-val/json-files/ML-DSA-keyGen-FIPS204/internalProjection.json) | 882,437 | `e67ee6540d40e11506c3c4e3b1f79fc1cefcd49820db99fc61f87cc8ba463baf` |
| [sigGen](https://github.com/usnistgov/ACVP-Server/blob/a7f283cdc87d2d6dd93c1bac59e5622c5f9f8324/gen-val/json-files/ML-DSA-sigGen-FIPS204/internalProjection.json) | 8,971,659 | `72dcaf5f69853ca267ccd16af9cb40949786aca0fcfbf05d1ebeba132b93af22` |
| [sigVer](https://github.com/usnistgov/ACVP-Server/blob/a7f283cdc87d2d6dd93c1bac59e5622c5f9f8324/gen-val/json-files/ML-DSA-sigVer-FIPS204/internalProjection.json) | 4,533,178 | `47cdd6314c7f746d02421ffcba89d4dbc7bb875ac49e07a029fdfc26fba55437` |

For each operation, iterate over the following case IDs in order. Read
the test from its group in `testGroups` and use the group's parameters.

- `keygen.kat`: tcId 1, 2, 3, 26, 27, 28, 51, 52, 53.
- `siggen.kat`: tcId 1, 16, 31, 46, 61, 76, 91, 106, 121, 136, 151, 166, 181, 196, 211, 226, 241, 256, 271, 286, 301, 316, 331, 346.
- `sigver.kat`: tcId 1, 2, 3, 5, 7, 16, 17, 18, 20, 21, 31, 32, 33, 34, 35, 46, 47, 49, 51, 55, 61, 63, 64, 65, 72, 76, 77, 79, 80, 81, 91, 92, 93, 94, 95, 106, 107, 108, 112, 115, 121, 123, 124, 126, 129, 136, 138, 139, 141, 143, 151, 152, 155, 157, 160, 166, 167, 168, 169, 172.

Start with `# NIST ACVP ML-DSA-OP-FIPS204 internalProjection (subset)`,
replacing `OP` with the operation in the first column above. Add a blank
line. Write one `field = value` per line in the order below. End every
case with a blank line, including the last case. Use UTF-8 and LF.

- **keyGen** uses `set tcId seed pk sk`.
- **sigGen** uses `set tcId deterministic interface prehash externalMu sk message mu context hashAlg rnd signature`.
- **sigVer** uses `set tcId interface prehash externalMu pk message mu context hashAlg signature passes reason`.

Read `set`, `interface`, `prehash` and `passes` from `parameterSet`,
`signatureInterface`, `preHash` and `testPassed`, respectively. Other
field names match the JSON keys. Omit absent `message`, `mu` and `rnd`
fields. For a missing context, write an empty value after the space
following the equals sign. Preserve the strings exactly and use lowercase
Booleans and decimal case IDs.

Compare the resulting bytes with the committed files. See the
[NIST notice](../../../../THIRD-PARTY-NOTICES.md#nist-acvp-fips-204-test-vector-subsets)
for attribution and the upstream terms.
