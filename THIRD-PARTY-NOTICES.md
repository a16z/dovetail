# Third-party notices

## RustCrypto Keccak round function

The round function in `crates/dovetail-keccak/src/x86.rs` is adapted from the
RustCrypto `keccak` implementation in
[RustCrypto/sponges](https://github.com/RustCrypto/sponges/tree/master/keccak).
Upstream source revision: **revision not recorded**. The currently pinned Cargo
dependency does not establish which revision was used for the adaptation.

The upstream [portable SIMD backend](https://github.com/RustCrypto/sponges/blob/master/keccak/src/backends/simd.rs)
uses the [portable round implementation](https://github.com/RustCrypto/sponges/blob/master/keccak/src/backends/soft.rs).
These links identify the upstream source locations, not a recovered adaptation
revision. The local adaptation replaces portable-SIMD lane operations with
stable `std::arch` intrinsics and transposes states into vectors before the
rounds and back afterwards.

Upstream offers the code under MIT OR Apache-2.0. The MIT licence text and
copyright notice are reproduced below for this adapted code. The captured
upstream `keccak/LICENSE-MIT` has Git blob identity
`3cd1ff74127d9d95dbd87645da1bc3cc3b59475d`; that identifies the notice text only,
not the adapted source revision.

### RustCrypto MIT licence

```text
Copyright (c) 2018-2026 The RustCrypto Project Developers

Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

## mldsa-native AArch64 SHA3 two-state Keccak-f[1600]

The instruction sequence of `keccak_f1600_x2_sha3` in
`crates/dovetail-keccak/src/keccak_x2_sha3_aarch64.rs` is adapted from
`mldsa-native` v2.1.0, file
`mldsa/src/fips202/native/aarch64/src/keccak_f1600_x2_v84a_aarch64_asm.S`, with
call-frame directives removed and the loop label made local. The original
implementation is by Hanno Becker and Matthias Kannwischer, after "Hybrid
scalar/vector implementations of Keccak and SPHINCS+ on AArch64"
(<https://eprint.iacr.org/2022/1243>).

Upstream offers the code under `Apache-2.0 OR ISC OR MIT`. The full upstream
licence file (including ISC, MIT, and Apache-2.0) is vendored at
`crates/dovetail-keccak/third_party/mldsa-native/LICENSE`. The file-header
copyright notices and the MIT licence text are reproduced below.

### mldsa-native MIT licence

```text
Copyright (c) The mlkem-native project authors
Copyright (c) The mldsa-native project authors
Copyright (c) 2021-2022 Arm Limited
Copyright (c) 2022 Matthias Kannwischer

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## leanEthereum/leanVM Keccak GKR reduction

The layer kernels, reverse multiplication-friendly embedding, prover, and
verifier equations in `crates/dovetail-keccak-gkr` (`src/lib.rs`, `src/basis.rs`,
`src/keccak.rs`, `src/kernels.rs`, `src/kernels/neon.rs`, `src/open.rs`,
`src/power.rs`, `src/power/tests.rs`, `src/protocol.rs`, `src/prover.rs`,
`src/prover/aarch64_rows.rs`, `src/prover/bit_passes.rs`, `src/rmfe.rs`, `src/verify.rs`, and
`src/witness.rs`) are adapted from `leanEthereum/leanVM` (`crates/keccak_gkr`
and its verifier) at commit `5bd58de304ed6b4525a59ebdcee6a79f19d83dff`, with
selected changes through commit `dd51f0f5e29461b1ea43f79d8e4bb079265b5ddc`
(`src/rmfe.rs` also names commit `8216589d`, as recorded in its file header,
and `crates/dovetail-keccak-gkr/README.md` records the range above).

The source files carry `SPDX-License-Identifier: MIT OR Apache-2.0`. The
in-tree crate licence files are `crates/dovetail-keccak-gkr/LICENSE-MIT` and
`crates/dovetail-keccak-gkr/LICENSE-APACHE` (which carries
`Copyright 2026 Succinct Labs, Benedikt Bunz, and William Wang` in its
appendix notice). The in-tree MIT licence text is reproduced below.

### leanVM MIT licence

```text
MIT License

Copyright (c) 2026 leanEthereum

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## NIST ACVP FIPS 204 test vector subsets

The National Institute of Standards and Technology (NIST) published the
ACVP test data for FIPS 204. Dovetail includes two subsets. The initial
import on 2026-12-16 included the selected records in these formats.

- The [text fixtures](crates/dovetail-mldsa/tests/acvp/README.md) select
  fields from 93 cases. ACVP-Server revision
  [`a7f283cdc`](https://github.com/usnistgov/ACVP-Server/tree/a7f283cdc87d2d6dd93c1bac59e5622c5f9f8324)
  reproduces the files exactly. The original download revision is unknown.
- The [binary fixtures](crates/dovetail-mldsa/tests/fips204_kats/README.md)
  encode selected key generation and signature verification cases from
  [`c719d09ba`](https://github.com/usnistgov/ACVP-Server/tree/c719d09ba78c58c8a2083f0967c23fafb2e088bc).

Both revisions carry the same [NIST software notice](https://github.com/usnistgov/ACVP-Server/blob/a7f283cdc87d2d6dd93c1bac59e5622c5f9f8324/README.md#license).
The fixture guides list the source hashes and explain the selection and
encoding rules.

```text
NIST-developed software is provided by NIST as a public service. You may use, copy, and distribute copies of the software in any medium, provided that you keep intact this entire notice. You may improve, modify, and create derivative works of the software or any portion of the software, and you may copy and distribute such modifications or works. Modified works should carry a notice stating that you changed the software and should note the date and nature of any such change. Please explicitly acknowledge the National Institute of Standards and Technology as the source of the software.

NIST-developed software is expressly provided "AS IS." NIST MAKES NO WARRANTY OF ANY KIND, EXPRESS, IMPLIED, IN FACT, OR ARISING BY OPERATION OF LAW, INCLUDING, WITHOUT LIMITATION, THE IMPLIED WARRANTY OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, NON-INFRINGEMENT, AND DATA ACCURACY. NIST NEITHER REPRESENTS NOR WARRANTS THAT THE OPERATION OF THE SOFTWARE WILL BE UNINTERRUPTED OR ERROR-FREE, OR THAT ANY DEFECTS WILL BE CORRECTED. NIST DOES NOT WARRANT OR MAKE ANY REPRESENTATIONS REGARDING THE USE OF THE SOFTWARE OR THE RESULTS THEREOF, INCLUDING BUT NOT LIMITED TO THE CORRECTNESS, ACCURACY, RELIABILITY, OR USEFULNESS OF THE SOFTWARE.

You are solely responsible for determining the appropriateness of using and distributing the software and you assume all risks associated with its use, including but not limited to the risks and costs of program errors, compliance with applicable laws, damage to or loss of data, programs or equipment, and the unavailability or interruption of operation. This software is not intended to be used in any situation where a failure could cause risk of injury or damage to property. The software developed by NIST employees is not subject to copyright protection within the United States.
```

These notices cover the adaptations identified above. Other copied components
retain their own notices, and dependencies retain their respective licences.
