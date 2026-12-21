# Dovetail v1 proof format and reductions

[Section 0](#0-envelope-statement-digest-and-session) specifies the bytes
that the prover and verifier share. Sections 1–6 describe the checks with
ML-DSA-44 dimensions unless stated otherwise. [Section 7](#7-dovetail-proof-correspondence)
relates those checks to the paper and gives the separate conditional
argument for ML-DSA-65 and ML-DSA-87. The paper calls the bit test FastBool.
See the [notation table](README.md#paper-and-code-notation) for field names.

## Public matrices

The [profile loader](../crates/dovetail-commitment/src/mldsa/protocol/profile.rs)
selects one catalog and one prefix registry for the expected parameter set
and record count. It constructs the Akita setup seed with
`AkitaSetupSeed::shake128_paged_v1(sample_akita_setup_seed().seed)`.
The [admission checks](../crates/dovetail-commitment/src/mldsa/admission.rs)
require the expected seed, prefix slots and canonical encoding.
The [pinned Akita revision](../Cargo.toml) defines the page streams and
sampling algorithms. The prover and verifier derive the matrices locally.

The three sets share matrix dimensions through 32,768 records. At 65,536
records ML-DSA-65 and ML-DSA-87 use wider blocks for $G$. The inner matrix for $V$ always uses $p=2^{64}-59$. The
inner matrix for $G$ uses $p$ or $q'=8{,}404{,}993$. The table gives each
matrix's output rank, input width and ring degree, followed by the number
of live $G$ blocks for ML-DSA-44, ML-DSA-65 and ML-DSA-87 in that order.
The [installed catalogs](../crates/dovetail-commitment/src/mldsa/catalogs)
specify these values separately for each set.

| Records | $G$ modulus | $G$ rank × width × degree | $V$ rank × width × degree | Live $G$ blocks (44 / 65 / 87) |
| ---: | --- | ---: | ---: | ---: |
| 256 | $p$ | 2 × 256 × 512 | 1 × 64 × 512 | 141 / 191 / 249 |
| 512 | $p$ | 2 × 256 × 512 | 1 × 64 × 512 | 282 / 382 / 498 |
| 1024 | $q'$ | 2 × 512 × 1024 | 1 × 256 × 512 | 141 / 191 / 249 |
| 2048 | $q'$ | 2 × 512 × 1024 | 1 × 256 × 512 | 282 / 382 / 498 |
| 4096 | $q'$ | 4 × 4096 × 512 | 1 × 512 × 512 | 141 / 191 / 249 |
| 8192 | $q'$ | 2 × 2048 × 1024 | 2 × 1024 × 512 | 282 / 382 / 498 |
| 16384 | $q'$ | 2 × 2048 × 1024 | 2 × 1024 × 512 | 564 / 764 / 996 |
| 32768 | $q'$ | 2 × 2048 × 1024 | 2 × 1024 × 512 | 1128 / 1528 / 1992 |
| 65536 (44) | $q'$ | 2 × 2048 × 1024 | 2 × 1024 × 512 | 2256 / n/a / n/a |
| 65536 (65, 87) | $p$ | 2 × 16384 × 512 | 2 × 1024 × 512 | n/a / 764 / 996 |

The small-prime profiles require coefficient bound $507{,}780$.
The [opening checks](../crates/dovetail-commitment/src/mldsa/admission.rs)
limit work below the root to eight bits per step. The first fold's ring
switch permits up to $\max(8,1+\log_2 d)$ bits for inner ring dimension $d$.
These checks constrain the schedule. The binding assumptions, including
those for the rank-two profiles, require separate review.

## 0. Envelope, statement digest and session

Dovetail accepts only v1. The [CLI](mldsa-cli.md) reports
`DOVETAIL-PROOF-V1`. In binary literals, `\0` denotes one zero byte.
All offsets start at zero and exclude the upper endpoint. `LE16`,
`LE32` and `LE64` encode unsigned integers in little-endian order.

### Shared header

The [header codec](../crates/dovetail-types/src/codec.rs) writes 28 bytes.
In domain strings, substitute the two ASCII digits of the set for `{s}`.
In binary fields, encode the set as one byte with decimal value 44, 65 or 87.

| Bytes | Field |
| --- | --- |
| 0..16 | `DOVETAIL-PUBLIC\0` for a statement or `DOVETAIL-PROOF\0\0` for a proof |
| 16..18 | `LE16(1)` format version |
| 18..20 | `LE16(1)` transcript version |
| 20..21 | Set tag, which must match the expected parameter set |
| 21..24 | Pure mode, empty context length and reserved flags, one zero byte each |
| 24..28 | `LE32(N)` for a power of two from 256 through 65,536 records |

The [shared count parser](../crates/dovetail-commitment/src/mldsa/aggregate/sizes.rs)
accepts the same nine [installed counts](#public-matrices) for statements and proofs.

### Public statement and digest

After the public header, write each raw key, `LE32(message length)` and
the message bytes in order. Keys occupy 1,312, 1,952 or 2,592 bytes in set
order. Write every occurrence of a repeated record in full. An empty
message has length zero. Messages may occupy at most $2^{20}$ bytes each
and $2^{24}$ bytes in total. The last record ends at EOF.

For each key, compute `tr = SHAKE256(pk, 64)`. The message representative
is `SHAKE256(tr || 0 || 0 || message, 64)`, with two single-byte zeros.
The prover and verifier reuse the ordered key hashes for the
[statement digest](../crates/dovetail-types/src/statement/digest.rs).

To compute $D$, start with the same 28-byte public header. Append
`tr || LE32(message length) || message` for each record in order,
including repeated keys. Apply ParallelHash256 to these bytes with
8,192-byte blocks, a 256-bit output and the ASCII customization string
`dovetail/mldsa{s}/statement-parallel-hash/v1` without a trailing NUL.
The CLI's `public_sha256` still covers the entire public file, including the raw keys.

### Setup manifest

Let `A` and `P` be the complete installed catalog (`.aks`) and prefix
registry (`.pfx`). The [profile loader](../crates/dovetail-commitment/src/mldsa/protocol/profile.rs)
computes the 32-byte manifest digest $M$ with SHA-256 over the ASCII domain
`dovetail/mldsa{s}/profile/v1` followed immediately by
`LE64(N) || LE64(len(A)) || A || LE64(len(P)) || P`.
Lengths count bytes, including the registry header.

| Registry bytes | Field |
| --- | --- |
| 0..8 | `DOVETAIL` |
| 8..10 | `LE16(1)` |
| 10..11 | Set tag |
| 11..19 | `LE64(N)` |
| 19..59 | Approved Akita revision, 40 ASCII hex digits |
| 59..99 | Linked Akita revision, 40 ASCII hex digits |
| 99..103 | Compressed payload length as `LE32` |
| 103.. | Nonempty Akita prefix registry payload ending at EOF |

### Proof envelope

The [proof codec](../crates/dovetail-types/src/wire.rs) limits the body
to $2^{26}$ bytes and the complete file to $2^{26}+96$ bytes.

| Bytes | Field |
| --- | --- |
| 0..28 | Shared proof header |
| 28..60 | Statement digest $D$ |
| 60..92 | Manifest digest $M$ |
| 92..96 | Body length as `LE32` |
| 96..104 | `PROOF-V1` |
| 104..108 | Hash proof length in bytes as `LE32` |
| 108.. | Hash proof, then `LE32(native length)` and the native stream |

Both parts must be nonempty. Their lengths plus 16 bytes must equal the
body length. The [hash proof](../crates/dovetail-types/src/wire/hash.rs) starts
with `HASH-V1\0`. The permutation vector precedes the reduction vector.
Each has an `LE32` element count and that many 16-byte little-endian
[`Gf128` elements](../crates/dovetail-proof/src/field.rs).
The profile determines both counts. Each frame ends exactly after its
last field.

The [verifier](../crates/dovetail/src/protocol/verifier.rs) checks outer
framing and the installed count before loading the caller's profile.
It checks any prepared setup, admits keys and computes the statement
digest and representatives. It compares the count, $D$ and $M$ in that
order before decoding the body. A mismatch returns `Error::StatementMismatch`.

### Session and work schedule

The [native channel](../crates/dovetail-proof/src/transcript/channel.rs)
uses the protocol tag derived from `dovetail/native-channel/v1`. For the
41-byte domain `d = dovetail/mldsa{s}/signature-aggregation/v1` and the 123-byte
[session statement](../crates/dovetail-types/src/binding.rs) `S`,
the channel instance is `LE64(41) || d || LE64(123) || S` (180 bytes).
The first message commits to $G$. The session binds both digests in
the order below.

| Bytes of `S` | Field |
| --- | --- |
| 0..1 | Set tag |
| 1..5 | `LE16(1)` for format followed by `LE16(1)` for transcript |
| 5..13 | `LE64(N)` |
| 13..45 | $M$ |
| 45..77 | $D$ |
| 77..85 | `LE64(38)` |
| 85..123 | Work schedule |

The [work schedule](../crates/dovetail-proof/src/work.rs) encodes 18
`WorkClass` entries followed by the lift point. Each pair below gives
the class ID and work exponent in decimal, one byte each. The schedule
lists each pair once. The stages determine draw order and repetitions.

```text
 0 1    1 2    2 1    3 3   10 1   11 4   12 3
22 1   23 1   24 3   25 6   26 2   27 1   28 1
29 1   30 1   33 2   37 1   38 9
```

Standalone channels can bind the same bytes under
`dovetail/work-schedule/v1`. The aggregate binds them once in `S`.

### Event labels

For each [event](../crates/dovetail-proof/src/transcript.rs), absorb
`dovetail/event/v1`, `LE32(label length)`, `LE32(payload length)`, the
label and the payload as five messages. Zero-pad each to a multiple of
eight bytes. Labels occupy 1 to 256 bytes and payloads at most 1 MiB.
A `dovetail/challenge/v1` event carries the 32-byte site and one kind byte.

The [stage labels](../crates/dovetail-types/src/labels.rs) have the
form `dovetail/mldsa{s}/{purpose}/v1`. The table groups purposes by use.

| Use | Purpose |
| --- | --- |
| Commitments | `commit-g`, `commit-v` |
| Native reduction | `quotient/challenges`, `quotient/terminal`, `quotient/mix`, `quotient/clear` |
| First reduction | `linear/start`, `linear/leaves` |
| Sampler | `sampler/read`, `sampler/slot` |
| Bit test | `bit-test/header`, `bit-test/projection-seed`, `bit-test/projection-output`, `bit-test/scalars`, `bit-test/terminal` |

The [hash relation](../crates/dovetail-hash/src/relation.rs) uses the
same pattern for `binary-hash-relation`, `dense-binary-source` and
`dense-source-reductions`. The [claim labels](../crates/dovetail-hash/src/claims.rs)
include `chain-tops`, `chain-bottoms` and numbered `chain-boundary-`
labels. Only the standalone relation absorbs representatives under
`public-mu`. The [aggregate adapter](../crates/dovetail/src/protocol/hash_stage.rs)
uses `dovetail/mldsa/{purpose}/v1` without set digits for `hash/field`,
`hash/label`, `binary-claims` and `binary-to-prime/widths`.
The [Keccak chain](../crates/dovetail-keccak-gkr/src/chain.rs) uses
`dovetail/keccak-gkr/chain/v1` for ML-DSA-44 and
`dovetail/keccak-gkr/wide-chain/v1` for both larger sets.
The [sampler](../crates/dovetail/src/protocol/sampler_stage.rs) uses
`dovetail/read/v1` and `dovetail/slot/v1` as polynomial namespaces.

Changes to literals, framing or statement parsing require new session
domains for all three sets, even when a sample encodes identically.
The [binding tests](../crates/dovetail-types/src/binding.rs) pin the
schedule for every set. The [ML-DSA-44 test](../crates/dovetail/src/protocol/binding_tests.rs)
also pins the domain against
sample header values, a representative, an encoded record pair and
written parser rules and the installed record counts. The tests cannot cover every parser change.
The correspondence argument assumes that maintainers follow the
[domain rule](../CONTRIBUTING.md#editing-the-protocol-session-domain).

### 0.1 Order of the stages on the native channel

The following steps use ML-DSA-44 dimensions. Each draw depends on all
earlier channel events. Although the file stores the hash proof first,
the transcript starts with the commitment to $G$.

1. Absorb the commitment to $G$.
2. Run the 12-round Keccak GKR reduction. The hash statement binds the
   relation label, source profile, record count, six shape parameters
   and eight claim labels. The verifier uses its own representatives
   for the public term at the chain bottoms. Absorb the eight binary
   claims and draw eight batching scalars. Each of the $8+\ell$ rounds
   has a message, a work step and a coordinate. Absorb the claimed source
   value and the lift message, then perform nine bits of work and draw
   the bridge point $\xi$.
3. Run the native draw, wide round and quadratic rounds. Absorb the
   terminal values and draw the mixing pair. Absorb the commitment to
   $V$ and the six clear quotients.
4. Draw the $\ell$ record coordinates of $\rho$ and six row weights
   $\rho_r$. Absorb $\tau_{F7}$ and $s_c$, then draw the $10+\ell$
   coordinates of the UseHint point. Each coordinate and row weight
   requires one bit of work. Draw $\varsigma$ and $\alpha_{\rm uh}$,
   run $10+\ell$ rounds and check the leaves and terminal equation.
   Each scalar and round challenge requires three bits of work.
5. Draw the read points (seven slot and $\ell$ record coordinates).
   Absorb $v_r$, then draw $\beta_b$ to combine it with $s_c$. Run the
   read reduction with two bits of work per round and absorb three leaves.
   Draw the six counter coordinates $r_e$ and absorb the sign claim $s'$
   at $(\rho,r_e)$. Draw the zero-check points (seven slot and $\ell$
   record coordinates), seven batching scalars and seven product weights.
   Each point coordinate requires one bit of work. Use four bits for $\beta_b$, four for
   the group of seven scalars and four per product weight. Run the zero check with three bits per round and check the
   leaves and terminal equations.
6. Run the bit test and batched sum-check, verify the joint opening of
   $G$ and $V$ and require the native stream to end.

Every guarded application draw binds its ordered list of sites and kinds
before work. The answer follows without an intervening label. Borrowed
sampler rounds use their round context without another draw label.
Application `Ext2` challenges consume 16 consecutive bytes as two canonical
little-endian 64-bit limbs, including in projection previews. The native
extension $E$ below and the Akita opening have separate codecs.

Work with exponent $g$ uses the exclusive nonce limit $2^{g+7}$.
Every quartic round at every set uses $g=3$ and limit 1024. The projection
seed uses $g=1$ and limit 256. A failed limb check aborts even in a
detached seed preview. A centered overflow or a failed word or group
cap advances the projection search.

The projection search counts every attempted nonce, including a work miss. The
prover tries 0 through 255 on the same pre-work state, stopping at the
first work success that also satisfies the projection caps. It commits
only the winning state. Exhaustion aborts. The stream carries one canonical
unsigned LEB128 nonce and the transcript absorbs the integer as LE64.
Verification checks the supplied candidate only. Two consecutive `Ext2` draws
give the 32-byte projection seed. The α and λ groups use separate work
steps. Each application `Ext2` draw rejects either limb at or above $2^{64}-59$.
Binary challenges retain their binary encoding. The native extension uses
23-bit candidates from little-endian triples in bounded blocks.

Stage 8 opens `G` and `V` in that order with weights $1$ and $ζ$ from
one scheduled Akita root challenge. The [opening configuration](../crates/dovetail-commitment/src/mldsa/protocol.rs)
sets `ROOT_ROW_BATCHING = RootRowBatching::TwoSingletonPowers`.
[The PCS manifest](../crates/dovetail-commitment/Cargo.toml) enables
`akita-config/root-row-powers`. The [profile test](../crates/dovetail-commitment/src/mldsa/protocol/root_bounds.rs)
checks for at least one work bit at the root batching draw. The Akita
schedule determines opening work separately from the application schedule.

### 0.2 Hash source tail for ML-DSA-65 and ML-DSA-87

The [slice layout](../crates/dovetail-types/src/bit_table/set_roster.rs)
allocates 117, 130 and 164 hash slices for 29,888, 33,216 and 41,792
useful bits per record in set order.

For ML-DSA-65 and ML-DSA-87 the hash relation absorbs the chain's padded
piece slot count after the six shape numbers and before the claim labels.
It draws the record point and runs the chain. The dense reduction absorbs
its label, query count ($8$ and $10$, respectively) and targets, then draws
one coefficient per query, a random $16$-coordinate point $u$ and a scale $a$.
It adds $a\,\mathrm{eq}(u,i)$ to the top query's weight at each unused bit
$i$ without changing its target, checking that the tail evaluates to zero at
$u$ and the top query's record point. Each of the $16$ rounds absorbs two
coefficients before its work step and draw. The declared source values
are absorbed last in the dense reduction. At all three sets the bridge
weight covers only live hash slices and the bit test checks filler on the
last such slice, with the dense tail check added only at the two wide sets.

## 1. Relation and algebra

Let $q = 8{,}380{,}417$ and $p = 2^{64} - 59$. The native extension field is

$$E = \mathbb{F}_q[u]/(u^6 - 7),$$

where $u^6-7$ is irreducible over $\mathbb F_q$. The extension tests
check the Frobenius orbit and Rabin's criterion. The
[native codec](../crates/dovetail/src/protocol/native_sumcheck.rs)
encodes the six coordinates in the power basis $1,u,\ldots,u^5$ as
little-endian unsigned 24-bit integers, 18 bytes per element. The reader
rejects any coordinate at least $q$. The protocol uses no `Ext6` inversion.

For $N=2^\ell$ records, the [installed profiles](../crates/dovetail-commitment/src/mldsa/protocol.rs)
admit every integer $\ell$ from 8 through 16. The hash stage permits up to 16 record bits.
The native sum-check and clear-quotient checks impose a separate no-wrap
limit of 16. The following dimensions are for ML-DSA-44.

- Each record $r \in \{0, \dots, N-1\}$ carries ML-DSA-44 public key $(\rho^{(r)}, t_1^{(r)})$ with expanded matrix $\mathbf{A}^{(r)} \in \mathbb{F}_q^{4 \times 4 \times 256}$ in NTT domain and $t_1^{(r)} \in \mathbb{Z}^{4 \times 256}$, and witness vectors $z^{(r)} \in \mathbb{Z}^{4 \times 256}$, $y^{(r)} \in \mathbb{Z}^{4 \times 256}$, $c^{(r)} \in \mathbb{Z}^{256}$.
- The module congruence checked per record is $\mathbf{A}^{(r)} \mathrm{NTT}(z^{(r)}) - \mathrm{NTT}(y^{(r)}) - 2^{13} \mathrm{NTT}(t_1^{(r)}) \odot \mathrm{NTT}(c^{(r)}) \equiv 0 \pmod q$ in $\mathbb{F}_q^{4 \times 256}$.

## 2. Two-slice late commitment group `V`

Each slice contains 256 bits per record. The early group $G$ holds
282, 382 or 498 live slices in set order. Its padded cube has 512 slices.
The late group $V$ occupies two consecutive slices starting at the first
index after the live slices of $G$. For ML-DSA-44 the indices are as follows.

- Slice 282 holds six 35-bit quotients $V_{r,t}\in[-2^{34},2^{34}-1]$.
  Encode each as $V_{r,t}+2^{34}$, using 210 bits in total.
- Slice 283 holds six 23-bit residues $v_{r,t}\in[-2^{22},2^{22}-1]$.
  Encode each as $v_{r,t}+2^{22}$, using 138 bits in total.

Since $282=2\cdot141$, the pair forms an aligned subcube of the unified
cube $U$. The two groups have $17+\ell$ and $9+\ell$ variables.
The verifier combines their evaluations at the unified opening point.

- `G` is opened at $(r^*_i, r^*_t, r^*_{\text{slice}})$ giving $g_G$.
- `V` is opened at $(r^*_i, r^*_t, r^*_{\text{slice}}[0])$ giving $g_V$.
- The unified opening value is

$$u^* = g_G + \mathrm{eq}(r^*_{\text{slice}}[1..9], 141) \cdot g_V.$$

### Filler cells

For ML-DSA-44 the [bit test](../crates/dovetail/src/protocol/bit_test_stage.rs)
uses five pairs of slice index and payload length $(s_k,p_k)$,
namely $(116,192)$, $(280,128)$, $(281,7)$, $(282,210)$ and $(283,138)$.
These correspond to the hash source, sampler, hint slack, quotients and
residues. The multilinear extension of the filler indicator is

$$P_F(s,i)=\sum_k\mathrm{eq}(s,s_k)[i\ge p_k].$$

The indicator is independent of the record. The prover adds $P_F b$
to the Boolean defect $b^2-b$. On filler cells the result is $b^2$,
which forces zero under the bit test's integer bound. The lift claim
F8 covers all 256 positions of the final hash slice, including its
64 filler cells. The other linear claims and residue ties omit filler.

## 3. Native draws and wide-fold sum-check over $E$

Fix the compile-time fold width $M = 2^k$ ($M = 4, k = 2$, requiring $M \le N \le 2^{16}$) and let $Q = N / M = 2^{\ell - k}$. Partition the $N$ records into $Q$ contiguous blocks $r = Mq + m$ ($q \in \{0, \dots, Q-1\}$, $m \in D_M := \{0, \dots, M - 1\}$).

After the hash reduction, binary batch and lift, the transcript draws the native challenges $(\rho_{\text{tail}}, \lambda) \in E^{(\ell - k) + 1024}$ from 27 blocks of 768 bytes each using 23-bit rejection sampling modulo $q$ (with no proof-of-work step on the native draw).

The unscaled weights for each record lie in $E$.

- $U_z^{(r)}[b, s] = \sum_{a=0}^3 \lambda[a, s] \cdot \mathbf{A}^{(r)}[a, b, s]$ for $b \in \{0..3\}$, $s \in \{0..255\}$.
- $U_c^{(r)}[s] = -2^{13} \sum_{a=0}^3 \lambda[a, s] \cdot \mathrm{NTT}(t_1^{(r)}[a])[s]$ for $s \in \{0..255\}$.

Let $L_m(X)$ ($m \in D_M$) be the degree-$(M-1)$ Lagrange basis on $D_M \subset \mathbb{F}_q \subset E$, and let $\tilde{U}_{z,q}(X) = \sum_{m=0}^{M-1} L_m(X) U_z^{(Mq+m)}$ (and similarly $\tilde{Z}_q(X), \tilde{U}_{c,q}(X), \tilde{C}_q(X), \tilde{Y}_q(X)$). The wide round polynomial of degree at most $2M - 2$ is

$$g_{\text{top}}(X) = \sum_{q=0}^{Q-1} \mathrm{eq}(\rho_{\text{tail}}, q)\Bigl(\langle \tilde{U}_{z,q}(X), \tilde{Z}_q(X) \rangle + \langle \tilde{U}_{c,q}(X), \tilde{C}_q(X) \rangle - \langle \lambda, \tilde{Y}_q(X) \rangle\Bigr).$$

Because an honest record satisfies the module congruence individually in $\mathbb{F}_q$, $g_{\text{top}}(m) = 0$ for every $m \in D_M$. In round 0, the prover evaluates and sends only the $M - 1$ off-grid values $g_{\text{top}}(M), \dots, g_{\text{top}}(2M - 2) \in E$ ($18(M - 1)$ bytes, or 54 bytes for $M = 4$), runs `WorkClass::NativeRound` (2 bits), and draws $r_{\text{top}} \in E$. The verifier imposes $g_{\text{top}}(0) = \dots = g_{\text{top}}(M - 1) = 0$ via division-free degree-$(2M - 2)$ Lagrange interpolation at $r_{\text{top}}$ (using precomputed base-field denominator inverses, no inversion in $E$, exact even if $r_{\text{top}} \in \{0, \dots, 2M-2\}$).

The prover then runs $(\ell - k) + 10$ standard degree-2 multilinear rounds over $E$ in order from the most significant bit ($\ell - k$ tail record rounds giving $r_{\text{tail}}$, $2$ block rounds, and $8$ slot rounds giving $r_{\text{low}}$), sending $(c_0, c_2) \in E^2$ (36 bytes) per round with `WorkClass::NativeRound`. Writing $w_{\text{rec}}(Mq + m) = L_m(r_{\text{top}})\,\mathrm{eq}(r_{\text{tail}}, q)$, the prover sends the three terminal values $(Z, Y, C) \in E^3$ (54 bytes), where

$$Z = \sum_{r, b, s} w_{\text{rec}}(r) \mathrm{eq}(r_{\text{low}}, (b, s)) \hat{z}(r, b, s), \quad Y = \sum_{r, b, s} w_{\text{rec}}(r) \mathrm{eq}(r_{\text{low}}, (b, s)) \hat{y}(r, b, s),$$

and $C = \sum_{r, s} w_{\text{rec}}(r) \mathrm{eq}(r_{\text{low}}, (0, s)) \hat{c}(r, s)$. The verifier draws $(\alpha, \alpha') \in E^2$ (two 96-byte rejection blocks, with no work step) and forms the batched target

$$T = Z + \alpha Y + \alpha' C \in E.$$

### Native-stage batching error

In the interactive PIOP model over $E$ (size $q^6$), a nonzero module-congruence defect at record $r^* = M q^* + m^*$ survives the $(\rho_{\text{tail}}, \lambda)$ draw at grid point $m^*$ with probability at most $(\ell - k + 1)/q^6$, the degree-$(2M - 2)$ wide round with probability at most $(2M - 2)/q^6$, the $(\ell - k) + 10$ degree-2 multilinear rounds with probability at most $2(\ell - k + 10)/q^6$, and the $(\alpha, \alpha')$ pair batching with probability at most $1/q^6$, giving total native-stage interactive error

$$\frac{\ell - k + 1}{q^6} + \frac{2M - 2 + 2(\ell - k + 10)}{q^6} + \frac{1}{q^6} = \frac{3\ell + 2M - 3k + 20}{q^6}.$$

For $M = 4$ ($k = 2$), this union-bound sum equals $(3\ell + 22)/q^6$ ($67/q^6$ at $\ell = 15$, $70/q^6$ at $\ell = 16$). The wide round has interactive error $(2M-2)/q^6=6/q^6$.
Each quadratic round contributes $2/q^6$. All $\ell+9$ rounds use a
two-bit `WorkClass::NativeRound` step. The native draw without work $(\ell - k + 1)/q^6 = (\ell - 1)/q^6$ remains the largest single interactive term at every installed $\ell$. Section 7 gives the compiled bound for these draws.

### Fused per-key verifier pass in dot form

After the native replay returns with its pair, the verifier checks wide
dimensions where applicable. With more than one worker it starts the
per-key tasks before deriving column weights and receiving V. With one worker
the verifier queues the ordered pass after the sampler in the same scope
as the bit test and opening. Without a pool the verifier calls the ordered
pass after the bit test and opening finish. All paths check the
expansion budget during the fused pass. A failure through
the sampler takes priority, then a per-key failure, then a bit test or
opening failure. No expanded matrix is retained per key.

Let $\mathrm{eq}_{\text{low}} = \mathrm{eq}(r_{\text{low}}, \cdot) \in E^{1024}$ and $\mathrm{eq}_{\text{low}, 0}(s) = \mathrm{eq}_{\text{low}}[0, s]$. The following vectors are independent of the key.

- $\phi[a, b, s] = \lambda[a, s] \cdot \mathrm{eq}_{\text{low}}[b, s] \in E$ ($16 \times 256$ elements).
- $\psi[a, \cdot] = 2^{13} \cdot \mathrm{NTT}^T\bigl(s \mapsto \lambda[a, s] \cdot \mathrm{eq}_{\text{low}, 0}(s)\bigr) \in E^{256}$ ($4 \times 256$ elements), where $\mathrm{NTT}^T$ is the transpose of the forward ML-DSA NTT over $\mathbb{F}_q$.

Then for each distinct public key $m$,

$$d_z^{(m)} = \sum_{b, s} U_z^{(m)}[b, s] \mathrm{eq}_{\text{low}}[b, s] = \sum_{a=0}^3 \sum_{b=0}^3 \sum_{s=0}^{255} \mathbf{A}^{(m)}[a, b, s] \cdot \phi[a, b, s],$$

$$d_c^{(m)} = -\sum_{s} U_c^{(m)}[s] \mathrm{eq}_{\text{low}, 0}(s) = \sum_{a=0}^3 \sum_{j=0}^{255} t_1^{(m)}[a, j] \cdot \psi[a, j].$$

The [verifier](../crates/dovetail-mldsa-arith/src/perkey.rs) processes up to
16 keys at a time. It expands $\mathbf{A}^{(m)}$ while computing the dot
products, using six 64-bit accumulators per product. It needs no transform
of $t_1^{(m)}$. The portable implementation accumulates each SHAKE128
coefficient as it accepts it. On little-endian AArch64 with NEON and SHA3,
the [pipelined kernel](../crates/dovetail-mldsa-arith/src/perkey/neon/interleaved.rs)
expands a pair of matrix entries while computing the dot product for the
preceding pair.

The verifier accumulates each key's pair $(d_z^{(m)}, d_c^{(m)})$ weighted by $\sigma_m = \sum_{r : \text{key}(r) = m} s_r$ where $s_r = \mathrm{eq}(\rho_{\text{tail}}, \lfloor r/M \rfloor)\, w_{\text{rec}}(r)$ into $\hat{W}_z(r) = \sum_m \sigma_m d_z^{(m)}$ and $\hat{W}_c(r) = \sum_m \sigma_m d_c^{(m)}$. Since $\sum_{m=0}^{M-1} L_m(r_{\text{top}}) = 1$, $\sum_r s_r = \sum_q \mathrm{eq}(\rho_{\text{tail}}, q)\,\mathrm{eq}(r_{\text{tail}}, q)$, and the verifier checks

$$g_{\text{last}} = \hat{W}_z(r) Z - \Bigl(\sum_r s_r\Bigr) \Bigl(\sum_{b,s} \lambda[b,s] \mathrm{eq}_{\text{low}}[b,s]\Bigr) Y - \hat{W}_c(r) C.$$

## 4. First reduction (over $\mathbb{F}_{p^2}$, combined stage)

From $(r_{\text{low}}, \alpha, \alpha')$, the verifier and prover derive key-independent centered column weights $(w_z, w_y, w_c)$ in $[-(q-1)/2, (q-1)/2]$ (`ColumnWeights`) via the forward NTT transpose on the block/slot weights. For each record $r$ and coordinate $t \in \{0..5\}$, the signed integer inner product is

$$I_{r, t} = \langle w_{z, t}, z^{(r)} \rangle + \langle w_{y, t}, y^{(r)} \rangle + \langle w_{c, t}, c^{(r)} \rangle = v_{r, t} + q \cdot V_{r, t},$$

with canonical centered residue $v_{r, t} \in [-(q-1)/2, (q-1)/2] \subset [-2^{22}, 2^{22} - 1]$ and signed quotient $V_{r, t} \in [-2^{34}, 2^{34} - 1]$. The prover commits $(V, v)$ in late group `V`, then sends the six clear quotients $V_{2, t} \in \mathbb{Z}$ (12 little-endian `i32` words in low and high pairs, 48 bytes total, with a nonnegative 31-bit low word and a signed high word) satisfying

$$\sum_{r=0}^{N-1} \sum_{u=0}^{5} \Omega_r^{(t, u)} v_{r, u} = T_t + q \cdot V_{2, t} \quad \text{in } \mathbb{Z},$$

where $\Omega_r^{(t, u)} \in [-(q-1)/2, (q-1)/2]$ is the centered lift of the $(t, u)$ multiplication-matrix entry of $w_{\text{rec}}(r) = L_{r \bmod M}(r_{\text{top}})\,\mathrm{eq}(r_{\text{tail}}, \lfloor r/M \rfloor) \in E$, and the verifier checks $|V_{2, t}| \le B_2(\ell)$ and `low >= 0` for all $t \in \{0..5\}$.

In the combined linear and `UseHint` sum-check over $\mathbb{F}_{p^2}$, the verifier draws $(\rho, \rho_r) \in \mathbb{F}_{p^2}^\ell \times \mathbb{F}_{p^2}^6$, receives the prover's claims $\tau_{F7}$ and $s_c$, and then draws $r_{\text{uh}} \in \mathbb{F}_{p^2}^{\ell + 10}$ and $(\varsigma, \alpha_{\text{uh}}) \in \mathbb{F}_{p^2}^2$. The key-independent linear relation checks

$$\sum_{r=0}^{N-1} \mathrm{eq}(\rho, r) \sum_{t=0}^5 \rho_{r, t} \bigl(I_{r, t} - (v_{r, t} + q V_{r, t})\bigr) = 0 \pmod p.$$

Because the combined summand has individual degree $4$ in each of the $\ell + 10$ variables (`w_y * y_circ` and `UseHint` both have degree $4$), the interactive soundness error for a first-reduction failure is

$$\frac{\ell + 2}{p^2} + \frac{4(\ell + 10)}{p^2} = \frac{5\ell + 42}{p^2},$$

comprising $(\ell + 1)/p^2$ for the $(\rho, \rho_r)$ batching draw, $1/p^2$ for combining with the independent `UseHint` sum via $\alpha_{\text{uh}}$, and $4(\ell + 10)/p^2$ for the $\ell + 10$ degree-4 sum-check rounds.

**Integer bound for the first reduction.** The first reduction shows $D_{r,t} \equiv 0 \pmod p$ for the integers $D_{r, t} = I_{r, t} - v_{r, t} - q V_{r, t}$.
To lift this equality to the integers, we need $|D_{r,t}|<p$ for
every assignment that passes the range checks. Write
$h=(q-1)/2=4{,}190{,}208$ and $\Gamma=2\gamma_2=190{,}464$.
The bounds below apply even to a dishonest prover.

- column weights of magnitude at most $h$ (computed by the verifier).
- a response cell of magnitude at most $R_z = \gamma_1 - \beta - 1 = 130{,}993$ (18 bits with a top weight, range $[0, 261{,}986]$ after the shift).
- a lifted-commitment cell $\Gamma (w_1 - \delta) + \gamma_2 s + L - \mathrm{wrap}$, with or without the constant $1 - \gamma_2$, of magnitude at most $64\Gamma + \gamma_2 + 95{,}231 + 1 + (\gamma_2 - 1) = 12{,}475{,}391$ under the ranges of its committed parts ($w_1$ of 6 bits, $\delta, \mathrm{wrap} \in \{-1, 0, 1\}$, $s$ a bit, $L \in [0, 95{,}231]$), which is below the constant $R_y = 129\Gamma + 1 = 24{,}569{,}857$ that the code uses.
- a challenge cell in $\{-1, 0, 1\}$ from the sampler stage.
- $v_{r,t} \in [-2^{22}, 2^{22} - 1]$ and $V_{r,t} \in [-2^{34}, 2^{34} - 1]$ (bits of slices `283` and `282`).

Hence, for every $\ell$,

$$|D_{r,t}| \le \Lambda_1 = h \bigl(1024 (R_z + R_y) + 256\bigr) + 2^{22} + q \cdot 2^{34} = 105{,}985{,}741{,}132{,}136{,}448 + 4{,}194{,}304 + 143{,}974{,}467{,}767{,}369{,}728 = 249{,}960{,}208{,}903{,}700{,}480,$$

and $\Lambda_1 < 2^{58} = 288{,}230{,}376{,}151{,}711{,}744 < p = 18{,}446{,}744{,}073{,}709{,}551{,}557$. The bound does not depend on the number of records. The quotient width suffices because honest cells satisfy $|V_{r,t}| \le (h(1024(R_z + R_y) + 256) + h)/q < 1.27 \cdot 10^{10} < 2^{34}$. Both inequalities, and the equality of the layout's widths and ranges with the ones used here, are constant assertions of the build (`quotient_bridge.rs`, `protocol/native_sumcheck.rs`).

See [coefficient ranges and UseHint](mldsa-digit-range.md) for the bit
weights and boundary assignments. The sampler uses the key-independent
`ColumnWeights` in `eval_sampler_w_c`.

## 5. Second reduction in the batched sum-check

The verifier checks the residue equations

$$\sum_{r=0}^{N-1} \sum_{u=0}^{5} \Omega_r^{(t, u)} v_{r, u} \equiv T_t + q V_{2, t} \pmod p \quad \text{for } t = 0, \dots, 5$$

as six independent linear claims (`beta_res[0..6]`, `TOTAL_CLAIMS = 212`) supported exclusively on slice `283` (`v_enc = v + 2^{22}`). Because each coordinate $t$ receives its own independent challenge $\beta_{\text{res}}[t] \in \mathbb{F}_{p^2}$, the six claims share the single interactive batching error of at most $1/p^2$ with the other claims in the same sum-check. They add no rounds or wire bytes.

**Integer bound for the second reduction.** The verifier checks $D_t \equiv 0 \pmod p$ for the six integers $D_t = \sum_{r, u} \Omega_r^{(t,u)} v_{r,u} - T_t - q V_{2,t}$, and the lift requires $|D_t| < p$ for every admitted assignment. The verifier requires canonical words for $Z,Y,C$ and computes
$\Omega$ (magnitude at most $h$) and $T_t\in[0,q-1]$. The bits of
slice 283 give $|v_{r,u}|\le2^{22}$. The verifier rejects any clear
quotient with $|V_{2,t}| > B_2(\ell)$, where

$$B_2(\ell) = \Bigl\lceil \frac{6 N h^2}{q} \Bigr\rceil, \qquad N = 2^\ell .$$

Hence

$$|D_t| \le \Lambda_2(\ell) = 6 N \cdot h \cdot 2^{22} + (q - 1) + q \cdot B_2(\ell).$$

| $\ell$ | $B_2(\ell)$ | $\Lambda_2(\ell)$ | $\Lambda_2(\ell) / p$ |
| --- | --- | --- | --- |
| 8 | 3,218,079,361 | 53,964,056,477,810,305 | 0.0029 |
| 10 | 12,872,317,441 | 215,856,225,860,958,721 | 0.0117 |
| 12 | 51,489,269,761 | 863,424,903,393,552,385 | 0.0468 |
| 15 | 411,914,158,081 | 6,907,399,227,031,093,249 | 0.3745 |
| 16 | 823,828,316,161 | 13,814,798,454,045,425,665 | 0.7489 |

The [integer bound](../crates/dovetail-mldsa-arith/src/quotient_bridge.rs)
uses $\Lambda_2(\ell)<p$ for $\ell\le16$. At $\ell=16$ the bound exceeds
$p/2$, but $|D_t|<p$ suffices. At $\ell=17$ the expression is about
$1.498p$. The native draw and clear-quotient checks reject $\ell>16$.
The installed profiles require $8\le\ell\le16$. For an honest prover the
residues have magnitude at most $h$, giving $|V_{2,t}|\le B_2(\ell)$.

The [filler check](#filler-cells) covers the unused bits of both late
slices. They have zero weight in the linear claims.

Three transcript inputs distinguish configurations with different constants.

- The bit test header starts with the record count as `LE64` and three
  `LE32` values for variable count, live slice count and total claim count.
  The projection parameters follow. `Parameters::encode`
  writes the variable count, group count, widths and radices as 64-bit
  little-endian words, the 128-bit cap and the sampler identifier
  `dovetail/bit-test/packed/ternary4-aes128ctr/v1`. The
  [packed projection](../crates/dovetail-bit-test/src/packed_projection.rs)
  forms a domain from `dovetail/bit-test/packed/core/v1`, the 32-byte
  seed, five `LE64` values (level, group count, level width, input and
  radix) and the sampler identifier. The [AES expansion](../crates/dovetail-bit-test/src/aes_expand.rs)
  hashes `dovetail/bit-test/packed/aes128ctr-expansion/v1`, the domain's
  `LE64` byte length and the domain with SHAKE256. The first 16 output
  bytes form the AES-128 key and the next 16 form the initial counter
  block for `Ctr64LE`.
- The bridge event encodes $(14,\ell-6,h)$ as three little-endian
  32-bit words. The hash slice width $h$ is 7 for ML-DSA-44 and 8 for
  both larger sets.
- The session statement includes the format and transcript versions and
  the work schedule (section 0).

Both parties derive these inputs from the count and the selected engine's constants.
They separate transcript domains without adding proof fields or checks
on prover messages. Changing them can change subsequent draws, proof bytes
and proof length.

## 6. Verifier check inventory

The [aggregate verifier](../crates/dovetail/src/protocol/verifier.rs)
checks the following conditions. Slice indices in this table refer to ML-DSA-44.

| Check | Implementation |
| --- | --- |
| Envelope magic, versions, installed count, lengths and exact EOF | `ProofEnvelope::decode`, `wire.rs` |
| Statement digest, setup manifest, session binding, key length and ExpandA budget | `binding.rs`, `verifier.rs`, [per-key pass](../crates/dovetail-mldsa-arith/src/perkey.rs) |
| Installed field lengths before decoding both commitments, commitment and claim kinds, roots and one joint opening | [Verifier adapter](../crates/dovetail-verifier/src/opening.rs) and [PCS checks](../crates/dovetail-proof/src/opening.rs) |
| Hash draw reservations against the work schedule, eight claims at 44 and 65 and ten at 87. A refused reservation invalidates the channel. | `hash_stage.rs`, [hash relation](../crates/dovetail-hash/src/relation.rs) |
| Module congruence over $\mathbb F_q$, wide fold with $M=4$ over $E$, per-key dot products | `native_sumcheck.rs` |
| Canonical round and terminal words below $q$ | `receive_ext6` |
| Native no-wrap cap $\ell\le16$ | `draw_native_for`, `receive_clear_for`, `ClearQuotients::admit` |
| Clear quotients with nonnegative low part and $\lvert V_{2,t}\rvert\le B_2(\ell)$ | `ClearQuotients::from_words`, `ClearQuotients::admit` |
| First reduction $I=v+qV$ with bound $\Lambda_1$, UseHint, response and slack ranges | `arithmetic_stage.rs`, claim F7 on slices 282 and 283, bit test |
| SampleInBall challenge and memory checks | `sampler_stage.rs` |
| Second reduction $\sum_{r,u}\Omega_r^{(t,u)}v_{r,u}=T_t+qV_{2,t}$ with bound $\Lambda_2$ | `bit_test_stage.rs`, `beta_res[0..6]` on slice 283 |
| Zero filler above the payloads of slices 116, 280, 281, 282 and 283 | Selector $P_F$ in the terminal check of the batched sum-check |
| Prefix magic, linked and catalog library revisions, host width | `ProofProfile::from_bytes` |
| One canonical catalog row, no adopted group, one precommitted group, digit sources for both groups, dimensions, live cells, root moduli, opening policy, work steps and setup budget | [Profile loader](../crates/dovetail-commitment/src/mldsa/protocol/profile.rs) |
| Body at most $2^{26}$ bytes, complete proof at most $2^{26}+96$ bytes in the library and CLI | [Envelope](../crates/dovetail-types/src/wire.rs), [CLI verifier](../crates/dovetail-cli/src/verify.rs) |

The prefix check restricts setup to the installed profiles. The catalog
tests reach the root-modulus and opening-policy checks with unchanged
catalogs. The library decoder rejects the tested mutations earlier.

The verifier evaluates the seeded projection weight after reading the
sum-check rounds and two terminal values. If this evaluation fails, the verifier
returns `InvalidProof`, as for other failures in the bit test.

## 7. Dovetail proof correspondence

The paper's theorem (`thm:plus-knowledge`) covers ML-DSA-44 for
$N=2^\ell$ with $\ell\in\{8,10,12,15\}$. The implementation also supports
512, 2,048, 8,192, 16,384 and 65,536 records. The implementation bounds below
include these sizes. The theorem bounds knowledge error for the original four in
the classical random-oracle model under the paper's Akita opening and
Module-SIS assumptions. See the [separate argument for the two larger sets](#composition-for-ml-dsa-65-and-ml-dsa-87). Here $b=\ell$,
$E_q=\mathbb F_{q^6}$ denotes the native extension and $E=\mathbb F_{p^2}$
denotes `Ext2`.

**Implementation assumptions.** Applying the argument to this code requires
the concrete transcript, statement digest, deterministic Akita
setup and AES-based bit test projections to satisfy the corresponding
models in the paper. It also assumes correct domain separation, the
specified parser semantics and the pinned backend implementation.
The paper describes SHA-256 on the full public encoding. Applying its
statement-binding argument to this v1 implementation also requires
accounting for the SHAKE256 key hashes and the ParallelHash256 digest.
[Profile admission](../crates/dovetail-commitment/src/mldsa/protocol/profile.rs)
checks artifact digests and layout constraints. These checks cannot
establish the oracle or binding assumptions.

**Committed integers.** The two checkpoints are the first draw after committing `G` and the first coordinate of $\rho$ after committing `V` and sending the clear quotients. At 256 records both groups use $p$. At the other three counts in the theorem the inner matrix of `G` uses $q'$. The authenticated quotient row has base-eight depths 8, 4 and 11 for images, responses and quotients. The no-wrap bound lifts this row to the integer ring. Subtracting siblings gives a relaxed opening of each block. Dividing by the nonzero challenge difference modulo $p$ determines a block over $\mathbb F_p$. Different blocks for one authenticated image give a Module-SIS solution of bound $2\cdot62\cdot4095=507780$ (`lem:plus-small-prime-unique`, `lem:plus-small-prime-extraction`).

Unpacking and centring modulo $p$ determines each integer cell. `lem:plus-late-commitment` fixes the candidate pair for the segment containing the projection seed. `lem:plus-seed-density` bounds passing seeds simultaneously for all large-norm candidates. The bit test proves the small-cell restriction. The integer reductions in sections 4 and 5 then follow from `lem:plus-ks-reductions` and `lem:plus-universal-v-transition`.

**One sum-check.** The 46 coefficients `beta` include F7 on slices 282 and 283. Appending the six `beta_res` coefficients on slice 283 gives the paper's $\alpha\in E^{52}$. The verifier absorbs the 160 projection entries before drawing these coefficients and $\lambda\in E^{160}$. Each residue weight is an arbitrary fixed table with a multilinear extension. The filler indicator enters the quadratic defect with coefficient one. Given the projection entries, a nonzero residual vector makes the combined test a nonzero affine polynomial in 212 variables. One interactive test and $b+17$ quadratic rounds cost at most $2^{-136}+(2b+35)/|E|$ including the projection (`lem:plus-combined-bit-test`). The two coefficient runs each carry one work bit in the compiled protocol, and the rounds carry three each. Their combined allowance including the seed is $2^{-136}+(b+21)/(4|E|)$ (`lem:plus-ks-bit-test`).

**Compiled native draws.** `draw_native` and `draw_pair` each form one unguarded tuple. The labels fix the order of blocks without intervening prover input (`lem:plus-transcript`). Conditional on a sufficient pattern of accepted candidates, the selected coordinates are independent uniform residues. Shortage rejects. `WorkClass::NativeRound` charges two bits for the wide round and each of the $b+8$ quadratic rounds. By `lem:plus-ks-native` the total weight is

$$\frac{(b-1)+6/4+2(b+8)/4+1}{q^6}=\frac{3b+11}{2q^6}.$$

The largest native weight is $(b-1)/q^6<2^{-128}$. The table `tab:plus-site-weights` includes the native sum in $\varepsilon_{\rm app}$ and bounds the cost of $Q$ transcript queries by $Q\,2^{-128}$. The theorem separately accounts for opening, digest, seed density, setup and binding.

For each set, `implemented_checks_passed` records the outcome of
[section 6](#6-verifier-check-inventory). The verifier reports
`unchecked: []` and `production_admitted: false`. The correspondence
argument remains conditional for every set.

### Parameters of the three sets

Write $N=2^b$ with $8\le b\le16$ and use the paper's fields $E_q$
and $E$. The examples in sections 3–6 use the dimensions of ML-DSA-44.
Use the following dimensions for the corresponding steps of the other sets.

| Set | Rows × columns | Live row cells | Padded cells | First slice of $V$ | Linear claims including residues | Initial blocks of 768 bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ML-DSA-44 | 4 × 4 | 1,024 | 1,024 | 282 | 52 | 27 |
| ML-DSA-65 | 6 × 5 | 1,536 | 2,048 | 382 | 50 | 39 |
| ML-DSA-87 | 8 × 7 | 2,048 | 2,048 | 498 | 50 | 51 |

### Extraction of the committed integers

Both commitments use $p$ at 256 and 512 records and for ML-DSA-65 and
ML-DSA-87 at 65,536 records. Those profiles have no integer quotient for $G$.
In the remaining profiles only the inner matrix of $G$ uses $q'=8{,}404{,}993$.
For these small-prime profiles apply
`lem:plus-small-prime-facts`, `lem:plus-small-prime-unique` and
`lem:plus-small-prime-extraction` with the installed number $B$ of live
blocks of $G$ from the [matrix table](#public-matrices).
The live coefficients occupy complete blocks. Multiplying the respective
block counts by width and degree gives $256Ns$ for $G$ and $512N$ for
$V$, where $s$ is the first slice of $V$. Only absent blocks are padded.
Both packing factors are therefore one. The width $W$ and ring degree $d$ satisfy $Wd\le 2^{21}$.
The digit depths for images, responses and quotients are 8, 4 and 11.
Thus every coefficient of the authenticated integer row has magnitude at most

$$
2256\cdot31\cdot9586980+2^{21}\cdot4202496\cdot2340
+8404993\cdot4908534052
=61879923388212196 < 2^{56} < (p-1)/2.
$$

The row vanishes modulo $p$, hence over the integers. Two sibling rows with
the same images and different challenges give a relaxed opening after
subtraction. The nonzero challenge difference has coefficient norm at most
two and is a unit modulo $p$ by the short-unit argument for $d=512,1024$.
Division therefore determines a block modulo $p$. The paper's uniqueness
argument applies unchanged because the challenge difference has 1-norm
at most 62 and the response difference has coefficient norm at most 4095.
The binding term retains the bound $2\cdot62\cdot4095=507780$ with the
actual matrix parameters of each set. The larger block counts affect the
row bound and the number of blocks to extract, never the per-block bound.

For extraction, also require
the common root prefix and coordinate siblings of `lem:plus-small-prime-extraction`.
Each extension must pass its determined checks. Its authenticated successor
table must satisfy the exact modified branch relation, with quotient and
remainder degrees below $d$, the scheduled $B/F$ and shared $D/H$ paths,
unweighted fold evaluations, the scalar row and the remaining admissibility
and unit-difference hypotheses in that lemma. The quotient term is linear
in the digits and the residual polynomial has degree at most $2d-1$.
The same successor argument thus applies block by block.

Use the first draw after $G$ and the first coordinate of $\rho$ after $V$
and the clear quotients as the two checkpoints. Under the hypotheses of
`lem:plus-late-commitment`, unpacking and centring the extracted block
coefficients determines the candidate integers before the projection seed.
The bit test below restricts them to negated bits with zero filler. The
candidate need not encode a unique centred residue modulo $q$. The relation
uses the congruence, as in section 5. The shared test
`protocol_dovetail_root_bounds` checks the decoded geometry and root batching work. It cannot check the
extraction assumptions.

### Bit test with a variable number of claims

Let $s$ be the first slice of $V$. The linear claim on $\tau_V$ spans
$s,s+1$. Each of the six residue equations has its own coefficient and
uses slice $s+1$. There are $5+h+23+8+4$ claims before the six residue equations, including
the claim on $\tau_V$, where $h=6,4,4$ is the number of high bits.
Thus the first coefficient vector has length $m=52,50,50$.
The verifier fixes all weights and targets before the seed. A shared
coordinate between two weights does not identify their coefficients.

The padded table has $2^{b+17}$ entries in every case. Set $U$ to the
negatives of the centred committed entries $u$. On each partial slice
let $f$ indicate cells at or beyond its payload. Include the entire
alignment slice for both larger sets. Outside the live prefix use the
zero extension. Each term of $D=\sum_x U_x(U_x-1+f_x)=\sum_x u_x(u_x+1-f_x)$ is nonnegative and at most $2u_x^2$.
It vanishes exactly on logical bits off the filler and on zero in the filler.
For $Q_0=\lceil(\mathsf{cap}_N+1)/\vartheta\rceil$ with
$\vartheta=114569963854888960/2^{45}$, the caps give $Q_0<2^{47}$ through 32,768 records
and $Q_0=281234830978258<2^{48}$ at 65,536 records.
If the squared norm is below $Q_0$, a nonzero defect stays nonzero modulo
$p$ since $2Q_0<p$. For larger norms the projection bound of
`lem:plus-combined-bit-test` uses only the padded size, the same four chains,
widths and caps. The density argument in `lem:plus-seed-density` already
ranges over every vector in that cube. It also applies to the other layouts
for a shared projection oracle. For separate oracles take a union bound
over the three density failure events.

On the good density event at most $p^4 2^{-135}$ of the canonical seeds can cause
a loss. The two extension elements encode the seed injectively. Each
pair has raw mass at most $2^{-256}$ and the seed has one work bit.
The resulting weight is at most $p^4 2^{-135}2^{-256}/2\le2^{-136}$.

After checking the 160 outputs $y$, the verifier draws coefficients for
the linear discrepancies $L$ and projection discrepancies $R=\Pi_{\rm seed} U-y$. If $(D,L,R)\ne0$, then
$D+\alpha\cdot L+\lambda\cdot R$ is a nonzero affine polynomial in
$m+160$ variables. Its zero probability is at most $1/|E|$ regardless of
$m$. For the compiled protocol, first replace $(D,L)=0$ by
$A=D+\alpha\cdot L=0$, keeping $R=0$. A loss requires $R=0$ and a
nonzero initial pair. Next replace $(A,R)=0$ by $A+\lambda\cdot R=0$.
A nonzero coefficient fixes one coordinate given the others. Injective
decoding without refill bounds each tuple's raw mass by $2^{-128}$ per
coordinate. Each run costs at most
$1/(2|E|)$ with one work bit. The $b+17$ quadratic rounds each cost
$2/(8|E|)$ with three work bits. The terminal check evaluates the same
multilinear weights at the opening point. The aligned pair of slices
starts at an even $s$, hence the low slice bit selects the entry of $V$.
The interactive bound is $2^{-136}+(2b+35)/|E|$. On the density event
the sum of compiled weights is $2^{-136}+(b+21)/(4|E|)$.

### Compiled module-congruence draws

For $k$ live matrix rows the first tuple has $n=b-2+256k$ elements of
$E_q$. The code requests $\lceil6n/256\rceil+2$ fixed blocks.
Each later element uses 32 candidates in 96 bytes. Conditional on any
sufficient acceptance pattern, each retained 23-bit candidate is uniform
below $q$ and independent of the others. A shortage rejects. Both the
initial tuple and the final pair have a fixed order of labelled blocks
without intervening prover messages. The vector-oracle argument of
`lem:plus-transcript` therefore counts each tuple as a single draw,
including when a query stops early.

In the argument of `lem:plus-ks-native`, a false congruence has a nonzero
coefficient at a live row and slot. Evaluating the tail point at its
Boolean record index isolates that coefficient of the corresponding
independent row weight. The polynomial has degree at most $b-1$ regardless
of $k$. Zero extension to the padded block domain preserves the sum on
live rows and columns. It adds one quadratic round for each larger set.
The four-record interpolation has degree at most six. The verifier
fixes the three terminal values before drawing the pair. With the per-key
check enforced, an erroneous terminal triple gives a nonzero affine form
in that pair. Deferring the per-key computation introduces no extra draw.

Put $r=b-2+\log_2(\text{padded cells})$. In units of $1/q^6$, the interactive
bound is $(b-1)+6+2r+1$ and the compiled sum is $(b-1)+6/4+2r/4+1$.
Only the interpolation and quadratic rounds have two work bits.
For 44 this gives $3b+22$ and $(3b+11)/2$. For 65 and 87 this gives
$3b+24$ and $(3b+12)/2$. The largest individual weight is at most
$14/q^6<2^{-128}$. These are Stage 4 bounds. They exclude other stages,
the opening, setup, digest, density and binding terms.

### Composition for ML-DSA-65 and ML-DSA-87

The following extension concerns the capped batch relation in
`sec:plus-statement` for a fixed set and size. Use the paper's classical
random-oracle knowledge game and the extraction and opening hypotheses
of `thm:plus-knowledge` with the selected catalog. In particular, require
an extraction-admissible two-group schedule with each opening address
weight at most $2^{-128}$. The theorem in the paper refers to ML-DSA-44.
This section gives a separate bound for the two larger sets. It supplies
neither an unforgeability result for those sets nor a numerical estimate
of the binding assumptions.

**From the committed tables to signatures.** Use $k$ rows and $l$ columns
with $(k,l)=(6,5),(8,7)$ respectively. The digest binds the set, count,
ordered keys of length 1,952 or 2,592 and length-prefixed messages. Check
the matrix expansion caps of 151 or 281 blocks per distinct key. The
response radii are 524,091 and 524,167. The high parts use four bits,
$\gamma_2=261888$ and $\Gamma=2\gamma_2$ with $q=16\Gamma+1$.
The top-weight argument of `lem:plus-word-ranges` gives the selected
response radius, $0\le L<\gamma_2$ and nonnegative slack bounded by
$\omega=55,75$ respectively. The hint sum plus slack is at most
$256k+\omega<p$. Equality to $\omega$ in the field bounds the integer
hint weight.

Write $w$ for a high part and $a,h,e$ for the sign, hint and wrap bits.
The only high-part constraint is $e(w-15h(1-a))=0$. Set
$u_0'=\gamma_2 a+L+1-\gamma_2$, $\delta=h(2a-1)$ and
$Y=\Gamma(w-\delta)+u_0'-e(1-2h(1-a))$.
The following cases give the forward direction of
`lem:plus-three-bit-tuple` with modulus 16.

* For $h=0$, $e=0$ gives high part $w$. If $e=1$, then $w=0$ and
  $Y=u_0'-1\in[-\gamma_2,\gamma_2-1]$, with high part zero.
* For $h=1,a=0$, the ordinary high part before applying the hint is
  $w+1$ when $w<15$. For $w=15$ the high part is zero and the low part
  is $u_0'-1$ or $u_0'$ according to $e$. In both cases decrement modulo 16.
* For $h=1,a=1$, the ordinary high part is $w-1$ when $w>0$. For $w=0$
  the representative modulo $q$ is $15\Gamma+1+u_0'-e$. Increment the
  high part 15 modulo 16 except when $u_0'=\gamma_2,e=0$. There the
  representative is $q-\gamma_2$, and clearing the hint gives high part zero.

Clearing that hint only decreases the weight. The sampler and hash
identities below tie the same high bits, sign bits and draw bytes to the
challenge. The congruence gives $Y$ modulo $q$ on every live cell. These
facts give a signature by the codec argument of `st:codec` with 20-bit
response coefficients, $\omega+k$ hint bytes and 48 or 64 challenge
bytes. The lengths are $48+5\cdot640+61=3309$ and
$64+7\cdot640+83=4627$. Thus true initial claims suffice for extraction.

**Counting losses.** Use the predicate of `eq:plus-doom`. A failed
determined check or a false pending claim makes the predicate true.
A determined check stays determined even if the verifier runs it later.
At a message, the new checks and claims imply the replaced claims.
At a draw, track any false replaced claim unless a failed check or a false
kept claim already rules out a loss. A nonzero multilinear residual has
a nonzero coefficient after restriction except at at most one value of
the next coordinate. Different endpoint sums in a degree-$d$ round give
at most $d$ agreement points. For a compiled site with work exponent
$g$, count raw answers before conditioning on success. Independent work
bits multiply the bad mass by $2^{-g}$. Reject decoding failures.
Apply `lem:plus-transcript` to the fixed set-specific labels, counts,
site indices and complete prefix including the nonce. Count each guessed,
abandoned or partially read address on first access.

**Hash and lift, Stages 2 and 3.** Let $h=7,9$ count the absorbs for
the challenge hash and $m=h+1$ count the requests. There are two squeeze
blocks for the sampler. Inactive pieces contribute zero, including their
round constants. Pass the full first squeeze state to the second.
The 18 or 22 active pieces occupy 32 positions. The 27 or 25 free
lane replies complete the top identity. Evaluating it at the committed
indices recovers the restricted lane identities as in `hb-lem:initial`.
The chain boundaries therefore express the same SHAKE computation on
the selected lengths. Use the argument of `lem:plus-ks-hash` on the
padded domains. For a false hash equation, restriction of a nonzero
coefficient at the top point costs at most one root per coordinate.
The 12 GKR layers each use a product point of degree at most 46,
$b+12$ cubic rounds and one closing combination of degree at most two.
The variable count is $(b-4)+5+11$ for packs, pieces and positions.
Each of the $h$ closing reductions uses four quadratic rounds.

Use the first 130 or 164 complete slices of $G$ and extend by zero to
65,536 bits. The useful prefix has 33,216 or 41,792 bits. Include the
last 64 or 192 filler bits in the source before extending. The bit test
also constrains those bits. Section 0.2 adds a check on the unused tail. Track the tail discrepancy
as a multilinear polynomial in the undrawn bit coordinates. A nonzero
tail at some record remains a nonzero polynomial through the top record
restriction except at the roots already counted there. In the request
combination the extra term is $e_0 a\widetilde T(r_{\rm top},u)$,
where $e_0$ weights the top request, $a$ is the fresh scale and $T$
is the masked tail. A nonzero request discrepancy gives a nonzero
constant coefficient in $a$ before binding the request weights.
If only the tail is false the coefficient of $a$ is nonzero before
binding $e_0$. Restrict the weights, 16 coordinates of $u$ and the scale
in order, tracking one nonzero coefficient each time. This counts even
the choice $e_0=0$. No division by a terminal weight is needed.
The 16 quadratic reduction rounds leave the declared source values.
The second combination uses $m$ coefficients and $b+9$ quadratic rounds
on the 128-bit packed source. These counts give $13b+206$ or $13b+214$
permutation draws, 41 or 43 dense draws and $m+b+9$ batch draws. The
seven low bit coordinates are common to the requests. At each terminal the new evaluations
and the deterministic check imply the previous identity.

| Stage 2 sites | Count | Degree | Work bits |
| --- | ---: | ---: | ---: |
| Top coordinates other than the first lane coordinate | $b+9$ | 1 | 0 |
| First lane coordinate | 1 | 1 | 1 |
| Product points | 12 | 46 | 6 |
| Layer rounds | $12(b+12)$ | 3 | 2 |
| Layer combinations, closings and both reductions | $12+4h+16+b+9$ | 2 | 1 |
| Two sets of coefficients, tail point and scale | $2m+17$ | 1 | 0 |

For the lift the widths are $(14,b-6,8)$. Each honest integer coefficient
is at most $12288\cdot2^{b+16}<2^{46}<p$. Canonical coefficients with the
claimed binary parity cannot agree modulo $p$ with the honest polynomial
when the binary claim is false. As in `lem:plus-lift-diff`, degree 381
and nine work bits give a weight of at most $381/(512|E|)$.

**Transport through the second commitment.** Before the first coordinate
of $\rho$ take the universal predicate of `lem:plus-universal-v-transition`.
Before committing $V$, its only condition involving $V$ is the bit condition,
which the all-zero choice satisfies. Stage 4 therefore uses the fixed $G$
and zero $V$. At the terminal triple the per-key equation is determined
and rejection is final even if the verifier defers the computation.
There is no draw between the pair and commitment to $V$ and the six clear
quotients. For any candidate $V$, a false terminal claim implies a failed
check or a false reduction if the kept claims hold. Indeed, with
$H=(q-1)/2$, $|z|\le524167$, $|Y|\le9166079$ by the displayed formula
and $|c|\le1$, the first residual has magnitude at most

$$
H\cdot256(7\cdot524167+8\cdot9166079+1)+2^{22}+q\cdot2^{34}<p.
$$

The second residual has the bound in section 5, independent of $k,l$.
These are the inequalities in `quotient_bridge::native_bounds_hold`.
Both field equations thus lift to integer equations. Reducing modulo $q$
recovers the terminal claim by linearity of the transposed transform on
the live rows and columns. This proves transport for every choice of $V$.

**Arithmetic, Stage 5.** Restrict the six residuals, the hint-weight
residual and the 64 sign residuals along $\rho$ as in `lem:plus-ks-arith`.
Prioritize a nonzero sign residual while one remains. Its disappearance
and a loss of all remaining discrepancies then require a root of the
same polynomial. Charge all six row weights separately. The reply
$(\tau_V,S_c)$ fixes the running claim before the hint point and both
mixers. Substituting the quotient and residue shifts and the constant
$1-\gamma_2$ in $Y$ gives the same linear split as in that lemma.
The verifier subtracts the response shift times the live-column indicator.
The lifted weights use only live rows. Extend the bit tables by zero and
use the multilinear extensions of these weights, including the indicator
in `response_shift`. The four high bits already give $0\le w<16$.
The remaining wrap constraint and the nonlinear part of $Y$ have degree
at most three per variable. Multiplication by the equality or column
weight raises this to at most four. The five leaves and four high bits,
together with the hint weight and $\tau_V$, give eleven linear claims.
The sampler retains $S_c$. The $2b+17$ coordinates have one work bit,
the two affine mixers have three each and $b+11$ quartic rounds have
three each. The compiled numerator is $(6b+57)/4$ over $|E|$.

**Sampler, Stage 6.** Use 264 live slots in a 512-slot cube, with
$\tau=49,60$ respectively. The six-bit counter label is $\tau-1-n$
after $n<\tau$ accepted draws and 63 after completion. The counter
identity and zero inactive accept and slack enforce this by induction.
The next target $i=256-\tau+n$ is at least 196. Bytes below 192 always
qualify. Otherwise $-59\le i-y\le63$, and the unique six-bit slack
$i-y+64(1-\mathsf{acc})$ forces acceptance exactly for $y\le i$.
The sign equation at label zero forces completion. The descending labels
associate signs with the accepted draws in order. At each accepted draw
the memory update copies the previous value to the next target and writes
the signed value at the drawn address, including when they coincide.
The count, sign and memory sums have integer residual magnitude at most
$2\cdot264+1$ for these Boolean executions. Hence the memory induction
of `thm:plus-sampler` gives the capped challenge.

Zero-extend the 23 sampler columns and eight byte bits. The read selector,
read contribution and update vanish on padding. Memory there retains
its final value. Use the full cube for the read equation and $S_c$ since
the equality weights sum to one. For the counter, acceptance and product
identities use $\sum_{j<264}\mathrm{eq}(r,j)\mathrm{eq}(y,j)$ and the
strict prefix $\sum_{j<k<264}\mathrm{eq}(y,j)\mathrm{eq}(r,k)$
as in the [sampler weight evaluators](../crates/dovetail-protocol/src/sampler/live_weights.rs).
Both are multilinear in each point. They add no separate multiplicative mask.

As in `lem:plus-ks-sampler`, split at the read value, mix with $S_c$,
and retain the read terminal check. Split at the sign value $s'$.
The last linear sign claim uses weights $-2\mathrm{eq}(r_e,\tau-1-\eta)$
on the sign bits with record weights $\mathrm{eq}(\rho,t)$ and target
$s'-\sum_{j<\tau}\mathrm{eq}(r_e,j)$. Combine seven non-product
claims with one run of independent scalars, then fold seven product
residuals separately. A false vector imposes a nonzero linear equation.
Reordering the strict prefix sum gives the slot identity on the padded
cube. A term has at most one weight, one accept bit, four byte factors
and one read or sign factor. The 31 terminal values plus the sign claim
leave 32 linear claims.

The read, sign and constraint points have $2b+24$ coordinates with one
work bit. The read mixer, seven-scalar run and seven folds give nine
sites with four bits. The $b+17$ cubic read rounds have two bits and
the $b+9$ degree-seven slot rounds have three. The compiled numerator
is $(42b+531)/16$ over $|E|$. The eleven arithmetic claims, 32 sampler
claims, one lift claim and six residue claims give the 50 claims above.

**Combined bound.** Let $Q$ and $Q_{\rm dig}$ count queries as in
`def:plus-knowledge-game`. For each fixed larger set and supported $b$,
the sum of the application weights is bounded by

$$
\begin{aligned}
A_P(b)={}&\frac{11b+1441/8+4h+2m}{2^{128}}
 +\frac{3b+12}{2q^6}+2^{-136}\\
 &+\frac{1}{|E|}\left(\frac{381}{512}
 +\frac{6b+57}{4}+\frac{42b+531}{16}+\frac{b+21}{4}\right).
\end{aligned}
$$

Here $h,m$ refer to Stage 2. The first term sums the six rows of its
table. The remaining terms account for Stage 4, the seed, the lift,
arithmetic, sampler and the rest of the bit test. Every binary site has
$d2^{-g}\le1$. For $E$, the largest ratio is $7/8<|E|/2^{128}$.
The native and projection bounds above and the opening hypothesis
therefore give a common address bound of $2^{-128}$.

Apply `lem:plus-late-commitment` with the original execution saved.
Require total deterministic polynomial-time maps for decoding, checks,
segment predicates, bad-set membership and witness recovery, with only
auxiliary oracle access on explicit inputs. Use the classical oracle and
conditional sampling hypotheses in that lemma. For each matrix view
assume efficient independent auxiliary sampling and exact conditional
setup simulation. Require authenticated sources, equal projections at
repeated commitments and the opening suffix structure in that lemma.
Define $R_{\rm app}(x;\Xi_G)$ as admission of the statement, the bit
and filler condition on $G$ and membership of the decoded witness in
the capped relation. When this conjunction fails, the signature
argument above gives a failed determined check or a false pending claim
at the first checkpoint for every $V$. The universal predicate
transports this obligation through the second commitment. For each
segment the fixed candidate and the message and draw rules above bound
every loss up to the opening. In particular the candidate is fixed
before testing a projection seed even if the extractor identifies it
later. At the root batching draw replace the two opening claims by the batched
root row in the pending predicate. With logical evaluations $g_G,g_V$,
the discrepancy is
$\widetilde u_G(r^*)+g_G+\zeta(\widetilde u_V(r^*_V)+g_V)$,
where $r^*_V$ keeps the coefficient, record and low slice coordinates.
If either claim is false the polynomial has at most one root in $\zeta$.
Charge $1/|E|$ to the opening error. The argument requires at least one
work bit at that draw. At the suffix checkpoint the authenticated row
and the determined checks now suffice to discharge the pending predicate.
This supplies the three checkpoint
conditions of the paper's composition proof for these layouts.

As in `thm:plus-knowledge`, the extractor uses at most
$4(Q+2)\widehat K$ expected prover runs for the selected schedule.
Count the distinct transcript addresses, including nonce attempts, by
$Q$. Apply the statement-digest and setup couplings of that proof to
the canonical fixed-set encoding and the selected matrices. Keep those
oracles and the projection oracle fixed during replay. The resulting
knowledge error is at most

$$
Q2^{-128}+A_P(b)+\varepsilon^0_{\rm ck}(\mathsf{sch})+1/|E|
+\frac{\binom{Q_{\rm dig}}2+Q Q_{\rm dig}}{2^{256}}
+\delta_X+\delta_{\rm setup}
+\sum_I\operatorname{Adv}_{\rm MSIS,I}(T_I)
+\operatorname{Adv}_{\rm MSIS,q'}(T_{q'}).
$$

Use the actual schedule's opening error, tree size and matrix occurrences
in `def:plus-error-terms`. The last term is absent at 256 records.
The digest contribution counts collisions and guessed digests.
The setup term vanishes under the paper's exact sampling model.
The seed term is the probability of the density exception. Each binding
term uses the corresponding matrix occurrence and expected cost
including simulation, as in the paper. The fixed-set statement makes
no joint claim for a verifier that accepts multiple sets under shared
oracles. The implementation uses concrete hash and projection functions.
The bounds are conditional on the paper's idealizations.
