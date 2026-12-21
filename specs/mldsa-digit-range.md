# Dovetail coefficient ranges and UseHint

Dovetail v1 uses the [bit test](../crates/dovetail-bit-test/src/lib.rs)
(FastBool in the paper) to constrain the committed cells. The range and
hint identities assume that these cells are bits and that the linear and
hash checks refer to the same cells.
[Section 7](linear-weights.md#7-dovetail-proof-correspondence)
gives the extraction and composition assumptions.

## Shortened top weights

For $d$ bits and an inclusive maximum $B$, use weights
$1,2,\ldots,2^{d-2},T$ with $T=B+1-2^{d-1}$.
When $0<T\le 2^{d-1}$, the lower bits cover $[0,2^{d-1}-1]$ and setting
the top bit shifts this interval by $T$. Their union is exactly $[0,B]$.
The intervals may overlap. The range argument does not require a unique encoding.

For the response $z$, encode $z+R_z$ with $B=2R_z$. For the shifted
low part $L$, use $B=\gamma_2-1$. For hint slack, use $B=\omega$.
Each pair in the last three columns gives $(d,T)$.

| Set | $R_z$ | $\gamma_2$ | $\omega$ | Response | Low part | Slack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ML-DSA-44 | 130993 | 95232 | 80 | (18, 130915) | (17, 29696) | (7, 17) |
| ML-DSA-65 | 524091 | 261888 | 55 | (20, 523895) | (18, 130816) | (6, 24) |
| ML-DSA-87 | 524167 | 261888 | 75 | (20, 524047) | (18, 130816) | (7, 12) |

[`integer_bounds.rs`](../crates/dovetail/src/integer_bounds.rs)
gives the compile-time checks for the response and low-part weights. The
[linear claims](../crates/dovetail/src/bit_table/claims/weight.rs)
use the selected slack weights. The late group uses the
[signed quotient and residue encodings](linear-weights.md#2-two-slice-late-commitment-group-v).

## Native module weights

The [native weight tests](../crates/dovetail-mldsa-arith/src/quotient_weights/tests.rs)
compare the weighted residual with direct evaluation. In
$R_q=\mathbb F_q[X]/(X^{256}+1)$ the adjoint of multiplication by
$f$ is multiplication by $f(X^{-1})$. Its constant coefficient is $f_0$
and coefficient $j$ is $-f_{256-j}$ for $1\le j<256$.

For a row functional $\lambda$, take centered representatives of
$a=A^*\lambda$, $b=(2^{13}t_1)^*\lambda$ and $l=\lambda$, where
$*$ transposes the matrix and applies the polynomial adjoint.
The coefficient dot products satisfy

$$\langle z,a\rangle-\langle c,b\rangle-\langle y,l\rangle
\equiv\langle Az-2^{13}ct_1-y,\lambda\rangle\pmod q.$$

The left side is divisible by $q$ exactly when the functional vanishes
on the residual. For the wide fold, see the
[per-key verifier pass](linear-weights.md#fused-per-key-verifier-pass-in-dot-form).

## Signed and bit forms of UseHint

Write $q=8380417$ and $m=(q-1)/(2\gamma_2)$. For ML-DSA-44 the six
bits of $w_1$ satisfy $b_5(b_4+b_3b_2)=0$ exactly when $w_1\le43$.
For the wider sets all four-bit values already lie in $[0,15]$.

In the [signed tuple](../crates/dovetail-mldsa/src/hint_tuple.rs),
$s$ is a bit, $\delta\in\{0,2s-1\}$ and $e\in\{0,1,\delta\}$.
The wrap equation is $2ew_1+(m-1)e(e-1)=0$. The lifted coefficient is

$$y=2\gamma_2(w_1-\delta)+\gamma_2s+L+1-\gamma_2-e.$$

Assume $y\equiv w\pmod q$ for the approximate commitment coefficient $w$.
Exactly two signed tuples $(L,s,\delta,e,w_1)$ give a different high part
from $\mathrm{UseHint}(\delta^2,w)$.

| $w$ | Tuple | $\mathrm{UseHint}(1,w)$ |
| --- | --- | --- |
| $\gamma_2$ | $(0,0,-1,1,0)$ | $1$ |
| $q-\gamma_2$ | $(\gamma_2-1,1,1,0,0)$ | $m-1$ |

The arithmetic stage uses bits $h,e_b$ with $\delta=h(2s-1)$,
$e=e_b(1-2h(1-s))$ and $e_b(w_1-(m-1)h(1-s))=0$.
The first tuple would require $h=1,s=0$ and $e=1$, but then $e=-e_b$.
Only the second tuple remains. The
[bit-form tests](../crates/dovetail/src/protocol/arithmetic_stage/usehint_bit_form.rs)
check this boundary, including all 17,808,384 admitted assignments at
the common wide-set parameters.

In both signed exceptions $w_1=\mathrm{UseHint}(0,w)$. Clearing the
indicator at each disagreement gives a matching FIPS 204 hint vector for
the same response and challenge seed. Its weight cannot increase.
For $k=4,6,8$ the sum of the squared steps plus slack is at most
$256k+\omega$, respectively 1104, 1591 and 2123. Each bound is below
$p=2^{64}-59$. Thus the field equality
$\sum_j\delta_j^2+\mathrm{slack}=\omega$ holds over the integers
and bounds the resulting weight by $\omega$. The prover's indicators can
differ from the resulting hint vector.
