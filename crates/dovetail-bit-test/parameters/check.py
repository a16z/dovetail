"""Replay the stored numerical inequalities; size_parameters.py recomputes the lower-tail bound, the analytic lemmas remain premises."""
from fractions import Fraction
from math import isqrt
from pathlib import Path
import json
r=json.loads(Path(__file__).with_name('dense160.json').read_text())
n=1<<r['max_source_log_n'];q=int(r['modulus'])
for x in r['records']:
    g=x['groups'];cs=x['widths'];cap=x['cap_per_group'];p=x['honest_abort_moment_order']
    tail=Fraction(int(x['lower_tail_bound_numerator']),int(x['lower_tail_bound_denominator']))
    survive=Fraction(1)
    for c in cs:survive*=1-Fraction(1,1<<c)
    collapse=Fraction(int(x['collapse_numerator']),int(x['collapse_denominator']))
    assert collapse==1-survive and 0<tail<=1
    assert (tail+collapse)**g <= Fraction(1,1<<r['projection_bits'])
    moment=Fraction(1)
    for c in cs:
        for j in range(p):moment*=Fraction(c,2)+j
    assert moment==Fraction(int(x['honest_moment_numerator']),int(x['honest_moment_denominator']))
    assert g*(1<<r['honest_abort_bits'])*n**p*moment <= cap**p
    divisor=Fraction(int(x['threshold_divisor_numerator']),int(x['threshold_divisor_denominator']))
    Q=-(-(cap+1)*divisor.denominator//divisor.numerator)
    assert divisor>0 and divisor*Q>cap
    tau=[(isqrt(cap)<<(len(cs)-i))+1 for i in range(len(cs)+1)]
    assert tau[-1]**2>cap and all(2*(tau[i]-1)<tau[i-1] for i in range(1,len(tau)))
    assert Q<q and n*Q<(q-Q)**2
    print(x['name'], 'PASS: probability with collapse term, honest cap, layer thresholds, Booleanity lift')
