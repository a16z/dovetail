#!/usr/bin/env python3
"""Size-specific exact arithmetic ledger for the two dense160 families.

Every inequality asserted here is exact integer or rational arithmetic. For
each family and size the script checks the numeric conditions of the
projection-proof analysis, which the field scope of dense160.json states in
full: no wrap inside a layer, the lower-tail bound of one group together
with the collapse term, the honest moment bound and the integer lift. The
lower-tail bound is recomputed here from the closed-form comparison law
(lower_tail_bound) and compared with the fraction that dense160.json
stores. The analytic statements that turn these inequalities into a bound
on the projection (the comparison of every layer with that law, the moment
bound and the chain argument) are premises: this script does not
rederive them, does not formalize them in Lean, and certifies nothing about
a PCS, Fiat--Shamir, sumcheck, privacy, or PRG security. Geometry is
optimized only for V + theta*S within the specified fixed width sequences.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIN_LOG_N = 20
MAX_LOG_N = 33

# Fixed-point scale and series length of exp_upper.
EXP_BITS = 192
EXP_TERMS = 40


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def ceil_root(num: int, den: int, order: int) -> int:
    """Smallest nonnegative integer C for which den*C**order >= num."""
    lo, hi = 0, 1 << ((num.bit_length() + order - 1) // order)
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if den * mid**order >= num:
            hi = mid
        else:
            lo = mid
    assert den * (hi - 1)**order < num <= den * hi**order
    return hi


def exp_upper(y: int) -> int:
    """Integer e with e / 2**EXP_BITS >= exp(y / 2**EXP_BITS), for y >= 0.

    The argument is halved until it is at most 1/8, the series is summed with
    every term rounded up and its remainder bounded by twice the next term
    (valid for an argument of at most 1/2), and the result is squared back
    with every square rounded up.
    """
    assert y >= 0
    shift = max(0, y.bit_length() - EXP_BITS + 3)
    t = ceil_div(y, 1 << shift)
    one = 1 << EXP_BITS
    assert 8 * t <= one
    term = total = one
    for i in range(1, EXP_TERMS):
        term = ceil_div(term * t, i << EXP_BITS)
        total += term
    total += 2 * ceil_div(term * t, EXP_TERMS << EXP_BITS)
    for _ in range(shift):
        total = ceil_div(total * total, one)
    return total


def grid_exponent(divisor: Fraction, grid: int) -> int:
    """Smallest integer T with ((grid+1)/grid)**T >= divisor."""
    def reaches(t):
        if t >= 0:
            return (grid + 1)**t * divisor.denominator >= divisor.numerator * grid**t
        return grid**(-t) * divisor.denominator >= divisor.numerator * (grid + 1)**(-t)
    lo, hi = -1, 1
    while not reaches(hi):
        hi *= 2
    while reaches(lo):
        lo *= 2
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if reaches(mid):
            hi = mid
        else:
            lo = mid
    assert reaches(hi) and not reaches(hi - 1)
    return hi


def tail_tables(widths, divisor: Fraction, grid: int, mass_bits: int):
    """Grid masses for lower_tail_bound.

    Z_c is the comparison variable with Pr[Z_c <= u] = min(1, (21/40)**c *
    exp(3u)) for u >= 0. With r = (grid+1)/grid and K_c = floor(log_r Z_c)
    (minus infinity at Z_c = 0), Pr[K_c <= j] <= Pr[Z_c <= r**(j+1)]. For
    each width the table G_c(j) below is a nondecreasing integer upper bound
    of 2**mass_bits times that probability, equal to 2**mass_bits from
    top_c on; so it is the distribution function of a variable that is
    stochastically below K_c. Returns (D, masses) with masses[i][m] the
    mass of that variable at top_c - m for 0 <= m <= D, where D = sum of
    the tops minus T and T = grid_exponent(divisor, grid); D < 0 means that
    no outcome reaches the divisor.
    """
    one = 1 << mass_bits
    up, down = [1 << EXP_BITS], [1 << EXP_BITS]

    def power(j):  # integer upper bound of r**j * 2**EXP_BITS
        if j >= 0:
            while len(up) <= j:
                up.append(ceil_div(up[-1] * (grid + 1), grid))
            return up[j]
        while len(down) <= -j:
            down.append(ceil_div(down[-1] * grid, grid + 1))
        return down[-j]

    @lru_cache(None)
    def exponential(j):
        return exp_upper(3 * power(j + 1))

    def cdf(c, j):
        return min(one, ceil_div((21**c * exponential(j)) << mass_bits, 40**c << EXP_BITS))

    tops = {}
    for c in set(widths):
        j = 0
        if cdf(c, 0) >= one:
            while cdf(c, j - 1) >= one:
                j -= 1
        else:
            while cdf(c, j) < one:
                j += 1
        tops[c] = j
    depth = sum(tops[c] for c in widths) - grid_exponent(divisor, grid)
    if depth < 0:
        return depth, None
    tables = {}
    for c in set(widths):
        values = [cdf(c, tops[c] - depth - 1)]
        for j in range(tops[c] - depth, tops[c]):
            values.append(max(values[-1], cdf(c, j)))
        values.append(one)
        tables[c] = [values[depth + 1 - m] - values[depth - m] for m in range(depth + 1)]
        assert all(mass >= 0 for mass in tables[c]) and sum(tables[c]) <= one
    return depth, [tables[c] for c in widths]


def lower_tail_bound(widths, divisor: Fraction, grid: int, mass_bits: int) -> Fraction:
    """Exact rational upper bound of Pr[prod_i Z_{widths[i]} < divisor].

    The Z are independent. The product is below the divisor only if the sum
    of the K_c of tail_tables is at most T - 1; replacing each K_c by the
    stochastically smaller grid variable can only raise that probability.
    The bound is one minus the probability that the grid variables sum to
    at least T, an exact sum of products of integer masses (one integer
    product per width, coefficients packed in fixed slots).
    """
    depth, masses = tail_tables(widths, divisor, grid, mass_bits)
    if depth < 0:
        return Fraction(1)
    slot = len(widths) * mass_bits // 8 + 1
    length = slot * (depth + 1)
    mask = (1 << (8 * length)) - 1
    packed = [int.from_bytes(b''.join(mass.to_bytes(slot, 'little') for mass in table), 'little')
              for table in masses]
    product = packed[0]
    for factor in packed[1:]:
        product = (product * factor) & mask
    raw = product.to_bytes(length, 'little')
    reached = sum(int.from_bytes(raw[i:i + slot], 'little') for i in range(0, length, slot))
    bound = 1 - Fraction(reached, 1 << (mass_bits * len(widths)))
    assert 0 < bound <= 1
    return bound


def collapse_term(widths) -> Fraction:
    """1 - prod_i (1 - 2**-c_i): some layer of one group collapses."""
    survive = Fraction(1)
    for c in widths:
        survive *= 1 - Fraction(1, 1 << c)
    return 1 - survive


def layer_thresholds(cap: int, layers: int):
    root = math.isqrt(cap)
    return [(root << (layers - i)) + 1 for i in range(layers + 1)]


def fan_in_no_wrap(exponents, widths, cap: int, q: int) -> bool:
    """f_i * (tau_{i-1} - 1) <= (q-1)/2 for every layer; f_1 = d_1, f_i = c_{i-1} * d_i."""
    tau = layer_thresholds(cap, len(widths))
    previous = 1
    for i, (e, width) in enumerate(zip(exponents, widths)):
        if 2 * previous * (1 << e) * (tau[i] - 1) > q - 1:
            return False
        previous = width
    return True


def costs(exponents, groups, widths):
    n, previous, consumed = 1 << sum(exponents), 1, 0
    matrix = retained = forward_tail = 0
    for i, (e, width) in enumerate(zip(exponents, widths)):
        matrix += groups * previous * width * (1 << e)
        if i:
            forward_tail += groups * previous * width * (n >> consumed)
        consumed += e
        if i + 1 < len(widths):
            retained += groups * width * (n >> consumed)
        previous = width
    return matrix, retained, forward_tail


def geometry(log_n, groups, widths, theta):
    @lru_cache(None)
    def suffix(i, used):
        if i == len(widths):
            return (0, 0, ()) if used == log_n else None
        previous = widths[i - 1] if i else 1
        candidates = []
        for e in range(1, log_n - used - (len(widths) - i - 1) + 1):
            rest = suffix(i + 1, used + e)
            if rest is None:
                continue
            v = groups * previous * widths[i] * (1 << e)
            s = groups * widths[i] * (1 << (log_n - used - e)) if i + 1 < len(widths) else 0
            candidates.append((v + theta * s + rest[0], s + rest[1], (e,) + rest[2]))
        return min(candidates) if candidates else None
    objective, retained, exponents = suffix(0, 0)
    v, s, forward = costs(exponents, groups, widths)
    assert s == retained and objective == v + theta * s
    products = (1 << exponents[0]) - 1
    for i in range(1, len(widths)):
        d = 1 << exponents[i]
        products += min(groups * widths[i - 1] * (d - 1),
                        d - 1 + groups * widths[i - 1] * widths[i])
    return {"theta": theta, "radix_exponents": list(exponents),
            "radices": [1 << e for e in exponents], "matrix_entries_V": v,
            "retained_prefix_entries_S": s,
            "retained_entries_including_terminal": s + groups * widths[-1],
            "forward_after_first_contributions": forward,
            "verifier_extension_products_P": products,
            "objective_value": objective}


def small_self_test():
    for value in range(1, 100):
        for p in range(1, 8):
            c = ceil_root(value, 3, p)
            assert 3 * (c - 1)**p < value <= 3 * c**p
    for m in range(5, 10):
        for widths in ((2, 3), (3, 2, 4)):
            for theta in (0, 1, 4):
                candidates = []
                for cuts in combinations(range(1, m), len(widths) - 1):
                    ends = (0,) + cuts + (m,)
                    exps = tuple(b - a for a, b in zip(ends, ends[1:]))
                    v, s, _ = costs(exps, 4, widths)
                    candidates.append((v + theta * s, s, exps))
                got = geometry(m, 4, widths, theta)
                assert (got['objective_value'], got['retained_prefix_entries_S'],
                        tuple(got['radix_exponents'])) == min(candidates)
    # exp_upper against a rational enclosure of e, and its rounding direction.
    unit = 1 << EXP_BITS
    assert Fraction(2718281828459045, 10**15) < Fraction(exp_upper(unit), unit) < Fraction(2718281828459046, 10**15)
    assert Fraction(2980957987041728, 10**12) < Fraction(exp_upper(8 * unit), unit) < Fraction(2980957987041729, 10**12)
    assert exp_upper(0) == unit
    for divisor in (Fraction(1, 3), Fraction(1), Fraction(13, 5), Fraction(4096)):
        for grid in (7, 64):
            t = grid_exponent(divisor, grid)
            assert Fraction(grid + 1, grid)**t >= divisor > Fraction(grid + 1, grid)**(t - 1)
    # One variable: the bound encloses the closed form min(1, (21/40)**c * exp(3*divisor)).
    grid, bits = 64, 64
    for c in (20, 43):
        for divisor in (Fraction(1, 2), Fraction(1), Fraction(3)):
            got = lower_tail_bound((c,), divisor, grid, bits)
            atom = Fraction(21, 40)**c
            widened = 3 * divisor * Fraction(grid + 1, grid)**2
            ceiling = atom * Fraction(exp_upper(ceil_div(widened.numerator << EXP_BITS, widened.denominator)), unit)
            assert atom <= got <= ceiling * (1 + Fraction(1, 1 << 100)) + Fraction(2, 1 << bits), (c, divisor)
    # Two and three variables: the packed product equals a direct sum over the same masses.
    for widths, divisor in (((20, 24), Fraction(9)), ((12, 16, 12), Fraction(5))):
        depth, masses = tail_tables(widths, divisor, 16, 32)
        assert depth >= 0
        reached = 0

        def walk(i, used, weight):
            nonlocal reached
            if i == len(widths):
                reached += weight
                return
            for m in range(depth - used + 1):
                if masses[i][m]:
                    walk(i + 1, used + m, weight * masses[i][m])
        walk(0, 0, 1)
        assert lower_tail_bound(widths, divisor, 16, 32) == 1 - Fraction(reached, 1 << (32 * len(widths)))
    assert lower_tail_bound((3, 3), Fraction(1000), 16, 32) == 1
    assert not fan_in_no_wrap((60, 1), (2, 2), 1 << 20, (1 << 64) - 59)
    assert fan_in_no_wrap((10, 1), (2, 2), 1 << 20, (1 << 64) - 59)


def generate():
    source_path = HERE / 'dense160.json'
    source = json.loads(source_path.read_text())
    q = int(source['modulus'])
    level = Fraction(1, 1 << source['projection_bits'])
    grid, mass_bits = source['lower_tail_grid_denominator'], source['lower_tail_mass_bits']
    records = []
    for family in source['records']:
        g, widths = family['groups'], family['widths']
        p = family['honest_abort_moment_order']
        moment = Fraction(1)
        for c in widths:
            for j in range(p):
                moment *= Fraction(c, 2) + j
        assert moment == Fraction(int(family['honest_moment_numerator']),
                                  int(family['honest_moment_denominator']))
        divisor = Fraction(int(family['threshold_divisor_numerator']),
                           int(family['threshold_divisor_denominator']))
        assert divisor > 0
        tail = lower_tail_bound(widths, divisor, grid, mass_bits)
        assert tail == Fraction(int(family['lower_tail_bound_numerator']),
                                int(family['lower_tail_bound_denominator'])), (
            family['name'], 'recomputed lower-tail bound', tail.numerator, tail.denominator)
        collapse = collapse_term(widths)
        assert collapse == Fraction(int(family['collapse_numerator']),
                                    int(family['collapse_denominator']))
        failure = tail + collapse
        assert failure**g <= level, (family['name'], 'group failure with collapse term above the level')
        for log_n in range(MIN_LOG_N, MAX_LOG_N + 1):
            n = 1 << log_n
            target = g * (1 << source['honest_abort_bits']) * n**p * moment
            cap = ceil_root(target.numerator, target.denominator, p)
            tau = layer_thresholds(cap, len(widths))
            threshold = ceil_div((cap + 1) * divisor.denominator, divisor.numerator)
            geometries = [geometry(log_n, g, widths, t) for t in (0, 1, 4)]
            for shape in geometries:
                shape['layer_fan_in_no_wrap'] = fan_in_no_wrap(shape['radix_exponents'], widths, cap, q)
            checks = {
                'projection_failure_bound': failure**g <= level,
                'honest_abort_bound': target <= cap**p,
                'minimal_cap_at_fixed_moment_order': (cap - 1)**p < target,
                'layer_thresholds_halve': all(2 * (tau[i] - 1) < tau[i - 1] for i in range(1, len(tau))),
                'terminal_threshold_above_cap': tau[-1]**2 > cap,
                'layer_fan_in_no_wrap': all(shape['layer_fan_in_no_wrap'] for shape in geometries),
                'threshold_times_divisor_above_cap': divisor * threshold > cap,
                'source_threshold_below_modulus': threshold < q,
                'canonical_defect_no_wrap': n * threshold < (q - threshold)**2 and threshold < q,
            }
            assert all(checks.values()), (family['name'], log_n, checks)
            if log_n == source['max_source_log_n']:
                assert cap == family['cap_per_group']
            records.append({
                'name': family['name'], 'log_n': log_n, 'n': n, 'groups': g,
                'widths': widths, 'terminal_coordinates': g * widths[-1],
                'cap_per_group': str(cap), 'honest_abort_moment_order': p,
                'honest_moment_numerator': str(moment.numerator),
                'honest_moment_denominator': str(moment.denominator),
                'threshold_divisor_numerator': family['threshold_divisor_numerator'],
                'threshold_divisor_denominator': family['threshold_divisor_denominator'],
                'lower_tail_bound_numerator': family['lower_tail_bound_numerator'],
                'lower_tail_bound_denominator': family['lower_tail_bound_denominator'],
                'collapse_numerator': family['collapse_numerator'],
                'collapse_denominator': family['collapse_denominator'],
                'group_failure_numerator': str(failure.numerator),
                'group_failure_denominator': str(failure.denominator),
                'source_threshold': str(threshold),
                'source_threshold_log2': math.log2(threshold),
                'source_threshold_over_honest_energy': float(Fraction(threshold, n)),
                'norm_slack': math.sqrt(float(Fraction(threshold, n))),
                'projection_bits_approx': -g * (math.log2(failure.numerator) - math.log2(failure.denominator)),
                'checks': checks,
                'geometries': geometries,
            })
    return {
        'schema_version': 2, 'scope': 'Exact size-specific arithmetic checks of the numeric conditions of the projection-proof analysis (stated in the field scope of dense160.json), conditional on its comparison and moment statements and on its model (interactive protocol, source fixed before independent ideal ternary matrix entries, binding commitment); no new analytic theorem, no statement about the non-interactive protocol, and no security level of any protocol.',
        'source_artifact_sha256': hashlib.sha256(source_path.read_bytes()).hexdigest(),
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_certificate': 'dense160.json',
        'lower_tail_provenance': 'Recomputed here by lower_tail_bound from the closed-form comparison law, exact integer arithmetic with every rounding toward a larger bound; equal to the fraction stored in dense160.json. The collapse term is a separate exact fraction and is added before the power over groups.',
        'modulus': str(q), 'projection_bits': source['projection_bits'],
        'honest_abort_bits': source['honest_abort_bits'], 'min_source_log_n': MIN_LOG_N,
        'max_source_log_n': MAX_LOG_N,
        'lower_tail_grid_denominator': grid, 'lower_tail_mass_bits': mass_bits,
        'cap_policy': 'Minimal exact integer root at inherited moment order20 (balanced) or21 (verifier); no new moment-order search.',
        'threshold_policy': 'Source threshold = ceil((cap + 1) / threshold_divisor). A source whose centered squared norm is at least the threshold passes one group with probability at most group_failure, under the premises named in scope.',
        'geometry_policy': 'Exact dynamic programming for V+theta*S, theta in {0,1,4}; positive dyadic radices and fixed width families only. S excludes terminal coordinates. Ties minimize S then exponents lexicographically. The weight theta of a geometry is not the threshold divisor.',
        'limitations': ['No global topology or runtime optimality claim.',
                       'Independent groups require separate centered integer terminal-norm caps.',
                       'Source must be fixed before independent projection sampling.',
                       'The comparison and moment statements of the projection-proof analysis are premises; they are not proved or checked here.',
                       'Statistical certificate excludes sumcheck, PCS, Fiat-Shamir, PRG, and privacy guarantees.'],
        'records': records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'sizes.json')
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    small_self_test()
    record = generate()
    if args.verify:
        assert json.loads(args.verify.read_text()) == record
    else:
        args.output.write_text(json.dumps(record, indent=2) + '\n')
    print(f"PASS: {len(record['records'])} exact size certificates; {3*len(record['records'])} optimal fixed-family geometries; small independent root/DP/tail checks.")
    for row in record['records']:
        if row['log_n'] in (MIN_LOG_N, 25, 27, 30, 31, 32, MAX_LOG_N):
            print(row['name'], row['log_n'], 'cap', row['cap_per_group'],
                  'log2Q', round(row['source_threshold_log2'], 4),
                  'theta1 radices', row['geometries'][1]['radix_exponents'])


if __name__ == '__main__':
    main()
