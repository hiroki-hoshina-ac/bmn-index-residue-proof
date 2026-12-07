"""Finite intersections and boundary periods of U(3) partial flux at degree five."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from math import prod

from kkkl_all_rotation_periods import inventory
from kkkl_cross_flag_walls import fingerprint
from kkkl_degree_four_certificate import cluster_rows
from kkkl_mixed_period_relations import ordered_period_products
from kkkl_moving_faces import tag
from kkkl_partial_flux_faces import perturb

ROT = (Q(2), Q(7), Q(1, 14))
MASS = Q(19)


@lru_cache(None)
def exponents(value):
    return tag(value, (2, 7, 19))


def shifted(column, signature, value, coefficient):
    if coefficient:
        sign, mono, factors = signature
        powers = tuple(a+b for a, b in zip(mono, exponents(value)))
        column[1, powers, factors] += sign*coefficient


def moments(factors, at_infinity):
    """First two coefficients of prod (1-Xt)^n in the monomial group ring."""
    linear, quadratic = Counter(), Counter()
    for root, n in factors.items():
        if n:
            x = root if at_infinity else 1/root
            for monomial, c in linear.items():
                quadratic[monomial*x] -= c*n
            quadratic[x*x] += n*(n-1)//2
            linear[x] -= n
    return linear, quadratic


def boundaries():
    short, long = defaultdict(Counter), defaultdict(Counter)
    trial_weights = {}
    for rows in cluster_rows(ROT, MASS, 2, (1, 0, -1)):
        roots = [r.copy() for r in perturb(ROT, MASS)]
        for row in rows:
            for all_roots, patch_roots in zip(roots, row[1]):
                all_roots.update(patch_roots)
        shapes = tuple(row[3] for row in rows)
        for axis in (0, 1):
            f, g, h = roots[axis], roots[1-axis], roots[2]
            for pole, order in f.items():
                if order >= 0:
                    continue
                assert order == -1
                key = axis, exponents(pole)
                weight = sum(row[2][axis].get(pole, 0) for row in rows)
                assert trial_weights.setdefault(key, weight) == weight
                reg = f.copy()
                del reg[pole]
                sig, _ = fingerprint(ROT, MASS, shapes, reg, {}, {}, pole, pole)
                # Transverse w=0 yields g'(0) + pole*h'(0);
                # the logarithmic residue of f supplies the other minus sign.
                for factors, scale in ((g, MASS**2/pole), (h, MASS**2)):
                    for root, n in factors.items():
                        shifted(short[key], sig, scale/root, n)
            assert sum(g.values()) == 2
            a, b = moments(f, False)
            c, d = moments(g, True)
            cross = Counter()
            for x, n in a.items():
                for y, k in c.items():
                    cross[x*y] += n*k
            lead = prod(root**(-n) for root, n in g.items())
            # Set u=zw and take transverse z=0. The coefficient of z^0 in
            # f(z)g(u/z) is lead*(b*u^2 + a*c*u + d).
            for pole, order in h.items():
                if order >= 0:
                    continue
                assert order == -1
                reg = h.copy()
                del reg[pole]
                sig, _ = fingerprint(ROT, MASS, shapes, {}, {}, reg, 1, pole)
                column = long[axis, exponents(pole)]
                for i, poly in enumerate((d, cross, b)):
                    scale = MASS**2*lead*pole**(i-1)
                    for monomial, n in poly.items():
                        shifted(column, sig, scale*monomial, -n)
    assert len(short) == len(long) == 50
    return short, long, trial_weights


def intersections():
    points = inventory(ROT, MASS, 2, partial=True, include_mass=True)
    labels = {p: p for p in points}
    first, _ = ordered_period_products(ROT, MASS, labels, partial=True)
    second, _ = ordered_period_products(ROT, MASS, labels, partial=True, axis=1)
    periods = []
    for p, (a, b) in sorted(points.items()):
        lhs, rhs = first[p], second[p]
        # Enforce every zero or equality as a formal product identity.
        if not a:
            assert not any(lhs.values())
        if not b:
            assert not any(rhs.values())
        if a and b:
            diff = lhs.copy()
            diff.subtract(rhs)
            assert a == b and not any(diff.values())
        if a or b:
            periods.append(lhs if a else rhs)
    assert len(points) == 405 and len(periods) == 201
    return periods


def verify_boundaries():
    """Independent scalar residues, including poles from the perturbative measure."""
    from kkkl_mixed_period_relations import evaluate
    from kkkl_partial_flux_faces import face_res, slope
    from kkkl_rank_one_faces import residue

    short, long, _ = boundaries()
    for primes in ((3, 5, 23), (5, 11, 29)):
        a, b, mass = map(Q, primes)
        rot = a, b, 1/(a*b)
        reference = [Counter(), Counter()]
        for rows in cluster_rows(rot, mass, 2, (1, 0, -1)):
            roots = [f.copy() for f in perturb(rot, mass)]
            scale = mass**2*prod(row[0] for row in rows)
            for row in rows:
                for f, local in zip(roots, row[1]):
                    f.update(local)
            for axis in (0, 1):
                f, g, h = roots[axis], roots[1-axis], roots[2]
                for pole, order in f.items():
                    if order < 0:
                        reference[0][axis, tag(pole, primes)] += scale*face_res(
                            f, pole, slope(g), slope(h))
                def second_moment(factors, inverse):
                    vals = [(r if inverse else 1/r, n) for r, n in factors.items() if n]
                    first = -sum(n*r for r, n in vals)
                    return first, (first**2-sum(n*r**2 for r, n in vals))/2
                f1, f2 = second_moment(f, False)
                g1, g2 = second_moment(g, True)
                leading = prod((-1/r)**n for r, n in g.items() if n)
                pref = scale*leading*prod((-1/r)**n for r, n in h.items() if n)
                for pole, order in h.items():
                    if order < 0:
                        value = Q(0)
                        for i, c in enumerate((g2, f1*g1, f2)):
                            powers = h.copy()
                            powers[0] += i-2
                            value += c*residue(pref, powers, pole)
                        reference[1][axis, tag(pole, primes)] += value
        for actual, ref in zip((short, long), reference):
            assert actual.keys() == ref.keys()
            for key, col in actual.items():
                assert evaluate(col, (a, b, mass)) == ref[key]
        print('all 100 boundary residues match at', primes, flush=True)


if __name__ == '__main__':
    verify_boundaries()
