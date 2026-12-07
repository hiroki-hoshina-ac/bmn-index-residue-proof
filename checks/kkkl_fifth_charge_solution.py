"""Solve for all physical fifth-degree charges before comparing to a contour table."""
from collections import Counter
from fractions import Fraction as Q
from itertools import permutations
from random import Random

from sympy import QQ
from sympy.polys.fields import field

from kkk_lens_origin_d5 import origin
from kkkl_abelian_origin_moments import calculate
from kkkl_degree_four_certificate import mixed_terms
from kkkl_fifth_face_identity import combined_character
from kkkl_fifth_partial_periods import boundaries, intersections
from kkkl_fifth_partial_span import evaluate, row_reduce
from kkkl_fifth_rotation_divisor import common_fraction, reduced_fraction, vacuum_face
from kkkl_mixed_wall_columns import build
from kkkl_unrefined_charge_reconstruction import orbits
from kkkl_zero_flux_one_box import one_box


def laurent(value):
    (shift, scale), = value.denom.to_dict().items()
    result = {}
    for exp, c in value.numer.to_dict().items():
        coeff = c/scale
        assert coeff.denominator == 1
        result[tuple(i-j for i, j in zip(exp, shift))] = int(coeff)
    return Counter(result)


def solve():
    _, a, b, m = field('a,b,m', QQ)
    rot = a, b, 1/(a*b)
    partial = laurent(calculate(rot, m, 2)[2])
    zero = laurent(m**4*one_box(rot, m, 3))
    vacuum = Counter({(i-k, j-k, 5-i-j-k): c for (d,i,j,k), c in origin().items() if d == 5})
    fixed = partial.copy()
    fixed.update(zero)
    fixed.update(vacuum)
    origin_terms = mixed_terms(4)
    mixed = build(degree=4)
    for col in mixed.values():
        origin_terms.subtract(col)
    for e, c in fixed.items():
        origin_terms[1, e, ()] += c

    short, long, weight = boundaries()
    columns = [mixed[k] for k in sorted(mixed)]+[vacuum_face()]
    columns += [short[k] for k in sorted(short)]+intersections()+[long[k] for k in sorted(long)]
    allowed = sorted({(a-c, b-c, h) for h, t in orbits(5) for a, b, c in permutations(t)})
    # A lambda - S gamma = -O. All 195 physical coefficients are unknown.
    minus_support = [{(1, e, ()): -1} for e in allowed]
    rhs = {sig: -w for sig, w in origin_terms.items() if w}
    p = 998244353
    rng = Random(197)
    pts = [tuple(rng.randrange(2, p) for _ in range(3)) for _ in range(360)]
    matrix = evaluate(columns+minus_support+[rhs], p, pts)
    piv, reduced = row_reduce(matrix, p)
    assert len(piv) == 327 and piv[-195:] == list(range(326, 521))
    inferred = {allowed[j-326]: (int(reduced[i, -1])+p//2)%p-p//2
                for i, j in enumerate(piv) if j >= 326 and reduced[i, -1]}

    # Lift the modular result: the mixed/face identity has its own full integer
    # certificate. Here divide the remaining signed partial-face sum exactly.
    face_terms = Counter()
    for k, terms in short.items():
        if weight[k]:
            for sig, w in terms.items():
                face_terms[sig] += weight[k]*w
    face_terms = {k: w for k, w in face_terms.items() if w}
    masses, den = common_fraction(face_terms)
    faces = Counter()
    for h, polynomial in masses.items():
        num, leftover = reduced_fraction(polynomial, den)
        assert not leftover
        for (i, j), c in num.items():
            assert Q(c).denominator == 1
            faces[i, j, h] = int(c)
    partial.update(faces)
    total = partial.copy()
    for col in (zero, vacuum, combined_character()):
        total.update(col)
    assert inferred == {e: c for e, c in total.items() if c}
    assert len(inferred) == 60 and sum(bool(c) for c in partial.values()) == 75
    targets = [(0, 0, -1), (-1, -1, -2), (1, 0, -2), (0, 1, -2)]
    for name, data in [('partial', partial), ('zero', zero), ('vacuum origin', vacuum),
                       ('all', total)]:
        print(name, [data[k] for k in targets])
    print('vacuum origin subtracted:', [total[k]-vacuum[k] for k in targets])


if __name__ == '__main__':
    solve()
