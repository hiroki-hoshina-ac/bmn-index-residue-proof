"""Exact denominator, mass coefficient by mass coefficient, of one U(3) vacuum face."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import gcd, prod

from sympy import Poly, cyclotomic_poly, divisors, symbols

from kkkl_complete_vacuum_faces import first_faces
from kkkl_cross_flag_walls import fingerprint
from kkkl_mixed_period_relations import evaluate

Q = Fraction


def vacuum_face():
    rot, mass = (Q(2), Q(7), Q(1, 14)), Q(19)
    faces = defaultdict(Counter)
    for axis, patch, pole, factors, _, _, shapes, _ in first_faces(rot, mass):
        signature, _ = fingerprint(rot, mass, shapes, factors, {}, {}, pole, pole)
        faces[axis, patch][signature] -= 1
    face = faces[0, 0]
    assert len(faces) == 6 and len(face) == 9
    assert all(terms == face for terms in faces.values())
    return face


def common_fraction(terms):
    denominator = Counter()
    for _, _, factors in terms:
        for v, n in factors:
            if n < 0:
                assert v[2] == 0
                denominator[v] = max(denominator[v], -n)
    numerator = Counter()
    for (sign, mono, factors), weight in terms.items():
        polynomial = {mono: sign * weight}
        powers = denominator.copy()
        powers.update(dict(factors))
        for (x, y, h), power in powers.items():
            assert power >= 0
            for _ in range(power):
                new = Counter(polynomial)
                for (i, j, k), c in polynomial.items():
                    new[i+x, j+y, k+h] -= c
                polynomial = {v: c for v, c in new.items() if c}
        numerator.update(polynomial)
    by_mass = defaultdict(dict)
    for (i, j, h), c in numerator.items():
        if c:
            by_mass[h][i, j] = c
    return by_mass, denominator


def divide_along_lines(poly, direction, coefficients):
    """Exact division in each coset of Z*direction in the rotation lattice."""
    x, y = direction
    assert (x, y) > (0, 0) and gcd(x, y) == 1 and coefficients[-1] == 1
    lines = defaultdict(list)
    for (a, b), c in poly.items():
        lines[a*y-b*x].append((a, b, c))
    quotient = {}
    for line in lines.values():
        line.sort()
        a, b, _ = line[0]
        row = {((i-a)//x if x else (j-b)//y): c for i, j, c in line}
        for n in range(max(row)-len(coefficients)+1, -1, -1):
            lead = row.get(n+len(coefficients)-1, 0)
            if lead:
                quotient[a+x*n, b+y*n] = lead
                for k, d in enumerate(coefficients):
                    row[n+k] = row.get(n+k, 0) - lead*d
        if any(row.values()):
            return None
    return quotient


def reduced_fraction(numerator, common):
    factors = Counter()
    for (x, y, _), n in common.items():
        g = gcd(x, y)
        for order in divisors(g):
            factors[(x//g, y//g), order] += n
    # prod Phi_d(X) = X^g-1, whereas each original denominator is 1-X^g.
    sign = (-1)**sum(common.values())
    numerator = {v: sign*c for v, c in numerator.items()}
    t = symbols('t')
    for (direction, order), n in sorted(factors.items()):
        coeffs = [int(a) for a in reversed(Poly(cyclotomic_poly(order, t), t).all_coeffs())]
        for _ in range(n):
            quotient = divide_along_lines(numerator, direction, coeffs)
            if quotient is None:
                break
            factors[direction, order] -= 1
            numerator = quotient
    return numerator, +factors


def expected_denominator():
    factors = Counter({(v, 1): 2 for v in ((1, -1), (1, 2), (2, 1))})
    for v in ((1, 0), (0, 1), (1, 1)):
        for order in (1, 3):
            factors[v, order] = 1
    for v in ((1, 5), (5, 1), (4, 5), (4, -1), (1, -4), (5, 4)):
        factors[v, 1] = 1
    return factors


def reduced_faces():
    terms = vacuum_face()
    by_mass, common = common_fraction(terms)
    assert set(by_mass) == set(range(-7, 10))
    expected = expected_denominator()
    rows = {}
    for h, polynomial in sorted(by_mass.items()):
        rows[h], denominator = reduced_fraction(polynomial, common)
        assert denominator == expected
    assert (len(rows[-1]), len(rows[-2])) == (307, 276)
    t = symbols('t')
    for a, b, m in ((Q(2), Q(7), Q(19)), (Q(3), Q(5), Q(23))):
        den = prod(cyclotomic_poly(order, t).subs(t, a**x*b**y)**n
                   for ((x, y), order), n in expected.items())
        num = sum(c*a**i*b**j*m**h for h, row in rows.items() for (i, j), c in row.items())
        assert num/den == evaluate(terms, (a, b, m))
    return rows, expected


if __name__ == '__main__':
    rows, denominator = reduced_faces()
    print('six identical faces; 15 irreducible components in each of 17 mass coefficients')
    for h, poly in rows.items():
        print(h, len(poly))
