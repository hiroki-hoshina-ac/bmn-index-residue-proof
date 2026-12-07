"""Add one-box zero-flux cycles and second poles on six vacuum faces at d=5."""
from collections import Counter, defaultdict
from itertools import permutations, product
from fractions import Fraction
from math import prod
from pathlib import Path
from random import Random
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np

from kkkl_binomial_identity import emit
from kkkl_complete_vacuum_faces import first_faces
from kkkl_cross_flag_walls import fingerprint
from kkkl_degree_four_certificate import cluster_rows
from kkkl_fifth_partial_periods import (MASS, ROT, boundaries, exponents, intersections,
                                        moments, shifted)
from kkkl_fifth_partial_span import evaluate, row_reduce
from kkkl_fifth_rotation_divisor import common_fraction, vacuum_face
from kkkl_mixed_wall_columns import build
from kkkl_unrefined_charge_reconstruction import orbits


def vacuum_periods():
    columns = defaultdict(Counter)
    for axis, patch, pole, first, second, long, shapes, _ in first_faces(ROT, MASS):
        restricted = second.copy()
        for root, n in long.items():
            restricted[root/pole] += n
        for x, order in restricted.items():
            if order < 0:
                assert order == -1
                regular = restricted.copy()
                del regular[x]
                sig, _ = fingerprint(ROT, MASS, shapes, first, regular, {}, pole, pole*x)
                # Two logarithmic residues have the same sign under both short-axis orderings.
                columns[axis, patch, exponents(x)][sig] += 1
    return columns


def boundary_column(column, sig, scale, pole, first, second):
    # Coefficient through order two of a product of two unit Taylor series.
    a, b = first
    c, d = second
    for x, n in b.items():
        shifted(column, sig, scale*x, -n)
    for x, n in d.items():
        shifted(column, sig, scale*x*pole**2, -n)
    for x, n in a.items():
        for y, k in c.items():
            shifted(column, sig, scale*x*y*pole, -n*k)


def zero_periods():
    columns = defaultdict(Counter)
    finite = 0
    for rows in cluster_rows(ROT, MASS, 1, (0, 0, 0)):
        shapes = tuple(row[3] for row in rows)
        roots = [Counter({Fraction(1): 2}) for _ in range(3)]
        for row in rows:
            for factors, patch in zip(roots, row[1]):
                factors.update(patch)
        axes = [[p for p, n in f.items() if n < 0] for f in roots]
        points = set(product(axes[0], axes[1]))
        points.update((p, r/p) for p, r in product(axes[0], axes[2]))
        points.update((r/q, q) for q, r in product(axes[1], axes[2]))
        for p, q in points:
            assert sum(f[x] for f, x in zip(roots, (p, q, p*q))) > -2
            finite += 1
        for axis in (0, 1):
            f, g, h = roots[axis], roots[1-axis], roots[2]
            for p in axes[axis]:
                reg = f.copy()
                assert reg.pop(p) == -1
                sig, _ = fingerprint(ROT, MASS, shapes, reg, {}, {}, p, p)
                boundary_column(columns['short', axis, exponents(p)], sig, MASS**4/p**2, p,
                                moments(g, False), moments(h, False))
            assert sum(g.values()) == 2
            lead = prod(r**(-n) for r, n in g.items())
            for p in axes[2]:
                reg = h.copy()
                assert reg.pop(p) == -1
                sig, _ = fingerprint(ROT, MASS, shapes, {}, {}, reg, 1, p)
                boundary_column(columns['long', axis, exponents(p)], sig, MASS**4*lead/p**2, p,
                                moments(g, True), moments(f, False))
    assert finite == 9
    return columns


def certify(columns, pivots, reduced, prime, path):
    shared = set()
    pending = 0
    with path.open('w') as out:
        for i in range(326, 458):
            if i in pivots:
                continue
            row, = np.flatnonzero(reduced[:, i])
            j = pivots[row]
            sign = int(reduced[row, i])
            sign = -1 if sign == prime-1 else sign
            assert abs(sign) == 1
            if i < 350:
                assert 25 <= j < 326
                shared.add(j)
            else:
                assert 350 <= j < 368
            diff = Counter()
            for factor, col in ((1, columns[i]), (-sign, columns[j])):
                for (s, e, fs), w in col.items():
                    diff[1, e, fs] += factor*s*w
            terms = {k: n for k, n in diff.items() if n}
            if terms:
                emit(terms, out)
                pending += 1
    assert len(shared) == 3
    for j in shared:
        terms = {k: w for k, w in columns[j].items() if w}
        masses, _ = common_fraction(terms)
        assert set(masses) == set(range(1, 8))
    return pending


def companion_columns():
    mixed = build(degree=4)
    short, long, _ = boundaries()
    zero, vacuum = zero_periods(), vacuum_periods()
    assert (len(zero), len(vacuum)) == (24, 108)
    columns = [mixed[k] for k in sorted(mixed)] + [vacuum_face()]
    columns += [short[k] for k in sorted(short)] + intersections() + [long[k] for k in sorted(long)]
    columns += [zero[k] for k in sorted(zero)] + [vacuum[k] for k in sorted(vacuum)]
    return columns


def main():
    columns = companion_columns()
    allowed = sorted({(a-c,b-c,h) for h,t in orbits(5) for a,b,c in permutations(t)})
    physical = [{(1, e, ()): 1} for e in allowed]
    for prime, seed in ((998244353, 741), (1000000007, 1667)):
        rng = Random(seed)
        pts = [tuple(rng.randrange(2, prime) for _ in range(3)) for _ in range(420)]
        pivots, reduced = row_reduce(evaluate(columns+physical, prime, pts), prime)
        assert len(pivots) == 345 and pivots[-195:] == list(range(458, 653))
        assert pivots[132:150] == list(range(350, 368))
        print(prime, 'rank 150; with 195 physical monomials rank 345', flush=True)
        if prime == 998244353:
            with TemporaryDirectory() as temp:
                path = Path(temp)/'checks.dat'
                count = certify(columns, pivots, reduced, prime, path)
                binary = Path(temp)/'verify'
                run(['g++', '-O3', Path(__file__).with_name('kkkl_binomial_zero.cc'),
                     '-lgmpxx', '-lgmp', '-o', binary], check=True)
                with path.open() as src:
                    out = run([binary], stdin=src, text=True, capture_output=True, check=True)
                assert len(out.stdout.splitlines()) == count
                print('114 added equalities verified, integer certificates:', count,
                      '; shared functions have mass support 1 through 7', flush=True)


if __name__ == '__main__':
    main()
