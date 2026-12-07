"""Certify uniqueness for the U(3) partial-flux cycles and the stated companion sectors."""
from collections import Counter
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from random import Random
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np

from kkkl_binomial_identity import emit
from kkkl_fifth_partial_periods import boundaries, intersections
from kkkl_fifth_rotation_divisor import vacuum_face
from kkkl_mixed_wall_columns import build
from kkkl_unrefined_charge_reconstruction import orbits


def evaluate(columns, prime, points):
    @lru_cache(None)
    def monomial(e):
        return np.array([pow(a, e[0], prime)*pow(b, e[1], prime)*pow(m, e[2], prime) % prime
                         for a, b, m in points], dtype=np.int64)

    @lru_cache(None)
    def binomial(e, n):
        values = (1-monomial(e)) % prime
        if n < 0:
            assert np.all(values)
        return np.array([pow(int(v), n, prime) for v in values], dtype=np.int64)

    @lru_cache(None)
    def term(signature):
        sign, exponent, factors = signature
        values = sign*monomial(exponent)
        for root, n in factors:
            values = values*binomial(root, n) % prime
        return values

    matrix = np.zeros((len(points), len(columns)), dtype=np.int64)
    for j, col in enumerate(columns):
        for sig, weight in col.items():
            if weight:
                assert int(weight) == weight
                matrix[:, j] = (matrix[:, j] + int(weight)*term(sig)) % prime
    return matrix


def row_reduce(matrix, prime):
    a = matrix.copy()
    rank, pivots = 0, []
    for j in range(a.shape[1]):
        choices = np.flatnonzero(a[rank:, j])
        if not len(choices):
            continue
        k = rank + choices[0]
        a[[rank, k]] = a[[k, rank]]
        a[rank] = a[rank]*pow(int(a[rank,j]), -1, prime) % prime
        factors = a[:, j:j+1].copy()
        factors[rank] = 0
        a = (a-factors*a[rank]) % prime
        pivots.append(j)
        rank += 1
    return pivots, a[:rank]


def distinct_periods(columns, pivots, reduced, path):
    """Certify every relation inferred from the evaluation over a prime field."""
    counts = Counter()
    with path.open('w') as out:
        for i, column in enumerate(columns):
            if i in pivots:
                continue
            rows = np.flatnonzero(reduced[:, i])
            assert len(rows) <= 1
            diff = Counter(column)
            if len(rows):
                j = pivots[rows[0]]
                assert 25 <= j < len(columns) and reduced[rows[0], i] == 1
                diff.subtract(columns[j])
            counts['equal' if len(rows) else 'zero'] += 1
            merged = Counter()
            for (sign, mono, bins), w in diff.items():
                merged[1, mono, bins] += sign*w
            remaining = {s: w for s, w in merged.items() if w}
            if remaining:
                emit(remaining, out)
                counts['integer tests'] += 1
    return counts


def main():
    mixed = build(degree=4)
    short, long, _ = boundaries()
    columns = [mixed[k] for k in sorted(mixed)] + [vacuum_face()]
    columns += [short[k] for k in sorted(short)] + intersections() + [long[k] for k in sorted(long)]
    allowed = sorted({(a-c, b-c, h) for h, t in orbits(5) for a, b, c in permutations(t)})
    physical = [{(1, weight, ()): 1} for weight in allowed]
    assert (len(columns), len(allowed)) == (326, 195)
    for prime in (998244353, 1000000007):
        rng = Random(741)
        points = [tuple(rng.randrange(2, prime) for _ in range(3)) for _ in range(380)]
        matrix = evaluate(columns+physical, prime, points)
        pivots, reduced = row_reduce(matrix, prime)
        assert len(pivots) == 327 and pivots[-195:] == list(range(326, 521))
        assert pivots[:25] == list(range(25))
        print(prime, 'ranks 132, 327; 195 independent physical monomials', flush=True)
        if prime == 998244353:
            with TemporaryDirectory() as temp:
                directory = Path(temp)
                tests = directory/'tests.dat'
                counts = distinct_periods(columns, pivots, reduced, tests)
                assert counts['equal'] == 170 and counts['zero'] == 24
                binary = directory/'verify'
                run(['g++', '-O3', Path(__file__).with_name('kkkl_binomial_zero.cc'),
                     '-lgmpxx', '-lgmp', '-o', binary], check=True)
                with tests.open() as src:
                    result = run([binary], stdin=src, capture_output=True, text=True, check=True)
                assert len(result.stdout.splitlines()) == counts['integer tests']
                print('characteristic-zero relations:', dict(counts), flush=True)


if __name__ == '__main__':
    main()
